//! The rules by which experts in RAM give way to others (`native/core/ram_cache.h`): which place is
//! reused, when an expert is found, and what a read that fails or is cancelled leaves. No GPU needed.

use torsion_sys::ram_cache::RamCache;

const SIZE: u64 = 100;
/// No layer is being served, as when experts are read ahead.
const NOW: u64 = u64::MAX;

/// Experts 0, 1 and 2 in places 0, 1 and 2, used once each at ticks 10, 20 and 30.
fn full() -> RamCache {
    let mut c = RamCache::new(8, &[SIZE; 3]);
    for i in 0..3 {
        c.fill(i, i, 10 * (i as u64 + 1));
        c.set_uses(i, 1);
    }
    c
}

/// Starts reading an expert into a place, in `parts` parts.
fn read(c: &mut RamCache, place: usize, expert: usize, parts: usize) {
    c.empty(place);
    c.fill(place, expert, 40);
    for _ in 0..parts {
        c.begin_part(place);
    }
}

#[test]
fn the_least_used_expert_gives_way_then_the_least_recently_used() {
    let mut c = full();
    assert_eq!(c.coldest_place(SIZE, NOW, 0), Some(0));
    c.set_uses(0, 3);
    c.set_uses(1, 2);
    assert_eq!(c.coldest_place(SIZE, NOW, 0), Some(2));
    c.set_uses(2, 2);
    assert_eq!(c.coldest_place(SIZE, NOW, 0), Some(1));
}

#[test]
fn an_empty_place_comes_first() {
    let mut c = full();
    c.empty(2);
    assert_eq!(c.find(2), None);
    assert_eq!(c.coldest_place(SIZE, NOW, 0), Some(2));
}

#[test]
fn only_a_place_of_the_same_size_will_do() {
    let mut c = RamCache::new(8, &[SIZE, SIZE + 1]);
    c.fill(0, 0, 1);
    c.fill(1, 1, 2);
    assert_eq!(c.coldest_place(SIZE + 1, NOW, 0), Some(1));
    assert_eq!(c.coldest_place(SIZE + 2, NOW, 0), None);
}

#[test]
fn a_place_being_read_into_is_not_reused() {
    let mut c = full();
    read(&mut c, 0, 5, 1);
    assert_eq!(c.coldest_place(SIZE, NOW, 0), Some(1));
    // Nor if a part of it was refused and its expert has been read to another place since.
    c.refuse_part(0);
    assert_eq!(c.coldest_place(SIZE, NOW, 0), Some(1));
    c.end_part(0, true);
    assert_eq!(c.coldest_place(SIZE, NOW, 0), Some(0));
}

#[test]
fn a_place_being_copied_is_not_reused() {
    let mut c = full();
    c.set_copying(0, true);
    assert_eq!(c.coldest_place(SIZE, NOW, 0), Some(1));
    // Not even without an expert.
    c.empty(0);
    assert_eq!(c.coldest_place(SIZE, NOW, 0), Some(1));
    c.set_copying(0, false);
    assert_eq!(c.coldest_place(SIZE, NOW, 0), Some(0));
}

#[test]
fn a_place_used_by_the_layer_being_served_is_not_reused() {
    let mut c = full();
    // The layer's first use was at tick 20.
    c.set_uses(0, 9);
    assert_eq!(c.coldest_place(SIZE, 20, 0), Some(0));
    assert_eq!(c.coldest_place(SIZE, 10, 0), None);
}

#[test]
fn a_place_wanted_by_a_later_layer_is_not_reused() {
    let mut c = full();
    c.set_wanted_by(0, 7);
    assert_eq!(c.coldest_place(SIZE, NOW, 6), Some(1));
    assert_eq!(c.coldest_place(SIZE, NOW, 7), Some(0), "layer 7 is served");
    // A new expert is not wanted for the old one's sake.
    c.empty(0);
    c.fill(0, 5, 0);
    assert_eq!(c.coldest_place(SIZE, NOW, 6), Some(0));
}

#[test]
fn an_expert_is_found_once_all_of_it_is_there() {
    let mut c = full();
    read(&mut c, 0, 5, 3);
    assert_eq!(c.find(0), None, "it gave way");
    for left in [2, 1] {
        assert!(!c.end_part(0, true), "{left} left");
        assert_eq!((c.find(5), c.reading(5)), (None, true), "{left} left");
    }
    assert!(c.end_part(0, true));
    assert_eq!((c.find(5), c.reading(5)), (Some(0), false));
}

#[test]
fn a_part_that_fails_leaves_the_place_empty() {
    for failing in 0..3 {
        let mut c = full();
        read(&mut c, 1, 5, 3);
        for part in 0..3 {
            assert!(!c.end_part(1, part != failing), "part {failing} fails");
        }
        assert_eq!((c.find(5), c.reading(5)), (None, false));
        assert_eq!(c.coldest_place(SIZE, NOW, 0), Some(1));
        // The failure is forgotten with the read.
        read(&mut c, 1, 6, 1);
        assert!(c.end_part(1, true));
        assert_eq!(c.find(6), Some(1));
    }
}

#[test]
fn a_refused_part_leaves_the_place_empty() {
    for accepted in 0..3 {
        let mut c = full();
        read(&mut c, 1, 5, accepted);
        c.refuse_part(1);
        assert_eq!(c.reading(5), accepted > 0);
        for _ in 0..accepted {
            assert!(!c.end_part(1, true), "after {accepted} parts");
        }
        assert_eq!((c.find(5), c.reading(5)), (None, false));
        assert_eq!(c.coldest_place(SIZE, NOW, 0), Some(1));
    }
}

#[test]
fn cancelled_reads_leave_their_places_empty_and_the_others_alone() {
    let mut c = full();
    read(&mut c, 0, 5, 3);
    c.end_part(0, false);
    read(&mut c, 2, 6, 1);
    c.drop_reads();
    assert_eq!((c.find(5), c.find(1), c.find(6)), (None, Some(1), None));
    assert!(!c.reading(5) && !c.reading(6));
    // Neither the parts nor the failure of the cancelled read count for the next one.
    read(&mut c, 0, 5, 1);
    assert!(c.end_part(0, true));
    assert_eq!(c.find(5), Some(0));
}

/// A part of expert 5 is refused, and it is read directly into another place before the parts under
/// way have ended.
#[test]
fn a_read_that_fails_late_does_not_hide_the_expert_read_elsewhere() {
    for cancelled in [false, true] {
        let mut c = full();
        read(&mut c, 0, 5, 1);
        c.refuse_part(0);
        c.empty(1);
        c.fill(1, 5, 50);
        assert_eq!(c.find(5), Some(1));
        if cancelled {
            c.drop_reads();
        } else {
            assert!(!c.end_part(0, true));
        }
        assert_eq!(c.find(5), Some(1), "cancelled: {cancelled}");
        // Place 0 is empty, and what becomes of it does not concern expert 5.
        assert_eq!(c.coldest_place(SIZE, NOW, 0), Some(0));
        c.fill(0, 6, 60);
        c.empty(0);
        assert_eq!((c.find(5), c.find(6)), (Some(1), None));
    }
}

/// The lookahead's condition: an engine without a RAM tier has nowhere to read to, and one with a
/// place for every expert nothing to read.
#[test]
fn reading_ahead_needs_places_but_fewer_than_experts() {
    let can = |places: usize| RamCache::new(8, &vec![SIZE; places]).can_read_ahead();
    assert_eq!([0, 1, 7, 8].map(can), [false, true, true, false]);
}
