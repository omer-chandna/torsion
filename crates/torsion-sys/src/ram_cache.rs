//! Safe view of the test entry of the engines' index of the experts in RAM
//! (`native/core/ram_cache.h`, whose comments say what each operation does).

use std::ptr::NonNull;

/// `torsion_ram_cache`.
#[repr(C)]
struct RawRamCache {
    _opaque: [u8; 0],
}

unsafe extern "C" {
    fn torsion_ram_cache_create(
        n_experts: i32,
        bytes: *const u64,
        n_places: i32,
    ) -> *mut RawRamCache;
    fn torsion_ram_cache_destroy(c: *mut RawRamCache);
    fn torsion_ram_cache_fill(c: *mut RawRamCache, p: i32, expert: i32, tick: u64);
    fn torsion_ram_cache_empty(c: *mut RawRamCache, p: i32);
    fn torsion_ram_cache_begin_part(c: *mut RawRamCache, p: i32);
    fn torsion_ram_cache_refuse_part(c: *mut RawRamCache, p: i32);
    fn torsion_ram_cache_end_part(c: *mut RawRamCache, p: i32, ok: i32) -> i32;
    fn torsion_ram_cache_drop_reads(c: *mut RawRamCache);
    fn torsion_ram_cache_set_uses(c: *mut RawRamCache, expert: i32, n: u32);
    fn torsion_ram_cache_set_copying(c: *mut RawRamCache, p: i32, copying: i32);
    fn torsion_ram_cache_set_wanted_by(c: *mut RawRamCache, p: i32, layer: u64);
    fn torsion_ram_cache_can_read_ahead(c: *const RawRamCache) -> i32;
    fn torsion_ram_cache_find(c: *const RawRamCache, expert: i32) -> i32;
    fn torsion_ram_cache_reading(c: *const RawRamCache, expert: i32) -> i32;
    fn torsion_ram_cache_coldest_place(
        c: *const RawRamCache,
        bytes: u64,
        protect: u64,
        layer: u64,
    ) -> i32;
}

/// The index alone, without memory for the experts. Panics on an expert or a place out of range.
pub struct RamCache {
    raw: NonNull<RawRamCache>,
    experts: usize,
    places: usize,
}

impl RamCache {
    /// For experts `0..experts`, with an empty place for each of `bytes`.
    pub fn new(experts: usize, bytes: &[u64]) -> Self {
        // SAFETY: `bytes` is valid for its length.
        let raw = unsafe {
            torsion_ram_cache_create(
                i32::try_from(experts).unwrap(),
                bytes.as_ptr(),
                i32::try_from(bytes.len()).unwrap(),
            )
        };
        Self {
            raw: NonNull::new(raw).expect("torsion_ram_cache_create"),
            experts,
            places: bytes.len(),
        }
    }

    fn expert(&self, expert: usize) -> i32 {
        assert!(expert < self.experts, "expert {expert}");
        expert as i32
    }

    fn place(&self, place: usize) -> i32 {
        assert!(place < self.places, "place {place}");
        place as i32
    }

    pub fn fill(&mut self, place: usize, expert: usize, tick: u64) {
        // SAFETY: here and below, `raw` is alive and both numbers are in range.
        unsafe {
            torsion_ram_cache_fill(
                self.raw.as_ptr(),
                self.place(place),
                self.expert(expert),
                tick,
            )
        }
    }

    pub fn empty(&mut self, place: usize) {
        unsafe { torsion_ram_cache_empty(self.raw.as_ptr(), self.place(place)) }
    }

    pub fn begin_part(&mut self, place: usize) {
        unsafe { torsion_ram_cache_begin_part(self.raw.as_ptr(), self.place(place)) }
    }

    pub fn refuse_part(&mut self, place: usize) {
        unsafe { torsion_ram_cache_refuse_part(self.raw.as_ptr(), self.place(place)) }
    }

    pub fn end_part(&mut self, place: usize, ok: bool) -> bool {
        unsafe { torsion_ram_cache_end_part(self.raw.as_ptr(), self.place(place), ok.into()) != 0 }
    }

    pub fn drop_reads(&mut self) {
        unsafe { torsion_ram_cache_drop_reads(self.raw.as_ptr()) }
    }

    /// The count `coldest_place` compares; the engine keeps it outside the index.
    pub fn set_uses(&mut self, expert: usize, n: u32) {
        unsafe { torsion_ram_cache_set_uses(self.raw.as_ptr(), self.expert(expert), n) }
    }

    pub fn set_copying(&mut self, place: usize, copying: bool) {
        unsafe {
            torsion_ram_cache_set_copying(self.raw.as_ptr(), self.place(place), copying.into())
        }
    }

    pub fn set_wanted_by(&mut self, place: usize, layer: u64) {
        unsafe { torsion_ram_cache_set_wanted_by(self.raw.as_ptr(), self.place(place), layer) }
    }

    pub fn can_read_ahead(&self) -> bool {
        unsafe { torsion_ram_cache_can_read_ahead(self.raw.as_ptr()) != 0 }
    }

    /// The place where the expert is found.
    pub fn find(&self, expert: usize) -> Option<usize> {
        let p = unsafe { torsion_ram_cache_find(self.raw.as_ptr(), self.expert(expert)) };
        usize::try_from(p).ok()
    }

    pub fn reading(&self, expert: usize) -> bool {
        unsafe { torsion_ram_cache_reading(self.raw.as_ptr(), self.expert(expert)) != 0 }
    }

    pub fn coldest_place(&self, bytes: u64, protect: u64, layer: u64) -> Option<usize> {
        let p =
            unsafe { torsion_ram_cache_coldest_place(self.raw.as_ptr(), bytes, protect, layer) };
        usize::try_from(p).ok()
    }
}

impl Drop for RamCache {
    fn drop(&mut self) {
        // SAFETY: `raw` came from create and is not used again.
        unsafe { torsion_ram_cache_destroy(self.raw.as_ptr()) }
    }
}
