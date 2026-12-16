use std::io::Write;
use torsion_stream::{AlignedBuf, DIRECT_ALIGN, DirectFile};

const LEN: usize = 1024 * 1024 + 123;

fn pattern() -> Vec<u8> {
    (0..LEN).map(|i| ((i * 31 + 7) % 251) as u8).collect()
}

fn pattern_file() -> (tempfile::TempDir, std::path::PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("pattern.bin");
    std::fs::File::create(&path)
        .unwrap()
        .write_all(&pattern())
        .unwrap();
    (dir, path)
}

#[test]
fn read_range_returns_exact_bytes_at_unaligned_offsets() {
    let (_dir, path) = pattern_file();
    let data = pattern();
    let f = DirectFile::open(&path).unwrap();
    assert_eq!(f.len(), LEN as u64);
    let mut scratch = AlignedBuf::new(4096);
    for offset in [0usize, 1, 4095, 4096, 5000, LEN - 10] {
        for len in [1usize, 100, 8192, 10] {
            let got = f.read_range(offset as u64, len, &mut scratch).unwrap();
            let end = (offset + len).min(LEN);
            assert_eq!(got, &data[offset..end], "offset {offset} len {len}");
        }
    }
}

#[test]
fn read_past_end_is_short_not_error() {
    let (_dir, path) = pattern_file();
    let data = pattern();
    let f = DirectFile::open(&path).unwrap();
    let mut scratch = AlignedBuf::new(4096);
    let got = f.read_range(LEN as u64 - 5, 100, &mut scratch).unwrap();
    assert_eq!(got, &data[LEN - 5..]);
    assert!(
        f.read_range(LEN as u64 + 10, 10, &mut scratch)
            .unwrap()
            .is_empty()
    );
    let mut buf = AlignedBuf::new(8192);
    let n = f
        .read_aligned(((LEN / 4096) * 4096) as u64, &mut buf)
        .unwrap();
    assert_eq!(n, LEN % 4096);
}

#[test]
fn unaligned_offset_is_invalid_input() {
    let (_dir, path) = pattern_file();
    let f = DirectFile::open(&path).unwrap();
    let mut buf = AlignedBuf::new(4096);
    let e = f.read_aligned(1, &mut buf).unwrap_err();
    assert_eq!(e.kind(), std::io::ErrorKind::InvalidInput);
}

#[test]
fn aligned_buf_is_aligned() {
    for len in [0usize, 1, 4096, 5000] {
        let b = AlignedBuf::new(len);
        assert_eq!(b.as_slice().as_ptr() as usize % DIRECT_ALIGN, 0);
        assert_eq!(b.len() % DIRECT_ALIGN, 0);
        assert!(b.len() >= len.max(1));
        assert!(b.as_slice().iter().all(|&x| x == 0));
    }
}

#[test]
fn shared_file_reads_from_threads() {
    let (_dir, path) = pattern_file();
    let data = pattern();
    let f = DirectFile::open(&path).unwrap();
    std::thread::scope(|s| {
        for t in 0..4usize {
            let (f, data) = (&f, &data);
            s.spawn(move || {
                let mut scratch = AlignedBuf::new(4096);
                let off = t * 70_001;
                let got = f.read_range(off as u64, 50_000, &mut scratch).unwrap();
                assert_eq!(got, &data[off..off + 50_000]);
            });
        }
    });
}

#[test]
fn one_handle_per_thread_reads_correct_bytes_concurrently() {
    let (_dir, path) = pattern_file();
    let data = pattern();
    std::thread::scope(|s| {
        for t in 0..4usize {
            let (path, data) = (&path, &data);
            s.spawn(move || {
                let f = DirectFile::open(path).unwrap();
                let mut scratch = AlignedBuf::new(4096);
                for i in 0..50usize {
                    let offset = (t * 100_003 + i * 977) % (LEN - 600);
                    let got = f.read_range(offset as u64, 500, &mut scratch).unwrap();
                    assert_eq!(got, &data[offset..offset + 500]);
                }
            });
        }
    });
}

#[test]
fn read_range_with_huge_len_returns_the_tail() {
    let (_dir, path) = pattern_file();
    let data = pattern();
    let f = DirectFile::open(&path).unwrap();
    let mut scratch = AlignedBuf::new(4096);
    let got = f.read_range(100, usize::MAX, &mut scratch).unwrap();
    assert_eq!(got, &data[100..]);
}

#[test]
fn read_range_past_the_end_is_empty() {
    let (_dir, path) = pattern_file();
    let f = DirectFile::open(&path).unwrap();
    let mut scratch = AlignedBuf::new(4096);
    assert!(
        f.read_range(u64::MAX - 10, 100, &mut scratch)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn try_new_reports_impossible_sizes() {
    let e = AlignedBuf::try_new(usize::MAX).err().unwrap();
    assert_eq!(e.kind(), std::io::ErrorKind::OutOfMemory);
    assert!(AlignedBuf::try_new(4096).is_ok());
}
