//! Fast helpers — part of the same single `typedcaps` crate.
//!
//! There are not two versions of typedcaps. The crate is one package:
//! the capability/verification core plus this `fast` module, always
//! included, no feature flag and no extra dependency. If you never
//! call anything here, the linker discards it (dead-code elimination),
//! so unused helpers cost no binary size or runtime.
//!
//! These exist because Blood's stdlib ships fast `find_from` and a
//! JSON derive; a capability layer that forces naive loops would lose
//! on real workloads. The helpers are plain functions — wrap them in
//! [`needs!`](crate::needs) at your call site to gate them behind a
//! capability token. Zero dependencies: AVX2/AVX-512 kernels on
//! x86_64 (runtime-detected), 16-byte wasm `simd128` / aarch64
//! NEON kernels where those are compile-time features, SWAR
//! streaming scans as the scalar fallback.
//!
//! ```
//! assert_eq!(typedcaps::fast::count_substring(b"ERROR x ERROR", b"ERROR"), 2);
//! assert_eq!(typedcaps::fast::fnv1a(b"", 0xcbf29ce484222325), 0xcbf29ce484222325);
//! ```

#[path = "fast_regex.rs"]
pub mod regex;

/// 16-byte SIMD kernels (wasm simd128 / aarch64 NEON) for the
/// targets the AVX2 paths do not cover. Compiled only where the
/// feature is a compile-time guarantee; scalar/SWAR elsewhere.
#[cfg(any(
    all(target_arch = "wasm32", target_feature = "simd128"),
    all(target_arch = "aarch64", target_feature = "neon")
))]
#[path = "fast_simd.rs"]
pub(crate) mod simd16;
pub use regex::{FindIter, Regex, RegexError};

/// Index of first occurrence of `needle` byte at/after `from`.
/// AVX2 (runtime-detected, x86_64), wasm simd128 / NEON where
/// compiled in, SWAR fallback elsewhere.
#[inline]
pub fn memchr(needle: u8, haystack: &[u8], from: usize) -> Option<usize> {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    {
        if haystack.len().saturating_sub(from) >= 64 {
            // SAFETY: avx512bw enabled at compile time for this build
            // (e.g. -C target-cpu=native); loads in-bounds. Runtime
            // detection is not used because AVX-512 intrinsics need
            // rustc >= 1.89, above this crate's MSRV.
            return unsafe { memchr_avx512(needle, haystack, from) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if haystack.len().saturating_sub(from) >= 32 && is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 checked at runtime; reads stay in-bounds
            // (only full 32-byte chunks inside the slice are loaded).
            return unsafe { memchr_avx2(needle, haystack, from) };
        }
    }
    #[cfg(any(
        all(target_arch = "wasm32", target_feature = "simd128"),
        all(target_arch = "aarch64", target_feature = "neon")
    ))]
    {
        if haystack.len().saturating_sub(from) >= 16 {
            return simd16::memchr(needle, haystack, from);
        }
    }
    memchr_swar(needle, haystack, from)
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
#[target_feature(enable = "avx512bw")]
unsafe fn memchr_avx512(needle: u8, haystack: &[u8], from: usize) -> Option<usize> {
    use core::arch::x86_64::*;
    let pat = _mm512_set1_epi8(needle as i8);
    let mut i = from;
    while i + 64 <= haystack.len() {
        // SAFETY: i+64 <= len.
        let chunk = unsafe { _mm512_loadu_si512(haystack.as_ptr().add(i) as *const _) };
        let mask = _mm512_cmpeq_epi8_mask(chunk, pat);
        if mask != 0 {
            return Some(i + mask.trailing_zeros() as usize);
        }
        i += 64;
    }
    memchr_swar(needle, haystack, i)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn memchr_avx2(needle: u8, haystack: &[u8], from: usize) -> Option<usize> {
    use core::arch::x86_64::*;
    let pat = _mm256_set1_epi8(needle as i8);
    let mut i = from;
    while i + 128 <= haystack.len() {
        // SAFETY: i+128 <= len, four in-bounds unaligned loads.
        let mut masks = [0u32; 4];
        for (k, off) in [0usize, 32, 64, 96].into_iter().enumerate() {
            let chunk =
                unsafe { _mm256_loadu_si256(haystack.as_ptr().add(i + off) as *const __m256i) };
            masks[k] = _mm256_movemask_epi8(_mm256_cmpeq_epi8(chunk, pat)) as u32;
        }
        if masks[0] | masks[1] | masks[2] | masks[3] != 0 {
            for (k, &m) in masks.iter().enumerate() {
                if m != 0 {
                    return Some(i + k * 32 + m.trailing_zeros() as usize);
                }
            }
        }
        i += 128;
    }
    while i + 64 <= haystack.len() {
        // SAFETY: i+64 <= len, two in-bounds unaligned loads.
        let a = unsafe { _mm256_loadu_si256(haystack.as_ptr().add(i) as *const __m256i) };
        let b = unsafe { _mm256_loadu_si256(haystack.as_ptr().add(i + 32) as *const __m256i) };
        let ma = _mm256_movemask_epi8(_mm256_cmpeq_epi8(a, pat)) as u32;
        let mb = _mm256_movemask_epi8(_mm256_cmpeq_epi8(b, pat)) as u32;
        if ma != 0 {
            return Some(i + ma.trailing_zeros() as usize);
        }
        if mb != 0 {
            return Some(i + 32 + mb.trailing_zeros() as usize);
        }
        i += 64;
    }
    while i + 32 <= haystack.len() {
        // SAFETY: i+32 <= len, unaligned load of 32 in-bounds bytes.
        let chunk = unsafe { _mm256_loadu_si256(haystack.as_ptr().add(i) as *const __m256i) };
        let eq = _mm256_cmpeq_epi8(chunk, pat);
        let mask = _mm256_movemask_epi8(eq) as u32;
        if mask != 0 {
            return Some(i + mask.trailing_zeros() as usize);
        }
        i += 32;
    }
    memchr_swar(needle, haystack, i)
}

/// SWAR fallback: 8 bytes at a time, no intrinsics.
#[inline]
fn memchr_swar(needle: u8, haystack: &[u8], from: usize) -> Option<usize> {
    if from >= haystack.len() {
        return None;
    }
    let hay = &haystack[from..];
    let broadcast = u64::from_ne_bytes([needle; 8]);
    let mut i = 0usize;
    // Main SWAR loop: 8 bytes at a time.
    while i + 8 <= hay.len() {
        let chunk = u64::from_le_bytes(hay[i..i + 8].try_into().unwrap());
        let x = chunk ^ broadcast;
        // Classic zero-byte detection.
        let found = x.wrapping_sub(0x0101_0101_0101_0101) & !x & 0x8080_8080_8080_8080;
        if found != 0 {
            return Some(from + i + (found.trailing_zeros() / 8) as usize);
        }
        i += 8;
    }
    while i < hay.len() {
        if hay[i] == needle {
            return Some(from + i);
        }
        i += 1;
    }
    None
}

/// Approximate byte frequency rank (lower = rarer) for anchor
/// selection. Uppercase/digits/punctuation are rare in log/text
/// workloads; common lowercase/space are not.
pub(crate) fn byte_rarity(b: u8) -> u8 {
    match b {
        b' ' | b'e' | b't' | b'a' | b'o' | b'i' | b'n' | b's' | b'r' => 200,
        b'h' | b'l' | b'd' | b'c' | b'u' | b'm' | b'f' | b'p' | b'g' => 150,
        b'w' | b'y' | b'b' | b'v' | b'k' | b'x' | b'j' | b'q' | b'z' => 100,
        b'\n' => 120,
        b'0'..=b'9' => 60,
        b'A'..=b'Z' => 40,
        _ => 10,
    }
}

/// Prefilter for a literal scan: `(mode, off)` where mode 0 checks
/// the single byte at `off`, mode 1 the adjacent pair at `off`,
/// mode 2 the adjacent triple at `off`. The pair is anchored on
/// the pattern's rarest byte plus its rarer neighbour (`qux`
/// checks `ux`, `zzqqx` checks `qx`): a single rare byte still
/// hits often enough in real text (`x` in `carol_x`, `q` in
/// `request`) that candidate verifies — or worse, memchr
/// restarts — dominate, while the pair rejects nearly
/// every false candidate in the mask itself for one extra
/// load/compare per 32 bytes. Only uncommon punctuation anchors
/// scan single-byte; all-common-letter patterns (`the`) need the
/// triple because even their rarest pair is frequent.
pub(crate) fn literal_prefilter(pat: &[u8]) -> (u8, usize) {
    if pat.len() == 1 {
        return (0, 0);
    }
    // Rarest byte; ties broken by rarer neighbour.
    let neighbour_rarity = |i: usize| -> u8 {
        let mut best = u8::MAX;
        if i > 0 {
            best = best.min(byte_rarity(pat[i - 1]));
        }
        if i + 1 < pat.len() {
            best = best.min(byte_rarity(pat[i + 1]));
        }
        best
    };
    let anchor = (0..pat.len())
        .min_by_key(|&i| (byte_rarity(pat[i]), neighbour_rarity(i)))
        .unwrap_or(0);
    let b = pat[anchor];
    if byte_rarity(b) <= 10
        && !matches!(
            b,
            b'=' | b'-'
                | b'_'
                | b'"'
                | b'\''
                | b':'
                | b';'
                | b','
                | b'.'
                | b'/'
                | b'\\'
                | b'|'
                | b'('
                | b')'
                | b'['
                | b']'
                | b'{'
                | b'}'
                | b'<'
                | b'>'
        )
    {
        return (0, anchor);
    }
    if byte_rarity(b) >= 150 && pat.len() >= 3 {
        let tri = (0..pat.len() - 2)
            .min_by_key(|&i| {
                byte_rarity(pat[i]) as u16
                    + byte_rarity(pat[i + 1]) as u16
                    + byte_rarity(pat[i + 2]) as u16
            })
            .unwrap_or(0);
        return (2, tri);
    }
    // Rarest adjacent pair; ties prefer the pair ending in the
    // rarer byte, then the later pair (`qux` checks `ux`, not
    // `qu` — `q` is almost always followed by `u`, so `qu`
    // candidates are frequent while `ux` candidates are not).
    let pair = (0..pat.len() - 1)
        .min_by_key(|&i| {
            (
                byte_rarity(pat[i]) as u16 + byte_rarity(pat[i + 1]) as u16,
                byte_rarity(pat[i + 1]),
                std::cmp::Reverse(i),
            )
        })
        .unwrap_or(0);
    (1, pair)
}

/// Sampled single-byte anchor: when some pattern byte is rare
/// in the actual haystack (strided sample, <= 2% of bytes), a
/// one-compare-per-block scan on that byte plus full verify
/// beats the pair/triple prefilter's extra shifted compares
/// per block. Static rarity tables cannot know that `k`
/// occurs only inside `worker-` or `F` only inside `INFO` in
/// log text. Sampling only picks the prefilter; a skewed
/// sample costs speed, never correctness. Returns the anchor
/// offset within `pat`.
pub(crate) fn sampled_anchor(data: &[u8], pat: &[u8]) -> Option<usize> {
    if pat.len() < 3 || data.len() < 8192 {
        return None;
    }
    // Distinct pattern bytes with their first offset.
    let mut bytes: [(u8, usize); 16] = [(0, 0); 16];
    let mut nb = 0usize;
    for (i, &b) in pat.iter().enumerate() {
        if nb < 16 && !bytes[..nb].iter().any(|&(x, _)| x == b) {
            bytes[nb] = (b, i);
            nb += 1;
        }
    }
    let samples = 4096usize.min(data.len());
    let stride = (data.len() / samples).max(1);
    let mut table = [0u32; 256];
    let mut i = 0usize;
    let mut taken = 0usize;
    while i < data.len() && taken < samples {
        table[data[i] as usize] += 1;
        i += stride;
        taken += 1;
    }
    let mut counts = [0u32; 16];
    for (j, &(x, _)) in bytes[..nb].iter().enumerate() {
        counts[j] = table[x as usize];
    }
    let (best, &count) = counts[..nb].iter().enumerate().min_by_key(|(_, c)| *c)?;
    // <= 2% sampled frequency: candidates stay sparse enough
    // that verify cost is below the saved compares.
    if (count as usize) * 50 <= taken {
        Some(bytes[best].1)
    } else {
        None
    }
}

/// First index >= `from` where `hay[i]==a && hay[i+1]==b`.
/// AVX2 shifted-compare where available, memchr+check otherwise.
pub(crate) fn memchr_pair(a: u8, b: u8, haystack: &[u8], from: usize) -> Option<usize> {
    #[cfg(target_arch = "x86_64")]
    {
        if haystack.len().saturating_sub(from) >= 33 && is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 checked; loads stay within the slice
            // (chunk and chunk+1 both fully in-bounds).
            return unsafe { memchr_pair_avx2(a, b, haystack, from) };
        }
    }
    #[cfg(any(
        all(target_arch = "wasm32", target_feature = "simd128"),
        all(target_arch = "aarch64", target_feature = "neon")
    ))]
    {
        if haystack.len().saturating_sub(from) >= 17 {
            return simd16::memchr_pair(a, b, haystack, from);
        }
    }
    let mut pos = from;
    while let Some(hit) = memchr(a, haystack, pos) {
        if haystack.get(hit + 1) == Some(&b) {
            return Some(hit);
        }
        pos = hit + 1;
    }
    None
}

/// `cur` shifted left by `n` bytes (1 or 2), pulling the tail
/// bytes from `next`: result[j] = data[at + j + n] when `cur`
/// holds data[at..at+32] and `next` data[at+32..at+64]. One
/// load per block plus permute/alignr beats a second overlapping
/// shifted load per block in absent-literal scans. The permute
/// fixes alignr's 128-bit lane boundary.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn shift1(
    cur: core::arch::x86_64::__m256i,
    next: core::arch::x86_64::__m256i,
) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::*;
    _mm256_alignr_epi8(_mm256_permute2x128_si256(cur, next, 0x21), cur, 1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn shift2(
    cur: core::arch::x86_64::__m256i,
    next: core::arch::x86_64::__m256i,
) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::*;
    _mm256_alignr_epi8(_mm256_permute2x128_si256(cur, next, 0x21), cur, 2)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn memchr_pair_avx2(a: u8, b: u8, haystack: &[u8], from: usize) -> Option<usize> {
    use core::arch::x86_64::*;
    let pa = _mm256_set1_epi8(a as i8);
    let pb = _mm256_set1_epi8(b as i8);
    let mut i = from;
    // 128-byte unrolled absent scan: independent blocks keep the
    // load/compare ports busy instead of serializing on movemask.
    while i + 160 <= haystack.len() {
        // SAFETY: i+160 <= len; the five block loads (four
        // scanned plus the shift tail) are in-bounds.
        let blocks = [
            unsafe { _mm256_loadu_si256(haystack.as_ptr().add(i) as *const __m256i) },
            unsafe { _mm256_loadu_si256(haystack.as_ptr().add(i + 32) as *const __m256i) },
            unsafe { _mm256_loadu_si256(haystack.as_ptr().add(i + 64) as *const __m256i) },
            unsafe { _mm256_loadu_si256(haystack.as_ptr().add(i + 96) as *const __m256i) },
            unsafe { _mm256_loadu_si256(haystack.as_ptr().add(i + 128) as *const __m256i) },
        ];
        let mut masks = [0u32; 4];
        for (k, m) in masks.iter_mut().enumerate() {
            // SAFETY: AVX2 checked by caller.
            let y = unsafe { shift1(blocks[k], blocks[k + 1]) };
            *m = _mm256_movemask_epi8(_mm256_and_si256(
                _mm256_cmpeq_epi8(blocks[k], pa),
                _mm256_cmpeq_epi8(y, pb),
            )) as u32;
        }
        if masks[0] | masks[1] | masks[2] | masks[3] != 0 {
            for (k, &m) in masks.iter().enumerate() {
                if m != 0 {
                    return Some(i + k * 32 + m.trailing_zeros() as usize);
                }
            }
        }
        i += 128;
    }
    while i + 33 <= haystack.len() {
        // SAFETY: i+33 <= len, both 32-byte loads in-bounds.
        let x = unsafe { _mm256_loadu_si256(haystack.as_ptr().add(i) as *const __m256i) };
        let y = unsafe { _mm256_loadu_si256(haystack.as_ptr().add(i + 1) as *const __m256i) };
        let mask = _mm256_movemask_epi8(_mm256_and_si256(
            _mm256_cmpeq_epi8(x, pa),
            _mm256_cmpeq_epi8(y, pb),
        )) as u32;
        if mask != 0 {
            return Some(i + mask.trailing_zeros() as usize);
        }
        i += 32;
    }
    let mut pos = i;
    while let Some(hit) = memchr(a, haystack, pos) {
        if haystack.get(hit + 1) == Some(&b) {
            return Some(hit);
        }
        pos = hit + 1;
    }
    None
}

/// First index >= `from` where hay[i..i+3] == [a,b,c]. AVX2
/// triple shifted-compare where available.
pub(crate) fn memchr_triple(a: u8, b: u8, c: u8, haystack: &[u8], from: usize) -> Option<usize> {
    #[cfg(target_arch = "x86_64")]
    {
        if haystack.len().saturating_sub(from) >= 34 && is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 checked; all three loads in-bounds.
            return unsafe { memchr_triple_avx2(a, b, c, haystack, from) };
        }
    }
    #[cfg(any(
        all(target_arch = "wasm32", target_feature = "simd128"),
        all(target_arch = "aarch64", target_feature = "neon")
    ))]
    {
        if haystack.len().saturating_sub(from) >= 18 {
            return simd16::memchr_triple(a, b, c, haystack, from);
        }
    }
    let mut pos = from;
    while let Some(hit) = memchr_pair(a, b, haystack, pos) {
        if haystack.get(hit + 2) == Some(&c) {
            return Some(hit);
        }
        pos = hit + 1;
    }
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn memchr_triple_avx2(a: u8, b: u8, c: u8, haystack: &[u8], from: usize) -> Option<usize> {
    use core::arch::x86_64::*;
    let (pa, pb, pc) = (
        _mm256_set1_epi8(a as i8),
        _mm256_set1_epi8(b as i8),
        _mm256_set1_epi8(c as i8),
    );
    let mut i = from;
    while i + 160 <= haystack.len() {
        // SAFETY: i+160 <= len; five block loads in-bounds.
        let blocks = [
            unsafe { _mm256_loadu_si256(haystack.as_ptr().add(i) as *const __m256i) },
            unsafe { _mm256_loadu_si256(haystack.as_ptr().add(i + 32) as *const __m256i) },
            unsafe { _mm256_loadu_si256(haystack.as_ptr().add(i + 64) as *const __m256i) },
            unsafe { _mm256_loadu_si256(haystack.as_ptr().add(i + 96) as *const __m256i) },
            unsafe { _mm256_loadu_si256(haystack.as_ptr().add(i + 128) as *const __m256i) },
        ];
        let mut masks = [0u32; 4];
        for (k, m) in masks.iter_mut().enumerate() {
            // SAFETY: AVX2 checked by caller.
            let y = unsafe { shift1(blocks[k], blocks[k + 1]) };
            let z = unsafe { shift2(blocks[k], blocks[k + 1]) };
            *m = _mm256_movemask_epi8(_mm256_and_si256(
                _mm256_and_si256(_mm256_cmpeq_epi8(blocks[k], pa), _mm256_cmpeq_epi8(y, pb)),
                _mm256_cmpeq_epi8(z, pc),
            )) as u32;
        }
        if masks[0] | masks[1] | masks[2] | masks[3] != 0 {
            for (k, &m) in masks.iter().enumerate() {
                if m != 0 {
                    return Some(i + k * 32 + m.trailing_zeros() as usize);
                }
            }
        }
        i += 128;
    }
    while i + 34 <= haystack.len() {
        // SAFETY: i+34 <= len, three 32-byte loads in-bounds.
        let x = unsafe { _mm256_loadu_si256(haystack.as_ptr().add(i) as *const __m256i) };
        let y = unsafe { _mm256_loadu_si256(haystack.as_ptr().add(i + 1) as *const __m256i) };
        let z = unsafe { _mm256_loadu_si256(haystack.as_ptr().add(i + 2) as *const __m256i) };
        let mask = _mm256_movemask_epi8(_mm256_and_si256(
            _mm256_and_si256(_mm256_cmpeq_epi8(x, pa), _mm256_cmpeq_epi8(y, pb)),
            _mm256_cmpeq_epi8(z, pc),
        )) as u32;
        if mask != 0 {
            return Some(i + mask.trailing_zeros() as usize);
        }
        i += 32;
    }
    let mut pos = i;
    while let Some(hit) = memchr_pair(a, b, haystack, pos) {
        if haystack.get(hit + 2) == Some(&c) {
            return Some(hit);
        }
        pos = hit + 1;
    }
    None
}

/// Teddy prefilter (BurntSushi's design, as used by ripgrep's
/// aho-corasick kernel): for each of `k` byte positions, two
/// 16-entry nibble tables map a byte's low/high nibble to a bitmask
/// of patterns that can match there. One `pshufb` per nibble per
/// position, ANDed together, yields candidate positions for up to
/// 8 patterns at once — including case-insensitive variants, which
/// shifted-compare cannot express. Candidates are always verified
/// against the full pattern(s), so false positives cost time only.
#[cfg(target_arch = "x86_64")]
pub(crate) struct Teddy {
    // lo[j]/hi[j]: 32-byte tables (16 entries duplicated per lane)
    lo: [[u8; 32]; 3],
    hi: [[u8; 32]; 3],
    k: usize,
}

#[cfg(target_arch = "x86_64")]
impl Teddy {
    /// Build for `patterns` (1..=8, non-empty), checking `k` bytes
    /// starting at `off` in each pattern. `ci` adds ASCII case
    /// variants of each checked byte.
    pub(crate) fn new(patterns: &[&[u8]], off: usize, k: usize, ci: bool) -> Option<Teddy> {
        if patterns.is_empty() || patterns.len() > 8 || k == 0 || k > 3 {
            return None;
        }
        if patterns.iter().any(|p| p.len() < off + k) {
            return None;
        }
        let mut lo = [[0u8; 32]; 3];
        let mut hi = [[0u8; 32]; 3];
        for (pi, p) in patterns.iter().enumerate() {
            // 0x80 flag so movemask sees candidate bytes
            let bit = (1u8 << pi) | 0x80;
            for j in 0..k {
                let b = p[off + j];
                let variants = if ci && b.is_ascii_alphabetic() {
                    [b.to_ascii_lowercase(), b.to_ascii_uppercase()]
                } else {
                    [b, b]
                };
                for v in variants {
                    lo[j][(v & 0x0f) as usize] |= bit;
                    lo[j][16 + (v & 0x0f) as usize] |= bit;
                    hi[j][(v >> 4) as usize] |= bit;
                    hi[j][16 + (v >> 4) as usize] |= bit;
                }
            }
        }
        Some(Teddy { lo, hi, k })
    }

    /// Candidate mask for the 32 bytes at `i` (pattern byte `off+j`
    /// read at `i+j`). Caller guarantees `i + 32 + k - 1 <= len`.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn mask_at(&self, ptr: *const u8, i: usize) -> u32 {
        use core::arch::x86_64::*;
        let nib = _mm256_set1_epi8(0x0f);
        let mut acc = _mm256_set1_epi8(-1);
        for j in 0..self.k {
            // SAFETY: caller bounds; tables are 32-byte arrays.
            let chunk = unsafe { _mm256_loadu_si256(ptr.add(i + j) as *const __m256i) };
            let lo_t = unsafe { _mm256_loadu_si256(self.lo[j].as_ptr() as *const __m256i) };
            let hi_t = unsafe { _mm256_loadu_si256(self.hi[j].as_ptr() as *const __m256i) };
            let lo = _mm256_shuffle_epi8(lo_t, _mm256_and_si256(chunk, nib));
            let hi = _mm256_shuffle_epi8(hi_t, _mm256_and_si256(_mm256_srli_epi16(chunk, 4), nib));
            acc = _mm256_and_si256(acc, _mm256_and_si256(lo, hi));
        }
        _mm256_movemask_epi8(acc) as u32
    }
}

#[inline]
fn is_word(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

#[inline]
fn word_ok_at(data: &[u8], s: usize, e: usize) -> bool {
    (s == 0 || !is_word(data[s - 1])) && (e >= data.len() || !is_word(data[e]))
}

/// Pattern verifier with the masked-u64 expectation precomputed
/// once per scan instead of rebuilt per candidate.
struct PatVerify<'a> {
    pat: &'a [u8],
    ci: bool,
    want: u64,
    mask: u64,
}

impl<'a> PatVerify<'a> {
    fn new(pat: &'a [u8], ci: bool) -> Self {
        let mask = if pat.len() >= 8 {
            u64::MAX
        } else if pat.is_empty() {
            0
        } else {
            (1u64 << (pat.len() * 8)) - 1
        };
        let mut pb = [0u8; 8];
        let n = pat.len().min(8);
        pb[..n].copy_from_slice(&pat[..n]);
        PatVerify {
            pat,
            ci,
            want: u64::from_le_bytes(pb) & mask,
            mask,
        }
    }

    #[inline]
    fn check(&self, data: &[u8], cand: usize) -> bool {
        if cand + self.pat.len() > data.len() {
            return false;
        }
        if self.ci {
            data[cand..cand + self.pat.len()].eq_ignore_ascii_case(self.pat)
        } else if self.pat.len() <= 8 && cand + 8 <= data.len() {
            let got = u64::from_le_bytes(data[cand..cand + 8].try_into().unwrap()) & self.mask;
            got == self.want
        } else {
            &data[cand..cand + self.pat.len()] == self.pat
        }
    }
}

/// Whole-buffer literal span scan: one AVX2 pass over 128-byte
/// unrolled blocks, iterating candidate bits from the prefilter
/// mask (Teddy for case-insensitive, rarest-pair/triple
/// shifted compare otherwise) instead of re-entering a memchr
/// search per candidate. Returns `None` when AVX2 is unavailable
/// or the pattern is empty, so callers keep their fallback.
pub(crate) fn find_literal_spans(
    data: &[u8],
    pat: &[u8],
    ci: bool,
    word: bool,
    first_only: bool,
) -> Option<Vec<(usize, usize)>> {
    let mut out = Vec::new();
    for_each_literal_span(data, pat, ci, word, &mut |a, b| {
        out.push((a, b));
        !first_only
    })?;
    Some(out)
}

/// Streaming literal span scan: same AVX2 pass as
/// `find_literal_spans`, invoking `f(start, end)` per
/// non-overlapping occurrence; `f` returns false to stop.
/// `None` when AVX2 is unavailable or the pattern is empty.
pub(crate) fn for_each_literal_span(
    data: &[u8],
    pat: &[u8],
    ci: bool,
    word: bool,
    f: &mut impl FnMut(usize, usize) -> bool,
) -> Option<()> {
    for_each_literal_span_from(data, pat, 0, ci, word, f)
}

/// As `for_each_literal_span`, occurrences starting at/after
/// `from` only.
pub(crate) fn for_each_literal_span_from(
    data: &[u8],
    pat: &[u8],
    from: usize,
    ci: bool,
    word: bool,
    f: &mut impl FnMut(usize, usize) -> bool,
) -> Option<()> {
    #[cfg(target_arch = "x86_64")]
    {
        if !pat.is_empty()
            && data.len().saturating_sub(from) >= 64
            && is_x86_feature_detected!("avx2")
        {
            // SAFETY: AVX2 runtime-checked; loads in-bounds below.
            unsafe { find_literal_spans_avx2(data, pat, from, ci, word, f) };
            return Some(());
        }
    }
    #[cfg(any(
        all(target_arch = "wasm32", target_feature = "simd128"),
        all(target_arch = "aarch64", target_feature = "neon")
    ))]
    {
        if !pat.is_empty() && data.len().saturating_sub(from) >= 32 {
            find_literal_spans_16(data, pat, from, ci, word, f);
            return Some(());
        }
    }
    if !pat.is_empty() && data.len().saturating_sub(from) >= 64 {
        find_literal_spans_swar(data, pat, from, ci, word, f);
        return Some(());
    }
    let _ = (data, pat, from, ci, word, f);
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn find_literal_spans_avx2(
    data: &[u8],
    pat: &[u8],
    from: usize,
    ci: bool,
    word: bool,
    f: &mut impl FnMut(usize, usize) -> bool,
) {
    use core::arch::x86_64::*;
    if data.len() < pat.len() {
        return;
    }
    let last = data.len() - pat.len();
    let tri = if pat.len() >= 3 {
        (0..pat.len() - 2)
            .min_by_key(|&i| {
                byte_rarity(pat[i]) as u16
                    + byte_rarity(pat[i + 1]) as u16
                    + byte_rarity(pat[i + 2]) as u16
            })
            .unwrap_or(0)
    } else {
        0
    };
    // mode: 0 = anchor byte, 1 = shifted pair, 2 = shifted
    // triple, 3 = teddy (ci), per `literal_prefilter`.
    let (mode, off, teddy) = if ci {
        let k = pat.len().min(3);
        let off = if pat.len() >= 3 { tri } else { 0 };
        (3u8, off, Teddy::new(&[pat], off, k, true))
    } else if let Some(off) = sampled_anchor(data, pat) {
        (0u8, off, None)
    } else {
        let (mode, off) = literal_prefilter(pat);
        (mode, off, None)
    };
    let verify = PatVerify::new(pat, ci);
    let pa = _mm256_set1_epi8(pat[off] as i8);
    let pb = _mm256_set1_epi8(pat[(off + 1).min(pat.len() - 1)] as i8);
    let pc = _mm256_set1_epi8(pat[(off + 2).min(pat.len() - 1)] as i8);
    let ptr = data.as_ptr();
    let scan_end = last + off + 1; // candidate checked-byte positions < scan_end
    let mut pos = from; // next match start allowed
    let mut i = from + off;
    // 128-byte unrolled main loop. No software prefetch: it
    // measured slower than the hardware prefetcher on in-cache
    // data, and the scan is sequential either way.
    while i + 160 <= data.len() && i < scan_end {
        let mut masks = [0u32; 4];
        if mode == 3 {
            for (blk, m) in masks.iter_mut().enumerate() {
                let at = i + blk * 32;
                *m = match &teddy {
                    // SAFETY: at+32+k-1 <= i+96+32+2 < i+160 <= len.
                    Some(t) => unsafe { t.mask_at(ptr, at) },
                    None => 0,
                };
            }
        } else {
            // SAFETY: i+160 <= len; five block loads in-bounds.
            let blocks = [
                unsafe { _mm256_loadu_si256(ptr.add(i) as *const __m256i) },
                unsafe { _mm256_loadu_si256(ptr.add(i + 32) as *const __m256i) },
                unsafe { _mm256_loadu_si256(ptr.add(i + 64) as *const __m256i) },
                unsafe { _mm256_loadu_si256(ptr.add(i + 96) as *const __m256i) },
                unsafe { _mm256_loadu_si256(ptr.add(i + 128) as *const __m256i) },
            ];
            for (blk, m) in masks.iter_mut().enumerate() {
                let mut eq = _mm256_cmpeq_epi8(blocks[blk], pa);
                if mode >= 1 {
                    // SAFETY: AVX2 checked by caller.
                    let y = unsafe { shift1(blocks[blk], blocks[blk + 1]) };
                    eq = _mm256_and_si256(eq, _mm256_cmpeq_epi8(y, pb));
                }
                if mode >= 2 {
                    let z = unsafe { shift2(blocks[blk], blocks[blk + 1]) };
                    eq = _mm256_and_si256(eq, _mm256_cmpeq_epi8(z, pc));
                }
                *m = _mm256_movemask_epi8(eq) as u32;
            }
        }
        // Absent-literal fast path: one OR test instead of
        // enumerating four empty masks per 128 bytes.
        if masks[0] | masks[1] | masks[2] | masks[3] == 0 {
            i += 128;
            continue;
        }
        for (blk, mut mask) in masks.into_iter().enumerate() {
            while mask != 0 {
                let bit = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let cand = i + blk * 32 + bit - off;
                if cand < pos || cand > last {
                    continue;
                }
                if verify.check(data, cand) && (!word || word_ok_at(data, cand, cand + pat.len())) {
                    if !f(cand, cand + pat.len()) {
                        return;
                    }
                    pos = cand + pat.len();
                } else if cand >= pos {
                    pos = cand + 1;
                }
            }
        }
        i += 128;
    }
    // Tail: 32-byte blocks, then scalar candidates via memchr.
    while i + 34 <= data.len() && i < scan_end {
        let mut mask = match mode {
            3 => match &teddy {
                // SAFETY: i+34 <= len covers k<=3.
                Some(t) => unsafe { t.mask_at(ptr, i) },
                None => 0,
            },
            _ => {
                // SAFETY: i+34 <= len.
                let x = unsafe { _mm256_loadu_si256(ptr.add(i) as *const __m256i) };
                let mut eq = _mm256_cmpeq_epi8(x, pa);
                if mode >= 1 {
                    let y = unsafe { _mm256_loadu_si256(ptr.add(i + 1) as *const __m256i) };
                    eq = _mm256_and_si256(eq, _mm256_cmpeq_epi8(y, pb));
                }
                if mode >= 2 {
                    let z = unsafe { _mm256_loadu_si256(ptr.add(i + 2) as *const __m256i) };
                    eq = _mm256_and_si256(eq, _mm256_cmpeq_epi8(z, pc));
                }
                _mm256_movemask_epi8(eq) as u32
            }
        };
        while mask != 0 {
            let bit = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let cand = i + bit - off;
            if cand < pos || cand > last {
                continue;
            }
            if verify.check(data, cand) && (!word || word_ok_at(data, cand, cand + pat.len())) {
                if !f(cand, cand + pat.len()) {
                    return;
                }
                pos = cand + pat.len();
            } else if cand >= pos {
                pos = cand + 1;
            }
        }
        i += 32;
    }
    // Remaining starts: direct check (at most ~34+pat.len()).
    let mut cand = pos.max(i.saturating_sub(off));
    while cand <= last {
        if verify.check(data, cand) && (!word || word_ok_at(data, cand, cand + pat.len())) {
            if !f(cand, cand + pat.len()) {
                return;
            }
            cand += pat.len();
        } else {
            cand += 1;
        }
    }
}

/// Multi-literal span scan in one Teddy pass (up to 8 patterns):
/// leftmost match wins, alternation order breaks ties at a start,
/// non-overlapping. `None` when AVX2 is unavailable or there are
/// more than 8 / empty patterns (caller keeps its fallback).
pub(crate) fn find_multi_literal_spans(
    data: &[u8],
    pats: &[&[u8]],
    word: bool,
    first_only: bool,
) -> Option<Vec<(usize, usize)>> {
    let mut out = Vec::new();
    for_each_multi_literal_span(data, pats, word, &mut |a, b| {
        out.push((a, b));
        !first_only
    })?;
    Some(out)
}

/// Streaming multi-literal scan: same Teddy pass, invoking
/// `f(start, end)` per non-overlapping occurrence (false stops),
/// so counting allocates no span vector.
pub(crate) fn for_each_multi_literal_span(
    data: &[u8],
    pats: &[&[u8]],
    word: bool,
    f: &mut impl FnMut(usize, usize) -> bool,
) -> Option<()> {
    #[cfg(target_arch = "x86_64")]
    {
        if !pats.is_empty()
            && pats.len() <= 8
            && pats.iter().all(|p| !p.is_empty())
            && data.len() >= 64
            && is_x86_feature_detected!("avx2")
        {
            // SAFETY: AVX2 runtime-checked; loads in-bounds below.
            unsafe { find_multi_literal_spans_avx2(data, pats, word, f) };
            return Some(());
        }
    }
    #[cfg(any(
        all(target_arch = "wasm32", target_feature = "simd128"),
        all(target_arch = "aarch64", target_feature = "neon")
    ))]
    {
        if !pats.is_empty()
            && pats.len() <= 8
            && pats.iter().all(|p| !p.is_empty())
            && data.len() >= 32
        {
            find_multi_literal_spans_16(data, pats, word, f);
            return Some(());
        }
    }
    if !pats.is_empty() && pats.len() <= 8 && pats.iter().all(|p| !p.is_empty()) && data.len() >= 64
    {
        find_multi_literal_spans_swar(data, pats, word, f);
        return Some(());
    }
    let _ = (data, pats, word, f);
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn find_multi_literal_spans_avx2(
    data: &[u8],
    pats: &[&[u8]],
    word: bool,
    f: &mut impl FnMut(usize, usize) -> bool,
) {
    let min_len = pats.iter().map(|p| p.len()).min().unwrap_or(0);
    if min_len == 0 || data.len() < min_len {
        return;
    }
    // Checked positions cost ~5 uops per 32 bytes each, while a
    // false candidate costs a verify. When every alternative
    // starts with a rare pair (e.g. uppercase level names), two
    // positions already reject nearly everything and the third
    // only slows the scan; common-letter alternatives keep k=3.
    let pair_score: u32 = if min_len >= 2 {
        pats.iter()
            .map(|p| byte_rarity(p[0]) as u32 * byte_rarity(p[1]) as u32)
            .sum()
    } else {
        u32::MAX
    };
    let k = if min_len >= 3 && pair_score > 8000 {
        3
    } else {
        min_len.min(2)
    };
    let Some(teddy) = Teddy::new(pats, 0, k, false) else {
        return;
    };
    // SAFETY: AVX2 checked by caller; bounds inside.
    unsafe {
        match k {
            1 => multi_scan::<1>(data, pats, word, &teddy, f),
            2 => multi_scan::<2>(data, pats, word, &teddy, f),
            _ => multi_scan::<3>(data, pats, word, &teddy, f),
        }
    }
}

/// Teddy scan with `K` checked positions, nibble tables held in
/// registers for the whole pass (reloading them per 32-byte block
/// was the dominant cost on sparse-candidate scans).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn multi_scan<const K: usize>(
    data: &[u8],
    pats: &[&[u8]],
    word: bool,
    teddy: &Teddy,
    f: &mut impl FnMut(usize, usize) -> bool,
) {
    use core::arch::x86_64::*;
    let min_len = pats.iter().map(|p| p.len()).min().unwrap_or(0);
    // SAFETY: tables are 32-byte arrays; AVX2 checked by caller.
    let (lo_t, hi_t) = unsafe {
        (
            [
                _mm256_loadu_si256(teddy.lo[0].as_ptr() as *const __m256i),
                _mm256_loadu_si256(teddy.lo[1].as_ptr() as *const __m256i),
                _mm256_loadu_si256(teddy.lo[2].as_ptr() as *const __m256i),
            ],
            [
                _mm256_loadu_si256(teddy.hi[0].as_ptr() as *const __m256i),
                _mm256_loadu_si256(teddy.hi[1].as_ptr() as *const __m256i),
                _mm256_loadu_si256(teddy.hi[2].as_ptr() as *const __m256i),
            ],
        )
    };
    let nib = _mm256_set1_epi8(0x0f);
    // Candidate mask for the 32 bytes at `i`. Caller bounds
    // `i + 32 + K - 1 <= len`.
    let mask_at = |ptr: *const u8, i: usize| -> u32 {
        let mut acc = _mm256_set1_epi8(-1);
        for j in 0..K {
            // SAFETY: caller bounds.
            let chunk = unsafe { _mm256_loadu_si256(ptr.add(i + j) as *const __m256i) };
            let lo = _mm256_shuffle_epi8(lo_t[j], _mm256_and_si256(chunk, nib));
            let hi =
                _mm256_shuffle_epi8(hi_t[j], _mm256_and_si256(_mm256_srli_epi16(chunk, 4), nib));
            acc = _mm256_and_si256(acc, _mm256_and_si256(lo, hi));
        }
        _mm256_movemask_epi8(acc) as u32
    };
    let verifies: Vec<PatVerify> = pats.iter().map(|p| PatVerify::new(p, false)).collect();
    let ptr = data.as_ptr();
    let last = data.len() - min_len;
    let mut pos = 0usize;
    let mut i = 0usize;
    // Returns false when the callback asks to stop.
    let mut handle = |cand: usize, pos: &mut usize| -> bool {
        for (p, v) in pats.iter().zip(&verifies) {
            if v.check(data, cand) && (!word || word_ok_at(data, cand, cand + p.len())) {
                *pos = cand + p.len();
                return f(cand, cand + p.len());
            }
        }
        if cand >= *pos {
            *pos = cand + 1;
        }
        true
    };
    while i + 128 + 2 < data.len() && i <= last {
        let mut masks = [0u32; 4];
        for (blk, m) in masks.iter_mut().enumerate() {
            // SAFETY: block end + K - 1 <= i+96+32+2 < len.
            *m = mask_at(ptr, i + blk * 32);
        }
        if masks[0] | masks[1] | masks[2] | masks[3] == 0 {
            i += 128;
            continue;
        }
        for (blk, mut mask) in masks.into_iter().enumerate() {
            while mask != 0 {
                let bit = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let cand = i + blk * 32 + bit;
                if cand < pos || cand > last {
                    continue;
                }
                if !handle(cand, &mut pos) {
                    return;
                }
            }
        }
        i += 128;
    }
    while i + 34 <= data.len() && i <= last {
        // SAFETY: i+34 <= len covers K<=3.
        let mut mask = mask_at(ptr, i);
        while mask != 0 {
            let bit = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let cand = i + bit;
            if cand < pos || cand > last {
                continue;
            }
            if !handle(cand, &mut pos) {
                return;
            }
        }
        i += 32;
    }
    let mut cand = pos.max(i);
    while cand <= last {
        let before = cand;
        if !handle(cand, &mut cand) {
            return;
        }
        if cand == before {
            cand += 1;
        }
    }
}

// ---- 16-byte SIMD scans (wasm simd128 / aarch64 NEON) ---------------
//
// Twins of the AVX2 literal/Teddy/count scans above at 16-byte
// width, sharing candidate verification and non-overlap rules.
// These are what make `worker` (literal span), `ERROR|WARN`
// (Teddy multi-literal) and `count_substring` fast off x86_64.

/// Teddy nibble tables at 16-byte width (see `Teddy`).
#[cfg(any(
    all(target_arch = "wasm32", target_feature = "simd128"),
    all(target_arch = "aarch64", target_feature = "neon")
))]
pub(crate) struct Teddy16 {
    lo: [[u8; 16]; 3],
    hi: [[u8; 16]; 3],
    k: usize,
}

#[cfg(any(
    all(target_arch = "wasm32", target_feature = "simd128"),
    all(target_arch = "aarch64", target_feature = "neon")
))]
impl Teddy16 {
    pub(crate) fn new(patterns: &[&[u8]], off: usize, k: usize, ci: bool) -> Option<Teddy16> {
        if patterns.is_empty() || patterns.len() > 8 || k == 0 || k > 3 {
            return None;
        }
        if patterns.iter().any(|p| p.len() < off + k) {
            return None;
        }
        let mut lo = [[0u8; 16]; 3];
        let mut hi = [[0u8; 16]; 3];
        for (pi, p) in patterns.iter().enumerate() {
            let bit = (1u8 << pi) | 0x80;
            for j in 0..k {
                let b = p[off + j];
                let variants = if ci && b.is_ascii_alphabetic() {
                    [b.to_ascii_lowercase(), b.to_ascii_uppercase()]
                } else {
                    [b, b]
                };
                for v in variants {
                    lo[j][(v & 0x0f) as usize] |= bit;
                    hi[j][(v >> 4) as usize] |= bit;
                }
            }
        }
        Some(Teddy16 { lo, hi, k })
    }

    /// Nibble tables preloaded into registers for a whole scan
    /// (reloading them per block dominated sparse scans, as on
    /// AVX2 before `multi_scan` hoisted them).
    fn tables(&self) -> [(simd16::V, simd16::V); 3] {
        [
            (
                simd16::load_table(&self.lo[0]),
                simd16::load_table(&self.hi[0]),
            ),
            (
                simd16::load_table(&self.lo[1]),
                simd16::load_table(&self.hi[1]),
            ),
            (
                simd16::load_table(&self.lo[2]),
                simd16::load_table(&self.hi[2]),
            ),
        ]
    }

    /// Candidate mask for the 16 bytes at `i`, tables preloaded.
    /// Caller guarantees `i + 16 + k - 1 <= len`.
    #[inline]
    fn mask_at(
        &self,
        tables: &[(simd16::V, simd16::V); 3],
        ptr: *const u8,
        i: usize,
    ) -> simd16::Mask {
        simd16::mask_of(self.vec_at(tables, ptr, i))
    }

    /// Vector form of `mask_at`.
    #[inline]
    fn vec_at(&self, tables: &[(simd16::V, simd16::V); 3], ptr: *const u8, i: usize) -> simd16::V {
        let mut acc: Option<simd16::V> = None;
        for j in 0..self.k {
            // SAFETY: caller bounds.
            let chunk = unsafe { simd16::load(ptr.add(i + j)) };
            let m = simd16::nibble_mask_vec(chunk, tables[j].0, tables[j].1);
            acc = Some(match acc {
                None => m,
                Some(a) => simd16::and(a, m),
            });
        }
        acc.unwrap()
    }
}

/// 16-byte twin of `find_literal_spans_avx2`.
#[cfg(any(
    all(target_arch = "wasm32", target_feature = "simd128"),
    all(target_arch = "aarch64", target_feature = "neon")
))]
fn find_literal_spans_16(
    data: &[u8],
    pat: &[u8],
    from: usize,
    ci: bool,
    word: bool,
    f: &mut impl FnMut(usize, usize) -> bool,
) {
    if data.len() < pat.len() {
        return;
    }
    let last = data.len() - pat.len();
    let tri = if pat.len() >= 3 {
        (0..pat.len() - 2)
            .min_by_key(|&i| {
                byte_rarity(pat[i]) as u16
                    + byte_rarity(pat[i + 1]) as u16
                    + byte_rarity(pat[i + 2]) as u16
            })
            .unwrap_or(0)
    } else {
        0
    };
    let (mode, off, teddy) = if ci {
        let k = pat.len().min(3);
        let off = if pat.len() >= 3 { tri } else { 0 };
        (3u8, off, Teddy16::new(&[pat], off, k, true))
    } else if let Some(off) = sampled_anchor(data, pat) {
        // Rare-in-this-haystack byte: single compare per block.
        (0u8, off, None)
    } else {
        let (mode, off) = literal_prefilter(pat);
        (mode, off, None)
    };
    let verify = PatVerify::new(pat, ci);
    let teddy_tables = teddy.as_ref().map(|t| t.tables());
    let pa = simd16::splat(pat[off]);
    let pb = simd16::splat(pat[(off + 1).min(pat.len() - 1)]);
    let pc = simd16::splat(pat[(off + 2).min(pat.len() - 1)]);
    let ptr = data.as_ptr();
    let scan_end = last + off + 1;
    let mut pos = from;
    let mut i = from + off;
    // Candidate vector for the block at `at`; caller bounds
    // `at + 18 <= len` (shifted loads / Teddy k <= 3).
    let vec_at = |at: usize| -> simd16::V {
        if mode == 3 {
            match (&teddy, &teddy_tables) {
                (Some(t), Some(tables)) => t.vec_at(tables, ptr, at),
                _ => simd16::splat(0),
            }
        } else {
            // SAFETY: at+18 <= len per caller.
            unsafe {
                let x = simd16::load(ptr.add(at));
                let mut eq = simd16::eq_vec(x, pa);
                if mode >= 1 {
                    let y = simd16::load(ptr.add(at + 1));
                    eq = simd16::and(eq, simd16::eq_vec(y, pb));
                }
                if mode >= 2 {
                    let z = simd16::load(ptr.add(at + 2));
                    eq = simd16::and(eq, simd16::eq_vec(z, pc));
                }
                eq
            }
        }
    };
    while i + 66 <= data.len() && i < scan_end {
        let masks = [
            simd16::mask_of(vec_at(i)),
            simd16::mask_of(vec_at(i + 16)),
            simd16::mask_of(vec_at(i + 32)),
            simd16::mask_of(vec_at(i + 48)),
        ];
        if (masks[0] | masks[1] | masks[2] | masks[3]).is_empty() {
            i += 64;
            continue;
        }
        for (blk, mut mask) in masks.into_iter().enumerate() {
            while !mask.is_empty() {
                let bit = mask.pop_first();
                let cand = i + blk * 16 + bit - off;
                if cand < pos || cand > last {
                    continue;
                }
                if verify.check(data, cand) && (!word || word_ok_at(data, cand, cand + pat.len())) {
                    if !f(cand, cand + pat.len()) {
                        return;
                    }
                    pos = cand + pat.len();
                } else if cand >= pos {
                    pos = cand + 1;
                }
            }
        }
        i += 64;
    }
    while i + 18 <= data.len() && i < scan_end {
        let mut mask = simd16::mask_of(vec_at(i));
        while !mask.is_empty() {
            let bit = mask.pop_first();
            let cand = i + bit - off;
            if cand < pos || cand > last {
                continue;
            }
            if verify.check(data, cand) && (!word || word_ok_at(data, cand, cand + pat.len())) {
                if !f(cand, cand + pat.len()) {
                    return;
                }
                pos = cand + pat.len();
            } else if cand >= pos {
                pos = cand + 1;
            }
        }
        i += 16;
    }
    let mut cand = pos.max(i.saturating_sub(off));
    while cand <= last {
        if verify.check(data, cand) && (!word || word_ok_at(data, cand, cand + pat.len())) {
            if !f(cand, cand + pat.len()) {
                return;
            }
            cand += pat.len();
        } else {
            cand += 1;
        }
    }
}

/// 16-byte twin of `find_multi_literal_spans_avx2` + `multi_scan`.
#[cfg(any(
    all(target_arch = "wasm32", target_feature = "simd128"),
    all(target_arch = "aarch64", target_feature = "neon")
))]
fn find_multi_literal_spans_16(
    data: &[u8],
    pats: &[&[u8]],
    word: bool,
    f: &mut impl FnMut(usize, usize) -> bool,
) {
    let min_len = pats.iter().map(|p| p.len()).min().unwrap_or(0);
    if min_len == 0 || data.len() < min_len {
        return;
    }
    let pair_score: u32 = if min_len >= 2 {
        pats.iter()
            .map(|p| byte_rarity(p[0]) as u32 * byte_rarity(p[1]) as u32)
            .sum()
    } else {
        u32::MAX
    };
    let k = if min_len >= 3 && pair_score > 8000 {
        3
    } else {
        min_len.min(2)
    };
    let Some(teddy) = Teddy16::new(pats, 0, k, false) else {
        return;
    };
    let verifies: Vec<PatVerify> = pats.iter().map(|p| PatVerify::new(p, false)).collect();
    let tables = teddy.tables();
    // Few, rare first bytes (`ERROR|WARN` -> {E, W}): an eq-OR
    // first-byte mask is several ops cheaper per block than
    // Teddy's swizzle chains at 16-byte width, and candidates
    // are rare enough that verify cost does not dominate.
    // Common-letter first bytes keep Teddy.
    //
    // Three or more alternatives (`ERROR|WARN|FATAL`) switch to
    // a two-byte pair mask — Teddy's idea with shifted compares
    // instead of swizzles: OR over alternatives of
    // `eq(chunk, p[0]) & eq(chunk+1, p[1])`, one bitmask extract
    // per block. A first-byte mask there admits every stray
    // first byte in the text (the `F` of every `INFO` line is a
    // false `FATAL` candidate), and three eq+bitmask chains per
    // block cost more than the pair mask's extra load.
    let mut firsts: Vec<u8> = Vec::new();
    for p in pats {
        if !firsts.contains(&p[0]) {
            firsts.push(p[0]);
        }
    }
    let mut pairs: Vec<(u8, u8)> = Vec::new();
    if min_len >= 2 {
        for p in pats {
            if !pairs.contains(&(p[0], p[1])) {
                pairs.push((p[0], p[1]));
            }
        }
    }
    let rare_firsts = firsts.iter().all(|&b| byte_rarity(b) <= 100);
    let pair_splats: Vec<(simd16::V, simd16::V)> = if rare_firsts && (3..=4).contains(&pairs.len())
    {
        pairs
            .iter()
            .map(|&(a, b)| (simd16::splat(a), simd16::splat(b)))
            .collect()
    } else {
        Vec::new()
    };
    let first_splats: Vec<simd16::V> = if pair_splats.is_empty() && firsts.len() <= 4 && rare_firsts
    {
        firsts.iter().map(|&b| simd16::splat(b)).collect()
    } else {
        Vec::new()
    };
    let vec_at = |at: usize| -> simd16::V {
        if !pair_splats.is_empty() {
            // SAFETY: caller bounds at+18 <= len (loops below
            // guarantee it via the Teddy bound), covering the
            // shifted load at at+1.
            unsafe {
                let chunk = simd16::load(data.as_ptr().add(at));
                let next = simd16::load(data.as_ptr().add(at + 1));
                if pair_splats.len() == 3 {
                    // Explicit unroll: Vec iteration here cost
                    // more than the compares it saved.
                    let (a0, b0) = pair_splats[0];
                    let (a1, b1) = pair_splats[1];
                    let (a2, b2) = pair_splats[2];
                    simd16::or(
                        simd16::or(
                            simd16::and(simd16::eq_vec(chunk, a0), simd16::eq_vec(next, b0)),
                            simd16::and(simd16::eq_vec(chunk, a1), simd16::eq_vec(next, b1)),
                        ),
                        simd16::and(simd16::eq_vec(chunk, a2), simd16::eq_vec(next, b2)),
                    )
                } else {
                    let mut acc: Option<simd16::V> = None;
                    for (pa, pb) in &pair_splats {
                        let m = simd16::and(simd16::eq_vec(chunk, *pa), simd16::eq_vec(next, *pb));
                        acc = Some(match acc {
                            None => m,
                            Some(a) => simd16::or(a, m),
                        });
                    }
                    acc.unwrap()
                }
            }
        } else if first_splats.is_empty() {
            teddy.vec_at(&tables, data.as_ptr(), at)
        } else {
            // SAFETY: caller bounds at+16 <= len (loops below
            // guarantee at+18 via the Teddy bound).
            let chunk = unsafe { simd16::load(data.as_ptr().add(at)) };
            let mut acc: Option<simd16::V> = None;
            for sp in &first_splats {
                let m = simd16::eq_vec(chunk, *sp);
                acc = Some(match acc {
                    None => m,
                    Some(a) => simd16::or(a, m),
                });
            }
            acc.unwrap()
        }
    };
    let last = data.len() - min_len;
    let mut pos = 0usize;
    let mut i = 0usize;
    // Returns false when the callback asks to stop. Verify is
    // dispatched on the candidate's first byte: alternatives
    // starting with a different byte cannot match, so their
    // masked-u64 compare is skipped (alternation order among
    // same-first-byte alternatives is preserved).
    let mut handle = |cand: usize, pos: &mut usize| -> bool {
        let first = data[cand];
        for (p, v) in pats.iter().zip(&verifies) {
            if p[0] == first
                && v.check(data, cand)
                && (!word || word_ok_at(data, cand, cand + p.len()))
            {
                *pos = cand + p.len();
                return f(cand, cand + p.len());
            }
        }
        if cand >= *pos {
            *pos = cand + 1;
        }
        true
    };
    while i + 66 <= data.len() && i <= last {
        let masks = [
            simd16::mask_of(vec_at(i)),
            simd16::mask_of(vec_at(i + 16)),
            simd16::mask_of(vec_at(i + 32)),
            simd16::mask_of(vec_at(i + 48)),
        ];
        if (masks[0] | masks[1] | masks[2] | masks[3]).is_empty() {
            i += 64;
            continue;
        }
        for (blk, mut mask) in masks.into_iter().enumerate() {
            while !mask.is_empty() {
                let bit = mask.pop_first();
                let cand = i + blk * 16 + bit;
                if cand < pos || cand > last {
                    continue;
                }
                if !handle(cand, &mut pos) {
                    return;
                }
            }
        }
        i += 64;
    }
    while i + 18 <= data.len() && i <= last {
        let mut mask = simd16::mask_of(vec_at(i));
        while !mask.is_empty() {
            let bit = mask.pop_first();
            let cand = i + bit;
            if cand < pos || cand > last {
                continue;
            }
            if !handle(cand, &mut pos) {
                return;
            }
        }
        i += 16;
    }
    let mut cand = pos.max(i);
    while cand <= last {
        let before = cand;
        if !handle(cand, &mut cand) {
            return;
        }
        if cand == before {
            cand += 1;
        }
    }
}

/// 16-byte twin of `count_range_avx2`.
#[cfg(any(
    all(target_arch = "wasm32", target_feature = "simd128"),
    all(target_arch = "aarch64", target_feature = "neon")
))]
#[allow(clippy::too_many_arguments)]
fn count_range_16(
    haystack: &[u8],
    pattern: &[u8],
    range_start: usize,
    range_end: usize,
    mode: u8,
    off: usize,
) -> (u64, Option<usize>, usize) {
    let last_start = haystack.len() - pattern.len();
    let end = range_end.min(last_start + 1);
    if range_start >= end {
        return (0, None, range_start);
    }
    let verify = PatVerify::new(pattern, false);
    let pa = simd16::splat(pattern[off]);
    let pb = simd16::splat(pattern[(off + 1).min(pattern.len() - 1)]);
    let pc = simd16::splat(pattern[(off + 2).min(pattern.len() - 1)]);
    let (mut n, mut pos) = (0u64, range_start);
    let mut first = None;
    let mut last_end = range_start;
    let scan_start = range_start + off;
    let scan_end = end + off;
    let mut i = scan_start;
    let ptr = haystack.as_ptr();
    let vec_at = |at: usize| -> simd16::V {
        // SAFETY: caller bounds at+18 <= len.
        unsafe {
            let x = simd16::load(ptr.add(at));
            let mut eq = simd16::eq_vec(x, pa);
            if mode >= 1 {
                let y = simd16::load(ptr.add(at + 1));
                eq = simd16::and(eq, simd16::eq_vec(y, pb));
            }
            if mode >= 2 {
                let z = simd16::load(ptr.add(at + 2));
                eq = simd16::and(eq, simd16::eq_vec(z, pc));
            }
            eq
        }
    };
    while i + 66 <= haystack.len() && i < scan_end {
        let masks = [
            simd16::mask_of(vec_at(i)),
            simd16::mask_of(vec_at(i + 16)),
            simd16::mask_of(vec_at(i + 32)),
            simd16::mask_of(vec_at(i + 48)),
        ];
        if !(masks[0] | masks[1] | masks[2] | masks[3]).is_empty() {
            for (blk, mut mask) in masks.into_iter().enumerate() {
                while !mask.is_empty() {
                    let bit = mask.pop_first();
                    let cand = i + blk * 16 + bit - off;
                    if cand < pos || cand >= end {
                        continue;
                    }
                    if verify.check(haystack, cand) {
                        if first.is_none() {
                            first = Some(cand);
                        }
                        n += 1;
                        last_end = cand + pattern.len();
                        pos = last_end;
                    } else {
                        pos = cand + 1;
                    }
                }
            }
        }
        i += 64;
    }
    while i + 18 <= haystack.len() && i < scan_end {
        let mut mask = simd16::mask_of(vec_at(i));
        while !mask.is_empty() {
            let bit = mask.pop_first();
            let cand = i + bit - off;
            if cand < pos || cand >= end {
                continue;
            }
            if verify.check(haystack, cand) {
                if first.is_none() {
                    first = Some(cand);
                }
                n += 1;
                last_end = cand + pattern.len();
                pos = last_end;
            } else {
                pos = cand + 1;
            }
        }
        i += 16;
    }
    pos = pos.max(i.saturating_sub(off));
    while pos < end {
        let Some(cand) = find_candidate(haystack, pattern, pos) else {
            break;
        };
        if cand >= end {
            break;
        }
        if haystack[cand..cand + pattern.len()]
            .iter()
            .zip(pattern)
            .all(|(a, b)| a == b)
        {
            if first.is_none() {
                first = Some(cand);
            }
            n += 1;
            last_end = cand + pattern.len();
            pos = last_end;
        } else {
            pos = cand + 1;
        }
    }
    (n, first, last_end)
}

// ---- SWAR streaming scans (scalar fallback) --------------------------
//
// For targets with neither AVX2 nor 16-byte SIMD (scalar WASM,
// older x86, other arches): one streaming pass over 8-byte SWAR
// candidate masks instead of restarting a substring search per
// occurrence, which was the scalar-WASM `worker` cliff.

/// SWAR equality mask: 0x80 bit per byte lane equal to `byte`.
#[inline]
fn swar_eq_mask(chunk: u64, byte: u8) -> u64 {
    let x = chunk ^ u64::from_ne_bytes([byte; 8]);
    x.wrapping_sub(0x0101_0101_0101_0101) & !x & 0x8080_8080_8080_8080
}

fn find_literal_spans_swar(
    data: &[u8],
    pat: &[u8],
    from: usize,
    ci: bool,
    word: bool,
    f: &mut impl FnMut(usize, usize) -> bool,
) {
    if data.len() < pat.len() {
        return;
    }
    let last = data.len() - pat.len();
    let (mode, off) = if ci {
        (0, 0)
    } else if let Some(off) = sampled_anchor(data, pat) {
        (0, off)
    } else {
        literal_prefilter(pat)
    };
    let _ = mode;
    let verify = PatVerify::new(pat, ci);
    let anchor = pat[off];
    let anchor_alt = if ci && anchor.is_ascii_alphabetic() {
        Some(if anchor.is_ascii_lowercase() {
            anchor.to_ascii_uppercase()
        } else {
            anchor.to_ascii_lowercase()
        })
    } else {
        None
    };
    let mut pos = from;
    let mut i = from + off;
    while i + 8 <= data.len() && i <= last + off {
        let chunk = u64::from_le_bytes(data[i..i + 8].try_into().unwrap());
        let mut mask = swar_eq_mask(chunk, anchor);
        if let Some(alt) = anchor_alt {
            mask |= swar_eq_mask(chunk, alt);
        }
        while mask != 0 {
            let bit = (mask.trailing_zeros() / 8) as usize;
            mask &= mask - 1;
            let cand = i + bit - off;
            if cand < pos || cand > last {
                continue;
            }
            if verify.check(data, cand) && (!word || word_ok_at(data, cand, cand + pat.len())) {
                if !f(cand, cand + pat.len()) {
                    return;
                }
                pos = cand + pat.len();
            } else if cand >= pos {
                pos = cand + 1;
            }
        }
        i += 8;
    }
    let mut cand = pos.max(i.saturating_sub(off));
    while cand <= last {
        if verify.check(data, cand) && (!word || word_ok_at(data, cand, cand + pat.len())) {
            if !f(cand, cand + pat.len()) {
                return;
            }
            cand += pat.len();
        } else {
            cand += 1;
        }
    }
}

fn find_multi_literal_spans_swar(
    data: &[u8],
    pats: &[&[u8]],
    word: bool,
    f: &mut impl FnMut(usize, usize) -> bool,
) {
    let min_len = pats.iter().map(|p| p.len()).min().unwrap_or(0);
    if min_len == 0 || data.len() < min_len {
        return;
    }
    let verifies: Vec<PatVerify> = pats.iter().map(|p| PatVerify::new(p, false)).collect();
    let mut firsts: Vec<u8> = Vec::new();
    for p in pats {
        if !firsts.contains(&p[0]) {
            firsts.push(p[0]);
        }
    }
    let last = data.len() - min_len;
    let mut pos = 0usize;
    // First-byte dispatched verify, as in the 16-byte scan.
    let mut handle = |cand: usize, pos: &mut usize| -> bool {
        let first = data[cand];
        for (p, v) in pats.iter().zip(&verifies) {
            if p[0] == first
                && v.check(data, cand)
                && (!word || word_ok_at(data, cand, cand + p.len()))
            {
                *pos = cand + p.len();
                return f(cand, cand + p.len());
            }
        }
        if cand >= *pos {
            *pos = cand + 1;
        }
        true
    };
    if firsts.len() <= 8 {
        // Three or more alternatives: two-byte pair mask (the
        // SWAR twin of the 16-byte pair mask) so stray first
        // bytes in the text do not become candidates.
        let mut pairs: Vec<(u8, u8)> = Vec::new();
        if min_len >= 2 {
            for p in pats {
                if !pairs.contains(&(p[0], p[1])) {
                    pairs.push((p[0], p[1]));
                }
            }
        }
        let use_pairs = (3..=4).contains(&pairs.len());
        let mut i = 0usize;
        while i + 8 <= data.len() && i <= last {
            let chunk = u64::from_le_bytes(data[i..i + 8].try_into().unwrap());
            let mut mask = 0u64;
            if use_pairs && i + 9 <= data.len() {
                let next = u64::from_le_bytes(data[i + 1..i + 9].try_into().unwrap());
                for &(a, b) in &pairs {
                    mask |= swar_eq_mask(chunk, a) & swar_eq_mask(next, b);
                }
            } else {
                for &b in &firsts {
                    mask |= swar_eq_mask(chunk, b);
                }
            }
            while mask != 0 {
                let bit = (mask.trailing_zeros() / 8) as usize;
                mask &= mask - 1;
                let cand = i + bit;
                if cand < pos || cand > last {
                    continue;
                }
                if !handle(cand, &mut pos) {
                    return;
                }
            }
            i += 8;
        }
        let mut cand = pos.max(i);
        while cand <= last {
            let before = cand;
            if !handle(cand, &mut cand) {
                return;
            }
            if cand == before {
                cand += 1;
            }
        }
    } else {
        let mut table = [false; 256];
        for &b in &firsts {
            table[b as usize] = true;
        }
        let mut cand = 0usize;
        while cand <= last {
            if cand >= pos && table[data[cand] as usize] {
                if !handle(cand, &mut pos) {
                    return;
                }
                cand = pos.max(cand + 1);
            } else {
                cand += 1;
            }
        }
    }
}

/// Next candidate match start >= `pos`: rarest-byte anchor when the
/// pattern has a rare byte, else an adjacent-pair (Teddy-lite)
/// prefilter on the rarest adjacent pair. This keeps common-letter
/// patterns like `the` from degenerating into per-byte checks.
fn find_candidate(haystack: &[u8], pattern: &[u8], pos: usize) -> Option<usize> {
    // Restart-per-candidate search pays per false candidate, so
    // structural-punctuation patterns (`status=`, whose `s=`
    // pair matches every `key=`) check a triple here even
    // though the streaming span/count scans prefer the pair
    // (their candidate verifies are cheap and in-mask).
    let structural = pattern.len() >= 3
        && pattern.iter().any(|&c| {
            byte_rarity(c) <= 10
                && matches!(
                    c,
                    b'=' | b'-'
                        | b'_'
                        | b'"'
                        | b'\''
                        | b':'
                        | b';'
                        | b','
                        | b'.'
                        | b'/'
                        | b'\\'
                        | b'|'
                        | b'('
                        | b')'
                        | b'['
                        | b']'
                        | b'{'
                        | b'}'
                        | b'<'
                        | b'>'
                )
        });
    let (mode, off) = if structural {
        let tri = (0..pattern.len() - 2)
            .min_by_key(|&i| {
                byte_rarity(pattern[i]) as u16
                    + byte_rarity(pattern[i + 1]) as u16
                    + byte_rarity(pattern[i + 2]) as u16
            })
            .unwrap_or(0);
        (2, tri)
    } else {
        literal_prefilter(pattern)
    };
    let hit = match mode {
        2 => memchr_triple(
            pattern[off],
            pattern[off + 1],
            pattern[off + 2],
            haystack,
            pos + off,
        )?,
        1 => memchr_pair(pattern[off], pattern[off + 1], haystack, pos + off)?,
        _ => memchr(pattern[off], haystack, pos + off)?,
    };
    if hit < off {
        return None;
    }
    Some(hit - off)
}

/// Count non-overlapping occurrences of `pattern`. Searches for the
/// pattern's rarest byte (anchor) with AVX2/SWAR memchr, then
/// verifies the full pattern — e.g. for `ERROR` it anchors on `O`,
/// not the far more common `E`/`R`. This is the literal-prefilter
/// trick ripgrep's kernel uses. Empty pattern counts 0.
pub fn count_substring(haystack: &[u8], pattern: &[u8]) -> u64 {
    if pattern.len() == 1 {
        return count_byte(haystack, pattern[0]);
    }
    count_substring_range(haystack, pattern, 0, haystack.len()).0
}

/// Whole-buffer AVX2 scan for `count_substring_range`: one pass
/// over 32-byte chunks, iterating candidate bits from the compare
/// mask instead of re-entering memchr per candidate (the memchr
/// crate's advantage). Mode: 0 = anchor byte at `off`, 1 = pair
/// starting at `off`, 2 = triple starting at `off`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn count_range_avx2(
    haystack: &[u8],
    pattern: &[u8],
    range_start: usize,
    range_end: usize,
    mode: u8,
    off: usize,
) -> (u64, Option<usize>, usize) {
    use core::arch::x86_64::*;
    let last_start = haystack.len() - pattern.len();
    let end = range_end.min(last_start + 1);
    if range_start >= end {
        return (0, None, range_start);
    }
    let verify = PatVerify::new(pattern, false);
    let pa = _mm256_set1_epi8(pattern[off] as i8);
    let pb = _mm256_set1_epi8(pattern[(off + 1).min(pattern.len() - 1)] as i8);
    let pc = _mm256_set1_epi8(pattern[(off + 2).min(pattern.len() - 1)] as i8);
    let (mut n, mut pos) = (0u64, range_start);
    let mut first = None;
    let mut last_end = range_start;
    // Scan candidate anchor positions in [range_start+off, end+off).
    let scan_start = range_start + off;
    let scan_end = end + off;
    let mut i = scan_start;
    // 128-byte unrolled blocks, alignr-shifted compares, no
    // software prefetch (measured slower than the hardware
    // prefetcher on in-cache data; scan is sequential).
    while i + 160 <= haystack.len() && i < scan_end {
        // SAFETY: i+160 <= len; five block loads in-bounds.
        let ptr = haystack.as_ptr();
        let blocks = [
            unsafe { _mm256_loadu_si256(ptr.add(i) as *const __m256i) },
            unsafe { _mm256_loadu_si256(ptr.add(i + 32) as *const __m256i) },
            unsafe { _mm256_loadu_si256(ptr.add(i + 64) as *const __m256i) },
            unsafe { _mm256_loadu_si256(ptr.add(i + 96) as *const __m256i) },
            unsafe { _mm256_loadu_si256(ptr.add(i + 128) as *const __m256i) },
        ];
        let mut masks = [0u32; 4];
        for (blk, m) in masks.iter_mut().enumerate() {
            let mut eq = _mm256_cmpeq_epi8(blocks[blk], pa);
            if mode >= 1 {
                // SAFETY: AVX2 checked by caller.
                let y = unsafe { shift1(blocks[blk], blocks[blk + 1]) };
                eq = _mm256_and_si256(eq, _mm256_cmpeq_epi8(y, pb));
            }
            if mode >= 2 {
                let z = unsafe { shift2(blocks[blk], blocks[blk + 1]) };
                eq = _mm256_and_si256(eq, _mm256_cmpeq_epi8(z, pc));
            }
            *m = _mm256_movemask_epi8(eq) as u32;
        }
        if masks[0] | masks[1] | masks[2] | masks[3] == 0 {
            i += 128;
            continue;
        }
        for (blk, mut mask) in masks.into_iter().enumerate() {
            while mask != 0 {
                let bit = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let cand = i + blk * 32 + bit - off;
                if cand < pos || cand >= end {
                    continue;
                }
                if verify.check(haystack, cand) {
                    if first.is_none() {
                        first = Some(cand);
                    }
                    n += 1;
                    last_end = cand + pattern.len();
                    pos = last_end;
                } else {
                    pos = cand + 1;
                }
            }
        }
        i += 128;
    }
    while i + 34 <= haystack.len() && i < scan_end {
        // SAFETY: i+34 <= len; loads at i, i+1, i+2 in-bounds.
        let x = unsafe { _mm256_loadu_si256(haystack.as_ptr().add(i) as *const __m256i) };
        let mut eq = _mm256_cmpeq_epi8(x, pa);
        if mode >= 1 {
            let y = unsafe { _mm256_loadu_si256(haystack.as_ptr().add(i + 1) as *const __m256i) };
            eq = _mm256_and_si256(eq, _mm256_cmpeq_epi8(y, pb));
        }
        if mode >= 2 {
            let z = unsafe { _mm256_loadu_si256(haystack.as_ptr().add(i + 2) as *const __m256i) };
            eq = _mm256_and_si256(eq, _mm256_cmpeq_epi8(z, pc));
        }
        let mut mask = _mm256_movemask_epi8(eq) as u32;
        while mask != 0 {
            let bit = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let cand = i + bit - off;
            if cand < pos || cand >= end {
                continue;
            }
            if verify.check(haystack, cand) {
                if first.is_none() {
                    first = Some(cand);
                }
                n += 1;
                last_end = cand + pattern.len();
                pos = last_end;
            } else {
                pos = cand + 1;
            }
        }
        i += 32;
    }
    // Tail via the generic candidate loop. Starts before
    // `i - off` were already mask-checked above; rescanning them
    // would double the absent-pattern cost.
    pos = pos.max(i.saturating_sub(off));
    while pos < end {
        let Some(cand) = find_candidate(haystack, pattern, pos) else {
            break;
        };
        if cand >= end {
            break;
        }
        if haystack[cand..cand + pattern.len()]
            .iter()
            .zip(pattern)
            .all(|(a, b)| a == b)
        {
            if first.is_none() {
                first = Some(cand);
            }
            n += 1;
            last_end = cand + pattern.len();
            pos = last_end;
        } else {
            pos = cand + 1;
        }
    }
    (n, first, last_end)
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
#[target_feature(enable = "avx512bw")]
#[allow(clippy::too_many_arguments)]
unsafe fn count_range_avx512(
    haystack: &[u8],
    pattern: &[u8],
    range_start: usize,
    range_end: usize,
    mode: u8,
    off: usize,
) -> (u64, Option<usize>, usize) {
    use core::arch::x86_64::*;
    let last_start = haystack.len() - pattern.len();
    let end = range_end.min(last_start + 1);
    if range_start >= end {
        return (0, None, range_start);
    }
    let pa = _mm512_set1_epi8(pattern[off] as i8);
    let pb = _mm512_set1_epi8(pattern[(off + 1).min(pattern.len() - 1)] as i8);
    let pc = _mm512_set1_epi8(pattern[(off + 2).min(pattern.len() - 1)] as i8);
    let (mut n, mut pos) = (0u64, range_start);
    let mut first = None;
    let mut last_end = range_start;
    let scan_start = range_start + off;
    let scan_end = end + off;
    let mut i = scan_start;
    while i + 66 <= haystack.len() && i < scan_end {
        // SAFETY: i+66 <= len; loads at i, i+1, i+2 in-bounds.
        let x = unsafe { _mm512_loadu_si512(haystack.as_ptr().add(i) as *const _) };
        let mut mask = _mm512_cmpeq_epi8_mask(x, pa);
        if mode >= 1 {
            let y = unsafe { _mm512_loadu_si512(haystack.as_ptr().add(i + 1) as *const _) };
            mask &= _mm512_cmpeq_epi8_mask(y, pb);
        }
        if mode >= 2 {
            let z = unsafe { _mm512_loadu_si512(haystack.as_ptr().add(i + 2) as *const _) };
            mask &= _mm512_cmpeq_epi8_mask(z, pc);
        }
        while mask != 0 {
            let bit = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let cand = i + bit - off;
            if cand < pos || cand >= end {
                continue;
            }
            if haystack[cand..cand + pattern.len()]
                .iter()
                .zip(pattern)
                .all(|(a, b)| a == b)
            {
                if first.is_none() {
                    first = Some(cand);
                }
                n += 1;
                last_end = cand + pattern.len();
                pos = last_end;
            } else {
                pos = cand + 1;
            }
        }
        i += 64;
    }
    // Starts before `i - off` were already mask-checked above.
    pos = pos.max(i.saturating_sub(off));
    while pos < end {
        let Some(cand) = find_candidate(haystack, pattern, pos) else {
            break;
        };
        if cand >= end {
            break;
        }
        if haystack[cand..cand + pattern.len()]
            .iter()
            .zip(pattern)
            .all(|(a, b)| a == b)
        {
            if first.is_none() {
                first = Some(cand);
            }
            n += 1;
            last_end = cand + pattern.len();
            pos = last_end;
        } else {
            pos = cand + 1;
        }
    }
    (n, first, last_end)
}

/// Count matches whose start lies in `[range_start, range_end)`,
/// scanning greedily from `range_start`. Returns
/// (count, first_match_start, last_match_end).
fn count_substring_range(
    haystack: &[u8],
    pattern: &[u8],
    range_start: usize,
    range_end: usize,
) -> (u64, Option<usize>, usize) {
    if pattern.is_empty() || haystack.len() < pattern.len() {
        return (0, None, range_start);
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    {
        if range_end.saturating_sub(range_start) >= 4096 {
            let (mode, off) = literal_prefilter(pattern);
            // SAFETY: compile-time avx512bw (see memchr).
            return unsafe {
                count_range_avx512(haystack, pattern, range_start, range_end, mode, off)
            };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if range_end.saturating_sub(range_start) >= 4096 && is_x86_feature_detected!("avx2") {
            let (mode, off) = literal_prefilter(pattern);
            // SAFETY: AVX2 runtime-checked above.
            return unsafe {
                count_range_avx2(haystack, pattern, range_start, range_end, mode, off)
            };
        }
    }
    #[cfg(any(
        all(target_arch = "wasm32", target_feature = "simd128"),
        all(target_arch = "aarch64", target_feature = "neon")
    ))]
    {
        if range_end.saturating_sub(range_start) >= 4096 {
            let (mode, off) = literal_prefilter(pattern);
            return count_range_16(haystack, pattern, range_start, range_end, mode, off);
        }
    }
    let last_start = haystack.len() - pattern.len();
    let (mut n, mut pos) = (0u64, range_start);
    let mut first = None;
    let mut last_end = range_start;
    while pos <= last_start && pos < range_end {
        let Some(cand) = find_candidate(haystack, pattern, pos) else {
            break;
        };
        if cand > last_start || cand >= range_end {
            break;
        }
        if cand < pos {
            // anchor hit inside already-consumed region; step past it
            pos = cand + 1;
            continue;
        }
        if haystack[cand..cand + pattern.len()]
            .iter()
            .zip(pattern)
            .all(|(a, b)| a == b)
        {
            if first.is_none() {
                first = Some(cand);
            }
            n += 1;
            last_end = cand + pattern.len();
            pos = last_end;
        } else {
            pos = cand + 1;
        }
    }
    (n, first, last_end)
}

/// Parallel [`count_substring`]: split the haystack into `threads`
/// ranges (0 = available parallelism), count each on its own
/// thread, reconcile matches overlapping a range boundary by
/// recounting the affected range sequentially. Result is identical
/// to [`count_substring`] for every pattern, including
/// self-overlapping ones. Small inputs run sequentially.
pub fn count_substring_parallel(haystack: &[u8], pattern: &[u8], threads: usize) -> u64 {
    let threads = if threads == 0 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    } else {
        threads
    };
    if threads <= 1 || haystack.len() < 1 << 20 || pattern.is_empty() {
        return count_substring(haystack, pattern);
    }
    let chunk = haystack.len().div_ceil(threads);
    let ranges: Vec<(usize, usize)> = (0..threads)
        .map(|t| {
            let a = (t * chunk).min(haystack.len());
            let b = ((t + 1) * chunk).min(haystack.len());
            (a, b)
        })
        .filter(|(a, b)| a < b)
        .collect();
    let results: Vec<(u64, Option<usize>, usize)> = std::thread::scope(|scope| {
        let handles: Vec<_> = ranges
            .iter()
            .map(|&(a, b)| scope.spawn(move || count_substring_range(haystack, pattern, a, b)))
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    // Merge left to right; if a range's first match overlaps the
    // previous range's last match, recount that range from the
    // previous match end (rare; only near boundaries).
    let (mut total, mut prev_end) = (0u64, 0usize);
    for (i, &(a, b)) in ranges.iter().enumerate() {
        let (count, first, last_end) = results[i];
        if first.map(|f| f < prev_end).unwrap_or(false) {
            let (c, _, e) = count_substring_range(haystack, pattern, prev_end.max(a), b);
            total += c;
            if c > 0 {
                prev_end = e;
            }
        } else {
            total += count;
            if count > 0 {
                prev_end = last_end;
            }
        }
    }
    total
}

/// Count non-overlapping occurrences of `pattern` in a stream,
/// reading in `chunk_size` blocks and searching each block while it
/// is still cache-hot. This avoids materializing the whole input
/// (the read-then-search two-pass over 50MB is what made naive Rust
/// lose to Blood; streaming ties/beats it — see BENCHMARKS.md).
/// Matches spanning chunk boundaries are counted exactly once;
/// semantics match [`count_substring`] on the full contents.
///
/// ```
/// let n = typedcaps::fast::count_substring_reader(
///     &b"xxERRORyyERROR"[..], b"ERROR", 4).unwrap();
/// assert_eq!(n, 2);
/// ```
pub fn count_substring_reader<R: std::io::Read>(
    mut reader: R,
    pattern: &[u8],
    chunk_size: usize,
) -> std::io::Result<u64> {
    if pattern.is_empty() {
        return Ok(0);
    }
    if pattern.len() == 1 {
        let mut buf = vec![0u8; chunk_size.max(1)];
        let mut total = 0u64;
        loop {
            let read = reader.read(&mut buf)?;
            if read == 0 {
                return Ok(total);
            }
            total += count_byte(&buf[..read], pattern[0]);
        }
    }
    let chunk_size = chunk_size.max(pattern.len());
    let mut buf: Vec<u8> = Vec::with_capacity(chunk_size + pattern.len());
    let mut chunk = vec![0u8; chunk_size];
    let mut total = 0u64;
    loop {
        let read = reader.read(&mut chunk)?;
        let eof = read == 0;
        if !eof {
            buf.extend_from_slice(&chunk[..read]);
        }
        // Matches starting before `limit` are fully inside buf and
        // definite; count them with the whole-buffer kernel, then
        // carry only the tail that could start a spanning match.
        let limit = if eof {
            buf.len()
        } else {
            buf.len().saturating_sub(pattern.len() - 1)
        };
        let (n, _, last_end) = count_substring_range(&buf, pattern, 0, limit);
        total += n;
        if eof {
            return Ok(total);
        }
        let drain = last_end.max(limit.min(buf.len()));
        buf.drain(..drain.min(buf.len()));
    }
}

/// Count occurrences of `pattern` in a file, streaming (see
/// [`count_substring_reader`]). 1MiB chunks.
pub fn count_substring_file(path: &std::path::Path, pattern: &[u8]) -> std::io::Result<u64> {
    let file = std::fs::File::open(path)?;
    // Read directly into the search chunk: no BufReader copy, no
    // UTF-8 validation, bytes only.
    count_substring_reader(file, pattern, 256 << 10)
}

/// Parallel file count: each thread `pread`s its own byte range
/// (plus pattern overlap) into a private buffer and counts matches
/// starting in that range — no shared cursor, no mmap needed, page
/// cache serves all readers. Boundary overlaps are reconciled like
/// [`count_substring_parallel`]. Falls back to
/// [`count_substring_file`] off Unix or for small files.
/// `threads == 0` means available parallelism.
pub fn count_substring_file_parallel(
    path: &std::path::Path,
    pattern: &[u8],
    threads: usize,
) -> std::io::Result<u64> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        let threads = if threads == 0 {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
        } else {
            threads
        };
        let file = std::fs::File::open(path)?;
        let len = file.metadata()?.len() as usize;
        if threads <= 1 || len < 4 << 20 || pattern.is_empty() {
            return count_substring_reader(file, pattern, 256 << 10);
        }
        let chunk = len.div_ceil(threads);
        let ranges: Vec<(usize, usize)> = (0..threads)
            .map(|t| {
                let a = (t * chunk).min(len);
                let b = ((t + 1) * chunk).min(len);
                (a, b)
            })
            .filter(|(a, b)| a < b)
            .collect();
        // Each worker returns its buffer too, so a boundary recount
        // needs no re-read.
        type RangeResult = std::io::Result<(Vec<u8>, u64, Option<usize>, usize)>;
        let results: Vec<RangeResult> = std::thread::scope(|scope| {
            let handles: Vec<_> = ranges
                .iter()
                .map(|&(a, b)| {
                    let file = &file;
                    scope.spawn(move || {
                        let read_end = (b + pattern.len() - 1).min(len);
                        let mut buf = vec![0u8; read_end - a];
                        file.read_exact_at(&mut buf, a as u64)?;
                        let (c, first, last_end) = count_substring_range(&buf, pattern, 0, b - a);
                        Ok((
                            buf,
                            c,
                            first.map(|f| f + a),
                            if c > 0 { last_end + a } else { a },
                        ))
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let (mut total, mut prev_end) = (0u64, 0usize);
        for (i, res) in results.into_iter().enumerate() {
            let (buf, count, first, last_end) = res?;
            let (a, b) = ranges[i];
            if first.map(|f| f < prev_end).unwrap_or(false) {
                let start = prev_end.max(a) - a;
                let (c, _, e) = count_substring_range(&buf, pattern, start, b - a);
                total += c;
                if c > 0 {
                    prev_end = e + a;
                }
            } else {
                total += count;
                if count > 0 {
                    prev_end = last_end;
                }
            }
        }
        Ok(total)
    }
    #[cfg(not(unix))]
    {
        let _ = threads;
        count_substring_file(path, pattern)
    }
}

/// FNV-1a 64-bit, continuing from `seed` (use
/// `0xcbf29ce484222325` for a fresh hash). Same output as the naive
/// byte loop — FNV is a serial dependency chain, so no honest
/// speedup exists without changing the hash; this is here so the
/// capability-gated call site has a named helper.
#[inline]
pub fn fnv1a(data: &[u8], mut hash: u64) -> u64 {
    for &b in data {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

/// Fast non-cryptographic hash (wyhash-inspired mum mixing over
/// 16-byte lanes). NOT FNV: output differs. Use when you need a
/// hash, not a specific hash. Several times faster than FNV-1a on
/// large inputs because lanes break the serial dependency chain.
pub fn fast_hash(data: &[u8], seed: u64) -> u64 {
    #[inline]
    fn mum(a: u64, b: u64) -> u64 {
        let r = (a as u128).wrapping_mul(b as u128);
        (r as u64) ^ ((r >> 64) as u64)
    }
    #[inline]
    fn read64(d: &[u8]) -> u64 {
        u64::from_le_bytes(d[..8].try_into().unwrap())
    }
    const P: u64 = 0xa0761d6478bd642f;
    let len = data.len();
    let mut h = seed ^ P ^ (len as u64).wrapping_mul(0x9e3779b97f4a7c15);
    if len <= 16 {
        if len >= 8 {
            let a = read64(data);
            let b = read64(&data[len - 8..]);
            return mum(a ^ h, b ^ P);
        }
        if len >= 4 {
            let a = u32::from_le_bytes(data[..4].try_into().unwrap()) as u64;
            let b = u32::from_le_bytes(data[len - 4..].try_into().unwrap()) as u64;
            return mum((a << 32 | b) ^ h, P);
        }
        let mut a = 0u64;
        for &b in data {
            a = (a << 8) | b as u64;
        }
        return mum(a ^ h, P);
    }
    if len <= 64 {
        let a = read64(data) ^ read64(&data[len - 16..]);
        let b = read64(&data[8..]) ^ read64(&data[len - 8..]);
        return mum(a ^ h, b ^ P);
    }
    // Eight independent lanes over 128-byte strides break the
    // serial mum dependency chain (foldhash territory).
    const Q: u64 = 0xe7037ed1a0b428db;
    let mut lanes = [
        h,
        h ^ P,
        h.rotate_left(17),
        h.rotate_left(41) ^ P,
        h.rotate_left(23) ^ Q,
        h.wrapping_add(Q),
        h.rotate_left(47),
        h.wrapping_add(P.rotate_left(7)),
    ];
    let mut chunks = data.chunks_exact(128);
    for c in &mut chunks {
        for k in 0..8 {
            lanes[k] = mum(
                read64(&c[16 * k..]) ^ lanes[k],
                read64(&c[16 * k + 8..]) ^ if k % 2 == 0 { P } else { Q },
            );
        }
    }
    h = mum(lanes[0], lanes[1])
        ^ mum(lanes[2], lanes[3])
        ^ mum(lanes[4], lanes[5])
        ^ mum(lanes[6], lanes[7])
        ^ seed.wrapping_mul(Q);
    let rem = chunks.remainder();
    // Tail in parallel mum lanes (not serial), covering every byte.
    let mut tail = rem.chunks_exact(16);
    for (lane, c) in (&mut tail).enumerate() {
        h ^= mum(
            read64(c) ^ (lane as u64).wrapping_mul(P),
            read64(&c[8..]) ^ Q,
        );
    }
    let r = tail.remainder();
    if !r.is_empty() {
        let a = read64(&data[len - 16..]);
        let b = read64(&data[len - 8..]);
        h ^= mum(a ^ P, b ^ Q ^ len as u64);
    }
    mum(h, P)
}

/// Count files and total bytes under `root` (recursive). Uses
/// `DirEntry::file_type` (no stat for the dir/file decision on
/// Linux) and only stats regular files for their length.
pub fn walk_count_size(root: &std::path::Path) -> std::io::Result<(u64, u64)> {
    let (mut count, mut size) = (0u64, 0u64);
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir)? {
            let entry = entry?;
            let ft = entry.file_type()?;
            if ft.is_dir() {
                stack.push(entry.path());
            } else if ft.is_file() {
                count += 1;
                size += entry.metadata()?.len();
            }
        }
    }
    Ok((count, size))
}

/// Parallel [`walk_count_size`] with `threads` workers sharing a
/// directory stack. Same result; helps on wide trees / slow
/// filesystems, roughly neutral on small trees. `threads == 0`
/// means available parallelism.
pub fn walk_count_size_parallel(
    root: &std::path::Path,
    threads: usize,
) -> std::io::Result<(u64, u64)> {
    use std::sync::{Arc, Condvar, Mutex};
    let threads = if threads == 0 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    } else {
        threads
    };
    if threads <= 1 {
        return walk_count_size(root);
    }
    // (pending dirs, active workers)
    let state = Arc::new((
        Mutex::new((vec![root.to_path_buf()], 0usize)),
        Condvar::new(),
    ));
    let mut handles = Vec::new();
    for _ in 0..threads {
        let state = Arc::clone(&state);
        handles.push(std::thread::spawn(
            move || -> std::io::Result<(u64, u64)> {
                let (mut count, mut size) = (0u64, 0u64);
                loop {
                    let dir = {
                        let (lock, cvar) = &*state;
                        let mut guard = lock.lock().unwrap();
                        loop {
                            if let Some(d) = guard.0.pop() {
                                guard.1 += 1;
                                break d;
                            }
                            if guard.1 == 0 {
                                cvar.notify_all();
                                return Ok((count, size));
                            }
                            guard = cvar.wait(guard).unwrap();
                        }
                    };
                    let mut subdirs = Vec::new();
                    let mut result = Ok(());
                    match std::fs::read_dir(&dir) {
                        Ok(entries) => {
                            for entry in entries {
                                match entry.and_then(|e| {
                                    let ft = e.file_type()?;
                                    Ok((e, ft))
                                }) {
                                    Ok((e, ft)) if ft.is_dir() => subdirs.push(e.path()),
                                    Ok((e, ft)) if ft.is_file() => match e.metadata() {
                                        Ok(m) => {
                                            count += 1;
                                            size += m.len();
                                        }
                                        Err(err) => result = Err(err),
                                    },
                                    Ok(_) => {}
                                    Err(err) => result = Err(err),
                                }
                            }
                        }
                        Err(err) => result = Err(err),
                    }
                    {
                        let (lock, cvar) = &*state;
                        let mut guard = lock.lock().unwrap();
                        guard.0.extend(subdirs);
                        guard.1 -= 1;
                        cvar.notify_all();
                    }
                    result?;
                }
            },
        ));
    }
    let (mut count, mut size) = (0u64, 0u64);
    for h in handles {
        let (c, s) = h.join().unwrap()?;
        count += c;
        size += s;
    }
    Ok((count, size))
}

/// Write `{"id":N,"name":"itemN","price":M}` into a reusable buffer
/// (no allocation after warm-up). Returns the written slice length.
pub fn write_item_json(buf: &mut String, id: u64, price: u64) -> usize {
    buf.clear();
    buf.push_str("{\"id\":");
    push_u64(buf, id);
    buf.push_str(",\"name\":\"item");
    push_u64(buf, id);
    buf.push_str("\",\"price\":");
    push_u64(buf, price);
    buf.push('}');
    buf.len()
}

#[inline]
fn push_u64(buf: &mut String, mut v: u64) {
    if v == 0 {
        buf.push('0');
        return;
    }
    let mut tmp = [0u8; 20];
    let mut i = 20;
    while v > 0 {
        i -= 1;
        tmp[i] = b'0' + (v % 10) as u8;
        v /= 10;
    }
    // SAFETY-free: tmp[i..] is ASCII digits.
    buf.push_str(core::str::from_utf8(&tmp[i..]).unwrap());
}

/// Parse the `"id":` value out of an item JSON object without
/// allocating. Returns `None` if absent/malformed.
pub fn parse_item_id(s: &str) -> Option<u64> {
    let bytes = s.as_bytes();
    let mut pos = 0usize;
    let start = loop {
        let hit = memchr(b'"', bytes, pos)?;
        if bytes[hit..].starts_with(b"\"id\":") {
            break hit + 5;
        }
        pos = hit + 1;
    };
    let mut v: u64 = 0;
    let mut any = false;
    for &b in &s.as_bytes()[start..] {
        if b.is_ascii_digit() {
            v = v.checked_mul(10)?.checked_add((b - b'0') as u64)?;
            any = true;
        } else {
            break;
        }
    }
    any.then_some(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_count(hay: &[u8], pat: &[u8]) -> u64 {
        if pat.is_empty() || hay.len() < pat.len() {
            return 0;
        }
        let (mut n, mut i) = (0u64, 0usize);
        while i + pat.len() <= hay.len() {
            if &hay[i..i + pat.len()] == pat {
                n += 1;
                i += pat.len();
            } else {
                i += 1;
            }
        }
        n
    }

    #[test]
    fn count_matches_naive() {
        // Deterministic pseudo-random haystacks incl. edge alignments.
        let mut state = 0x1234_5678_9abc_def0u64;
        let mut rnd = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for len in [0usize, 1, 7, 8, 9, 63, 64, 65, 1000, 100_003] {
            let hay: Vec<u8> = (0..len)
                .map(|_| b"ERRORxyz "[(rnd() % 9) as usize])
                .collect();
            for pat in [&b"ERROR"[..], b"E", b"xyz", b"notpresent", b""] {
                assert_eq!(
                    count_substring(&hay, pat),
                    naive_count(&hay, pat),
                    "len={len} pat={pat:?}"
                );
            }
        }
        assert_eq!(count_substring(b"ERRORERROR", b"ERROR"), 2);
        assert_eq!(count_substring(b"ERR", b"ERROR"), 0);
    }

    #[test]
    fn streaming_matches_in_memory() {
        // Boundary-spanning and self-overlapping patterns, tiny chunks.
        for (hay, pat) in [
            (&b"ERRORERROR"[..], &b"ERROR"[..]),
            (b"aaaaaa", b"aa"),
            (b"abababab", b"abab"),
            (b"no match here", b"ERROR"),
            (b"ERR", b"ERROR"),
            (b"", b"ERROR"),
            (b"ERROR", b"ERROR"),
        ] {
            for chunk in [1usize, 2, 3, 4, 5, 64] {
                assert_eq!(
                    count_substring_reader(hay, pat, chunk).unwrap(),
                    count_substring(hay, pat),
                    "hay={hay:?} pat={pat:?} chunk={chunk}"
                );
            }
        }
        // Random-ish larger input vs in-memory.
        let mut state = 0xdead_beefu64;
        let hay: Vec<u8> = (0..50_000)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                b"ERRORxyz "[(state % 9) as usize]
            })
            .collect();
        for chunk in [7usize, 100, 4096] {
            assert_eq!(
                count_substring_reader(&hay[..], b"ERROR", chunk).unwrap(),
                count_substring(&hay, b"ERROR")
            );
        }
    }

    #[test]
    fn parallel_count_matches_sequential() {
        let mut state = 0x9e37_79b9u64;
        let hay: Vec<u8> = (0..2_000_000)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                b"ERRORxyz a"[((state >> 8) % 10) as usize]
            })
            .collect();
        for pat in [&b"ERROR"[..], b"aa", b"E", b"xyz", b"notpresent"] {
            assert_eq!(
                count_substring_parallel(&hay, pat, 4),
                count_substring(&hay, pat),
                "pat={pat:?}"
            );
        }
        // Self-overlapping across every boundary.
        let aaaa = vec![b'a'; 1_500_001];
        assert_eq!(count_substring_parallel(&aaaa, b"aa", 4), 750_000);
        assert_eq!(count_substring_parallel(&aaaa, b"aaa", 4), 500_000);
        // File parallel vs sequential.
        let path = std::env::temp_dir().join(format!("typedcaps-count-{}", std::process::id()));
        std::fs::write(&path, &hay).unwrap();
        assert_eq!(
            count_substring_file_parallel(&path, b"ERROR", 4).unwrap(),
            count_substring(&hay, b"ERROR")
        );
        assert_eq!(
            count_substring_file(&path, b"ERROR").unwrap(),
            count_substring(&hay, b"ERROR")
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn literal_prefilter_modes_match_naive() {
        // One pattern per prefilter mode (rare anchor / pair /
        // triple) plus structural punctuation; spans, count and
        // find must equal a naive scan on data with hits at
        // block boundaries and near the tail.
        let mut hay = Vec::new();
        let filler = b"2026 INFO user=alice worker-3 status=200 ms=42 msg=\"request ok\"\n";
        while hay.len() < 8192 {
            hay.extend_from_slice(filler);
        }
        for pat in [
            &b"zzqqx"[..],
            b"qux",
            b"status=",
            b"ERROR",
            b"the",
            b"404",
            b"by",
            b"a=",
            b"www",
            b"request",
            b"INFO",
            b"worker-",
            b"ms=",
            b"E",
            b"aa",
        ] {
            let mut with_hits = hay.clone();
            // Lane (16), block (32) and unroll (128) boundaries:
            // the alignr-shifted compares must not drop or
            // invent candidates where checked bytes cross them.
            for at in [
                0usize, 13, 14, 15, 16, 29, 30, 31, 32, 33, 62, 63, 64, 65, 94, 95, 96, 97, 125,
                126, 127, 128, 129, 4096,
            ] {
                with_hits[at..at + pat.len()].copy_from_slice(pat);
            }
            let tail = with_hits.len() - pat.len();
            with_hits[tail..].copy_from_slice(pat);
            let mut naive = Vec::new();
            let mut i = 0;
            while i + pat.len() <= with_hits.len() {
                if &with_hits[i..i + pat.len()] == pat {
                    naive.push((i, i + pat.len()));
                    i += pat.len();
                } else {
                    i += 1;
                }
            }
            // Spans scan is AVX2-only; None keeps caller fallback.
            if let Some(spans) = find_literal_spans(&with_hits, pat, false, false, false) {
                assert_eq!(spans, naive, "spans pat={pat:?}");
            }
            assert_eq!(
                count_substring(&with_hits, pat),
                naive.len() as u64,
                "count pat={pat:?}"
            );
            assert_eq!(
                find_substring(&with_hits, pat, 0),
                naive.first().map(|&(a, _)| a),
                "find pat={pat:?}"
            );
            // Absent in the plain filler for the no-match shapes.
            if matches!(pat, b"zzqqx" | b"qux" | b"ERROR" | b"404" | b"www") {
                assert_eq!(find_substring(&hay, pat, 0), None, "absent pat={pat:?}");
                assert_eq!(count_substring(&hay, pat), 0, "absent pat={pat:?}");
            }
        }
    }

    #[test]
    fn hashes() {
        assert_eq!(fnv1a(b"", 0xcbf29ce484222325), 0xcbf29ce484222325);
        // Chunked FNV equals one-shot.
        let data = b"hello typedcaps world";
        assert_eq!(
            fnv1a(&data[6..], fnv1a(&data[..6], 0xcbf29ce484222325)),
            fnv1a(data, 0xcbf29ce484222325)
        );
        // fast_hash: deterministic, seed/length sensitive, no panics
        // on any length.
        for len in 0..=64usize {
            let d = vec![b'x'; len];
            assert_eq!(fast_hash(&d, 1), fast_hash(&d, 1));
            if len > 0 {
                assert_ne!(fast_hash(&d, 1), fast_hash(&d, 2));
            }
        }
        assert_ne!(fast_hash(b"abc", 0), fast_hash(b"abd", 0));
        assert_ne!(fast_hash(b"abc", 0), fast_hash(b"abcd", 0));
    }

    #[test]
    fn walk_counts() {
        let root = std::env::temp_dir().join(format!("typedcaps-walk-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("a/b")).unwrap();
        std::fs::write(root.join("a/f1"), b"12345").unwrap();
        std::fs::write(root.join("a/b/f2"), b"123").unwrap();
        std::fs::write(root.join("f3"), b"").unwrap();
        assert_eq!(walk_count_size(&root).unwrap(), (3, 8));
        assert_eq!(walk_count_size_parallel(&root, 4).unwrap(), (3, 8));
        assert_eq!(walk_count_size_parallel(&root, 1).unwrap(), (3, 8));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn json_roundtrip_reuse() {
        let mut buf = String::new();
        for id in [0u64, 1, 42, 99_999, u64::MAX / 3] {
            let len = write_item_json(&mut buf, id, id * 3);
            assert_eq!(len, buf.len());
            assert_eq!(parse_item_id(&buf), Some(id));
            assert!(buf.starts_with("{\"id\":"));
        }
        assert_eq!(parse_item_id("{}"), None);
        assert_eq!(parse_item_id("{\"id\":}"), None);
    }
}

/// Append `s` as a JSON string literal (with quotes) to `buf`,
/// escaping only what JSON requires. SWAR-scans for bytes needing
/// escape; clean spans are copied in bulk. No allocation beyond
/// `buf` growth.
pub fn write_json_string(buf: &mut String, s: &str) {
    buf.push('"');
    let bytes = s.as_bytes();
    let mut start = 0usize;
    let mut i = 0usize;
    // SWAR fast-forward over clean 8-byte spans (no quote/backslash/
    // control byte); the byte loop below handles the dirty span.
    while i + 8 <= bytes.len() {
        let x = u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
        let has = |v: u64| {
            let y = x ^ v;
            y.wrapping_sub(0x0101_0101_0101_0101) & !y & 0x8080_8080_8080_8080
        };
        let ctrl = x.wrapping_sub(0x2020_2020_2020_2020) & !x & 0x8080_8080_8080_8080;
        if has(0x2222_2222_2222_2222) | has(0x5c5c_5c5c_5c5c_5c5c) | ctrl == 0 {
            i += 8;
            continue;
        }
        break;
    }
    while i < bytes.len() {
        let b = bytes[i];
        if b < 0x20 || b == b'"' || b == b'\\' {
            buf.push_str(&s[start..i]);
            match b {
                b'"' => buf.push_str("\\\""),
                b'\\' => buf.push_str("\\\\"),
                b'\n' => buf.push_str("\\n"),
                b'\r' => buf.push_str("\\r"),
                b'\t' => buf.push_str("\\t"),
                0x08 => buf.push_str("\\b"),
                0x0c => buf.push_str("\\f"),
                _ => {
                    buf.push_str("\\u00");
                    const HEX: &[u8; 16] = b"0123456789abcdef";
                    buf.push(HEX[(b >> 4) as usize] as char);
                    buf.push(HEX[(b & 0xf) as usize] as char);
                }
            }
            i += 1;
            start = i;
        } else {
            i += 1;
        }
    }
    buf.push_str(&s[start..]);
    buf.push('"');
}

/// Sum one integer column of CSV bytes (header row skipped).
/// Quote-aware field splitting, no allocation, no UTF-8 validation.
/// Returns `None` on malformed rows/numbers.
pub fn csv_sum_column(data: &[u8], col: usize) -> Option<i64> {
    let mut total: i64 = 0;
    let mut pos = memchr(b'\n', data, 0)? + 1; // header
    while pos < data.len() {
        let line_end = memchr(b'\n', data, pos).unwrap_or(data.len());
        let line = data[pos..line_end]
            .strip_suffix(b"\r")
            .unwrap_or(&data[pos..line_end]);
        pos = line_end + 1;
        if line.is_empty() {
            continue;
        }
        // Skip `col` fields with memchr, quote-aware.
        let mut i = 0usize;
        for _ in 0..col {
            if i >= line.len() {
                return None;
            }
            if line[i] == b'"' {
                i += 1;
                loop {
                    let q = memchr(b'"', line, i)?;
                    if line.get(q + 1) == Some(&b'"') {
                        i = q + 2;
                    } else {
                        i = q + 1;
                        break;
                    }
                }
            } else {
                i = memchr(b',', line, i)?;
            }
            if line.get(i) != Some(&b',') {
                return None;
            }
            i += 1;
        }
        let value = if line.get(i) == Some(&b'"') {
            let start = i + 1;
            let q = memchr(b'"', line, start)?;
            if line.get(q + 1) == Some(&b'"') {
                return None; // escaped quote in numeric field
            }
            &line[start..q]
        } else {
            let end = memchr(b',', line, i).unwrap_or(line.len());
            &line[i..end]
        };
        total = total.checked_add(parse_i64(value)?)?;
    }
    Some(total)
}

fn parse_i64(bytes: &[u8]) -> Option<i64> {
    let (neg, digits) = match bytes.first() {
        Some(b'-') => (true, &bytes[1..]),
        Some(b'+') => (false, &bytes[1..]),
        _ => (false, bytes),
    };
    if digits.is_empty() {
        return None;
    }
    let mut v: i64 = 0;
    for &b in digits {
        if !b.is_ascii_digit() {
            return None;
        }
        v = v.checked_mul(10)?.checked_add((b - b'0') as i64)?;
    }
    Some(if neg { -v } else { v })
}

/// Zero-allocation HTTP/1.x request-head parse: method, path,
/// version minor, and header count. Returns `None` if the head is
/// incomplete/malformed. Header values are not materialized —
/// use [`http_header`] to fetch one by name.
pub fn parse_http_request_head(data: &[u8]) -> Option<(&[u8], &[u8], u8, usize)> {
    // Single byte scan: request line, then header lines to blank.
    let mut i = 0usize;
    let sp1 = loop {
        match *data.get(i)? {
            b' ' => break i,
            b'\n' | b'\r' => return None,
            _ => i += 1,
        }
    };
    if sp1 == 0 {
        return None;
    }
    let method = &data[..sp1];
    i = sp1 + 1;
    let sp2 = loop {
        match *data.get(i)? {
            b' ' => break i,
            b'\n' | b'\r' => return None,
            _ => i += 1,
        }
    };
    if sp2 == sp1 + 1 {
        return None;
    }
    let path = &data[sp1 + 1..sp2];
    let version = data.get(sp2 + 1..sp2 + 9)?;
    let minor = match version {
        b"HTTP/1.0" => 0,
        b"HTTP/1.1" => 1,
        _ => return None,
    };
    i = sp2 + 9;
    if data.get(i) == Some(&b'\r') {
        i += 1;
    }
    if data.get(i) != Some(&b'\n') {
        return None;
    }
    i += 1;
    let mut headers = 0usize;
    loop {
        if data.get(i) == Some(&b'\r') {
            i += 1;
        }
        match data.get(i) {
            Some(b'\n') => return Some((method, path, minor, headers)),
            None => return None,
            _ => {}
        }
        let mut colon = false;
        loop {
            match *data.get(i)? {
                b'\n' => {
                    i += 1;
                    break;
                }
                b':' => {
                    colon = true;
                    i += 1;
                }
                _ => i += 1,
            }
        }
        if !colon {
            return None;
        }
        headers += 1;
    }
}

/// Fetch a header value by case-insensitive name from a request
/// head. Zero allocation.
pub fn http_header<'a>(data: &'a [u8], name: &[u8]) -> Option<&'a [u8]> {
    let mut pos = memchr(b'\n', data, 0)? + 1;
    loop {
        let end = memchr(b'\n', data, pos)?;
        let line = data[pos..end]
            .strip_suffix(b"\r")
            .unwrap_or(&data[pos..end]);
        if line.is_empty() {
            return None;
        }
        if let Some(colon) = line.iter().position(|&b| b == b':') {
            if line[..colon].eq_ignore_ascii_case(name) {
                let mut v = &line[colon + 1..];
                while v.first() == Some(&b' ') || v.first() == Some(&b'\t') {
                    v = &v[1..];
                }
                return Some(v);
            }
        }
        pos = end + 1;
    }
}

#[cfg(test)]
mod tests2 {
    use super::*;

    #[test]
    fn json_string_escapes() {
        let mut buf = String::new();
        write_json_string(&mut buf, "a\"b\\c\nd\u{1}é");
        assert_eq!(buf, "\"a\\\"b\\\\c\\nd\\u0001é\"");
        buf.clear();
        write_json_string(&mut buf, "plain");
        assert_eq!(buf, "\"plain\"");
    }

    #[test]
    fn csv_sum() {
        let csv = b"id,name,price\n1,\"a,b\",10\n2,x,-3\n3,\"q\"\"z\",7\n";
        assert_eq!(csv_sum_column(csv, 2), Some(14));
        assert_eq!(csv_sum_column(csv, 0), Some(6));
        assert_eq!(csv_sum_column(b"id\nnope\n", 0), None);
        assert_eq!(csv_sum_column(b"id,x\n1\n", 1), None);
    }

    #[test]
    fn http_head() {
        let req = b"GET /index.html HTTP/1.1\r\nHost: example.com\r\nAccept: */*\r\n\r\nbody";
        let (m, p, minor, n) = parse_http_request_head(req).unwrap();
        assert_eq!((m, p, minor, n), (&b"GET"[..], &b"/index.html"[..], 1, 2));
        assert_eq!(http_header(req, b"host"), Some(&b"example.com"[..]));
        assert_eq!(http_header(req, b"x-missing"), None);
        assert_eq!(parse_http_request_head(b"GET / HTTP/1.1\r\n"), None);
        assert_eq!(parse_http_request_head(b"BAD\r\n\r\n"), None);
    }
}

/// Count occurrences of a single byte. AVX2 mask-popcount scan
/// (no per-hit iteration), SWAR fallback. This is the line-count
/// kernel (`count_byte(data, b'\n')`).
pub fn count_byte(haystack: &[u8], needle: u8) -> u64 {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    {
        if haystack.len() >= 64 {
            // SAFETY: compile-time avx512bw (see memchr).
            return unsafe { count_byte_avx512(haystack, needle) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if haystack.len() >= 32 && is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime-checked; loads in-bounds.
            return unsafe { count_byte_avx2(haystack, needle) };
        }
    }
    #[cfg(any(
        all(target_arch = "wasm32", target_feature = "simd128"),
        all(target_arch = "aarch64", target_feature = "neon")
    ))]
    {
        if haystack.len() >= 16 {
            return simd16::count_byte(haystack, needle);
        }
    }
    let mut n = 0u64;
    let broadcast = u64::from_ne_bytes([needle; 8]);
    let mut chunks = haystack.chunks_exact(8);
    for c in &mut chunks {
        let x = u64::from_le_bytes(c.try_into().unwrap()) ^ broadcast;
        let found = x.wrapping_sub(0x0101_0101_0101_0101) & !x & 0x8080_8080_8080_8080;
        n += found.count_ones() as u64;
    }
    n + chunks.remainder().iter().filter(|&&b| b == needle).count() as u64
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
#[target_feature(enable = "avx512bw")]
unsafe fn count_byte_avx512(haystack: &[u8], needle: u8) -> u64 {
    use core::arch::x86_64::*;
    let pat = _mm512_set1_epi8(needle as i8);
    let mut n = 0u64;
    let mut i = 0usize;
    let (mut n0, mut n1, mut n2, mut n3) = (0u64, 0u64, 0u64, 0u64);
    while i + 256 <= haystack.len() {
        // SAFETY: i+256 <= len.
        let c0 = unsafe { _mm512_loadu_si512(haystack.as_ptr().add(i) as *const _) };
        let c1 = unsafe { _mm512_loadu_si512(haystack.as_ptr().add(i + 64) as *const _) };
        let c2 = unsafe { _mm512_loadu_si512(haystack.as_ptr().add(i + 128) as *const _) };
        let c3 = unsafe { _mm512_loadu_si512(haystack.as_ptr().add(i + 192) as *const _) };
        n0 += _mm512_cmpeq_epi8_mask(c0, pat).count_ones() as u64;
        n1 += _mm512_cmpeq_epi8_mask(c1, pat).count_ones() as u64;
        n2 += _mm512_cmpeq_epi8_mask(c2, pat).count_ones() as u64;
        n3 += _mm512_cmpeq_epi8_mask(c3, pat).count_ones() as u64;
        i += 256;
    }
    n += n0 + n1 + n2 + n3;
    while i + 64 <= haystack.len() {
        // SAFETY: i+64 <= len.
        let chunk = unsafe { _mm512_loadu_si512(haystack.as_ptr().add(i) as *const _) };
        n += _mm512_cmpeq_epi8_mask(chunk, pat).count_ones() as u64;
        i += 64;
    }
    n + haystack[i..].iter().filter(|&&b| b == needle).count() as u64
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn count_byte_avx2(haystack: &[u8], needle: u8) -> u64 {
    use core::arch::x86_64::*;
    let pat = _mm256_set1_epi8(needle as i8);
    let mut n = 0u64;
    let mut i = 0usize;
    while i + 128 <= haystack.len() {
        // SAFETY: i+128 <= len, four in-bounds unaligned loads.
        for off in [0usize, 32, 64, 96] {
            let chunk =
                unsafe { _mm256_loadu_si256(haystack.as_ptr().add(i + off) as *const __m256i) };
            n += (_mm256_movemask_epi8(_mm256_cmpeq_epi8(chunk, pat)) as u32).count_ones() as u64;
        }
        i += 128;
    }
    while i + 32 <= haystack.len() {
        // SAFETY: i+32 <= len.
        let chunk = unsafe { _mm256_loadu_si256(haystack.as_ptr().add(i) as *const __m256i) };
        n += (_mm256_movemask_epi8(_mm256_cmpeq_epi8(chunk, pat)) as u32).count_ones() as u64;
        i += 32;
    }
    n + haystack[i..].iter().filter(|&&b| b == needle).count() as u64
}

/// Count non-overlapping occurrences of any of `patterns`
/// (leftmost match wins; ties broken by longest pattern, then
/// order). Single pass with a first-byte table — the multi-pattern
/// counterpart of [`count_substring`], vs aho-corasick / regex
/// alternation. Empty patterns are ignored.
pub fn count_substrings(haystack: &[u8], patterns: &[&[u8]]) -> u64 {
    let pats: Vec<&[u8]> = patterns.iter().copied().filter(|p| !p.is_empty()).collect();
    if pats.is_empty() || haystack.is_empty() {
        return 0;
    }
    if pats.len() == 1 {
        return count_substring(haystack, pats[0]);
    }
    // If no two patterns can overlap (no suffix of one is a prefix
    // of another, incl. itself handled by count_substring), the
    // leftmost-longest count is exactly the sum of single counts,
    // each with the AVX2 Teddy-lite kernel.
    let overlaps = pats.iter().any(|a| {
        pats.iter().any(|b| {
            let max = a.len().min(b.len().saturating_sub(1));
            (1..=max).any(|k| a[a.len() - k..] == b[..k])
                || (a.len() != b.len() && (a.starts_with(b) || b.starts_with(a)))
        })
    });
    if !overlaps {
        return pats.iter().map(|p| count_substring(haystack, p)).sum();
    }
    let mut first = [false; 256];
    for p in &pats {
        first[p[0] as usize] = true;
    }
    let (mut n, mut i) = (0u64, 0usize);
    while i < haystack.len() {
        if first[haystack[i] as usize] {
            let mut best = 0usize;
            for p in &pats {
                if p.len() > best && haystack[i..].starts_with(p) {
                    best = p.len();
                }
            }
            if best > 0 {
                n += 1;
                i += best;
                continue;
            }
        }
        i += 1;
    }
    n
}

/// Glob match: `*` (any run except `/`), `**` (any run incl `/`),
/// `?` (single byte except `/`), literal otherwise. Byte-wise,
/// no allocation. Vs globset for the common path-pattern cases.
pub fn glob_match(pattern: &[u8], path: &[u8]) -> bool {
    fn seg_match(pat: &[u8], s: &[u8]) -> bool {
        let (mut p, mut i) = (0usize, 0usize);
        let (mut star_p, mut star_i) = (usize::MAX, 0usize);
        while i < s.len() {
            if p < pat.len() && pat[p] == b'*' {
                star_p = p;
                star_i = i;
                p += 1;
            } else if p < pat.len() && (pat[p] == s[i] || pat[p] == b'?') {
                p += 1;
                i += 1;
            } else if star_p != usize::MAX {
                p = star_p + 1;
                star_i += 1;
                i = star_i;
            } else {
                return false;
            }
        }
        while p < pat.len() && pat[p] == b'*' {
            p += 1;
        }
        p == pat.len()
    }
    // Fast path: `**/<seg>` matches the basename segment only.
    if let Some(rest) = pattern.strip_prefix(b"**/") {
        if !rest.contains(&b'/') {
            let base = path.rsplit(|&b| b == b'/').next().unwrap_or(path);
            return seg_match(rest, base);
        }
    }
    if pattern == b"**" {
        return true;
    }
    if !pattern.contains(&b'/') {
        return !path.contains(&b'/') && seg_match(pattern, path);
    }
    fn rec(pats: &[&[u8]], segs: &[&[u8]]) -> bool {
        if pats.is_empty() {
            return segs.is_empty();
        }
        if pats[0] == b"**" {
            return (0..=segs.len()).any(|k| rec(&pats[1..], &segs[k..]));
        }
        !segs.is_empty() && seg_match(pats[0], segs[0]) && rec(&pats[1..], &segs[1..])
    }
    let pats: Vec<&[u8]> = pattern.split(|&b| b == b'/').collect();
    let segs: Vec<&[u8]> = path.split(|&b| b == b'/').collect();
    rec(&pats, &segs)
}

/// Append `v` as unsigned LEB128 varint (bincode/postcard-style
/// compact integer). Returns bytes written.
pub fn write_uvarint(buf: &mut Vec<u8>, mut v: u64) -> usize {
    let start = buf.len();
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            buf.push(b);
            break;
        }
        buf.push(b | 0x80);
    }
    buf.len() - start
}

/// Read unsigned LEB128 varint; returns (value, bytes consumed).
pub fn read_uvarint(data: &[u8]) -> Option<(u64, usize)> {
    let (mut v, mut shift) = (0u64, 0u32);
    for (i, &b) in data.iter().enumerate() {
        if shift >= 64 {
            return None;
        }
        v |= ((b & 0x7f) as u64) << shift;
        if b & 0x80 == 0 {
            return Some((v, i + 1));
        }
        shift += 7;
    }
    None
}

/// Zigzag encode signed to unsigned (for [`write_uvarint`]).
#[inline]
pub fn zigzag(v: i64) -> u64 {
    ((v << 1) ^ (v >> 63)) as u64
}

/// Inverse of [`zigzag`].
#[inline]
pub fn unzigzag(v: u64) -> i64 {
    ((v >> 1) as i64) ^ -((v & 1) as i64)
}

/// Count `prefix` immediately followed by one or more ASCII digits
/// (e.g. `count_prefix_digits(data, b"status=")` — the common
/// regex `status=\d+` shape without a regex engine).
pub fn count_prefix_digits(haystack: &[u8], prefix: &[u8]) -> u64 {
    if prefix.is_empty() {
        return 0;
    }
    let anchor = (0..prefix.len())
        .min_by_key(|&i| byte_rarity(prefix[i]))
        .unwrap_or(0);
    let (mut n, mut pos) = (0u64, 0usize);
    while let Some(hit) = memchr(prefix[anchor], haystack, pos + anchor) {
        if hit < anchor {
            break;
        }
        let start = hit - anchor;
        let after = start + prefix.len();
        if haystack[start..].starts_with(prefix)
            && haystack
                .get(after)
                .map(|b| b.is_ascii_digit())
                .unwrap_or(false)
        {
            n += 1;
            pos = after;
            while pos < haystack.len() && haystack[pos].is_ascii_digit() {
                pos += 1;
            }
        } else {
            pos = start + 1;
        }
    }
    n
}

#[cfg(test)]
mod tests3 {
    use super::*;
    #[test]
    fn teddy_and_span_scans_match_naive() {
        // deterministic pseudo-random haystack over a small alphabet
        let mut hay = Vec::new();
        let mut x: u64 = 0x12345678;
        for _ in 0..200_000 {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
            hay.push(b"aAbBeErRoO tThH\n"[(x >> 33) as usize % 14]);
        }
        hay.extend_from_slice(b"ERROR error eRrOr the ERROR");
        let naive = |pat: &[u8], ci: bool, word: bool| -> Vec<(usize, usize)> {
            let mut out = Vec::new();
            let mut i = 0;
            while i + pat.len() <= hay.len() {
                let eq = if ci {
                    hay[i..i + pat.len()].eq_ignore_ascii_case(pat)
                } else {
                    &hay[i..i + pat.len()] == pat
                };
                if eq && (!word || word_ok_at(&hay, i, i + pat.len())) {
                    out.push((i, i + pat.len()));
                    i += pat.len();
                } else {
                    i += 1;
                }
            }
            out
        };
        for (pat, ci, word) in [
            (&b"ERROR"[..], false, false),
            (b"error", true, false),
            (b"the", false, true),
            (b"ab", true, false),
            (b"e", false, false),
            (b"ERRORERROR", false, false),
        ] {
            let got = find_literal_spans(&hay, pat, ci, word, false);
            if let Some(got) = got {
                assert_eq!(got, naive(pat, ci, word), "pat={pat:?} ci={ci} word={word}");
                let first = find_literal_spans(&hay, pat, ci, word, true).unwrap();
                assert_eq!(first.len(), got.len().min(1));
            }
        }
        // multi-literal Teddy vs naive leftmost-first
        let pats: Vec<&[u8]> = vec![b"ERROR", b"error", b"the", b"ab"];
        if let Some(got) = find_multi_literal_spans(&hay, &pats, false, false) {
            let mut want = Vec::new();
            let mut i = 0;
            while i < hay.len() {
                let mut took = false;
                for p in &pats {
                    if hay[i..].starts_with(p) {
                        want.push((i, i + p.len()));
                        i += p.len();
                        took = true;
                        break;
                    }
                }
                if !took {
                    i += 1;
                }
            }
            assert_eq!(got, want);
        }
        // multi-literal k selection: rare-pair alternatives
        // (k=2) and common-letter alternatives (k=3), plus the
        // streaming count path, vs naive leftmost-first
        for pats in [
            vec![&b"ERROR"[..], b"WARN", b"FATAL"],
            vec![&b"the"[..], b"and", b"error"],
            vec![&b"ab"[..], b"a"],
        ] {
            let mut want = Vec::new();
            let mut i = 0;
            while i < hay.len() {
                let mut took = false;
                for p in &pats {
                    if hay[i..].starts_with(p) {
                        want.push((i, i + p.len()));
                        i += p.len();
                        took = true;
                        break;
                    }
                }
                if !took {
                    i += 1;
                }
            }
            if let Some(got) = find_multi_literal_spans(&hay, &pats, false, false) {
                assert_eq!(got, want, "pats={pats:?}");
                let mut n = 0usize;
                for_each_multi_literal_span(&hay, &pats, false, &mut |_, _| {
                    n += 1;
                    true
                })
                .unwrap();
                assert_eq!(n, want.len(), "streaming pats={pats:?}");
            }
        }
        // tail-boundary: matches straddling block edges and at EOF
        let mut edge = vec![b'x'; 5000];
        for at in [0usize, 27, 32, 123, 128, 4093, 4995] {
            edge[at..at + 5].copy_from_slice(b"ERROR");
        }
        if let Some(got) = find_literal_spans(&edge, b"ERROR", false, false, false) {
            assert_eq!(got.len(), 7, "{got:?}");
        }
    }

    #[test]
    fn count_byte_and_multi() {
        assert_eq!(count_byte(b"a\nb\n\nc", b'\n'), 3);
        assert_eq!(count_byte(&vec![b'x'; 100_003], b'x'), 100_003);
        assert_eq!(count_byte(b"", b'x'), 0);
        let hay = b"ERROR x WARN y INFO z ERROR";
        assert_eq!(count_substrings(hay, &[b"ERROR", b"WARN", b"INFO"]), 4);
        assert_eq!(count_substrings(b"aaaa", &[b"aa", b"aaa"]), 1); // leftmost-longest: aaa, then lone a
    }

    #[test]
    fn glob_cases() {
        assert!(glob_match(b"**/*.rs", b"src/mod/file.rs"));
        assert!(glob_match(b"**/*.rs", b"file.rs"));
        assert!(!glob_match(b"**/*.rs", b"src/file.txt"));
        assert!(glob_match(b"*.rs", b"file.rs"));
        assert!(!glob_match(b"*.rs", b"src/file.rs"));
        assert!(glob_match(b"src/*/f?.txt", b"src/a/f1.txt"));
        assert!(!glob_match(b"src/*/f?.txt", b"src/a/b/f1.txt"));
        assert!(glob_match(b"**", b"a/b/c"));
        assert!(glob_match(b"exact", b"exact"));
        assert!(!glob_match(b"exact", b"exact2"));
    }

    #[test]
    fn varint_roundtrip() {
        for v in [0u64, 1, 127, 128, 300, 16_384, u64::MAX / 3, u64::MAX] {
            let mut buf = Vec::new();
            let n = write_uvarint(&mut buf, v);
            assert_eq!(n, buf.len());
            assert_eq!(read_uvarint(&buf), Some((v, n)));
        }
        assert_eq!(read_uvarint(&[0x80]), None);
        for v in [0i64, -1, 1, -64, 64, i64::MIN + 1, i64::MAX] {
            assert_eq!(unzigzag(zigzag(v)), v);
        }
    }

    #[test]
    fn prefix_digits() {
        assert_eq!(
            count_prefix_digits(b"status=200 x status=404 status=abc status=", b"status="),
            2
        );
        assert_eq!(count_prefix_digits(b"", b"status="), 0);
    }
}

/// First index of `pattern` in `haystack` at/after `from`
/// (memmem equivalent). Empty pattern matches at `from` if in range.
///
/// ```
/// assert_eq!(typedcaps::fast::find_substring(b"xxERRORyy", b"ERROR", 0), Some(2));
/// assert_eq!(typedcaps::fast::find_substring(b"xx", b"ERROR", 0), None);
/// ```
pub fn find_substring(haystack: &[u8], pattern: &[u8], from: usize) -> Option<usize> {
    if pattern.is_empty() {
        return (from <= haystack.len()).then_some(from);
    }
    if pattern.len() == 1 {
        return memchr(pattern[0], haystack, from);
    }
    // Candidate loop first: a hit (or absence) usually resolves
    // in one pair/triple scan, and per-occurrence callers with a
    // hit a few dozen bytes away avoid large-scan setup. Only
    // when false candidates keep restarting the search (anchor
    // pair frequent, full pattern absent) switch to one
    // streaming mask pass over the remainder.
    let mut pos = from;
    let mut tries = 0usize;
    while pos + pattern.len() <= haystack.len() {
        let cand = find_candidate(haystack, pattern, pos)?;
        if cand + pattern.len() > haystack.len() {
            return None;
        }
        if haystack[cand..cand + pattern.len()]
            .iter()
            .zip(pattern)
            .all(|(a, b)| a == b)
        {
            return Some(cand);
        }
        pos = cand + 1;
        tries += 1;
        if tries >= 4 && haystack.len().saturating_sub(pos) >= 4096 {
            let mut found = None;
            let streamed =
                for_each_literal_span_from(haystack, pattern, pos, false, false, &mut |a, _| {
                    found = Some(a);
                    false
                });
            if streamed.is_some() {
                return found;
            }
            tries = 0;
        }
    }
    None
}

/// Number of `\n` bytes (line count for newline-terminated text).
#[inline]
pub fn count_lines(haystack: &[u8]) -> u64 {
    count_byte(haystack, b'\n')
}

/// Stream-copy all bytes from `reader` to `writer` with a 256KiB
/// buffer (vs `std::io::copy`'s small default buffer for generic
/// readers/writers). Returns bytes copied. This is the `cat` kernel.
///
/// ```
/// let mut out = Vec::new();
/// let n = typedcaps::fast::copy_stream(&b"hello"[..], &mut out).unwrap();
/// assert_eq!((n, &out[..]), (5, &b"hello"[..]));
/// ```
pub fn copy_stream<R: std::io::Read, W: std::io::Write>(
    mut reader: R,
    mut writer: W,
) -> std::io::Result<u64> {
    let mut buf = [0u8; 32 << 10];
    let mut total = 0u64;
    loop {
        let read = reader.read(&mut buf)?;
        if read == 0 {
            writer.flush()?;
            return Ok(total);
        }
        writer.write_all(&buf[..read])?;
        total += read as u64;
    }
}

pub fn memchr2(a: u8, b: u8, haystack: &[u8], from: usize) -> Option<usize> {
    #[cfg(target_arch = "x86_64")]
    {
        if haystack.len().saturating_sub(from) >= 32 && is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 checked; full in-bounds chunks only.
            return unsafe { memchr2_avx2(a, b, haystack, from) };
        }
    }
    #[cfg(any(
        all(target_arch = "wasm32", target_feature = "simd128"),
        all(target_arch = "aarch64", target_feature = "neon")
    ))]
    {
        if haystack.len().saturating_sub(from) >= 16 {
            return simd16::memchr2(a, b, haystack, from);
        }
    }
    let mut i = from;
    while i < haystack.len() {
        if haystack[i] == a || haystack[i] == b {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// First index >= `from` where `haystack[i]` is `a`, `b`, or
/// `c`. SIMD16 where compiled in, SWAR elsewhere (the AVX2
/// Teddy/set scans cover the x86_64 hot paths).
pub(crate) fn memchr3(a: u8, b: u8, c: u8, haystack: &[u8], from: usize) -> Option<usize> {
    #[cfg(any(
        all(target_arch = "wasm32", target_feature = "simd128"),
        all(target_arch = "aarch64", target_feature = "neon")
    ))]
    {
        if haystack.len().saturating_sub(from) >= 16 {
            return simd16::memchr3(a, b, c, haystack, from);
        }
    }
    if from >= haystack.len() {
        return None;
    }
    let hay = &haystack[from..];
    let (ba, bb, bc) = (
        u64::from_ne_bytes([a; 8]),
        u64::from_ne_bytes([b; 8]),
        u64::from_ne_bytes([c; 8]),
    );
    let eq_mask = |chunk: u64, bcst: u64| {
        let x = chunk ^ bcst;
        x.wrapping_sub(0x0101_0101_0101_0101) & !x & 0x8080_8080_8080_8080
    };
    let mut i = 0usize;
    while i + 8 <= hay.len() {
        let chunk = u64::from_le_bytes(hay[i..i + 8].try_into().unwrap());
        let found = eq_mask(chunk, ba) | eq_mask(chunk, bb) | eq_mask(chunk, bc);
        if found != 0 {
            return Some(from + i + (found.trailing_zeros() >> 3) as usize);
        }
        i += 8;
    }
    while i < hay.len() {
        if hay[i] == a || hay[i] == b || hay[i] == c {
            return Some(from + i);
        }
        i += 1;
    }
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn memchr2_avx2(a: u8, b: u8, haystack: &[u8], from: usize) -> Option<usize> {
    use core::arch::x86_64::*;
    let pa = _mm256_set1_epi8(a as i8);
    let pb = _mm256_set1_epi8(b as i8);
    let mut i = from;
    while i + 128 <= haystack.len() {
        let mut masks = [0u32; 4];
        for (k, m) in masks.iter_mut().enumerate() {
            // SAFETY: i+128 <= len, four in-bounds loads.
            let x =
                unsafe { _mm256_loadu_si256(haystack.as_ptr().add(i + k * 32) as *const __m256i) };
            *m = _mm256_movemask_epi8(_mm256_or_si256(
                _mm256_cmpeq_epi8(x, pa),
                _mm256_cmpeq_epi8(x, pb),
            )) as u32;
        }
        if masks[0] | masks[1] | masks[2] | masks[3] != 0 {
            for (k, &m) in masks.iter().enumerate() {
                if m != 0 {
                    return Some(i + k * 32 + m.trailing_zeros() as usize);
                }
            }
        }
        i += 128;
    }
    while i + 32 <= haystack.len() {
        // SAFETY: i+32 <= len.
        let x = unsafe { _mm256_loadu_si256(haystack.as_ptr().add(i) as *const __m256i) };
        let eq = _mm256_or_si256(_mm256_cmpeq_epi8(x, pa), _mm256_cmpeq_epi8(x, pb));
        let mask = _mm256_movemask_epi8(eq) as u32;
        if mask != 0 {
            return Some(i + mask.trailing_zeros() as usize);
        }
        i += 32;
    }
    while i < haystack.len() {
        if haystack[i] == a || haystack[i] == b {
            return Some(i);
        }
        i += 1;
    }
    None
}
