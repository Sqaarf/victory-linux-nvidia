//! Debugging aid: title memory watched for what the GPU side does with it
//! (`VICTORY_WATCH_DUMP` items ending in `!`, set from the front end once a
//! second). Counts, for those ranges, the shader writes declared over them
//! and how each was taken (written in place, left on the card as
//! write-combined, to be copied back), and the merges of what shaders wrote
//! into title memory. Off, one relaxed load per call.

use std::sync::RwLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// What is counted.
#[derive(Clone, Copy)]
pub(crate) enum Seen {
    /// A shader write declared over the range, the copy written in place.
    InPlace = 0,
    /// Declared, left on the card (write-combined, `crate::wc`).
    LeftOnCard = 1,
    /// Declared, to be copied back after the submission.
    ToCopyBack = 2,
    /// What shaders wrote merged into title memory there (any path).
    Merged = 3,
    /// A piece fetched from the card's copy and handed to the landing
    /// threads (`crate::land`), changed bytes or not.
    Fetched = 4,
}

static ON: AtomicBool = AtomicBool::new(false);
static RANGES: RwLock<Vec<(usize, usize)>> = RwLock::new(Vec::new());
static COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// The title ranges `[start, end)` to watch (empty: none).
pub fn set(ranges: Vec<(usize, usize)>) {
    ON.store(!ranges.is_empty(), Ordering::Relaxed);
    *RANGES.write().unwrap_or_else(std::sync::PoisonError::into_inner) = ranges;
}

/// Counts `what` if `[start, start + len)` meets a watched range.
#[inline]
pub(crate) fn note(what: Seen, start: usize, len: usize) {
    if !ON.load(Ordering::Relaxed) {
        return;
    }
    let end = start.saturating_add(len.max(1));
    let ranges = RANGES.read().unwrap_or_else(std::sync::PoisonError::into_inner);
    if ranges.iter().any(|&(from, to)| start < to && from < end) {
        COUNTS[what as usize].fetch_add(1, Ordering::Relaxed);
    }
}

/// The counts since the last call: in place, left on the card, to copy
/// back, merged, fetched for landing.
pub fn take() -> [u64; 5] {
    std::array::from_fn(|i| COUNTS[i].swap(0, Ordering::Relaxed))
}

/// How a copy into a watched range took its source.
#[derive(Clone, Copy)]
pub(crate) enum CopyFrom {
    /// From the source's host copy, which shaders write (`HostList::place_copy`).
    ShadersCopy = 0,
    /// From title memory as the CPU holds it (`place_copy`, through scratch).
    TitleMemory = 1,
    /// By the card's own steps (`host::card_steps`), from a host copy.
    CardSteps = 2,
    /// Left to the submission (`HostList::defer_copy`).
    AtSubmission = 3,
}

static COPIES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static SOURCES: RwLock<Vec<(usize, usize)>> = RwLock::new(Vec::new());
/// Declarations over the sources (`Shadow::writing`, any path), pieces of
/// them fetched for landing.
static AT_SOURCES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A copy of `len` bytes from `src` to `dst`: counted, and its source
/// watched, if `dst` meets a watched range.
pub(crate) fn note_copy(how: CopyFrom, dst: usize, src: usize, len: usize) {
    if !ON.load(Ordering::Relaxed) {
        return;
    }
    let end = dst.saturating_add(len.max(1));
    let hit = RANGES.read().unwrap_or_else(std::sync::PoisonError::into_inner).iter().any(|&(f, t)| dst < t && f < end);
    if !hit {
        return;
    }
    COPIES[how as usize].fetch_add(1, Ordering::Relaxed);
    let mut sources = SOURCES.write().unwrap_or_else(std::sync::PoisonError::into_inner);
    if !sources.contains(&(src, src + len)) && sources.len() < 16 {
        sources.push((src, src + len));
    }
}

/// `Shadow::writing` (0) or a landing fetch (1) over `[start, start + len)`:
/// counted if it meets a copy source.
#[inline]
pub(crate) fn note_source(what: usize, start: usize, len: usize) {
    if !ON.load(Ordering::Relaxed) {
        return;
    }
    let end = start.saturating_add(len.max(1));
    if SOURCES.read().unwrap_or_else(std::sync::PoisonError::into_inner).iter().any(|&(f, t)| start < t && f < end) {
        AT_SOURCES[what].fetch_add(1, Ordering::Relaxed);
    }
}

/// Since the last call: copies into the watched ranges by how they took
/// their source (shaders' copy, title memory, card steps, at submission),
/// the sources seen so far, and over them declarations and landing fetches.
pub fn take_copies() -> ([u64; 4], Vec<(usize, usize)>, [u64; 2]) {
    (
        std::array::from_fn(|i| COPIES[i].swap(0, Ordering::Relaxed)),
        SOURCES.read().unwrap_or_else(std::sync::PoisonError::into_inner).clone(),
        std::array::from_fn(|i| AT_SOURCES[i].swap(0, Ordering::Relaxed)),
    )
}
