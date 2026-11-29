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
