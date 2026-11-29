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
        if matches!(what, Seen::InPlace | Seen::LeftOnCard | Seen::ToCopyBack) {
            drop(ranges);
            CURRENT.with(|c| {
                let (pipeline, name) = &*c.borrow();
                let mut writers = WRITERS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                let w = writers.entry(*pipeline).or_insert_with(|| (name.clone(), [0; 3]));
                w.1[0] += 1;
            });
        }
    }
}

thread_local! {
    /// The pipeline being bound on this thread, and its name.
    static CURRENT: std::cell::RefCell<(usize, String)> = const { std::cell::RefCell::new((0, String::new())) };
}

/// Pipelines that declared writes over a watched range: name, and since
/// the last call how many declarations, runs and drops.
static WRITERS: std::sync::Mutex<std::collections::BTreeMap<usize, (String, [u64; 3])>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// `pipeline` (named `name`) is being bound on this thread.
#[inline]
pub(crate) fn binding(pipeline: usize, name: &str) {
    if ON.load(Ordering::Relaxed) {
        CURRENT.with(|c| {
            let mut c = c.borrow_mut();
            if c.0 != pipeline {
                *c = (pipeline, name.to_owned());
            }
        });
        let writer = WRITERS.lock().unwrap_or_else(std::sync::PoisonError::into_inner).contains_key(&pipeline);
        BINDING_WRITER.with(|w| w.set(writer));
    }
}

thread_local! {
    /// Whether the pipeline being bound on this thread is a known writer.
    static BINDING_WRITER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Buffer views the writers bind: unordered, title address, bytes.
static WRITER_VIEWS: std::sync::Mutex<Vec<(bool, usize, usize)>> = std::sync::Mutex::new(Vec::new());

/// A buffer view bound for the pipeline being bound: kept if that is a
/// writer.
#[inline]
pub(crate) fn note_view(unordered: bool, address: usize, len: usize) {
    if ON.load(Ordering::Relaxed) && BINDING_WRITER.with(std::cell::Cell::get) {
        let mut views = WRITER_VIEWS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if !views.contains(&(unordered, address, len)) && views.len() < 96 {
            views.push((unordered, address, len));
        }
    }
}

/// The buffer views the writers bound so far.
pub fn writer_views() -> Vec<(bool, usize, usize)> {
    WRITER_VIEWS.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone()
}

/// A dispatch or execution of `pipeline` was recorded (`ran`) or dropped
/// after its binding: counted if it declared writes over a watched range.
#[inline]
pub(crate) fn outcome(pipeline: usize, ran: bool) {
    if ON.load(Ordering::Relaxed) {
        let mut writers = WRITERS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(w) = writers.get_mut(&pipeline) {
            w.1[if ran { 1 } else { 2 }] += 1;
        }
    }
}

/// The writers since the last call: pipeline, name, declarations, runs,
/// drops (the counts are cleared, the writers kept).
pub fn take_writers() -> Vec<(usize, String, [u64; 3])> {
    let mut writers = WRITERS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    writers.iter_mut().map(|(p, (name, n))| (*p, name.clone(), std::mem::take(n))).collect()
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
