//! Write-combined title memory, and what shaders write into its host copies
//! (after foxhound's `VICTORY_WC_NO_BACK` and `VICTORY_WC_NO_BACK_MIN_KB`).
//!
//! The title asks for some of its memory write-combined (the console's
//! `0x400` protection bit, `XMemVirtualAlloc`): memory its CPU writes and
//! the GPU reads, which reads back uncached on the console. Its copies are
//! written back like any other ([`crate::shadow`]: after a submission whose
//! shaders were declared to write a range of a copy, the range is compared
//! with its bytes from before, on the card for a copy with a card side or
//! on the CPU from a snapshot otherwise, and what differs is merged into
//! title memory). On foxhound's PC most of the gameplay frame's compares lay
//! in write-combined memory, and leaving shader writes in copies of 1 MiB or
//! more on the card took gameplay from 38.3 to 33.3 ms a frame; leaving them
//! in every copy, small results the title reads back (exposure) came back
//! stale and cutscenes went near black.
//!
//! Ported from claude-enjoyer-6205-victory v1.0 (GPL-3.0), there after
//! foxhound `50c15a1` and `2f81d0c`. In this tree write-combined memory is
//! private memory (`XMemVirtualAlloc`), copied like the rest; this switch is
//! about those copies.
//!
//! `VICTORY_WC_NO_BACK`: `1` (and unset: the default) leaves shader writes on
//! the card in copies of write-combined memory that have a card side
//! (foxhound's case); `2` in every copy of write-combined memory (the PC's
//! memory too: untried); `3` in every copy with a card side, of any memory
//! (an experiment); `0` off. `VICTORY_WC_NO_BACK_MIN_KB` (with it; 256
//! unless set; foxhound's was 1024; 0 every size): only copies of at least
//! that many KiB. Every GPU result the title reads back on the CPU is 64 KiB
//! or less (Strauberry's census of the title's readbacks: 14 channels, 12 of
//! them 256 bytes or less, the largest a ring of three 64 KiB records): at
//! 256 KiB the fetch from the card halved (6.9 to 3.4 MB a frame) and the
//! cutscenes kept their exposure (2026-11-29; 128 KiB looked right too).
//!
//! What it risks (foxhound's notes, and ours):
//! - The title's CPU reading what shaders wrote there reads older bytes.
//! - A page the title writes goes up whole and takes back what shaders
//!   wrote in the same page since (with the write-back those bytes were in
//!   title memory).
//! - Another host copy of the same bytes (a texture placed there) does not
//!   see what shaders wrote, nor does a copy or fill the runtime makes on
//!   the CPU from that memory.
//! - With `2`, copies in the PC's memory: the range is not declared, so with
//!   submissions sent ahead (`VICTORY_LATE_WAIT`) a refresh of a page the
//!   title wrote may copy over it while a flight in the air writes it (a
//!   copy with a card side takes refreshes on the card, in order).

use std::sync::RwLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// Title memory the title asked for write-combined, as `[start, end)`.
static REGIONS: RwLock<Vec<(u64, u64)>> = RwLock::new(Vec::new());

/// The title asked for `[at, at + len)` write-combined (its CPU writes the
/// memory and does not read it). Noted only while the switch is on.
pub fn title_memory_write_combined(at: usize, len: usize) {
    if mode() > 0 {
        note(at, len);
    }
}

/// [`title_memory_write_combined`], whatever the switch says.
fn note(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    let (at, end) = (at as u64, at.saturating_add(len) as u64);
    let mut all = REGIONS.write().unwrap_or_else(|e| e.into_inner());
    // (A commit of part of a reservation asked for so is in it already.)
    if all.iter().any(|&(from, to)| from <= at && end <= to) {
        return;
    }
    all.push((at, end));
}

/// The title let go of `[at, at + len)` (`len` 0: of the allocation at `at`):
/// write-combined regions in it are forgotten.
pub(crate) fn freed(at: usize, len: usize) {
    if REGIONS.read().unwrap_or_else(|e| e.into_inner()).is_empty() {
        return;
    }
    let (at, end) = (at as u64, at.saturating_add(len) as u64);
    let mut all = REGIONS.write().unwrap_or_else(|e| e.into_inner());
    all.retain(|&(from, to)| if len == 0 { from != at } else { to <= at || from >= end });
}

/// Whether all of `[start, start + len)` lies in write-combined title memory
/// (in one region the title asked for so: they are hundreds of MB to GB).
pub(crate) fn holds(start: u64, len: u64) -> bool {
    let all = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    all.iter().any(|&(from, to)| from <= start && start.saturating_add(len) <= to)
}

/// `VICTORY_WC_NO_BACK`: 0 off, 1 copies with a card side, 2 every copy.
fn mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        // On unless said otherwise, for copies with a card side: at the
        // fixed scene 44.0, 45.2 and 45.6 ms a frame against 46.8 to 49.3
        // without (four runs), the landings 8.5 ms a frame instead of 32
        // (`docs/performance.md`).
        let mode = match std::env::var("VICTORY_WC_NO_BACK").as_deref().map(str::trim) {
            Err(_) | Ok("1") => 1,
            Ok("2") => 2,
            Ok("3") => 3,
            _ => 0,
        };
        if mode > 0 {
            tracing::info!(
                mode,
                min_kb = min_len() >> 10,
                "VICTORY_WC_NO_BACK: what shaders write in copies of write-combined title memory stays on the card ({})",
                match mode {
                    1 => "copies with a card side",
                    2 => "every copy",
                    _ => "copies with a card side, of any title memory (not only write-combined)",
                }
            );
        }
        mode
    })
}

/// `VICTORY_WC_NO_BACK_MIN_KB` in bytes (0: every size; unset: 256 KiB).
fn min_len() -> u64 {
    static MIN: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("VICTORY_WC_NO_BACK_MIN_KB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(256).saturating_mul(1024)
    })
}

/// Whether the switch could leave out a copy of `len` bytes, by its kind
/// (`card`: it has a card side) and size, before asking where its memory
/// lies: cheap, for every declared write.
pub(crate) fn may_leave(card: bool, len: u64) -> bool {
    match mode() {
        0 => false,
        1 | 3 if !card => false,
        _ => len >= min_len(),
    }
}

/// `VICTORY_WC_NO_BACK=3` (an experiment after Strauberry's census, which
/// found every GPU result the title reads back to be 64 KiB or less): what
/// shaders write in any copy with a card side of at least the minimum size
/// stays on the card, write-combined memory or not.
pub(crate) fn any_memory() -> bool {
    mode() == 3
}

/// Bytes declared written in copies of write-combined memory and left on
/// the card, since the last frame-rate line.
pub(crate) static LEFT: AtomicU64 = AtomicU64::new(0);

/// For the frame-rate line: what was left on the card per frame.
pub(crate) fn line(frames: f64) {
    let left = LEFT.swap(0, Ordering::Relaxed);
    if left > 0 {
        tracing::info!(
            "{:.1} MB a frame declared written by shaders in copies of write-combined title memory left on the card \
             (VICTORY_WC_NO_BACK)",
            left as f64 / 1e6 / frames
        );
    }
}

#[cfg(test)]
mod tests {
    use super::{freed, holds, note};

    /// A range counts as write-combined only inside one such region, and not
    /// after the region is let go (part of it or the whole allocation).
    #[test]
    fn write_combined_regions() {
        // Addresses of their own: other tests share the registry.
        let base = 0x7f00_0000_0000usize;
        note(base, 0x100_0000);
        note(base + 0x1000, 0x1000);
        assert!(holds(base as u64, 0x1000));
        assert!(holds(base as u64 + 0xff_f000, 0x1000));
        assert!(!holds(base as u64 + 0xff_f000, 0x2000), "past its end");
        assert!(!holds(base as u64 - 0x1000, 0x2000), "before its start");
        freed(base + 0x10_0000, 0x1000);
        assert!(!holds(base as u64, 0x1000), "part of it decommitted");
        let other = base + 0x1000_0000;
        note(other, 0x10_0000);
        freed(other, 0);
        assert!(!holds(other as u64, 0x1000), "the allocation released");
    }
}
