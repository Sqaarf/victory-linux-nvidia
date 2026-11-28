//! `VirtualQuery`, counted by the place in our code that asks: under Wine
//! each query takes the process's virtual-memory lock and walks the
//! region's pages (~94 us each, ~1,300 a frame on the submitting thread
//! and the helpers, timeline run 186). Diagnostics builds log the calls
//! and their time per place on the frame-rate report.

#![cfg_attr(not(feature = "diagnostics"), allow(dead_code, unused_imports))]

use std::sync::atomic::{AtomicU64, Ordering};
use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};

/// The places that ask.
pub(crate) const SITES: [&str; 14] = [
    "texture committed_by_query",
    "texture mapped_bytes",
    "copystat regions",
    "copystat source",
    "watch is_view",
    "watch uncommitted_end (look_at_holes)",
    "watch readable_view",
    "watch allocation_end",
    "watch rearm_guard",
    "watch writable",
    "watch protection",
    "host read_sparse",
    "watch uncommitted_end (a range taken)",
    "watch uncommitted_end (protect)",
];

static CALLS: [AtomicU64; 14] = [const { AtomicU64::new(0) }; 14];
static NANOS: [AtomicU64; 14] = [const { AtomicU64::new(0) }; 14];

/// `VirtualQuery(at, info)` for place `site` (an index into [`SITES`]).
pub(crate) fn query(site: usize, at: *const core::ffi::c_void, info: &mut MEMORY_BASIC_INFORMATION) -> usize {
    #[cfg(feature = "diagnostics")]
    let began = std::time::Instant::now();
    // SAFETY: a valid out pointer of the right size; any address may be asked about.
    let n = unsafe { VirtualQuery(at, info, size_of::<MEMORY_BASIC_INFORMATION>()) };
    #[cfg(feature = "diagnostics")]
    {
        CALLS[site].fetch_add(1, Ordering::Relaxed);
        NANOS[site].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = site;
    n
}

/// Diagnostics: the calls and their time per place since the last line.
#[cfg(feature = "diagnostics")]
pub(crate) fn log(frames: f64) {
    let mut parts = Vec::new();
    for (i, name) in SITES.iter().enumerate() {
        let calls = CALLS[i].swap(0, Ordering::Relaxed);
        let nanos = NANOS[i].swap(0, Ordering::Relaxed);
        if calls > 0 {
            parts.push(format!("{name} {:.0} ({:.2} ms)", calls as f64 / frames, nanos as f64 / 1e6 / frames));
        }
    }
    let holes = crate::watch::HOLES_COUNTS.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
    parts.push(format!(
        "holes known (VICTORY_HOLE_CACHE_MS): {:.0} hits, {:.0} misses, {:.0} dropped by the runtime's changes",
        holes[0], holes[1], holes[2]
    ));
    tracing::info!("VirtualQuery per frame, by the place that asks: {}", parts.join("; "));
}
