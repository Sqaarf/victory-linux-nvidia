use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use victory_shader::emit::loop_probe::{
    BASE, CAPPED, FIRST, LAST, LOOPS, MISSING, NODE, NODE_WORDS, RING, RING_SLOTS, RING_WORDS,
    STARTED, VISITS, WORDS, named,
};
use windows::Win32::Graphics::Direct3D12::*;

use crate::host::{HostList, host, transition};
use crate::pipeline::host::HostPipeline;

const N: usize = WORDS as usize;

pub(crate) fn after_dispatch(list: &HostList, pipeline: &HostPipeline) {
    let name = named();
    if name.is_empty() || !pipeline.stages[0].shader.hash.starts_with(name) {
        return;
    }
    static NTH: AtomicU64 = AtomicU64::new(0);
    let nth = NTH.fetch_add(1, Ordering::Relaxed);
    let frame = crate::queue::presented() + 1;
    let guard = super::MEMORY.lock().unwrap_or_else(|e| e.into_inner());
    let faults = guard.as_ref().map(|memory| memory.faults.0.clone());
    drop(guard);
    let Some(readback) = faults.and_then(|faults| copy(list, &faults)) else {
        tracing::warn!(frame, "loop probe: readback unavailable");
        return;
    };
    list.after_gpu(move || {
        let Some(now) = read(&readback) else {
            return;
        };
        static BEFORE: Mutex<[u32; N]> = Mutex::new([0; N]);
        let mut before = BEFORE.lock().unwrap_or_else(|e| e.into_inner());
        let delta = |i: u32| now[i as usize].wrapping_sub(before[i as usize]);
        let capped: Vec<(u32, u32)> = (CAPPED..CAPPED + LOOPS)
            .filter(|&i| delta(i) != 0)
            .map(|i| (i - CAPPED, delta(i)))
            .collect();
        if !capped.is_empty() || delta(MISSING) != 0 || nth.is_multiple_of(1000) {
            let word = |i: u32| now[i as usize];
            tracing::info!(
                target: "victory_gpu::trace",
                frame, nth,
                started = delta(STARTED),
                missing = delta(MISSING),
                first = format_args!("{:#x}", u64::from(word(FIRST)) | u64::from(word(FIRST + 1)) << 32),
                last = format_args!("{:#x}", u64::from(word(LAST)) | u64::from(word(LAST + 1)) << 32),
                ?capped,
                visits = delta(VISITS),
                node = %hex(&now[NODE as usize..(NODE + NODE_WORDS) as usize]),
                ring = %hex(&now[RING as usize..(RING + RING_SLOTS * RING_WORDS) as usize]),
                "loop probe"
            );
        }
        if !capped.is_empty() {
            let at = u64::from(now[NODE as usize + 10]) | u64::from(now[NODE as usize + 11]) << 32;
            dump(frame, nth, at);
        }
        *before = now;
    });
}

fn copy(list: &HostList, faults: &ID3D12Resource) -> Option<ID3D12Resource> {
    let bytes = u64::from(WORDS) * 4;
    let readback = host()?.read_back_buffer(bytes)?;
    let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    let copy = D3D12_RESOURCE_STATE_COPY_SOURCE;
    unsafe {
        list.list.ResourceBarrier(&[transition(faults, uav, copy)]);
        list.list
            .CopyBufferRegion(&readback, 0, faults, u64::from(BASE) * 4, bytes);
        list.list
            .ResourceBarrier(&[transition(faults, copy, D3D12_RESOURCE_STATE_COMMON)]);
    }
    list.keep(faults);
    list.keep(&readback);
    Some(readback)
}

fn read(readback: &ID3D12Resource) -> Option<[u32; N]> {
    let mut data = std::ptr::null_mut();
    unsafe {
        let range = D3D12_RANGE {
            Begin: 0,
            End: N * 4,
        };
        readback.Map(0, Some(&range), Some(&mut data)).ok()?;
        let words = std::ptr::NonNull::new(data).map(|p| p.cast::<[u32; N]>().read());
        readback.Unmap(0, Some(&D3D12_RANGE::default()));
        words
    }
}

fn hex(words: &[u32]) -> String {
    words
        .iter()
        .map(|w| format!("{w:x}"))
        .collect::<Vec<_>>()
        .join(",")
}

fn dump(frame: u64, nth: u64, at: u64) {
    const BEFORE: u64 = 6 << 20;
    const BYTES: usize = 8 << 20;
    static DUMPS: AtomicU64 = AtomicU64::new(0);
    static LAST: AtomicU64 = AtomicU64::new(0);
    let Some(dir) = std::env::var_os("VICTORY_LOOP_PROBE_DUMP") else {
        return;
    };
    if LAST.swap(frame, Ordering::Relaxed) == frame || DUMPS.fetch_add(1, Ordering::Relaxed) >= 12 {
        return;
    }
    let from = at.saturating_sub(BEFORE) & !0xffff;
    {
        let guard = super::MEMORY.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(memory) = guard.as_ref() {
            let mut text = String::new();
            let mut last = None;
            for page in from >> 16..(from + BYTES as u64) >> 16 {
                let entry = unsafe { memory.entry(page).read() };
                let buffer = crate::shadow::in_buffer(page << 16, 1);
                let small = crate::shadow::small_buffer_in(page << 16, 1 << 16, 256 << 10);
                let now = (entry, buffer, small);
                if last != Some(now) {
                    text += &format!(" {:#x}:{entry:#x}:{buffer:x?}:{small}", page << 16);
                    last = Some(now);
                }
            }
            tracing::info!(target: "victory_gpu::trace", frame, nth, "loop probe pages (address:entry:buffer:small):{text}");
            let node = at & !63;
            let mut bytes = [0u8; 64];
            crate::host::copy_mapped(bytes.as_mut_ptr(), node as *const u8, 64, false);
            let words: Vec<String> = bytes
                .chunks_exact(4)
                .map(|w| format!("{:x}", u32::from_le_bytes([w[0], w[1], w[2], w[3]])))
                .collect();
            let packed = memory
                .packed
                .iter()
                .find(|(start, p)| (**start..**start + p.len).contains(&node))
                .map(|(start, p)| (format!("{start:#x}"), p.len, p.frame));
            let built = memory
                .dump
                .built
                .range(..=node)
                .next_back()
                .map(|(start, seen)| (format!("{start:#x}"), *seen));
            tracing::info!(
                target: "victory_gpu::trace",
                frame,
                nth,
                node = format_args!("{node:#x}"),
                entry = format_args!("{:#x}", unsafe { memory.entry(node >> 16).read() }),
                lazy = ?crate::um::lazy::state(node as usize),
                covered = crate::um::covers(node, 64),
                shown = crate::um::holds(node as usize, 64),
                committed = crate::texture::committed(node as *const u8, 64),
                ?packed,
                ?built,
                title = %words.join(","),
                "loop probe node: what the title has where the walk stopped"
            );
        }
    }
    let mut bytes = vec![0u8; BYTES];
    crate::host::copy_mapped(bytes.as_mut_ptr(), from as *const u8, BYTES, false);
    let path = std::path::Path::new(&dir).join(format!("{frame}-{nth}-{from:x}-{at:x}.bin"));
    if let Err(error) = std::fs::write(&path, &bytes) {
        tracing::warn!(%error, "loop probe: dump not written");
    }
}
