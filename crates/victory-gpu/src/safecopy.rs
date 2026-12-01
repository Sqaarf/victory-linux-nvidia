//! Copies between our memory and the title's that fail instead of faulting.
//!
//! Title memory may be unmapped, remapped or made read-only by the title's
//! other threads while we copy it, so copies went through the kernel
//! (`ReadProcessMemory`, `NtWriteVirtualMemory`), which reports a missing
//! page instead of faulting: some 35,000 calls a frame, each of which locks
//! the pages it copies, 39 ms of kernel time on the submitting thread alone.
//!
//! [`copy`] is one `rep movsb`. A fault in it is taken by the handler of
//! [`crate::watch`] (`on_write`, the first in the process), which opens a
//! block we guard ourselves and lets the copy go on, and otherwise sends it
//! to its failing exit.

use std::sync::OnceLock;

std::arch::global_asm!(
    ".globl victory_safe_copy",
    ".globl victory_safe_copy_at",
    ".globl victory_safe_copy_after",
    ".globl victory_safe_copy_failed",
    // rcx destination, rdx source, r8 bytes; eax: whether all were copied.
    // A leaf that leaves the stack alone (the two registers it must give
    // back are kept in volatile ones), so a stack walk through it works.
    "victory_safe_copy:",
    "mov r10, rsi",
    "mov r11, rdi",
    "mov rdi, rcx",
    "mov rsi, rdx",
    "mov rcx, r8",
    "victory_safe_copy_at:",
    "rep movsb",
    "victory_safe_copy_after:",
    "mov eax, 1",
    "mov rsi, r10",
    "mov rdi, r11",
    "ret",
    "victory_safe_copy_failed:",
    "xor eax, eax",
    "mov rsi, r10",
    "mov rdi, r11",
    "ret",
    ".globl victory_wc_lines",
    ".globl victory_wc_at",
    ".globl victory_wc_after",
    ".globl victory_wc_failed",
    "victory_wc_lines:",
    "victory_wc_at:",
    "movntdqa xmm0, xmmword ptr [rdx]",
    "movntdqa xmm1, xmmword ptr [rdx + 16]",
    "movntdqa xmm2, xmmword ptr [rdx + 32]",
    "movntdqa xmm3, xmmword ptr [rdx + 48]",
    "movdqu xmmword ptr [rcx], xmm0",
    "movdqu xmmword ptr [rcx + 16], xmm1",
    "movdqu xmmword ptr [rcx + 32], xmm2",
    "movdqu xmmword ptr [rcx + 48], xmm3",
    "victory_wc_after:",
    "add rdx, 64",
    "add rcx, 64",
    "dec r8",
    "jnz victory_wc_at",
    "mfence",
    "mov eax, 1",
    "ret",
    "victory_wc_failed:",
    "mfence",
    "xor eax, eax",
    "ret",
    ".globl victory_safe_changed",
    ".globl victory_safe_changed_at",
    ".globl victory_safe_changed_after",
    ".globl victory_safe_changed_failed",
    // rcx title memory, rdx what was last seen there, r8 records of 32
    // bytes, r9 a bit per record (zeroed by the caller): each record of
    // title memory is read once; where it differs from the one last seen it
    // goes over that one, and then its bit is set. eax: whether all could
    // be read (where one could not, those before it are done).
    "victory_safe_changed:",
    "xor r10d, r10d",
    "test r8, r8",
    "jz 3f",
    "2:",
    "victory_safe_changed_at:",
    "vmovdqu ymm0, ymmword ptr [rcx]",
    "victory_safe_changed_after:",
    "vpcmpeqb ymm1, ymm0, ymmword ptr [rdx]",
    "vpmovmskb eax, ymm1",
    "cmp eax, -1",
    "je 4f",
    "vmovdqu ymmword ptr [rdx], ymm0",
    "bts qword ptr [r9], r10",
    "4:",
    "add rcx, 32",
    "add rdx, 32",
    "inc r10",
    "cmp r10, r8",
    "jb 2b",
    "3:",
    "vzeroupper",
    "mov eax, 1",
    "ret",
    "victory_safe_changed_failed:",
    "vzeroupper",
    "xor eax, eax",
    "ret",
);

unsafe extern "system" {
    fn victory_safe_copy(dst: *mut u8, src: *const u8, len: usize) -> u32;
    fn victory_wc_lines(dst: *mut u8, src: *const u8, lines: usize) -> u32;
    fn victory_wc_at();
    fn victory_wc_after();
    fn victory_wc_failed();
    fn victory_safe_copy_at();
    fn victory_safe_copy_after();
    fn victory_safe_copy_failed();
    fn victory_safe_changed_at();
    fn victory_safe_changed_after();
    fn victory_safe_changed_failed();
}

/// Whether copies are made here and not by the kernel.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        crate::watch::install();
        true
    })
}

/// Copies `len` bytes. False if a page of the source cannot be read or one
/// of the destination cannot be written; then some of the bytes may have
/// been copied.
///
/// # Safety
/// Of the two ranges, what is not title memory must be valid, and no Rust
/// reference may cover the destination. [`on`] must have been asked.
pub(crate) unsafe fn copy(dst: *mut u8, src: *const u8, len: usize) -> bool {
    if crate::um::lazy::touches(src as usize, len) || crate::um::lazy::touches(dst as usize, len) {
        return unsafe { through(dst, src, len) };
    }
    // SAFETY: a fault on either side leaves through the failing exit
    // ([`failing_exit`]); the rest is the caller's.
    unsafe { victory_safe_copy(dst, src, len) != 0 }
}

unsafe fn through(dst: *mut u8, src: *const u8, len: usize) -> bool {
    use crate::um::lazy::{Piece, read_through, refused, run, wrote_through};
    let mut done = 0;
    while done < len {
        let (from, n) = run(src as usize + done, len - done);
        let (to, m) = run(dst as usize + done, len - done);
        let n = n.min(m);
        let from = match from {
            Piece::Plain => src as usize + done,
            Piece::Through(window) => {
                read_through(n);
                crate::um::residency::read_through(src as usize + done, n);
                window
            }
            Piece::Hole => {
                refused();
                return false;
            }
        };
        let (to, told) = match to {
            Piece::Plain => (dst as usize + done, false),
            Piece::Through(window) => (window, true),
            Piece::Hole => {
                refused();
                return false;
            }
        };
        if unsafe { victory_safe_copy(to as *mut u8, from as *const u8, n) } == 0 {
            return false;
        }
        if told {
            wrote_through(n);
            crate::watch::written_through(dst as usize + done, n);
        }
        done += n;
    }
    true
}

pub(crate) unsafe fn read_wc(dst: *mut u8, src: *const u8, len: usize) -> bool {
    use crate::um::lazy::{Piece, read_through, refused, run};
    if !crate::um::lazy::touches(src as usize, len) {
        return unsafe { read_wc_at(dst, src, len) };
    }
    let mut done = 0;
    while done < len {
        let (from, n) = run(src as usize + done, len - done);
        let from = match from {
            Piece::Plain => src as usize + done,
            Piece::Through(window) => {
                read_through(n);
                window
            }
            Piece::Hole => {
                refused();
                return false;
            }
        };
        if !unsafe { read_wc_at(dst.add(done), from as *const u8, n) } {
            return false;
        }
        done += n;
    }
    true
}

unsafe fn read_wc_at(dst: *mut u8, src: *const u8, len: usize) -> bool {
    let head = ((src as usize).wrapping_neg() & 63).min(len);
    let lines = (len - head) / 64;
    let tail = head + lines * 64;
    unsafe {
        (head == 0 || victory_safe_copy(dst, src, head) != 0)
            && (lines == 0 || victory_wc_lines(dst.add(head), src.add(head), lines) != 0)
            && (tail == len || victory_safe_copy(dst.add(tail), src.add(tail), len - tail) != 0)
    }
}

/// For the fault handler: where a fault at instruction `at` is to go on, if
/// it is [`copy`]'s.
pub(crate) fn failing_exit(at: usize) -> Option<usize> {
    if (victory_wc_at as *const () as usize..victory_wc_after as *const () as usize).contains(&at) {
        return Some(victory_wc_failed as *const () as usize);
    }
    let (from, to) = (
        victory_safe_copy_at as *const () as usize,
        victory_safe_copy_after as *const () as usize,
    );
    if (from..to).contains(&at) {
        return Some(victory_safe_copy_failed as *const () as usize);
    }
    let (from, to) = (
        victory_safe_changed_at as *const () as usize,
        victory_safe_changed_after as *const () as usize,
    );
    (from..to)
        .contains(&at)
        .then_some(victory_safe_changed_failed as *const () as usize)
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_GUARD,
        PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualProtect,
        VirtualQuery,
    };

    struct Pages(*mut u8, usize);

    impl Pages {
        fn new(len: usize) -> Pages {
            // SAFETY: plain allocation.
            let at = unsafe {
                VirtualAlloc(
                    std::ptr::null(),
                    len,
                    MEM_RESERVE | MEM_COMMIT,
                    PAGE_READWRITE,
                )
            };
            assert!(!at.is_null());
            Pages(at.cast(), len)
        }
        fn fill(&self) {
            for i in 0..self.1 {
                // SAFETY: inside the allocation.
                unsafe { self.0.add(i).write((i * 31 + 7) as u8) };
            }
        }
    }

    impl Drop for Pages {
        fn drop(&mut self) {
            // SAFETY: our allocation.
            unsafe { VirtualFree(self.0.cast(), 0, MEM_RELEASE) };
        }
    }

    #[test]
    fn copies_every_length_and_alignment() {
        assert!(on());
        let (a, b) = (Pages::new(1 << 16), Pages::new(1 << 16));
        a.fill();
        for len in [0usize, 1, 3, 4, 8, 31, 64, 255, 4095, 4096, 4097, 60_000] {
            for (da, sa) in [(0usize, 0usize), (1, 0), (0, 3), (5, 2)] {
                // SAFETY: inside the two allocations.
                unsafe {
                    std::ptr::write_bytes(b.0, 0xEE, b.1);
                    assert!(copy(b.0.add(da), a.0.add(sa), len));
                    let (to, from) = (
                        std::slice::from_raw_parts(b.0, b.1),
                        std::slice::from_raw_parts(a.0, a.1),
                    );
                    assert_eq!(to[da..da + len], from[sa..sa + len]);
                    assert!(to[..da].iter().chain(&to[da + len..]).all(|&x| x == 0xEE));
                }
            }
        }
    }

    /// What the copies cost (ignored: a measurement): 64 KiB pieces of
    /// scattered memory into a buffer the card reads, by the kernel and here.
    #[test]
    #[ignore]
    fn copy_costs() {
        use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        assert!(on());
        let Some(host) = crate::host::host() else {
            return;
        };
        const N: usize = 128 << 20;
        let from = Pages::new(N);
        from.fill();
        let (_buffer, shared) = host.shared_buffer(N as u64).expect("a shared buffer");
        let plain = Pages::new(N);
        plain.fill();
        for (what, to) in [
            ("a buffer the card reads", shared),
            ("plain memory", plain.0),
        ] {
            for piece in [256usize, 4 << 10, 64 << 10] {
                let count = (N / piece).min(4096);
                // A different, scattered piece each time.
                let at = |i: usize| (i * 7919 % (N / piece)) * piece;
                let time = |f: &dyn Fn(usize) -> bool| {
                    let mut best = f64::MAX;
                    for _ in 0..5 {
                        let t = crate::clock::Instant::now();
                        for i in 0..count {
                            assert!(f(at(i)));
                        }
                        best = best.min(t.elapsed().as_secs_f64());
                    }
                    (
                        best * 1e6 / count as f64,
                        count as f64 * piece as f64 / best / 1e9,
                    )
                };
                // SAFETY: inside the buffers.
                let kernel = time(&|o| unsafe {
                    let mut done = 0;
                    ReadProcessMemory(
                        GetCurrentProcess(),
                        from.0.add(o).cast(),
                        to.add(o).cast(),
                        piece,
                        &mut done,
                    ) != 0
                });
                // SAFETY: as above.
                let here = time(&|o| unsafe { copy(to.add(o), from.0.add(o), piece) });
                // SAFETY: as above.
                let std_copy = time(&|o| unsafe {
                    std::ptr::copy_nonoverlapping(from.0.add(o), to.add(o), piece);
                    true
                });
                println!(
                    "{piece:>6} bytes into {what}: kernel {:.2} us ({:.1} GB/s), rep movsb {:.2} us ({:.1} GB/s), memcpy {:.2} us ({:.1} GB/s)",
                    kernel.0, kernel.1, here.0, here.1, std_copy.0, std_copy.1
                );
            }
        }
    }

    /// Missing, forbidden and read-only pages: the copy fails, at any byte,
    /// and the process goes on.
    #[test]
    fn faults_are_failures() {
        assert!(on());
        let (a, b) = (Pages::new(3 << 12), Pages::new(3 << 12));
        a.fill();
        let mut old = 0;
        // SAFETY: pages of our allocations.
        unsafe {
            assert!(copy(b.0, a.0, b.1));
            VirtualProtect(a.0.add(4096).cast(), 4096, PAGE_NOACCESS, &mut old);
            assert!(!copy(b.0, a.0, b.1));
            assert!(copy(b.0, a.0, 4096));
            assert!(!copy(b.0, a.0.add(8191), 1));
            assert!(copy(b.0, a.0.add(8192), 4096));
            VirtualProtect(a.0.add(4096).cast(), 4096, PAGE_READWRITE, &mut old);
            VirtualFree(a.0.add(8192).cast(), 4096, MEM_DECOMMIT);
            assert!(!copy(b.0, a.0, b.1));
            VirtualProtect(b.0.add(4096).cast(), 4096, PAGE_READONLY, &mut old);
            assert!(!copy(b.0, a.0, 8192));
            assert!(!copy(std::ptr::without_provenance_mut(0x10), a.0, 4));
            assert!(!copy(b.0, std::ptr::without_provenance(usize::MAX - 7), 4));
            VirtualProtect(b.0.add(4096).cast(), 4096, PAGE_READWRITE, &mut old);
        }
        // Many faults, on several threads at once.
        let at = a.0 as usize;
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(move || {
                    let mut to = [0u8; 64];
                    for _ in 0..500 {
                        // SAFETY: a decommitted page and our own buffer.
                        assert!(!unsafe { copy(to.as_mut_ptr(), (at + 8192) as *const u8, 64) });
                    }
                });
            }
        });
    }

    /// Whether the page at `at` is a guard page.
    fn guarded(at: usize) -> bool {
        let mut info = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: a valid out pointer of the right size.
        assert_ne!(
            unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) },
            0
        );
        info.Protect & PAGE_GUARD != 0
    }

    /// A guard page in the source fails the copy, and stays a guard page: the
    /// fault that reported it cleared the flag, so it is set again.
    #[test]
    fn a_guard_page_fails_the_copy_and_stays_a_guard_page() {
        assert!(on());
        let (a, mut to) = (Pages::new(2 << 12), vec![0u8; 2 << 12]);
        let mut old = 0;
        // SAFETY: pages of our allocation; the second is made a guard page.
        unsafe {
            assert_ne!(
                VirtualProtect(
                    a.0.add(4096).cast(),
                    4096,
                    PAGE_READWRITE | PAGE_GUARD,
                    &mut old
                ),
                0
            );
            assert!(!copy(to.as_mut_ptr(), a.0, 8192));
        }
        assert!(guarded(a.0.addr() + 4096), "the guard flag was consumed");
    }

    /// Two pages, the second a guard page.
    fn guard_second_page() -> Pages {
        let pages = Pages::new(2 << 12);
        let mut old = 0;
        // SAFETY: the second page of our allocation.
        unsafe {
            assert_ne!(
                VirtualProtect(
                    pages.0.add(4096).cast(),
                    4096,
                    PAGE_READWRITE | PAGE_GUARD,
                    &mut old
                ),
                0
            );
        }
        pages
    }

    /// A copy into a guard page fails, and the page stays a guard page.
    #[test]
    fn a_guard_page_in_the_destination_fails_a_copy_and_stays_guarded() {
        assert!(on());
        let pages = guard_second_page();
        let at = pages.0.addr() + 4096;
        let src = vec![0x5Au8; 4096];
        // SAFETY: the destination is a guard page of our allocation; the source is ours.
        assert!(!unsafe { copy(at as *mut u8, src.as_ptr(), 4096) });
        assert!(guarded(at), "the copy's fault cleared the guard flag");
    }
}
