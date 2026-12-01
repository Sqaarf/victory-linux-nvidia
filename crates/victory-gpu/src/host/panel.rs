//! Live translucent rounded-corner TrueType statistics HUD (`VICTORY_PANEL=1` or
//! `VICTORY_PANEL=compact`; `F3` hides/shows, `Shift+F3` toggles compact mode).
//!
//! Renders real anti-aliased monospace TrueType text (`DejaVu Sans Mono` via GDI
//! into a 32-bit memory DIB) and alpha-blends it at the **top-left** corner of
//! the swapchain backbuffer with an analytical SDF rounded rectangle, hairline
//! border, and smoked-glass translucent backdrop (~76% opacity).

use std::collections::VecDeque;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::time::{Duration, Instant};

use windows::Win32::Foundation::{COLORREF, RECT};
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::{D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, ID3DBlob};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Gdi::*;
use windows::core::{PCSTR, PCWSTR, s, w};
use windows_sys::Win32::Foundation::FILETIME;
use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes, GetSystemTimes};
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{GetAsyncKeyState, VK_F3, VK_SHIFT};
use windows_sys::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowThreadProcessId};

use super::{Host, HostList, transition};

const EVERY: Duration = Duration::from_millis(250);
const GRAPH_BARS: usize = 110;
const WINDOW_SAMPLES: usize = 240;
const HITCH_MS: f64 = 80.0;
const UPLOADS: usize = 4;

const MODE_HIDDEN: u8 = 0;
const MODE_FULL: u8 = 1;
const MODE_COMPACT: u8 = 2;

const FULL_SIZE: (u32, u32) = (576, 212);
const COMPACT_SIZE: (u32, u32) = (324, 52);
const MARGIN_LEFT: i32 = 12;
const MARGIN_TOP: i32 = 10;

const BG_R: u8 = 14;
const BG_G: u8 = 16;
const BG_B: u8 = 22;

const SHADER_SRC: &str = r#"
#define RS "RootConstants(num32BitConstants=3, b0, visibility=SHADER_VISIBILITY_PIXEL), DescriptorTable(SRV(t0, numDescriptors=1), visibility=SHADER_VISIBILITY_PIXEL), StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_POINT, addressU=TEXTURE_ADDRESS_CLAMP, addressV=TEXTURE_ADDRESS_CLAMP)"
cbuffer Size : register(b0) { float2 panel_size; float scale; };
Texture2D<float4> hud : register(t0);
SamplerState samp : register(s0);

struct V { float4 pos : SV_Position; float2 uv : TEXCOORD0; };

[RootSignature(RS)]
V vs(uint id : SV_VertexID) {
    V v;
    v.uv = float2((id << 1) & 2, id & 2);
    v.pos = float4(v.uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
    return v;
}

float rounded_box_sdf(float2 p, float2 half_size, float radius) {
    float2 q = abs(p) - half_size + radius;
    return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - radius;
}

[RootSignature(RS)]
float4 ps(V v) : SV_Target {
    float2 px = v.uv * panel_size;
    float2 half_size = panel_size * 0.5;
    float sdf = rounded_box_sdf(px - half_size, half_size - 0.5, 8.0 * scale);
    float mask = 1.0 - smoothstep(-0.75, 0.75, sdf);
    if (mask <= 0.001) discard;

    float3 base_bg = float3(14.0 / 255.0, 16.0 / 255.0, 22.0 / 255.0);
    float3 col = hud.SampleLevel(samp, v.uv, 0).rgb;

    float diff = max(abs(col.r - base_bg.r), max(abs(col.g - base_bg.g), abs(col.b - base_bg.b)));
    float fg = saturate(diff * 8.0);
    float alpha = lerp(0.76, 0.98, fg) * mask;

    float edge = sdf / scale;
    float border = smoothstep(-1.6, -0.6, edge) * (1.0 - smoothstep(-0.4, 0.6, edge));
    col = lerp(col, float3(0.42, 0.46, 0.56), border * 0.55);
    alpha = max(alpha, border * 0.55 * mask);

    return float4(col, alpha);
}
"#;

fn initial_mode() -> u8 {
    match std::env::var("VICTORY_PANEL")
        .ok()
        .as_deref()
        .map(str::trim)
    {
        Some("compact") | Some("2") => MODE_COMPACT,
        Some("0") | Some("off") | Some("false") => MODE_HIDDEN,
        _ => MODE_FULL,
    }
}

fn asked_scale() -> f64 {
    static ASKED: OnceLock<f64> = OnceLock::new();
    *ASKED.get_or_init(|| {
        std::env::var("VICTORY_PANEL_SCALE")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite() && (0.25..=4.0).contains(v))
            .unwrap_or(1.0)
    })
}

fn thirds_for(height: u32) -> i32 {
    ((f64::from(height) / 900.0 * asked_scale() * 3.0).round() as i32).clamp(3, 18)
}

fn scaled(v: i32, thirds: i32) -> i32 {
    (v * thirds * 2 + 3).div_euclid(6)
}

fn mode_cell() -> &'static AtomicU8 {
    static MODE: OnceLock<AtomicU8> = OnceLock::new();
    MODE.get_or_init(|| AtomicU8::new(initial_mode()))
}

fn last_visible_cell() -> &'static AtomicU8 {
    static LAST: OnceLock<AtomicU8> = OnceLock::new();
    LAST.get_or_init(|| {
        let init = initial_mode();
        AtomicU8::new(if init == MODE_COMPACT {
            MODE_COMPACT
        } else {
            MODE_FULL
        })
    })
}

fn poll_hotkeys() {
    static DOWN: AtomicBool = AtomicBool::new(false);
    // SAFETY: plain Windows key-state query.
    let down = unsafe { GetAsyncKeyState(i32::from(VK_F3)) } < 0;
    if DOWN.swap(down, Ordering::Relaxed) || !down {
        return;
    }
    let mut process = 0;
    // SAFETY: plain foreground-window query.
    unsafe { GetWindowThreadProcessId(GetForegroundWindow(), &mut process) };
    if process != std::process::id() {
        return;
    }
    // SAFETY: plain modifier query.
    let shift = unsafe { GetAsyncKeyState(i32::from(VK_SHIFT)) } < 0;
    let cur = mode_cell().load(Ordering::Relaxed);
    if shift {
        let next = if cur == MODE_COMPACT {
            MODE_FULL
        } else {
            MODE_COMPACT
        };
        mode_cell().store(next, Ordering::Relaxed);
        last_visible_cell().store(next, Ordering::Relaxed);
    } else if cur == MODE_HIDDEN {
        let restore = last_visible_cell().load(Ordering::Relaxed);
        mode_cell().store(restore, Ordering::Relaxed);
    } else {
        last_visible_cell().store(cur, Ordering::Relaxed);
        mode_cell().store(MODE_HIDDEN, Ordering::Relaxed);
    }
}

const fn rgb(r: u8, g: u8, b: u8) -> COLORREF {
    COLORREF((r as u32) | ((g as u32) << 8) | ((b as u32) << 16))
}

const COL_BG: COLORREF = rgb(BG_R, BG_G, BG_B);
const COL_TRACK: COLORREF = rgb(24, 27, 36);
const COL_RULE: COLORREF = rgb(62, 68, 84);
const COL_DIM: COLORREF = rgb(146, 154, 168);
const COL_TEXT: COLORREF = rgb(236, 240, 246);
const COL_GREEN: COLORREF = rgb(92, 222, 130);
const COL_AMBER: COLORREF = rgb(240, 190, 78);
const COL_RED: COLORREF = rgb(236, 86, 86);
const COL_CYAN: COLORREF = rgb(104, 206, 244);

fn fps_col(fps: f64) -> COLORREF {
    if fps >= 29.0 {
        COL_GREEN
    } else if fps >= 20.0 {
        COL_AMBER
    } else {
        COL_RED
    }
}

fn ms_col(ms: f64) -> COLORREF {
    if ms <= 34.5 {
        COL_GREEN
    } else if ms <= 52.0 {
        COL_AMBER
    } else {
        COL_RED
    }
}

fn pct_col(pct: f64, warn: f64, crit: f64) -> COLORREF {
    if pct >= crit {
        COL_RED
    } else if pct >= warn {
        COL_AMBER
    } else {
        COL_GREEN
    }
}

#[derive(Default)]
struct CpuClock {
    last_wall: Option<Instant>,
    last_proc: u64,
    last_sys_busy: u64,
    last_sys_total: u64,
    proc_pct: f64,
    proc_cores: f64,
    sys_pct: f64,
}

fn ft_u64(ft: FILETIME) -> u64 {
    u64::from(ft.dwLowDateTime) | (u64::from(ft.dwHighDateTime) << 32)
}

impl CpuClock {
    fn sample(&mut self, now: Instant) {
        let (mut c, mut e, mut k, mut u) = (
            FILETIME::default(),
            FILETIME::default(),
            FILETIME::default(),
            FILETIME::default(),
        );
        let (mut si, mut sk, mut su) = (
            FILETIME::default(),
            FILETIME::default(),
            FILETIME::default(),
        );
        // SAFETY: plain Windows timing queries on our own process.
        let ok_p =
            unsafe { GetProcessTimes(GetCurrentProcess(), &mut c, &mut e, &mut k, &mut u) } != 0;
        let ok_s = unsafe { GetSystemTimes(&mut si, &mut sk, &mut su) } != 0;
        let proc_ticks = if ok_p {
            ft_u64(k).saturating_add(ft_u64(u))
        } else {
            0
        };
        let sys_total = if ok_s {
            ft_u64(sk).saturating_add(ft_u64(su))
        } else {
            0
        };
        let sys_busy = if ok_s {
            sys_total.saturating_sub(ft_u64(si))
        } else {
            0
        };
        if let Some(prev) = self.last_wall {
            let wall_ticks = now.duration_since(prev).as_secs_f64() * 1e7;
            if wall_ticks > 1.0 {
                let dp = proc_ticks.saturating_sub(self.last_proc) as f64;
                let cpus = std::thread::available_parallelism().map_or(16, usize::from) as f64;
                self.proc_cores = (dp / wall_ticks).clamp(0.0, cpus);
                self.proc_pct = (self.proc_cores / cpus * 100.0).clamp(0.0, 100.0);
                let dt = sys_total.saturating_sub(self.last_sys_total) as f64;
                let db = sys_busy.saturating_sub(self.last_sys_busy) as f64;
                if dt > 1.0 {
                    self.sys_pct = (db / dt * 100.0).clamp(0.0, 100.0);
                }
            }
        }
        self.last_wall = Some(now);
        self.last_proc = proc_ticks;
        self.last_sys_busy = sys_busy;
        self.last_sys_total = sys_total;
    }
}

fn process_memory() -> (u64, u64) {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    (c.WorkingSetSize as u64, c.PagefileUsage as u64)
}

fn system_ram() -> (u64, u64, u64, u32) {
    // SAFETY: plain Windows system memory query.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    if unsafe { GlobalMemoryStatusEx(&mut m) } == 0 {
        return (0, 0, 0, 0);
    }
    (
        m.ullTotalPhys,
        m.ullAvailPhys,
        m.ullAvailPageFile,
        m.dwMemoryLoad,
    )
}

fn gpu_name(host: &Host) -> String {
    let Some(adapter) = host.adapter.as_ref() else {
        return "Host D3D12 GPU".to_owned();
    };
    // SAFETY: plain DXGI descriptor query.
    let Ok(desc) = (unsafe { adapter.GetDesc1() }) else {
        return "Host D3D12 GPU".to_owned();
    };
    let end = desc
        .Description
        .iter()
        .position(|&c| c == 0)
        .unwrap_or(desc.Description.len());
    let name = String::from_utf16_lossy(&desc.Description[..end])
        .trim()
        .to_owned();
    if name.is_empty() {
        "Host D3D12 GPU".to_owned()
    } else {
        name
    }
}

#[derive(Clone, Copy, Default)]
struct Counters([u64; COUNTERS]);

const COUNTERS: usize = 11;

impl Counters {
    fn now() -> Counters {
        use super::{CARD_CLOCK_US, PREPARING};
        let get = |a: &std::sync::atomic::AtomicU64| a.load(Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        let record_ns = crate::copystat::peek(crate::copystat::C::RecordNs);
        #[cfg(not(feature = "diagnostics"))]
        let record_ns = 0;
        Counters([
            super::worked(),                    // 0: submit thread busy us
            get(&CARD_CLOCK_US[0]),             // 1: GPU idle us
            get(&CARD_CLOCK_US[1]),             // 2: GPU idle behind us us
            get(&CARD_CLOCK_US[2]),             // 3: CPU wait on GPU us
            get(&PREPARING[0]),                 // 4: copy prep us
            get(&PREPARING[1]),                 // 5: copy prep bytes
            get(&PREPARING[2]),                 // 6: tex upload us
            get(&PREPARING[3]),                 // 7: tex upload bytes
            get(&crate::shadow::CARD_STATS[0]), // 8: buffer upload bytes
            crate::draw::drawn(),               // 9: draw calls
            record_ns,                          // 10: record ns (diag)
        ])
    }

    fn since(self, before: Counters, frames: f64) -> [f64; COUNTERS] {
        let mut out = [0.0; COUNTERS];
        for (i, out) in out.iter_mut().enumerate() {
            let (was, is) = (before.0[i], self.0[i]);
            *out = if is >= was { is - was } else { is } as f64 / frames;
        }
        out
    }
}

struct Snapshot {
    fps: f64,
    ms: f64,
    low_1pct_fps: f64,
    worst_ms: f64,
    hitches_10s: usize,
    last_hitch: Option<(f64, u64)>,
    output_size: [u32; 2],
    mode_tag: String,
    proc_cpu_pct: f64,
    proc_cores: f64,
    sys_cpu_pct: f64,
    c: [f64; COUNTERS],
    dropped: u64,
    overlay_us: f64,
    adapter: String,
    vram_used: u64,
    vram_budget: u64,
    shared_used: u64,
    vram_rt: u64,
    vram_tex: u64,
    vram_buf: u64,
    vram_bvh: u64,
    tex_alive_n: u64,
    tex_q_due: u64,
    tex_q_wait: u64,
    tex_staging: u64,
    host_lists_alive: u64,
    um_ram: u64,
    um_vram: u64,
    um_inplace: u64,
    um_refused: u64,
    private_bytes: u64,
    working_bytes: u64,
    sys_total: u64,
    sys_avail: u64,
    commit_left: u64,
    mem_load_pct: u32,
    bars_ms: Vec<f32>,
}

struct GdiSurface {
    w: u32,
    h: u32,
    wide: i32,
    tall: i32,
    thirds: i32,
    dc: HDC,
    bmp: HBITMAP,
    old_bmp: HGDIOBJ,
    font_head: HFONT,
    font_bold: HFONT,
    font_reg: HFONT,
    bits: *const u8,
}

// SAFETY: owned exclusively by `Panel` under the presenter mutex.
unsafe impl Send for GdiSurface {}

impl Drop for GdiSurface {
    fn drop(&mut self) {
        // SAFETY: resources created by `GdiSurface::new`.
        unsafe {
            let _ = SelectObject(self.dc, self.old_bmp);
            let _ = DeleteObject(self.font_head.into());
            let _ = DeleteObject(self.font_bold.into());
            let _ = DeleteObject(self.font_reg.into());
            let _ = DeleteObject(self.bmp.into());
            let _ = DeleteDC(self.dc);
        }
    }
}

fn make_font(height: i32, weight: i32, face: PCWSTR) -> HFONT {
    // SAFETY: plain GDI TrueType font creation.
    unsafe {
        CreateFontW(
            -height,
            0,
            0,
            0,
            weight,
            0,
            0,
            0,
            DEFAULT_CHARSET,
            OUT_TT_PRECIS,
            CLIP_DEFAULT_PRECIS,
            ANTIALIASED_QUALITY,
            (FIXED_PITCH.0 | FF_MODERN.0) as u32,
            face,
        )
    }
}

impl GdiSurface {
    fn new(wide: u32, tall: u32, thirds: i32) -> Option<Self> {
        let w = scaled(wide as i32, thirds) as u32;
        let h = scaled(tall as i32, thirds) as u32;
        // SAFETY: self-contained GDI memory DC + top-down 32-bit BGRA DIB section.
        unsafe {
            let dc = CreateCompatibleDC(None);
            if dc.is_invalid() {
                return None;
            }
            let bmi = BITMAPINFO {
                bmiHeader: BITMAPINFOHEADER {
                    biSize: size_of::<BITMAPINFOHEADER>() as u32,
                    biWidth: w as i32,
                    biHeight: -(h as i32),
                    biPlanes: 1,
                    biBitCount: 32,
                    biCompression: BI_RGB.0,
                    ..Default::default()
                },
                ..Default::default()
            };
            let mut bits: *mut std::ffi::c_void = std::ptr::null_mut();
            let bmp = CreateDIBSection(Some(dc), &bmi, DIB_RGB_COLORS, &mut bits, None, 0).ok()?;
            if bits.is_null() {
                let _ = DeleteObject(bmp.into());
                let _ = DeleteDC(dc);
                return None;
            }
            let old_bmp = SelectObject(dc, bmp.into());
            let face = w!("DejaVu Sans Mono");
            let font_head = make_font(scaled(12, thirds), FW_BOLD.0 as i32, face);
            let font_bold = make_font(scaled(10, thirds), FW_BOLD.0 as i32, face);
            let font_reg = make_font(scaled(10, thirds), FW_NORMAL.0 as i32, face);
            let _ = SetBkMode(dc, TRANSPARENT);
            Some(Self {
                w,
                h,
                wide: wide as i32,
                tall: tall as i32,
                thirds,
                dc,
                bmp,
                old_bmp,
                font_head,
                font_bold,
                font_reg,
                bits: bits.cast(),
            })
        }
    }

    fn px(&self, v: i32) -> i32 {
        scaled(v, self.thirds)
    }

    fn fill_rect(&self, x0: i32, y0: i32, x1: i32, y1: i32, col: COLORREF) {
        // SAFETY: valid memory DC owned by `self`.
        unsafe {
            let brush = CreateSolidBrush(col);
            let r = RECT {
                left: self.px(x0),
                top: self.px(y0),
                right: self.px(x1),
                bottom: self.px(y1),
            };
            FillRect(self.dc, &r, brush);
            let _ = DeleteObject(brush.into());
        }
    }

    fn text(&self, font: HFONT, x: i32, y: i32, max_w: i32, s: &str, col: COLORREF) {
        let mut wide: Vec<u16> = s.encode_utf16().collect();
        if wide.is_empty() {
            return;
        }
        // SAFETY: valid memory DC and font owned by `self`.
        unsafe {
            let _ = SelectObject(self.dc, font.into());
            let _ = SetTextColor(self.dc, col);
            let mut r = RECT {
                left: self.px(x),
                top: self.px(y),
                right: self.px(x + max_w),
                bottom: self.px(y + 20),
            };
            DrawTextW(
                self.dc,
                &mut wide,
                &mut r,
                DT_LEFT | DT_TOP | DT_SINGLELINE | DT_NOPREFIX | DT_END_ELLIPSIS,
            );
        }
    }

    fn section(&self, x: i32, y: i32, col_w: i32, title: &str) {
        let mid_y = y + 5;
        self.fill_rect(x, mid_y, x + 6, mid_y + 1, COL_RULE);
        self.text(self.font_bold, x + 9, y, col_w - 11, title, COL_TEXT);
        let after = x + 11 + (title.len() as i32) * 6 + 3;
        if after < x + col_w - 3 {
            self.fill_rect(after, mid_y, x + col_w - 3, mid_y + 1, COL_RULE);
        }
    }

    fn kv(&self, x: i32, y: i32, col_w: i32, label: &str, val: &str, col: COLORREF) {
        let val_x = x + 68;
        self.text(self.font_reg, x + 3, y, 64, label, COL_DIM);
        self.text(
            self.font_reg,
            val_x,
            y,
            (x + col_w - val_x - 2).max(20),
            val,
            col,
        );
    }

    fn paint(&self, s: &Snapshot, mode: u8) {
        let gb = |b: u64| b as f64 / (1u64 << 30) as f64;
        let mb = |b: u64| b as f64 / (1u64 << 20) as f64;
        self.fill_rect(0, 0, self.wide, self.tall, COL_BG);

        let head = format!("{:5.1} FPS  {:4.1} ms", s.fps, s.ms);
        self.text(self.font_head, 9, 6, 136, &head, fps_col(s.fps));
        let badge = format!(
            "VIctory | {}  {}x{}  FG:OFF",
            s.mode_tag, s.output_size[0], s.output_size[1]
        );
        self.text(self.font_bold, 146, 7, self.wide - 154, &badge, COL_CYAN);

        let gx = 9;
        let gy = 21;
        let bars_max = if mode == MODE_COMPACT { 100 } else { 96 };
        let gw = (bars_max as i32) * 3;
        let gh = 14;
        self.fill_rect(gx, gy, gx + gw, gy + gh, COL_TRACK);
        self.fill_rect(gx, gy + gh / 2, gx + gw, gy + gh / 2 + 1, COL_RULE);
        let skip = s.bars_ms.len().saturating_sub(bars_max);
        let slice = &s.bars_ms[skip..];
        let start = bars_max.saturating_sub(slice.len());
        for (i, &ft) in slice.iter().enumerate() {
            let bx = gx + ((start + i) as i32) * 3;
            let frac = (f64::from(ft) / 66.67).clamp(0.06, 1.0);
            let bh = ((frac * gh as f64).round() as i32).clamp(1, gh);
            let col = if ft <= 34.0 {
                COL_GREEN
            } else if ft <= 50.0 {
                COL_AMBER
            } else {
                COL_RED
            };
            self.fill_rect(bx, gy + gh - bh, bx + 2, gy + gh, col);
        }

        if mode == MODE_COMPACT {
            let vram_pct = if s.vram_budget > 0 {
                s.vram_used as f64 * 100.0 / s.vram_budget as f64
            } else {
                0.0
            };
            let gpu_busy = (s.ms - (s.c[1] / 1e3).min(s.ms)).max(0.0);
            let strip = format!(
                "1% {:.1} | S {:.0} G {:.0}ms | V {:.1}/{:.0}G ({:.0}%) | R {:.1}G",
                s.low_1pct_fps,
                s.c[0] / 1e3,
                gpu_busy,
                gb(s.vram_used),
                gb(s.vram_budget),
                vram_pct,
                gb(s.working_bytes)
            );
            self.text(self.font_reg, 9, 38, self.wide - 18, &strip, COL_TEXT);
            return;
        }

        let right_x = gx + gw + 10;
        let hitch_col = if s.hitches_10s == 0 {
            COL_GREEN
        } else {
            COL_RED
        };
        let hitch_s = match s.last_hitch {
            Some((hms, ago)) => format!(
                "1% {:4.1}  Hitches: {} ({:.0}ms {}s)",
                s.low_1pct_fps, s.hitches_10s, hms, ago
            ),
            None => format!(
                "1% {:4.1}  Hitches: 0  Max: {:.0}ms",
                s.low_1pct_fps, s.worst_ms
            ),
        };
        self.text(
            self.font_reg,
            right_x,
            22,
            self.wide - right_x - 9,
            &hitch_s,
            hitch_col,
        );

        let top_y = 40;
        let row_h = 12;
        let col_w = 182;
        let c1 = 9;
        let c2 = c1 + col_w + 6;
        let c3 = c2 + col_w + 6;
        let r = |row: i32| top_y + row * row_h;

        // ── Column 1: Frames & CPU ──
        self.section(c1, r(0), col_w, "Frames");
        self.kv(
            c1,
            r(1),
            col_w,
            "1% low",
            &format!("{:.1} FPS", s.low_1pct_fps),
            fps_col(s.low_1pct_fps),
        );
        self.kv(
            c1,
            r(2),
            col_w,
            "Worst",
            &format!("{:.1} ms", s.worst_ms),
            ms_col(s.worst_ms),
        );
        self.kv(
            c1,
            r(3),
            col_w,
            "Output",
            &format!("{}x{}", s.output_size[0], s.output_size[1]),
            COL_TEXT,
        );
        self.kv(
            c1,
            r(4),
            col_w,
            "Dropped",
            &format!("{} draws", s.dropped),
            if s.dropped == 0 { COL_GREEN } else { COL_AMBER },
        );

        self.section(c1, r(6), col_w, "CPU");
        self.kv(
            c1,
            r(7),
            col_w,
            "VIctory",
            &format!("{:.0}% ({:.1}c)", s.proc_cpu_pct, s.proc_cores),
            pct_col(s.proc_cpu_pct, 65.0, 85.0),
        );
        self.kv(
            c1,
            r(8),
            col_w,
            "Machine",
            &format!("{:.0}%", s.sys_cpu_pct),
            pct_col(s.sys_cpu_pct, 75.0, 92.0),
        );
        self.kv(
            c1,
            r(9),
            col_w,
            "Submit",
            &format!("{:.1} ms/f", s.c[0] / 1e3),
            ms_col(s.c[0] / 1e3),
        );
        self.kv(
            c1,
            r(10),
            col_w,
            "Copy prep",
            &format!("{:.1} ms/f", s.c[4] / 1e3),
            ms_col(s.c[4] / 1e3 * 1.4),
        );
        self.kv(
            c1,
            r(11),
            col_w,
            "xmem pool",
            &format!("V{:.1}G R{:.1}G", gb(s.um_vram), gb(s.um_ram)),
            COL_GREEN,
        );
        self.text(
            self.font_reg,
            c1 + 3,
            r(12) + 1,
            col_w,
            "Shift+F3 compact  F3 hide",
            COL_DIM,
        );

        // ── Column 2: GPU & VRAM ──
        let gpu_idle = (s.c[1] / 1e3).min(s.ms);
        let gpu_busy = (s.ms - gpu_idle).max(0.0);
        self.section(c2, r(0), col_w, "GPU");
        self.kv(c2, r(1), col_w, "Device", &s.adapter, COL_TEXT);
        self.kv(
            c2,
            r(2),
            col_w,
            "Draws",
            &format!("{:.0}/f", s.c[9]),
            COL_TEXT,
        );
        self.kv(
            c2,
            r(3),
            col_w,
            "GPU / Wait",
            &format!("{:.1} / {:.1} ms", gpu_busy, s.c[3] / 1e3),
            COL_TEXT,
        );
        self.kv(
            c2,
            r(4),
            col_w,
            "Prep / Tex",
            &format!("{:.1} / {:.1} ms", s.c[4] / 1e3, s.c[6] / 1e3),
            COL_TEXT,
        );
        self.kv(
            c2,
            r(5),
            col_w,
            "Transfers",
            &format!("{:.1} MB/f up", mb(s.c[8] as u64 + s.c[7] as u64)),
            COL_TEXT,
        );
        self.kv(
            c2,
            r(6),
            col_w,
            "xmem maps",
            &format!("{} direct / {} refused", s.um_inplace, s.um_refused),
            if s.um_refused == 0 {
                COL_GREEN
            } else {
                COL_AMBER
            },
        );

        let vram_pct = if s.vram_budget > 0 {
            s.vram_used as f64 * 100.0 / s.vram_budget as f64
        } else {
            0.0
        };
        self.section(c2, r(8), col_w, "GPU Memory");
        self.kv(
            c2,
            r(9),
            col_w,
            "VRAM",
            &format!(
                "{:.2}/{:.2} GB ({:.0}%)",
                gb(s.vram_used),
                gb(s.vram_budget),
                vram_pct
            ),
            pct_col(vram_pct, 82.0, 91.0),
        );
        self.kv(
            c2,
            r(10),
            col_w,
            "Shared GPU",
            &format!("{:.2} GB", gb(s.shared_used)),
            COL_TEXT,
        );
        self.kv(
            c2,
            r(11),
            col_w,
            "RT / Tex",
            &format!("{:.2} / {:.2} GB", gb(s.vram_rt), gb(s.vram_tex)),
            COL_TEXT,
        );
        self.kv(
            c2,
            r(12),
            col_w,
            "Buf / BVH",
            &format!("{:.2} / {:.2} GB", gb(s.vram_buf), gb(s.vram_bvh)),
            COL_TEXT,
        );
        self.kv(
            c2,
            r(13),
            col_w,
            "Tex queue",
            &format!("{} due / {} wait", s.tex_q_due, s.tex_q_wait),
            if s.tex_q_due > 400 {
                COL_AMBER
            } else {
                COL_GREEN
            },
        );

        // ── Column 3: Translation & System Memory ──
        self.section(c3, r(0), col_w, "Translation");
        self.kv(
            c3,
            r(1),
            col_w,
            "Tex alive",
            &format!("{} handles", s.tex_alive_n),
            COL_TEXT,
        );
        self.kv(
            c3,
            r(2),
            col_w,
            "Tex staging",
            &format!("{:.0} MB", mb(s.tex_staging)),
            COL_TEXT,
        );
        self.kv(
            c3,
            r(3),
            col_w,
            "Host lists",
            &format!("{} alive", s.host_lists_alive),
            COL_TEXT,
        );
        self.kv(
            c3,
            r(4),
            col_w,
            "HUD cost",
            &format!("{:.0} us/f", s.overlay_us),
            COL_DIM,
        );

        self.section(c3, r(6), col_w, "Process & System");
        self.kv(
            c3,
            r(7),
            col_w,
            "Private",
            &format!("{:.2} GB", gb(s.private_bytes)),
            COL_TEXT,
        );
        self.kv(
            c3,
            r(8),
            col_w,
            "Working set",
            &format!("{:.2} GB", gb(s.working_bytes)),
            COL_TEXT,
        );

        let sys_used = s.sys_total.saturating_sub(s.sys_avail);
        let sys_pct = if s.sys_total > 0 {
            sys_used as f64 * 100.0 / s.sys_total as f64
        } else {
            0.0
        };
        let (pressure, pcol) = if s.mem_load_pct >= 92 || gb(s.sys_avail) < 2.0 {
            ("Critical", COL_RED)
        } else if s.mem_load_pct >= 82 || gb(s.sys_avail) < 4.5 {
            ("Elevated", COL_AMBER)
        } else {
            ("Normal", COL_GREEN)
        };
        self.kv(
            c3,
            r(9),
            col_w,
            "System RAM",
            &format!("{:.1}/{:.1} GB", gb(sys_used), gb(s.sys_total)),
            pct_col(sys_pct, 80.0, 90.0),
        );
        self.kv(
            c3,
            r(10),
            col_w,
            "Available",
            &format!("{:.2} GB ({pressure})", gb(s.sys_avail)),
            pcol,
        );
        self.kv(
            c3,
            r(11),
            col_w,
            "Commit left",
            &format!("{:.1} GB", gb(s.commit_left)),
            COL_DIM,
        );
    }

    fn copy_to_upload(&self, dst: *mut u8, pitch: usize) {
        let row_bytes = (self.w as usize) * 4;
        // SAFETY: `self.bits` is a top-down `w * h * 4` BGRA DIB and `dst` is `pitch * h`.
        unsafe {
            for y in 0..self.h as usize {
                std::ptr::copy_nonoverlapping(
                    self.bits.add(y * row_bytes),
                    dst.add(y * pitch),
                    row_bytes,
                );
            }
        }
    }
}

fn compile_shader(entry: PCSTR, target: PCSTR) -> windows::core::Result<ID3DBlob> {
    let mut code: Option<ID3DBlob> = None;
    // SAFETY: static HLSL source and entry names.
    unsafe {
        D3DCompile(
            SHADER_SRC.as_ptr().cast(),
            SHADER_SRC.len(),
            s!("victory-hud"),
            None,
            None,
            entry,
            target,
            0,
            0,
            &mut code,
            None,
        )?;
    }
    code.ok_or_else(windows::core::Error::empty)
}

struct GpuHud {
    format: DXGI_FORMAT,
    mode: u8,
    thirds: i32,
    w: u32,
    h: u32,
    pitch: u32,
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    srv_heap: ID3D12DescriptorHeap,
    texture: ID3D12Resource,
    uploads: Vec<(ID3D12Resource, *mut u8)>,
    gdi: GdiSurface,
    turn: usize,
    fresh: bool,
    initialized: bool,
}

// SAFETY: free-threaded D3D12 resources + GdiSurface accessed only under presenter lock.
unsafe impl Send for GpuHud {}

impl GpuHud {
    fn new(host: &Host, format: DXGI_FORMAT, mode: u8, thirds: i32) -> Option<Self> {
        let (wide, tall) = if mode == MODE_COMPACT {
            COMPACT_SIZE
        } else {
            FULL_SIZE
        };
        let gdi = GdiSurface::new(wide, tall, thirds)?;
        let (w, h) = (gdi.w, gdi.h);
        let vs = compile_shader(s!("vs"), s!("vs_5_1")).ok()?;
        let ps = compile_shader(s!("ps"), s!("ps_5_1")).ok()?;
        let pitch = (w * 4).next_multiple_of(256);
        let upload_bytes = u64::from(pitch) * u64::from(h);
        let uploads = (0..UPLOADS)
            .map(|_| host.upload_buffer(upload_bytes))
            .collect::<Option<Vec<_>>>()?;
        // SAFETY: plain D3D12 pipeline, texture, and SRV heap creation.
        unsafe {
            let device = &host.device;
            let bytes = |b: &ID3DBlob| {
                std::slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize())
            };
            let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes(&vs)).ok()?;
            let code = |b: &ID3DBlob| D3D12_SHADER_BYTECODE {
                pShaderBytecode: b.GetBufferPointer(),
                BytecodeLength: b.GetBufferSize(),
            };
            let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                VS: code(&vs),
                PS: code(&ps),
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                ..Default::default()
            };
            desc.RTVFormats[0] = format;
            desc.BlendState.RenderTarget[0] = D3D12_RENDER_TARGET_BLEND_DESC {
                BlendEnable: true.into(),
                LogicOpEnable: false.into(),
                SrcBlend: D3D12_BLEND_SRC_ALPHA,
                DestBlend: D3D12_BLEND_INV_SRC_ALPHA,
                BlendOp: D3D12_BLEND_OP_ADD,
                SrcBlendAlpha: D3D12_BLEND_ONE,
                DestBlendAlpha: D3D12_BLEND_INV_SRC_ALPHA,
                BlendOpAlpha: D3D12_BLEND_OP_ADD,
                LogicOp: D3D12_LOGIC_OP_NOOP,
                RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
            };
            let pso = device.CreateGraphicsPipelineState(&desc).ok()?;

            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let tex_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: u64::from(w),
                Height: h,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_B8G8R8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                ..Default::default()
            };
            let mut texture: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &tex_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut texture,
                )
                .ok()?;
            let texture = texture?;

            let srv_heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 1,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .ok()?;
            device.CreateShaderResourceView(
                &texture,
                None,
                srv_heap.GetCPUDescriptorHandleForHeapStart(),
            );

            Some(Self {
                format,
                mode,
                thirds,
                w,
                h,
                pitch,
                root,
                pso,
                srv_heap,
                texture,
                uploads,
                gdi,
                turn: 0,
                fresh: false,
                initialized: false,
            })
        }
    }

    fn update(&mut self, snapshot: &Snapshot) {
        self.gdi.paint(snapshot, self.mode);
        self.turn = (self.turn + 1) % UPLOADS;
        self.gdi
            .copy_to_upload(self.uploads[self.turn].1, self.pitch as usize);
        self.fresh = true;
    }
}

pub(super) struct Panel {
    since: Instant,
    frames: u32,
    last: Instant,
    worst: f64,
    cost: Duration,
    before: Counters,
    cpu: CpuClock,
    frame_times_ms: VecDeque<f32>,
    hitches: VecDeque<Instant>,
    last_hitch: Option<(f64, Instant)>,
    adapter: Option<String>,
    output_size: [u32; 2],
    snapshot: Option<Snapshot>,
    changed: bool,
    gpu: Option<GpuHud>,
    failed: bool,
}

impl Panel {
    pub(super) fn new() -> Panel {
        let now = Instant::now();
        Panel {
            since: now,
            frames: 0,
            last: now,
            worst: 0.0,
            cost: Duration::ZERO,
            before: Counters::default(),
            cpu: CpuClock::default(),
            frame_times_ms: VecDeque::with_capacity(WINDOW_SAMPLES + 8),
            hitches: VecDeque::new(),
            last_hitch: None,
            adapter: None,
            output_size: [2560, 1440],
            snapshot: None,
            changed: false,
            gpu: None,
            failed: false,
        }
    }

    pub(super) fn frame(&mut self, line: bool) {
        poll_hotkeys();
        let mode = mode_cell().load(Ordering::Relaxed);
        if mode == MODE_HIDDEN {
            self.frames = 0;
            return;
        }
        let now = Instant::now();
        if self.frames == 0 && now.saturating_duration_since(self.last) > 2 * EVERY {
            self.since = now;
            self.last = now;
            self.worst = 0.0;
            self.before = Counters::now();
            self.cpu.sample(now);
            self.frames = 0;
        }
        let dt_ms = now.saturating_duration_since(self.last).as_secs_f64() * 1e3;
        self.last = now;
        if self.frames > 0 && dt_ms > 0.05 && dt_ms < 5000.0 {
            self.worst = self.worst.max(dt_ms);
            if self.frame_times_ms.len() >= WINDOW_SAMPLES {
                self.frame_times_ms.pop_front();
            }
            self.frame_times_ms.push_back(dt_ms as f32);
            if dt_ms >= HITCH_MS {
                self.hitches.push_back(now);
                self.last_hitch = Some((dt_ms, now));
            }
        }
        while self
            .hitches
            .front()
            .is_some_and(|t| now.saturating_duration_since(*t) > Duration::from_secs(10))
        {
            self.hitches.pop_front();
        }
        self.frames += 1;

        let elapsed = now.saturating_duration_since(self.since);
        if elapsed < EVERY && !(line && elapsed * 2 >= EVERY) {
            return;
        }
        let Some(host) = super::host() else { return };
        let frames = f64::from(self.frames.max(1));
        let secs = elapsed.as_secs_f64().max(1e-4);
        let ms = secs * 1e3 / frames;
        let fps = 1e3 / ms.max(0.001);

        let counters = Counters::now();
        let c = counters.since(self.before, frames);
        self.before = counters;

        self.cpu.sample(now);

        let low_1pct_fps = if !self.frame_times_ms.is_empty() {
            let mut sorted: Vec<f32> = self.frame_times_ms.iter().copied().collect();
            sorted.sort_by(|a, b| a.total_cmp(b));
            let idx = ((sorted.len() as f64 * 0.99).floor() as usize).min(sorted.len() - 1);
            1e3 / f64::from(sorted[idx]).max(0.001)
        } else {
            fps
        };

        let (working_bytes, private_bytes) = process_memory();
        // Measurement (local, for comparing builds): one line a second.
        {
            static LAST: std::sync::Mutex<Option<Instant>> = std::sync::Mutex::new(None);
            let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
            if last.is_none_or(|t| now.saturating_duration_since(t) >= Duration::from_secs(1)) {
                *last = Some(now);
                tracing::info!(
                    "um-frame: {:.1} fps, {:.1} ms/frame, private {} MB, working set {} MB",
                    fps,
                    ms,
                    private_bytes >> 20,
                    working_bytes >> 20
                );
            }
        }
        let [vram_budget, vram_used, _, shared_used] = host.video_memory().unwrap_or_default();
        let (sys_total, sys_avail, commit_left, mem_load_pct) = system_ram();
        let tex_alive_n = crate::resource::HOST_TEXTURES[0].load(Ordering::Relaxed);
        let all_tex = crate::resource::HOST_TEXTURES[1].load(Ordering::Relaxed);
        let filled_tex = crate::resource::KINDS[1].load(Ordering::Relaxed);
        let vram_rt = all_tex.saturating_sub(filled_tex);
        let pool_bytes = crate::pool::memory()[0] << 20;
        let vram_tex = filled_tex.max(pool_bytes);
        let [vram_buf, vram_bvh] = crate::shadow::vram_breakdown();
        let tex_q_due = crate::draw::HEAP_TEXTURES_QUEUE[1].load(Ordering::Relaxed);
        let tex_q_wait = crate::draw::HEAP_TEXTURES_QUEUE[2].load(Ordering::Relaxed);
        let tex_staging = crate::texture::live_staging_bytes();
        let host_lists_alive = super::ALIVE[0].load(Ordering::Relaxed);
        let (um_ram, um_vram, um_inplace, um_refused) = crate::um::panel_counts();
        let adapter = self.adapter.get_or_insert_with(|| gpu_name(host)).clone();

        let mode_tag = match std::env::var("VICTORY_FSR_4K")
            .ok()
            .as_deref()
            .map(str::trim)
        {
            Some(p) if !p.is_empty() && p != "0" => format!("xmem FSR4-{p}"),
            _ => {
                if crate::pipeline::builder_runs() {
                    "xmem RT".to_owned()
                } else {
                    "xmem".to_owned()
                }
            }
        };

        let bars_start = self.frame_times_ms.len().saturating_sub(GRAPH_BARS);
        let bars_ms: Vec<f32> = self
            .frame_times_ms
            .iter()
            .skip(bars_start)
            .copied()
            .collect();
        let overlay_us = self.cost.as_secs_f64() * 1e6 / frames;

        self.snapshot = Some(Snapshot {
            fps,
            ms,
            low_1pct_fps,
            worst_ms: self.worst.max(ms),
            hitches_10s: self.hitches.len(),
            last_hitch: self
                .last_hitch
                .map(|(hms, at)| (hms, now.saturating_duration_since(at).as_secs())),
            output_size: self.output_size,
            mode_tag,
            proc_cpu_pct: self.cpu.proc_pct,
            proc_cores: self.cpu.proc_cores,
            sys_cpu_pct: self.cpu.sys_pct,
            c,
            dropped: crate::draw::dropped_now(),
            overlay_us,
            adapter,
            vram_used,
            vram_budget,
            shared_used,
            vram_rt,
            vram_tex,
            vram_buf,
            vram_bvh,
            tex_alive_n,
            tex_q_due,
            tex_q_wait,
            tex_staging,
            host_lists_alive,
            um_ram,
            um_vram,
            um_inplace,
            um_refused,
            private_bytes,
            working_bytes,
            sys_total,
            sys_avail,
            commit_left,
            mem_load_pct,
            bars_ms,
        });
        self.changed = true;
        self.since = now;
        self.frames = 0;
        self.worst = 0.0;
        self.cost = now.elapsed();
    }

    pub(super) fn draw(
        &mut self,
        host: &Host,
        list: &HostList,
        back: &ID3D12Resource,
        (width, height): (u32, u32),
        format: DXGI_FORMAT,
    ) {
        self.output_size = [width, height];
        let mode = mode_cell().load(Ordering::Relaxed);
        if mode == MODE_HIDDEN || self.failed {
            return;
        }
        let Some(snapshot) = &self.snapshot else {
            return;
        };
        let began = Instant::now();
        #[cfg(feature = "diagnostics")]
        let _ours = crate::replay::record::unrecorded();

        let thirds = thirds_for(height);
        if self
            .gpu
            .as_ref()
            .is_none_or(|g| (g.format, g.mode, g.thirds) != (format, mode, thirds))
        {
            std::mem::forget(self.gpu.take());
            self.gpu = GpuHud::new(host, format, mode, thirds);
            self.failed = self.gpu.is_none();
            self.changed = true;
        }
        let Some(gpu) = &mut self.gpu else { return };
        if std::mem::take(&mut self.changed) || !gpu.initialized {
            gpu.update(snapshot);
        }

        let left = scaled(MARGIN_LEFT, thirds);
        let top = scaled(MARGIN_TOP, thirds);
        let draw_w = gpu.w.min(width.saturating_sub(left as u32 * 2).max(1));
        let draw_h = gpu.h.min(height.saturating_sub(top as u32 * 2).max(1));
        let x = left.min(width.saturating_sub(draw_w) as i32);
        let y = top.min(height.saturating_sub(draw_h) as i32);

        let cmd = &list.list;
        // SAFETY: open command list, live backbuffer in COPY_DEST, live HUD resources.
        unsafe {
            if std::mem::take(&mut gpu.fresh) {
                if gpu.initialized {
                    cmd.ResourceBarrier(&[transition(
                        &gpu.texture,
                        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                    )]);
                }
                let src = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&gpu.uploads[gpu.turn].0),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 0,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: DXGI_FORMAT_B8G8R8A8_UNORM,
                                Width: gpu.w,
                                Height: gpu.h,
                                Depth: 1,
                                RowPitch: gpu.pitch,
                            },
                        },
                    },
                };
                let dst = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&gpu.texture),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        SubresourceIndex: 0,
                    },
                };
                cmd.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
                cmd.ResourceBarrier(&[transition(
                    &gpu.texture,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                )]);
                gpu.initialized = true;
            }

            cmd.ResourceBarrier(&[transition(
                back,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
            )]);
            let rtv = host.rtv(Some(back), None);
            cmd.OMSetRenderTargets(1, Some(&rtv), false, None);
            cmd.SetDescriptorHeaps(&[Some(gpu.srv_heap.clone())]);
            cmd.SetGraphicsRootSignature(&gpu.root);
            cmd.SetPipelineState(&gpu.pso);
            let dims = [draw_w as f32, draw_h as f32, thirds as f32 / 3.0];
            cmd.SetGraphicsRoot32BitConstants(0, 3, dims.as_ptr().cast(), 0);
            cmd.SetGraphicsRootDescriptorTable(
                1,
                gpu.srv_heap.GetGPUDescriptorHandleForHeapStart(),
            );
            cmd.RSSetViewports(&[D3D12_VIEWPORT {
                TopLeftX: x as f32,
                TopLeftY: y as f32,
                Width: draw_w as f32,
                Height: draw_h as f32,
                MinDepth: 0.0,
                MaxDepth: 1.0,
            }]);
            cmd.RSSetScissorRects(&[RECT {
                left: x,
                top: y,
                right: x + draw_w as i32,
                bottom: y + draw_h as i32,
            }]);
            cmd.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            cmd.DrawInstanced(3, 1, 0, 0);
            cmd.ResourceBarrier(&[transition(
                back,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
        }
        self.cost += began.elapsed();
    }
}
