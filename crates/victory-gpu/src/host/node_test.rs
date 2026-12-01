//! Whether the card runs the console's ray-tracing node test itself: the
//! translator's probe program (`victory_shader::emit::node_probe`) run once
//! over its own node. Asked once, when the device is made, and only of a
//! driver that says it has the instruction (`crate::um::card_tests_nodes`):
//! a shader compiler that does not know the probe's operation refuses the
//! pipeline, and the node test stays inline code.
//!
//! The probe runs in a process of its own (`victory node-probe`, [`apart`]):
//! a buffer made on the title's device as it is created, before unified
//! memory lays out title memory on the card, left an RX 6700 XT's (RDNA 2)
//! scene black and untextured for the whole run. Its own process has its own
//! device, gone when it ends.

use victory_shader::emit::{
    NODE_PROBE_ADDRESS, NODE_PROBE_BYTES, NODE_PROBE_FOUND, NODE_PROBE_RESULT, ROOT_CBV_SPACE,
    node_probe, node_probe_node,
};
use windows::Win32::Foundation::CloseHandle;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::Interface;

/// For so long the probe's one dispatch is waited for.
const WAIT_MS: u32 = 10_000;

/// For so long the probe's process is waited for.
const APART_WAIT: std::time::Duration = std::time::Duration::from_secs(30);

/// [`runs`] in a process of its own (`victory node-probe`, [`standalone`]).
pub(super) fn apart() -> bool {
    let Ok(exe) = std::env::current_exe() else {
        return false;
    };
    let mut child = match std::process::Command::new(exe)
        .arg("node-probe")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .spawn()
    {
        Ok(child) => child,
        Err(error) => {
            tracing::info!(%error, "the ray-tracing node test's probe process does not start");
            return false;
        }
    };
    let started = std::time::Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return status.success(),
            Ok(None) if started.elapsed() < APART_WAIT => {
                std::thread::sleep(std::time::Duration::from_millis(20))
            }
            _ => {
                let _ = child.kill();
                tracing::warn!(
                    "the ray-tracing node test's probe process does not end; the node test stays inline code"
                );
                return false;
            }
        }
    }
}

/// `victory node-probe`: [`runs`] on a device of this process's own; the
/// exit code is 0 when the card gives the console's answer.
pub fn standalone() -> i32 {
    match victory_shader::emit::host::create_preferred_device() {
        Ok(device) if runs(&device) => 0,
        Ok(_) => 1,
        Err(error) => {
            tracing::info!(%error, "node probe: no host device");
            2
        }
    }
}

pub(super) fn runs(device: &ID3D12Device) -> bool {
    match run(device) {
        Ok(found) if found == NODE_PROBE_FOUND => true,
        Ok(found) => {
            tracing::warn!(
                ?found,
                wanted = ?NODE_PROBE_FOUND,
                "the card's ray-tracing node test returns something else than the console's"
            );
            false
        }
        Err(error) => {
            tracing::info!(%error, "the card's ray-tracing node test does not run");
            false
        }
    }
}

fn run(device: &ID3D12Device) -> windows::core::Result<[u32; 4]> {
    let source = format!(
        "#define RS \"UAV(u0, space={ROOT_CBV_SPACE})\"\n[RootSignature(RS)]\n[numthreads(1, 1, 1)]\nvoid main() {{}}\n"
    );
    let signature = super::compile(
        &source,
        windows::core::s!("main"),
        windows::core::s!("cs_5_1"),
    )?;
    let code = node_probe();
    // SAFETY: plain object creation; the code lives through the calls. The
    // buffer is mapped for its life and read after its one list has run.
    unsafe {
        let root: ID3D12RootSignature = device.CreateRootSignature(0, &signature)?;
        let pso: ID3D12PipelineState =
            device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: code.as_ptr().cast(),
                    BytecodeLength: code.len(),
                },
                ..Default::default()
            })?;
        let mut buffer: Option<ID3D12Resource> = None;
        device.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                ..Default::default()
            },
            D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: u64::from(NODE_PROBE_BYTES),
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            },
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut buffer,
        )?;
        let buffer = buffer.ok_or_else(windows::core::Error::empty)?;
        let mut data = std::ptr::null_mut();
        buffer.Map(0, None, Some(&mut data))?;
        let words = data.cast::<u32>();
        std::ptr::write_bytes(words, 0, NODE_PROBE_BYTES as usize / 4);
        let node = node_probe_node();
        std::ptr::copy_nonoverlapping(node.as_ptr(), words, node.len());
        let at = buffer.GetGPUVirtualAddress();
        let address = words.add(NODE_PROBE_ADDRESS as usize / 4);
        address.write_volatile((at >> 8) as u32);
        address.add(1).write_volatile((at >> 40) as u32 & 0xff);
        let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
            ..Default::default()
        })?;
        let allocator: ID3D12CommandAllocator =
            device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE)?;
        let list: ID3D12GraphicsCommandList =
            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &allocator, &pso)?;
        list.SetComputeRootSignature(&root);
        list.SetComputeRootUnorderedAccessView(0, at);
        list.Dispatch(1, 1, 1);
        list.Close()?;
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let event = CreateEventW(None, false, false, None)?;
        queue.ExecuteCommandLists(&[Some(list.cast::<ID3D12CommandList>()?)]);
        let done = queue
            .Signal(&fence, 1)
            .and_then(|()| fence.SetEventOnCompletion(1, event));
        if done.is_ok() {
            WaitForSingleObject(event, WAIT_MS);
        }
        let _ = CloseHandle(event);
        done?;
        if fence.GetCompletedValue() < 1 {
            // What was sent may still write the buffer: it is left alive.
            std::mem::forget((buffer, list, allocator, pso, root, queue, fence));
            return Err(windows::core::Error::empty());
        }
        let result = words.add(NODE_PROBE_RESULT as usize / 4);
        Ok(std::array::from_fn(|k| result.add(k).read_volatile()))
    }
}
