//! A compute program that asks the card for the console's ray-tracing node
//! test once ([`super::shader::OP_BVH64_INTERSECT_RAY`]), over a node the
//! host puts before it: the host runs it to learn whether its card and its
//! shader compiler have the instruction, before it tells the translator so
//! ([`super::set_host_bvh`]).
//!
//! One raw buffer, the root unordered access view `u0` in
//! [`super::ROOT_CBV_SPACE`]: [`node_probe_node`] at its first byte, the
//! card's address of that byte in 256-byte units at [`NODE_PROBE_ADDRESS`]
//! (two dwords), and the four result dwords at [`NODE_PROBE_RESULT`], which
//! are [`NODE_PROBE_FOUND`] when the instruction ran.

use super::bitcode::{Attr, Bin, Cast, Term};
use super::shader::{OP_BVH64_INTERSECT_RAY, Shader};
use crate::bvh;

/// Bytes of the buffer.
pub const NODE_PROBE_BYTES: u32 = 256;
/// See the module.
pub const NODE_PROBE_ADDRESS: u32 = 128;
/// See the module.
pub const NODE_PROBE_RESULT: u32 = 144;

const CHILDREN: [u32; 4] = [0x105, 0x20c, 0x304, 0x400];
/// The centres of the node's four boxes, each one unit to every side.
const CENTRES: [[f32; 3]; 4] = [
    [30.0, 0.0, 0.0],
    [10.0, 0.0, 0.0],
    [10.0, 5.0, 0.0],
    [20.0, 0.0, 0.0],
];
const DIRECTION: [f32; 3] = [1.0, 0.01, -0.005];
const EXTENT: f32 = 1000.0;

/// What the instruction returns for the probe's ray: the boxes it enters
/// nearest first, then the one it passes.
pub const NODE_PROBE_FOUND: [u32; 4] = [CHILDREN[1], CHILDREN[3], CHILDREN[0], bvh::NONE];

/// A box node of 32-bit floats (128 bytes).
pub fn node_probe_node() -> [u32; 32] {
    let mut words = [0u32; 32];
    words[..4].copy_from_slice(&CHILDREN);
    for (n, centre) in CENTRES.iter().enumerate() {
        for a in 0..3 {
            words[4 + 6 * n + a] = (centre[a] - 1.0).to_bits();
            words[7 + 6 * n + a] = (centre[a] + 1.0).to_bits();
        }
    }
    words
}

/// The program, a DXIL container.
pub fn node_probe() -> Vec<u8> {
    let mut s = Shader::new(false);
    s.threads = Some([1, 1, 1]);
    let b = s.entry;
    let buffer = s.root_uav_handle(0);
    let (i32t, res, found) = (s.t.i32, s.t.res_ret, s.t.cbuf_ret);
    let (undef, align) = (s.m.undef(i32t), s.m.i32(4));
    let (at, two) = (s.m.i32(NODE_PROBE_ADDRESS), s.m.i8(3));
    let address = s.op(
        b,
        "rawBufferLoad.f32",
        Attr::ReadOnly,
        res,
        139,
        &[buffer, at, undef, two, align],
    );
    let address: [_; 2] = std::array::from_fn(|k| {
        let f = s.m.extract(b, address, k as u32);
        s.m.cast(b, Cast::Bitcast, f, i32t)
    });
    let sort = s.m.i32(bvh::BOX_SORT);
    let word1 = s.m.bin(b, Bin::Or, address[1], sort);
    let mut args = vec![
        address[0],
        word1,
        s.m.i32(1),
        s.m.i32(bvh::DESCRIPTOR_TYPE << 28 | bvh::RETURN_BARYCENTRICS),
        s.m.i32(5),
        s.m.i32(0),
        s.m.f32(EXTENT.to_bits()),
    ];
    let origin = [0f32; 3];
    let inverse = DIRECTION.map(|d| 1.0 / d);
    for f in origin.iter().chain(&DIRECTION).chain(&inverse) {
        args.push(s.m.f32(f.to_bits()));
    }
    let result = s.op(
        b,
        "bvh64IntersectRay",
        Attr::ReadOnly,
        found,
        OP_BVH64_INTERSECT_RAY,
        &args,
    );
    let mut store = vec![buffer, s.m.i32(NODE_PROBE_RESULT), undef];
    store.extend((0..4).map(|k| s.m.extract(b, result, k)));
    store.extend([s.m.i8(15), align]);
    let void = s.t.void;
    s.op(b, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &store);
    s.m.terminate(b, Term::Ret);
    s.finish()
}
