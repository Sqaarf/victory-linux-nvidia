//! A DXIL module and its LLVM 3.7 bitcode, written with unabbreviated
//! records only (the format DXIL fixes; codes from LLVM's `LLVMBitCodes.h`).
//!
//! Values are symbolic while the module is built ([`V`]) and numbered when
//! it is written: functions, then constants (all at module level), then the
//! instructions of `main` in block order.

use std::collections::HashMap;

pub mod census;
pub(crate) mod opt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct Ty(u32);

/// What the lowering made an instruction for, where it says so (counted by
/// [`census`], nothing else reads it).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Tag {
    /// The select that keeps a register's old value in lanes a guard masks.
    Guard,
    /// An index clamp the translation adds (the console has none).
    Clamp,
    /// The iteration counter and limit test the translation adds to a loop.
    Counter,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum TypeDef {
    Void,
    Int(u32),
    Float,
    Double,
    /// Pointee and address space.
    Ptr(Ty, u32),
    Struct(Option<String>, Vec<Ty>),
    Array(u32, Ty),
    Func(Ty, Vec<Ty>),
}

/// A value: a global variable, a function, a module constant, or an
/// instruction result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum V {
    Global(u32),
    Func(u32),
    Const(u32),
    Inst(u32),
}

/// A global variable declaration (thread-group shared memory).
struct Global {
    name: String,
    ty: Ty,
    /// Its pointer type.
    ptr: Ty,
    space: u32,
    /// An internal constant with this initialiser (a constant table).
    init: Option<u32>,
    written: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Const {
    Int(i64),
    Float(u32),
    Undef,
    Aggregate(Vec<u32>),
}

/// LLVM binary opcodes (the same codes serve the float forms).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Bin {
    Add = 0,
    Sub = 1,
    Mul = 2,
    UDiv = 3,
    SDiv = 4,
    URem = 5,
    Shl = 7,
    LShr = 8,
    AShr = 9,
    And = 10,
    Or = 11,
    Xor = 12,
}

/// `atomicrmw` operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Rmw {
    Xchg = 0,
    Add = 1,
    Sub = 2,
    And = 3,
    Or = 5,
    Xor = 6,
    Max = 7,
    Min = 8,
    UMax = 9,
    UMin = 10,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Cast {
    Trunc = 0,
    ZExt = 1,
    SExt = 2,
    FpToUi = 3,
    FpToSi = 4,
    UiToFp = 5,
    SiToFp = 6,
    Bitcast = 11,
}

/// Compare predicates: floats 0-15, integers 32-41.
pub(crate) mod pred {
    pub(crate) const FALSE: u8 = 0;
    pub(crate) const OEQ: u8 = 1;
    pub(crate) const OGT: u8 = 2;
    pub(crate) const OGE: u8 = 3;
    pub(crate) const OLT: u8 = 4;
    pub(crate) const OLE: u8 = 5;
    // Not emitted: the AMD D3D12 driver treats it as UNE, so `v_cmp_lg`
    // lowers as OLT | OGT instead.
    #[allow(dead_code)]
    pub(crate) const ONE: u8 = 6;
    pub(crate) const ORD: u8 = 7;
    pub(crate) const UNO: u8 = 8;
    pub(crate) const UEQ: u8 = 9;
    pub(crate) const UGT: u8 = 10;
    pub(crate) const UGE: u8 = 11;
    pub(crate) const ULT: u8 = 12;
    pub(crate) const ULE: u8 = 13;
    pub(crate) const UNE: u8 = 14;
    pub(crate) const TRUE: u8 = 15;
    pub(crate) const EQ: u8 = 32;
    pub(crate) const NE: u8 = 33;
    pub(crate) const IUGT: u8 = 34;
    pub(crate) const IUGE: u8 = 35;
    pub(crate) const IULT: u8 = 36;
    pub(crate) const IULE: u8 = 37;
    pub(crate) const SGT: u8 = 38;
    pub(crate) const SGE: u8 = 39;
    pub(crate) const SLT: u8 = 40;
    pub(crate) const SLE: u8 = 41;
}

#[derive(Debug, Clone)]
enum Op {
    Bin(Bin, V, V),
    Cast(Cast, V),
    Cmp(u8, V, V),
    Select(V, V, V),
    Extract(V, u32),
    Call(u32, Vec<V>),
    /// Filled in later: (value, block).
    Phi(Vec<(V, usize)>),
    /// `getelementptr` over the pointee type, from a pointer.
    Gep(Ty, V, Vec<V>),
    Load(V),
    /// Pointer, value.
    Store(V, V),
    AtomicRmw(Rmw, V, V),
    /// Pointer, expected, new; returns `{i32, i1}`.
    CmpXchg(V, V, V),
}

#[derive(Debug, Clone)]
struct Inst {
    ty: Ty,
    op: Op,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum Term {
    Br(usize),
    CondBr(V, usize, usize),
    Ret,
}

#[derive(Debug, Clone, Default)]
struct Block {
    phis: Vec<u32>,
    body: Vec<u32>,
    term: Option<Term>,
}

/// Function attributes of a `dx.op` declaration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Attr {
    ReadNone = 1,
    NoUnwind = 2,
    ReadOnly = 3,
    /// Barriers.
    NoDuplicate = 4,
}

struct Func {
    name: String,
    ty: Ty,
    attr: Option<Attr>,
    body: bool,
}

/// A metadata node operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Md(u32);

enum MdDef {
    Str(String),
    Value(Ty, V),
    Node(Vec<Option<Md>>),
}

#[derive(Default)]
pub(crate) struct Module {
    types: Vec<TypeDef>,
    type_ids: HashMap<TypeDef, u32>,
    consts: Vec<(Ty, Const)>,
    const_ids: HashMap<(Ty, Const), u32>,
    globals: Vec<Global>,
    funcs: Vec<Func>,
    func_ids: HashMap<String, u32>,
    insts: Vec<Inst>,
    blocks: Vec<Block>,
    shortcuts: Vec<(usize, usize, usize, V)>,
    mds: Vec<MdDef>,
    named: Vec<(String, Vec<Md>)>,
    /// See [`Tag`]: by instruction.
    tags: HashMap<u32, Tag>,
}

impl Module {
    fn ty(&mut self, def: TypeDef) -> Ty {
        if let Some(&t) = self.type_ids.get(&def) {
            return Ty(t);
        }
        let t = self.types.len() as u32;
        self.types.push(def.clone());
        self.type_ids.insert(def, t);
        Ty(t)
    }

    pub fn void(&mut self) -> Ty {
        self.ty(TypeDef::Void)
    }
    pub(crate) fn int(&mut self, bits: u32) -> Ty {
        self.ty(TypeDef::Int(bits))
    }
    pub fn float(&mut self) -> Ty {
        self.ty(TypeDef::Float)
    }
    pub fn double(&mut self) -> Ty {
        self.ty(TypeDef::Double)
    }
    pub fn ptr(&mut self, to: Ty) -> Ty {
        self.ty(TypeDef::Ptr(to, 0))
    }
    pub(crate) fn ptr_in(&mut self, to: Ty, space: u32) -> Ty {
        self.ty(TypeDef::Ptr(to, space))
    }
    pub fn array(&mut self, n: u32, of: Ty) -> Ty {
        self.ty(TypeDef::Array(n, of))
    }
    pub(crate) fn named_struct(&mut self, name: &str, fields: Vec<Ty>) -> Ty {
        self.ty(TypeDef::Struct(Some(name.into()), fields))
    }
    pub(crate) fn func_ty(&mut self, ret: Ty, params: Vec<Ty>) -> Ty {
        self.ty(TypeDef::Func(ret, params))
    }

    fn is_void(&self, t: Ty) -> bool {
        self.types[t.0 as usize] == TypeDef::Void
    }

    fn constant(&mut self, ty: Ty, c: Const) -> V {
        if let Some(&i) = self.const_ids.get(&(ty, c.clone())) {
            return V::Const(i);
        }
        let i = self.consts.len() as u32;
        self.consts.push((ty, c.clone()));
        self.const_ids.insert((ty, c), i);
        V::Const(i)
    }

    pub(crate) fn int_const(&mut self, ty: Ty, v: i64) -> V {
        self.constant(ty, Const::Int(v))
    }
    pub fn i32(&mut self, v: u32) -> V {
        let t = self.int(32);
        self.int_const(t, i64::from(v as i32))
    }
    pub fn i8(&mut self, v: u8) -> V {
        let t = self.int(8);
        self.int_const(t, i64::from(v as i8))
    }
    pub fn bool(&mut self, v: bool) -> V {
        let t = self.int(1);
        self.int_const(t, -i64::from(v))
    }
    pub fn f32(&mut self, bits: u32) -> V {
        let t = self.float();
        self.constant(t, Const::Float(bits))
    }
    pub(crate) fn undef(&mut self, ty: Ty) -> V {
        self.constant(ty, Const::Undef)
    }
    /// A constant struct or array of constants.
    pub(crate) fn aggregate(&mut self, ty: Ty, fields: &[V]) -> V {
        let ids = fields
            .iter()
            .map(|f| match f {
                V::Const(i) => *i,
                _ => panic!("aggregate of a non-constant"),
            })
            .collect();
        self.constant(ty, Const::Aggregate(ids))
    }

    /// The value of an integer constant; `None` for anything else.
    pub(crate) fn int_value(&self, v: V) -> Option<i64> {
        match v {
            V::Const(i) => match self.consts[i as usize].1 {
                Const::Int(x) => Some(x),
                _ => None,
            },
            _ => None,
        }
    }

    /// Gives constant `old` the content of `new` (both stay valid).
    pub(crate) fn replace_const(&mut self, old: V, new: V) {
        if let (V::Const(o), V::Const(n)) = (old, new) {
            self.consts[o as usize] = self.consts[n as usize].clone();
        }
    }

    /// A function declaration (or `main` with `body`), found by name.
    pub fn function(&mut self, name: &str, ty: Ty, attr: Option<Attr>, body: bool) -> V {
        if let Some(&i) = self.func_ids.get(name) {
            return V::Func(i);
        }
        let i = self.funcs.len() as u32;
        self.funcs.push(Func {
            name: name.into(),
            ty,
            attr,
            body,
        });
        self.func_ids.insert(name.into(), i);
        V::Func(i)
    }

    /// An external global of type `ty` in address space `space` (DXIL
    /// declares thread-group shared memory this way).
    pub fn global(&mut self, name: &str, ty: Ty, space: u32) -> V {
        let ptr = self.ptr_in(ty, space);
        self.globals.push(Global {
            name: name.into(),
            ty,
            ptr,
            space,
            init: None,
            written: false,
        });
        V::Global(self.globals.len() as u32 - 1)
    }

    pub(crate) fn variable(&mut self, name: &str, init: V) -> V {
        let g = self.constant_global(name, init);
        if let V::Global(n) = g {
            self.globals[n as usize].written = true;
        }
        g
    }

    /// An internal constant global initialised with the constant `init`.
    pub(crate) fn constant_global(&mut self, name: &str, init: V) -> V {
        let V::Const(i) = init else {
            panic!("a global initialised with a non-constant")
        };
        let ty = self.consts[i as usize].0;
        let g = self.global(name, ty, 0);
        if let V::Global(n) = g {
            self.globals[n as usize].init = Some(i);
        }
        g
    }

    /// Notes what instruction `v` is for (see [`Tag`]); only when modules
    /// are counted.
    pub fn tag(&mut self, v: V, tag: Tag) {
        if let V::Inst(i) = v
            && census::enabled()
        {
            self.tags.insert(i, tag);
        }
    }

    pub fn new_block(&mut self) -> usize {
        self.blocks.push(Block::default());
        self.blocks.len() - 1
    }

    pub(crate) fn finish_shortcuts(&mut self) {
        for (head, start, end, cond) in std::mem::take(&mut self.shortcuts).into_iter().rev() {
            let (slow, join) = (self.new_block(), self.new_block());
            let old = self.blocks[head].term;
            for &succ in successors(old).iter() {
                for &id in &self.blocks[succ].phis {
                    if let Op::Phi(incoming) = &mut self.insts[id as usize].op {
                        for (_, pred) in incoming.iter_mut() {
                            if *pred == head {
                                *pred = join;
                            }
                        }
                    }
                }
            }
            let mut rest = self.blocks[head].body.split_off(end);
            self.blocks[join].body = rest.split_off(4);
            for &id in &rest {
                let Op::Select(_, fast, cold) = self.insts[id as usize].op else {
                    unreachable!()
                };
                self.insts[id as usize].op = Op::Phi(vec![(fast, head), (cold, slow)]);
            }
            self.blocks[join].phis = rest;
            self.blocks[join].term = old;
            self.blocks[slow].body = self.blocks[head].body.split_off(start);
            self.blocks[slow].term = Some(Term::Br(join));
            self.blocks[head].term = Some(Term::CondBr(cond, join, slow));
        }
    }

    pub(crate) fn type_of(&self, v: V) -> Ty {
        match v {
            V::Global(i) => self.globals[i as usize].ptr,
            V::Const(i) => self.consts[i as usize].0,
            V::Inst(i) => self.insts[i as usize].ty,
            V::Func(i) => {
                let t = self.funcs[i as usize].ty;
                *self
                    .type_ids
                    .get(&TypeDef::Ptr(t, 0))
                    .map(|t| Ty(*t))
                    .as_ref()
                    .expect("function pointer type")
            }
        }
    }

    fn push(&mut self, block: usize, ty: Ty, op: Op) -> V {
        let i = self.insts.len() as u32;
        self.insts.push(Inst { ty, op });
        // Terminators are kept apart, so a block can still grow at its end.
        self.blocks[block].body.push(i);
        V::Inst(i)
    }

    pub fn bin(&mut self, block: usize, op: Bin, a: V, b: V) -> V {
        let ty = self.type_of(a);
        self.push(block, ty, Op::Bin(op, a, b))
    }
    pub fn cast(&mut self, block: usize, op: Cast, v: V, to: Ty) -> V {
        self.push(block, to, Op::Cast(op, v))
    }
    pub fn cmp(&mut self, block: usize, pred: u8, a: V, b: V) -> V {
        let t = self.int(1);
        self.push(block, t, Op::Cmp(pred, a, b))
    }
    pub fn select(&mut self, block: usize, c: V, t: V, f: V) -> V {
        let ty = self.type_of(t);
        self.push(block, ty, Op::Select(c, t, f))
    }
    pub(crate) fn extract(&mut self, block: usize, agg: V, index: u32) -> V {
        let ty = match &self.types[self.type_of(agg).0 as usize] {
            TypeDef::Struct(_, f) => f[index as usize],
            TypeDef::Array(_, t) => *t,
            t => panic!("extractvalue from {t:?}"),
        };
        self.push(block, ty, Op::Extract(agg, index))
    }
    pub fn call(&mut self, block: usize, f: V, args: Vec<V>) -> V {
        let V::Func(i) = f else {
            panic!("call of a non-function")
        };
        let TypeDef::Func(ret, _) = self.types[self.funcs[i as usize].ty.0 as usize] else {
            unreachable!()
        };
        self.push(block, ret, Op::Call(i, args))
    }
    /// A phi at the top of `block`; incoming values come with [`Module::set_phi`].
    pub(crate) fn phi(&mut self, block: usize, ty: Ty) -> V {
        let i = self.insts.len() as u32;
        self.insts.push(Inst {
            ty,
            op: Op::Phi(Vec::new()),
        });
        self.blocks[block].phis.push(i);
        V::Inst(i)
    }
    /// The address of element `index` of the array `ptr` points to.
    pub fn element(&mut self, block: usize, ptr: V, index: V) -> V {
        let TypeDef::Ptr(arr, space) = self.types[self.type_of(ptr).0 as usize] else {
            panic!("element of a non-pointer")
        };
        let TypeDef::Array(_, elem) = self.types[arr.0 as usize] else {
            panic!("element of a non-array")
        };
        let ty = self.ptr_in(elem, space);
        let zero = self.i32(0);
        self.push(block, ty, Op::Gep(arr, ptr, vec![zero, index]))
    }
    pub fn load(&mut self, block: usize, ptr: V) -> V {
        let TypeDef::Ptr(ty, _) = self.types[self.type_of(ptr).0 as usize] else {
            panic!("load from a non-pointer")
        };
        self.push(block, ty, Op::Load(ptr))
    }
    pub fn store(&mut self, block: usize, ptr: V, value: V) {
        let void = self.void();
        self.push(block, void, Op::Store(ptr, value));
    }
    pub fn atomic(&mut self, block: usize, op: Rmw, ptr: V, value: V) -> V {
        let ty = self.type_of(value);
        self.push(block, ty, Op::AtomicRmw(op, ptr, value))
    }
    /// The old value of a compare-exchange.
    pub(crate) fn cmpxchg(&mut self, block: usize, ptr: V, expected: V, new: V) -> V {
        let (i32t, i1) = (self.type_of(new), self.int(1));
        let pair = self.ty(TypeDef::Struct(None, vec![i32t, i1]));
        let r = self.push(block, pair, Op::CmpXchg(ptr, expected, new));
        self.extract(block, r, 0)
    }

    pub(crate) fn set_phi(&mut self, phi: V, incoming: Vec<(V, usize)>) {
        let V::Inst(i) = phi else { panic!() };
        self.insts[i as usize].op = Op::Phi(incoming);
    }
    /// The one block `block` branches to, if it branches to one only.
    pub fn only_successor(&self, block: usize) -> Option<usize> {
        match self.blocks.get(block)?.term {
            Some(Term::Br(t)) => Some(t),
            _ => None,
        }
    }

    pub fn terminate(&mut self, block: usize, t: Term) {
        self.blocks[block].term = Some(t);
    }

    /// Gives every loop header one back edge: where several blocks branch
    /// back to a header (an edge to a block not after them in reverse
    /// postorder), they branch to a new latch instead, which branches to
    /// the header; the header's phis take those blocks' values through
    /// phis of the latch. DXC's loops always have one latch, and
    /// dxil-spirv (vkd3d-proton, so every Proton run) asserts on a header
    /// with two back edges, and without asserts recursed without end in
    /// its dominator search (the compile's thread died in the stack
    /// overflow; three of the title's compute programs, faces missing).
    /// Moves a mesh program's vertex output stores from where the console
    /// exports them (the end of the program, under the export's condition)
    /// to where the values they store are made, and returns how many moved.
    ///
    /// The console holds what it exports in its registers until the export;
    /// NVIDIA's compiler does the same with the stores at the end, which in
    /// the title's mesh programs takes 206 to 255 registers a thread (17 %
    /// occupancy) where the console used 33 to 137. A store made where its
    /// value is made frees the register at once: 25 to 45 % fewer registers
    /// in the programs measured (tools/vk-census/mesh-regs).
    ///
    /// A moved store may run where the console would not export (a vertex it
    /// culls, a path that skips the export): the caller makes sure every lane
    /// writes only its own vertex, in bounds, which no other lane reads, so
    /// such a value is one the vertex's undefined output may take. A store
    /// moves only when it is the only store of its output channel, its value
    /// is a conversion (shifts, masks, casts, 16-bit halves) of one value
    /// made elsewhere, and that value is an instruction's (a store follows
    /// it) or a phi outside any loop whose edges all go straight to it: of
    /// one instruction's value and constants (the value's store follows its
    /// making, each constant's is on its edge), or of several made values
    /// (each stored on its edge: after its making when the edge's block makes
    /// it, else at the edge's end). So on every path the last store before
    /// the export's place is of the value the export stores. Stores never precede
    /// `setMeshOutputCounts` and the thread index, both in the entry block.
    pub fn hoist_vertex_stores(&mut self) -> usize {
        let named = |m: &Self, name: &str| m.func_ids.get(name).copied();
        let stores: Vec<u32> = ["dx.op.storeVertexOutput.f32", "dx.op.storeVertexOutput.i32"]
            .iter()
            .filter_map(|n| named(self, n))
            .collect();
        let (Some(counts), Some(flat)) = (
            named(self, "dx.op.setMeshOutputCounts"),
            named(self, "dx.op.flattenedThreadIdInGroup.i32"),
        ) else {
            return 0;
        };
        let pure_calls: Vec<u32> = ["dx.op.legacyF16ToF32", "dx.op.legacyF32ToF16"]
            .iter()
            .filter_map(|n| named(self, n))
            .collect();
        if stores.is_empty() || self.blocks.is_empty() {
            return 0;
        }
        // Where each instruction is: (block, index in the body), phis at usize::MAX.
        let mut at: HashMap<u32, (usize, usize)> = HashMap::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            for &i in &blk.phis {
                at.insert(i, (b, usize::MAX));
            }
            for (k, &i) in blk.body.iter().enumerate() {
                at.insert(i, (b, k));
            }
        }
        let call_of = |m: &Self, i: u32| match &m.insts[i as usize].op {
            Op::Call(f, args) => Some((*f, args.clone())),
            _ => None,
        };
        // The entry block's floor: after setMeshOutputCounts and every thread index.
        let mut floor = None::<usize>;
        for (k, &i) in self.blocks[0].body.iter().enumerate() {
            if let Some((f, _)) = call_of(self, i)
                && (f == counts || f == flat)
            {
                floor = Some(floor.map_or(k, |x: usize| x.max(k)));
            }
        }
        let Some(floor) = floor else {
            return 0;
        };
        let counted = self.blocks[0]
            .body
            .iter()
            .any(|&i| call_of(self, i).is_some_and(|(f, _)| f == counts));
        if !counted {
            return 0;
        }
        let is_flat = |m: &Self, v: V| match v {
            V::Inst(i) => call_of(m, i).is_some_and(|(f, _)| f == flat),
            _ => false,
        };
        let mut preds = vec![Vec::new(); self.blocks.len()];
        for b in 0..self.blocks.len() {
            for &s in successors(self.blocks[b].term).iter() {
                preds[s].push(b);
            }
        }
        // Blocks on a cycle: reachable from one of their successors.
        let on_cycle = |m: &Self, b: usize| {
            let mut seen = vec![false; m.blocks.len()];
            let mut work: Vec<usize> = successors(m.blocks[b].term).to_vec();
            while let Some(x) = work.pop() {
                if x == b {
                    return true;
                }
                if !std::mem::replace(&mut seen[x], true) {
                    work.extend(successors(m.blocks[x].term).iter());
                }
            }
            false
        };
        // Stores by output channel (element, row, column).
        let mut found: Vec<(usize, usize, u32, Vec<V>)> = Vec::new();
        let mut channels: HashMap<(V, V, V), usize> = HashMap::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            for (k, &i) in blk.body.iter().enumerate() {
                if let Some((f, args)) = call_of(self, i)
                    && stores.contains(&f)
                    && args.len() == 6
                {
                    *channels.entry((args[1], args[2], args[3])).or_default() += 1;
                    found.push((b, k, i, args));
                }
            }
        }
        // Uses of each instruction, to drop a conversion only the store read.
        let mut uses = vec![0u32; self.insts.len()];
        for inst in &self.insts {
            for_each_operand(&inst.op, |v| {
                if let V::Inst(i) = v {
                    uses[i as usize] += 1;
                }
            });
        }
        for blk in &self.blocks {
            if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term {
                uses[c as usize] += 1;
            }
        }
        // Insertions before body index k of block b (k = len: at the end).
        let mut inserts: std::collections::BTreeMap<(usize, usize), Vec<u32>> = std::collections::BTreeMap::new();
        let mut removed: std::collections::HashSet<u32> = Default::default();
        let mut moved = 0;
        for (b, _k, store, args) in found {
            if channels[&(args[1], args[2], args[3])] != 1 || !is_flat(self, args[5]) {
                continue;
            }
            // The conversion from the stored value back to the one value it is made of.
            let mut chain: Vec<u32> = Vec::new();
            let mut roots: Vec<V> = Vec::new();
            let mut work = vec![args[4]];
            let mut ok = true;
            while let Some(v) = work.pop() {
                let V::Inst(i) = v else { continue };
                if chain.contains(&i) || roots.contains(&v) {
                    continue;
                }
                let local = at.get(&i).is_some_and(|&(bb, k)| bb == b && k != usize::MAX);
                let pure = match &self.insts[i as usize].op {
                    Op::Bin(op, ..) => !matches!(op, Bin::UDiv | Bin::SDiv | Bin::URem),
                    Op::Cast(..) | Op::Extract(..) => true,
                    Op::Call(f, _) => pure_calls.contains(f),
                    _ => false,
                };
                if local && pure {
                    chain.push(i);
                    for_each_operand(&self.insts[i as usize].op, |o| work.push(o));
                } else if is_flat(self, v) {
                } else {
                    roots.push(v);
                }
            }
            if roots.len() != 1 {
                ok = false;
            }
            chain.sort_by_key(|i| at[i].1);
            // Where the value is final: (value, block, insert before index).
            let mut places: Vec<(V, usize, usize)> = Vec::new();
            fn plan(
                m: &Module,
                v: V,
                depth: u32,
                at: &HashMap<u32, (usize, usize)>,
                floor: usize,
                preds: &[Vec<usize>],
                on_cycle: &dyn Fn(&Module, usize) -> bool,
                out: &mut Vec<(V, usize, usize)>,
            ) -> bool {
                let V::Inst(i) = v else { return false };
                let Some(&(b, k)) = at.get(&i) else {
                    return false;
                };
                if k != usize::MAX {
                    let k = if b == 0 { k.max(floor) } else { k };
                    out.push((v, b, k + 1));
                    return true;
                }
                let Op::Phi(inc) = &m.insts[i as usize].op else {
                    return false;
                };
                if depth == 0 || on_cycle(m, b) || inc.len() != preds[b].len() {
                    return false;
                }
                let made: Vec<&(V, usize)> = inc.iter().filter(|(x, _)| !matches!(x, V::Const(_))).collect();
                let direct = |from: usize| matches!(m.blocks[from].term, Some(Term::Br(t)) if t == b);
                let end_of = |from: usize| {
                    let end = m.blocks[from].body.len();
                    if from == 0 { end.max(floor + 1) } else { end }
                };
                if made.len() != 1 {
                    // Several made values: each is stored on its own edge, after its
                    // making when its edge's block makes it, else at the edge's end.
                    // Every edge goes straight to the phi, so a path's last store
                    // before it is its own edge's.
                    if !inc.iter().all(|&(_, from)| direct(from)) {
                        return false;
                    }
                    for &(x, from) in inc {
                        let k = match x {
                            V::Inst(i) => match at.get(&i) {
                                Some(&(bb, k)) if bb == from && k != usize::MAX => {
                                    if from == 0 { k.max(floor) + 1 } else { k + 1 }
                                }
                                _ => end_of(from),
                            },
                            _ => end_of(from),
                        };
                        out.push((x, from, k));
                    }
                    return true;
                }
                for &(x, from) in inc {
                    if let V::Const(_) = x {
                        if !matches!(m.blocks[from].term, Some(Term::Br(t)) if t == b) {
                            return false;
                        }
                        let end = m.blocks[from].body.len();
                        out.push((x, from, if from == 0 { end.max(floor + 1) } else { end }));
                    }
                }
                plan(m, made[0].0, depth - 1, at, floor, preds, on_cycle, out)
            }
            if !ok || !plan(self, roots[0], 4, &at, floor, &preds, &on_cycle, &mut places) {
                continue;
            }
            // A copy of the conversion and the store at each place.
            for (value, pb, pk) in places {
                let mut map: HashMap<V, V> = HashMap::new();
                map.insert(roots[0], value);
                let mut made = Vec::new();
                for &c in &chain {
                    let inst = self.insts[c as usize].clone();
                    let op = map_operands(&inst.op, |o| *map.get(&o).unwrap_or(&o));
                    let n = self.insts.len() as u32;
                    self.insts.push(Inst { ty: inst.ty, op });
                    map.insert(V::Inst(c), V::Inst(n));
                    made.push(n);
                }
                let inst = self.insts[store as usize].clone();
                let op = map_operands(&inst.op, |o| *map.get(&o).unwrap_or(&o));
                let n = self.insts.len() as u32;
                self.insts.push(Inst { ty: inst.ty, op });
                made.push(n);
                inserts.entry((pb, pk)).or_default().extend(made);
            }
            fn drop(i: u32, removed: &mut std::collections::HashSet<u32>, insts: &[Inst], uses: &mut [u32]) {
                removed.insert(i);
                for_each_operand(&insts[i as usize].op, |v| {
                    if let V::Inst(j) = v {
                        uses[j as usize] -= 1;
                    }
                });
            }
            drop(store, &mut removed, &self.insts, &mut uses);
            // Later links first: a conversion only dropped links read goes too.
            for &c in chain.iter().rev() {
                if uses[c as usize] == 0 {
                    drop(c, &mut removed, &self.insts, &mut uses);
                }
            }
            moved += 1;
        }
        if moved == 0 {
            return 0;
        }
        for (b, blk) in self.blocks.iter_mut().enumerate() {
            let old = std::mem::take(&mut blk.body);
            let mut body = Vec::with_capacity(old.len());
            for (k, &i) in old.iter().enumerate() {
                if let Some(add) = inserts.get(&(b, k)) {
                    body.extend(add);
                }
                if !removed.contains(&i) {
                    body.push(i);
                }
            }
            if let Some(add) = inserts.get(&(b, old.len())) {
                body.extend(add);
            }
            blk.body = body;
        }
        moved
    }

    pub fn single_latches(&mut self) {
        let n = self.blocks.len();
        if n == 0 {
            return;
        }
        let succs = |m: &Self, b: usize| successors(m.blocks[b].term);
        // Reverse postorder from the entry, as `write` lays blocks out.
        let mut seen = vec![false; n];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(self, b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let mut pos = vec![usize::MAX; n];
        for (i, &b) in post.iter().enumerate() {
            pos[b] = i;
        }
        // Each header's back-edge sources, in layout order.
        let mut back: std::collections::BTreeMap<usize, Vec<usize>> = Default::default();
        for &b in &post {
            for &s in succs(self, b).iter() {
                if pos[s] <= pos[b] && !back.get(&s).is_some_and(|v| v.contains(&b)) {
                    back.entry(s).or_default().push(b);
                }
            }
        }
        for (header, sources) in back {
            if sources.len() < 2 {
                continue;
            }
            let latch = self.new_block();
            for &src in &sources {
                let swap = |t: usize| if t == header { latch } else { t };
                self.blocks[src].term = match self.blocks[src].term {
                    Some(Term::Br(t)) => Some(Term::Br(swap(t))),
                    Some(Term::CondBr(c, t, f)) => Some(Term::CondBr(c, swap(t), swap(f))),
                    other => other,
                };
            }
            for phi in self.blocks[header].phis.clone() {
                let ty = self.insts[phi as usize].ty;
                let Op::Phi(incoming) = self.insts[phi as usize].op.clone() else {
                    continue;
                };
                let (from_back, mut kept): (Vec<_>, Vec<_>) = incoming
                    .into_iter()
                    .partition(|&(_, b)| sources.contains(&b));
                if from_back.is_empty() {
                    continue;
                }
                let joined = self.phi(latch, ty);
                self.set_phi(joined, from_back);
                kept.push((joined, latch));
                self.insts[phi as usize].op = Op::Phi(kept);
            }
            self.blocks[latch].term = Some(Term::Br(header));
        }
    }

    pub(crate) fn md_str(&mut self, s: &str) -> Md {
        self.mds.push(MdDef::Str(s.into()));
        Md(self.mds.len() as u32 - 1)
    }
    pub(crate) fn md_value(&mut self, v: V) -> Md {
        let ty = self.type_of(v);
        self.mds.push(MdDef::Value(ty, v));
        Md(self.mds.len() as u32 - 1)
    }
    pub(crate) fn md_node(&mut self, ops: Vec<Option<Md>>) -> Md {
        self.mds.push(MdDef::Node(ops));
        Md(self.mds.len() as u32 - 1)
    }
    pub(crate) fn named_md(&mut self, name: &str, nodes: Vec<Md>) {
        self.named.push((name.into(), nodes));
    }

    /// The module as bitcode.
    /// Which instructions are written: every body instruction, the branch
    /// conditions, and whatever they read, transitively (a phi nothing reads
    /// is dropped). A worklist visits each instruction once, so a long chain
    /// of merges costs one pass, not one pass per merge.
    fn live(&self) -> Vec<bool> {
        let mut live = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let mark = |live: &mut [bool], work: &mut Vec<u32>, v: V| {
            if let V::Inst(i) = v
                && !live[i as usize]
            {
                live[i as usize] = true;
                work.push(i);
            }
        };
        for b in &self.blocks {
            for &i in &b.body {
                mark(&mut live, &mut work, V::Inst(i));
            }
            if let Some(Term::CondBr(c, ..)) = b.term {
                mark(&mut live, &mut work, c);
            }
        }
        while let Some(i) = work.pop() {
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(&mut live, &mut work, v)
            });
        }
        live
    }

    pub fn write(&self) -> Vec<u8> {
        let mut w = Writer::default();
        w.bytes(b"BC\xC0\xDE");
        w.enter(MODULE_BLOCK, 3);
        w.record(1, &[1]); // VERSION: relative value ids

        // Attribute groups 1-4 and one list per group.
        w.enter(PARAMATTR_GROUP_BLOCK, 3);
        for (id, kinds) in [
            (1, &[18u64, 20][..]),
            (2, &[18]),
            (3, &[18, 21]),
            (4, &[12, 18]),
        ] {
            let mut r = vec![id, 0xFFFF_FFFF];
            for &k in kinds {
                r.extend([0, k]);
            }
            w.record(3, &r);
        }
        w.exit();
        w.enter(PARAMATTR_BLOCK, 3);
        for id in 1..=4 {
            w.record(2, &[id]);
        }
        w.exit();

        w.enter(TYPE_BLOCK, 4);
        w.record(1, &[self.types.len() as u64]);
        for t in &self.types {
            match t {
                TypeDef::Void => w.record(2, &[]),
                TypeDef::Float => w.record(3, &[]),
                TypeDef::Double => w.record(4, &[]),
                TypeDef::Int(b) => w.record(7, &[u64::from(*b)]),
                TypeDef::Ptr(p, space) => w.record(8, &[u64::from(p.0), u64::from(*space)]),
                TypeDef::Array(n, e) => w.record(11, &[u64::from(*n), u64::from(e.0)]),
                TypeDef::Struct(name, fields) => {
                    let mut r = vec![0];
                    r.extend(fields.iter().map(|f| u64::from(f.0)));
                    match name {
                        Some(n) => {
                            w.record(19, &chars(n));
                            w.record(20, &r);
                        }
                        None => w.record(18, &r),
                    }
                }
                TypeDef::Func(ret, params) => {
                    let mut r = vec![0, u64::from(ret.0)];
                    r.extend(params.iter().map(|p| u64::from(p.0)));
                    w.record(21, &r);
                }
            }
        }
        w.exit();

        w.record(2, &chars("dxil-ms-dx"));
        w.record(
            3,
            &chars(
                "e-m:e-p:32:32-i1:32-i8:32-i16:32-i32:32-i64:64-f16:32-f32:32-f64:64-n8:16:32:64",
            ),
        );
        let first_const = (self.globals.len() + self.funcs.len()) as u64;
        for g in &self.globals {
            // [type, address space << 2 | explicit type | constant, init id
            // + 1, linkage (external 0, internal 3), log2 alignment + 1,
            // section]
            let (constant, init, linkage) = match g.init {
                Some(i) => (u64::from(!g.written), first_const + u64::from(i) + 1, 3),
                None => (0, 0, 0),
            };
            w.record(
                7,
                &[
                    u64::from(g.ty.0),
                    u64::from(g.space) << 2 | 2 | constant,
                    init,
                    linkage,
                    3,
                    0,
                ],
            );
        }
        for f in &self.funcs {
            // [type, cc, isproto, linkage, paramattr, align, section,
            // visibility, gc, unnamed_addr, prologue, dllstorage, comdat, prefix]
            let attr = f.attr.map_or(0, |a| a as u64);
            w.record(
                8,
                &[
                    u64::from(f.ty.0),
                    0,
                    u64::from(!f.body),
                    0,
                    attr,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                ],
            );
        }

        // Value ids: globals, functions, constants, instructions.
        let globals = self.globals.len() as u32;
        let funcs = globals + self.funcs.len() as u32;
        let const_id = |i: u32| u64::from(funcs + i);
        w.enter(CONSTANTS_BLOCK, 4);
        let mut current = None;
        for (ty, c) in &self.consts {
            if current != Some(*ty) {
                w.record(1, &[u64::from(ty.0)]);
                current = Some(*ty);
            }
            match c {
                Const::Undef => w.record(3, &[]),
                Const::Int(v) => w.record(4, &[signed(*v)]),
                Const::Float(bits) => w.record(6, &[u64::from(*bits)]),
                Const::Aggregate(ids) => {
                    let r: Vec<u64> = ids.iter().map(|&i| const_id(i)).collect();
                    w.record(7, &r);
                }
            }
        }
        w.exit();

        // Phis nothing reads are left out (one register per phi makes many).
        let live = self.live();

        // Blocks are laid out in reverse postorder, so every block follows
        // its forward predecessors (drivers take a branch to an earlier
        // block for a loop's back edge).
        let succs = |b: usize| successors(self.blocks[b].term);
        let mut seen = vec![false; self.blocks.len()];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let mut pos = vec![u64::MAX; self.blocks.len()];
        for (n, &b) in post.iter().enumerate() {
            pos[b] = n as u64;
        }
        // An empty latch (only a branch back to its loop header) is folded
        // into its one predecessor, so the exiting block is the latch as in
        // DXC's loops; the AMD driver hangs on divergent loops otherwise.
        let mut preds = vec![Vec::new(); self.blocks.len()];
        for &b in &post {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        let mut fold = vec![None; self.blocks.len()];
        for &b in &post {
            let blk = &self.blocks[b];
            if let (Some(Term::Br(h)), true, [p]) = (
                blk.term,
                blk.phis.iter().all(|&i| !live[i as usize]) && blk.body.is_empty(),
                &preds[b][..],
            ) && pos[h] < pos[b]
                && !succs(*p).contains(&h)
            {
                fold[b] = Some((*p, h));
            }
        }
        let layout: Vec<usize> = post.into_iter().filter(|&b| fold[b].is_none()).collect();
        let mut pos = vec![u64::MAX; self.blocks.len()];
        for (n, &b) in layout.iter().enumerate() {
            pos[b] = n as u64;
        }
        // Branch targets and phi blocks through folded latches.
        let target = |t: usize| fold[t].map_or(pos[t], |(_, h)| pos[h]);
        let from = |b: usize| fold[b].map_or(pos[b], |(p, _)| pos[p]);

        // Instruction value ids, in layout order.
        let base = funcs + self.consts.len() as u32;
        let mut ids = vec![u32::MAX; self.insts.len()];
        let mut next = base;
        for b in layout.iter().map(|&b| &self.blocks[b]) {
            for &i in b.phis.iter().filter(|&&i| live[i as usize]).chain(&b.body) {
                if !self.is_void(self.insts[i as usize].ty) {
                    ids[i as usize] = next;
                    next += 1;
                }
            }
        }
        let abs = |v: V| -> u32 {
            match v {
                V::Global(i) => i,
                V::Func(i) => globals + i,
                V::Const(i) => funcs + i,
                V::Inst(i) => {
                    let id = ids[i as usize];
                    assert_ne!(id, u32::MAX, "use of a void value");
                    id
                }
            }
        };

        w.enter(METADATA_BLOCK, 3);
        for m in &self.mds {
            match m {
                MdDef::Str(s) => w.record(1, &chars(s)),
                MdDef::Value(ty, v) => w.record(2, &[u64::from(ty.0), u64::from(abs(*v))]),
                MdDef::Node(ops) => {
                    let r: Vec<u64> = ops
                        .iter()
                        .map(|o| o.map_or(0, |m| u64::from(m.0) + 1))
                        .collect();
                    w.record(3, &r);
                }
            }
        }
        for (name, nodes) in &self.named {
            w.record(4, &chars(name));
            let r: Vec<u64> = nodes.iter().map(|m| u64::from(m.0)).collect();
            w.record(10, &r);
        }
        w.exit();
        // The metadata kinds an LLVM 3.7 module declares, as DXC writes them.
        w.enter(METADATA_BLOCK, 3);
        for (id, kind) in [
            "dbg",
            "tbaa",
            "prof",
            "fpmath",
            "range",
            "tbaa.struct",
            "invariant.load",
            "alias.scope",
            "noalias",
            "nontemporal",
            "llvm.mem.parallel_loop_access",
            "nonnull",
            "dereferenceable",
            "dereferenceable_or_null",
        ]
        .into_iter()
        .enumerate()
        {
            let mut r = vec![id as u64];
            r.extend(chars(kind));
            w.record(6, &r);
        }
        w.exit();

        w.enter(VALUE_SYMTAB_BLOCK, 4);
        let names = self.globals.iter().map(|g| &g.name);
        for (i, name) in names.chain(self.funcs.iter().map(|f| &f.name)).enumerate() {
            let mut r = vec![i as u64];
            r.extend(chars(name));
            w.record(1, &r);
        }
        w.exit();

        w.enter(FUNCTION_BLOCK, 4);
        w.record(1, &[layout.len() as u64]);
        let mut inst_id = base;
        // The operands of variable-length records, reused across them.
        let mut r: Vec<u64> = Vec::new();
        for b in layout.iter().map(|&b| &self.blocks[b]) {
            for &i in b.phis.iter().filter(|&&i| live[i as usize]).chain(&b.body) {
                let inst = &self.insts[i as usize];
                let rel = |v: V| {
                    let a = abs(v);
                    if a >= inst_id {
                        // Which instruction, reading what (to find the lowering that
                        // put a use before its definition).
                        eprintln!(
                            "FORWARD-REF in {:?} reads {:?}",
                            inst.op,
                            match v {
                                V::Inst(k) =>
                                    self.insts.get(k as usize).map(|d| format!("{:?}", d.op)),
                                _ => None,
                            }
                        );
                    }
                    assert!(a < inst_id, "forward reference outside a phi");
                    u64::from(inst_id - a)
                };
                match &inst.op {
                    Op::Bin(op, a, b) => w.record(2, &[rel(*a), rel(*b), *op as u64]),
                    Op::Cast(op, v) => w.record(3, &[rel(*v), u64::from(inst.ty.0), *op as u64]),
                    Op::Cmp(p, a, b) => w.record(28, &[rel(*a), rel(*b), u64::from(*p)]),
                    Op::Select(c, t, f) => w.record(29, &[rel(*t), rel(*f), rel(*c)]),
                    Op::Extract(a, idx) => w.record(26, &[rel(*a), u64::from(*idx)]),
                    Op::Call(f, args) => {
                        r.clear();
                        r.extend([0, 1 << 15, u64::from(self.funcs[*f as usize].ty.0)]);
                        r.push(rel(V::Func(*f)));
                        r.extend(args.iter().map(|&a| rel(a)));
                        w.record(34, &r);
                    }
                    Op::Phi(incoming) => {
                        r.clear();
                        r.push(u64::from(inst.ty.0));
                        for &(v, b) in incoming {
                            r.push(signed(i64::from(inst_id) - i64::from(abs(v))));
                            r.push(from(b));
                        }
                        w.record(16, &r);
                    }
                    Op::Gep(ty, p, idx) => {
                        r.clear();
                        r.extend([0, u64::from(ty.0), rel(*p)]);
                        r.extend(idx.iter().map(|&i| rel(i)));
                        w.record(43, &r);
                    }
                    // Alignment 4 (log2 + 1), not volatile.
                    Op::Load(p) => w.record(20, &[rel(*p), u64::from(inst.ty.0), 3, 0]),
                    Op::Store(p, v) => w.record(44, &[rel(*p), rel(*v), 3, 0]),
                    // Sequentially consistent, across threads.
                    Op::AtomicRmw(op, p, v) => {
                        w.record(38, &[rel(*p), rel(*v), *op as u64, 0, 6, 1])
                    }
                    Op::CmpXchg(p, c, n) => {
                        w.record(46, &[rel(*p), rel(*c), rel(*n), 0, 6, 1, 6, 0]);
                    }
                }
                if !self.is_void(inst.ty) {
                    inst_id += 1;
                }
            }
            match b.term.expect("unterminated block") {
                Term::Ret => w.record(10, &[]),
                Term::Br(t) => w.record(11, &[target(t)]),
                Term::CondBr(c, t, f) => {
                    let a = abs(c);
                    assert!(a < inst_id);
                    w.record(11, &[target(t), target(f), u64::from(inst_id - a)]);
                }
            }
        }
        w.exit();
        w.exit();
        w.finish()
    }
}

const MODULE_BLOCK: u64 = 8;
const PARAMATTR_BLOCK: u64 = 9;
const PARAMATTR_GROUP_BLOCK: u64 = 10;
const CONSTANTS_BLOCK: u64 = 11;
const FUNCTION_BLOCK: u64 = 12;
const VALUE_SYMTAB_BLOCK: u64 = 14;
const METADATA_BLOCK: u64 = 15;
const TYPE_BLOCK: u64 = 17;

/// Calls `f` with every value `op` reads, in operand order.
fn for_each_operand(op: &Op, mut f: impl FnMut(V)) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            f(*a);
            f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => f(*v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            f(*a);
            f(*b);
            f(*c);
        }
        Op::Call(_, args) => args.iter().copied().for_each(f),
        Op::Phi(inc) => inc.iter().for_each(|x| f(x.0)),
        Op::Gep(_, p, idx) => {
            f(*p);
            idx.iter().copied().for_each(f);
        }
    }
}

/// `op` with every value it reads replaced by `f` of it.
fn map_operands(op: &Op, mut f: impl FnMut(V) -> V) -> Op {
    match op {
        Op::Bin(b, x, y) => Op::Bin(*b, f(*x), f(*y)),
        Op::Cmp(p, x, y) => Op::Cmp(*p, f(*x), f(*y)),
        Op::Store(x, y) => Op::Store(f(*x), f(*y)),
        Op::AtomicRmw(r, x, y) => Op::AtomicRmw(*r, f(*x), f(*y)),
        Op::Cast(c, v) => Op::Cast(*c, f(*v)),
        Op::Extract(v, k) => Op::Extract(f(*v), *k),
        Op::Load(v) => Op::Load(f(*v)),
        Op::Select(a, b, c) => Op::Select(f(*a), f(*b), f(*c)),
        Op::CmpXchg(a, b, c) => Op::CmpXchg(f(*a), f(*b), f(*c)),
        Op::Call(g, args) => Op::Call(*g, args.iter().map(|&a| f(a)).collect()),
        Op::Phi(inc) => Op::Phi(inc.iter().map(|&(v, b)| (f(v), b)).collect()),
        Op::Gep(t, p, idx) => Op::Gep(*t, f(*p), idx.iter().map(|&i| f(i)).collect()),
    }
}

/// A block's successors (at most two), without allocating.
struct Succs {
    to: [usize; 2],
    len: usize,
}

impl std::ops::Deref for Succs {
    type Target = [usize];
    fn deref(&self) -> &[usize] {
        &self.to[..self.len]
    }
}

fn successors(term: Option<Term>) -> Succs {
    match term {
        Some(Term::Br(t)) => Succs { to: [t, 0], len: 1 },
        Some(Term::CondBr(_, t, f)) => Succs { to: [t, f], len: 2 },
        _ => Succs { to: [0, 0], len: 0 },
    }
}

fn chars(s: &str) -> Vec<u64> {
    s.bytes().map(u64::from).collect()
}

/// LLVM's signed VBR operand: magnitude shifted left, sign in bit 0.
fn signed(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        (v.unsigned_abs() << 1) | 1
    }
}

/// The bitstream: little-endian 32-bit words filled from bit 0.
#[derive(Default)]
struct Writer {
    words: Vec<u32>,
    cur: u64,
    bits: u32,
    /// Per open block: abbreviation width, index of its length word.
    stack: Vec<(u32, usize)>,
}

impl Writer {
    fn width(&self) -> u32 {
        self.stack.last().map_or(2, |b| b.0)
    }

    fn emit(&mut self, v: u64, width: u32) {
        debug_assert!(width == 64 || v >> width == 0);
        self.cur |= v << self.bits;
        self.bits += width;
        while self.bits >= 32 {
            self.words.push(self.cur as u32);
            self.cur >>= 32;
            self.bits -= 32;
        }
    }

    fn vbr(&mut self, mut v: u64, width: u32) {
        let hi = 1u64 << (width - 1);
        while v >= hi {
            self.emit(v & (hi - 1) | hi, width);
            v >>= width - 1;
        }
        self.emit(v, width);
    }

    fn align(&mut self) {
        if self.bits > 0 {
            self.words.push(self.cur as u32);
            self.cur = 0;
            self.bits = 0;
        }
    }

    fn bytes(&mut self, b: &[u8]) {
        for &x in b {
            self.emit(u64::from(x), 8);
        }
    }

    fn enter(&mut self, id: u64, width: u32) {
        self.emit(1, self.width()); // ENTER_SUBBLOCK
        self.vbr(id, 8);
        self.vbr(u64::from(width), 4);
        self.align();
        self.words.push(0);
        self.stack.push((width, self.words.len()));
    }

    fn exit(&mut self) {
        self.emit(0, self.width()); // END_BLOCK
        self.align();
        let (_, start) = self.stack.pop().expect("open block");
        self.words[start - 1] = (self.words.len() - start) as u32;
    }

    /// An unabbreviated record.
    fn record(&mut self, code: u64, ops: &[u64]) {
        self.emit(3, self.width());
        self.vbr(code, 6);
        self.vbr(ops.len() as u64, 6);
        for &o in ops {
            self.vbr(o, 6);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        self.align();
        self.words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }
}

/// A test's input values: from (the call's name, its arguments after the opcode) to the value.
#[cfg(test)]
pub(crate) type EvalInputs = Box<dyn Fn(&str, &[u64]) -> Option<u64>>;

#[cfg(test)]
thread_local! {
    /// Test only: what [`Module::eval_stores`] gives the input calls it meets, in this thread
    /// (each test runs in its own); none, an input call is an error.
    pub(crate) static EVAL_INPUTS: std::cell::RefCell<Option<EvalInputs>> =
        const { std::cell::RefCell::new(None) };
}

/// Test only: a small evaluator, so that unit tests on any host can check the values a lowered
/// program stores, not only that it lowers. It runs the module from its first block for one
/// lane that reads no inputs, and knows only the operations a straight-line export lowers to:
/// integer and float `add`/`sub`/`mul`, the bit operations, casts between integers and
/// bitcasts, compares, selects, phis, branches, and two `dx.op` calls: `legacyF16ToF32` (IEEE
/// widening of the low 16 bits: exact, denormals kept, a NaN stays a NaN with its payload) and
/// `storeOutput.*`, whose (element, column, bits) it returns in order. Anything else is an
/// error naming it, so a test never passes on an operation the evaluator does not model.
///
/// Inputs, where a test gives them ([`EVAL_INPUTS`]): `loadInput.*` and `attributeAtVertex.*`
/// return what the test's function says for (the call's name, its arguments after the opcode);
/// `tertiary.f32` (`fmad`) is `a * b + c` rounded once after each operation, which equals the
/// fused result only where the product is exact, so tests choose such values; `fptoui` of a
/// float in [0, 2^32) truncates toward zero, and is an error elsewhere (LLVM's poison);
/// `uitofp` rounds to the nearest float.
#[cfg(test)]
impl Module {
    pub(crate) fn eval_stores(&self) -> Result<Vec<(u32, u8, u32)>, String> {
        let width = |ty: Ty| match self.types[ty.0 as usize] {
            TypeDef::Int(n) => Ok(n),
            TypeDef::Float => Ok(32),
            ref t => Err(format!("a value of type {t:?}")),
        };
        let float = |ty: Ty| matches!(self.types[ty.0 as usize], TypeDef::Float);
        let mask = |bits: u32, x: u64| {
            if bits >= 64 {
                x
            } else {
                x & ((1u64 << bits) - 1)
            }
        };
        let value = |vals: &HashMap<u32, u64>, v: V| -> Result<u64, String> {
            match v {
                V::Const(i) => {
                    let (ty, c) = &self.consts[i as usize];
                    match c {
                        Const::Int(x) => Ok(mask(width(*ty)?, *x as u64)),
                        Const::Float(bits) => Ok(u64::from(*bits)),
                        Const::Undef => Ok(0),
                        Const::Aggregate(_) => Err("an aggregate constant".into()),
                    }
                }
                V::Inst(i) => vals
                    .get(&i)
                    .copied()
                    .ok_or(format!("instruction {i} read before set")),
                other => Err(format!("{other:?} as a value")),
            }
        };
        let f = |x: u64| f32::from_bits(x as u32);
        let (mut vals, mut out) = (HashMap::new(), Vec::new());
        let (mut b, mut prev) = (0usize, usize::MAX);
        for _ in 0..100_000 {
            let block = &self.blocks[b];
            let mut phis = Vec::new();
            for &i in &block.phis {
                let Op::Phi(incoming) = &self.insts[i as usize].op else {
                    return Err("a phi that is none".into());
                };
                let (v, _) = incoming
                    .iter()
                    .find(|(_, from)| *from == prev)
                    .ok_or("a phi without the edge taken")?;
                phis.push((i, value(&vals, *v)?));
            }
            vals.extend(phis);
            for &i in &block.body {
                let inst = &self.insts[i as usize];
                let r = match &inst.op {
                    Op::Bin(op, a, c) => {
                        let (x, y) = (value(&vals, *a)?, value(&vals, *c)?);
                        let w = width(inst.ty)?;
                        if float(inst.ty) {
                            let r = match op {
                                Bin::Add => f(x) + f(y),
                                Bin::Sub => f(x) - f(y),
                                Bin::Mul => f(x) * f(y),
                                op => return Err(format!("float {op:?}")),
                            };
                            u64::from(r.to_bits())
                        } else {
                            let s = |x: u64| ((x << (64 - w)) as i64) >> (64 - w);
                            mask(
                                w,
                                match op {
                                    Bin::Add => x.wrapping_add(y),
                                    Bin::Sub => x.wrapping_sub(y),
                                    Bin::Mul => x.wrapping_mul(y),
                                    Bin::And => x & y,
                                    Bin::Or => x | y,
                                    Bin::Xor => x ^ y,
                                    Bin::Shl => x.checked_shl(y as u32).unwrap_or(0),
                                    Bin::LShr => x.checked_shr(y as u32).unwrap_or(0),
                                    Bin::AShr => (s(x) >> (y as u32).min(63)) as u64,
                                    op => return Err(format!("integer {op:?}")),
                                },
                            )
                        }
                    }
                    Op::Cast(op, v) => {
                        let x = value(&vals, *v)?;
                        let (from, to) = (width(self.type_of(*v))?, width(inst.ty)?);
                        match op {
                            Cast::Bitcast | Cast::ZExt => x,
                            Cast::Trunc => mask(to, x),
                            Cast::FpToUi if float(self.type_of(*v)) => {
                                let x = f(x);
                                if !(0.0..4_294_967_296.0).contains(&x) {
                                    return Err(format!("fptoui of {x}"));
                                }
                                mask(to, x.trunc() as u64)
                            }
                            // Rounded to nearest, ties to even, as LLVM's `uitofp`.
                            Cast::UiToFp if float(inst.ty) => {
                                u64::from((mask(from, x) as f32).to_bits())
                            }
                            Cast::SExt => {
                                mask(to, (((x << (64 - from)) as i64) >> (64 - from)) as u64)
                            }
                            op => return Err(format!("cast {op:?}")),
                        }
                    }
                    Op::Cmp(p, a, c) => {
                        let (x, y) = (value(&vals, *a)?, value(&vals, *c)?);
                        let w = width(self.type_of(*a))?;
                        let s = |x: u64| ((x << (64 - w)) as i64) >> (64 - w);
                        let r = if *p < 32 {
                            let (x, y) = (f(x), f(y));
                            let unordered = x.is_nan() || y.is_nan();
                            let ordered = |r: bool| !unordered && r;
                            let either = |r: bool| unordered || r;
                            match *p {
                                pred::FALSE => false,
                                pred::OEQ => ordered(x == y),
                                pred::OGT => ordered(x > y),
                                pred::OGE => ordered(x >= y),
                                pred::OLT => ordered(x < y),
                                pred::OLE => ordered(x <= y),
                                pred::ORD => !unordered,
                                pred::UNO => unordered,
                                pred::UEQ => either(x == y),
                                pred::UGT => either(x > y),
                                pred::UGE => either(x >= y),
                                pred::ULT => either(x < y),
                                pred::ULE => either(x <= y),
                                pred::UNE => either(x != y),
                                pred::TRUE => true,
                                p => return Err(format!("float compare {p}")),
                            }
                        } else {
                            match *p {
                                pred::EQ => x == y,
                                pred::NE => x != y,
                                pred::IUGT => x > y,
                                pred::IUGE => x >= y,
                                pred::IULT => x < y,
                                pred::IULE => x <= y,
                                pred::SGT => s(x) > s(y),
                                pred::SGE => s(x) >= s(y),
                                pred::SLT => s(x) < s(y),
                                pred::SLE => s(x) <= s(y),
                                p => return Err(format!("integer compare {p}")),
                            }
                        };
                        u64::from(r)
                    }
                    Op::Select(c, t, e) => {
                        let pick = if value(&vals, *c)? & 1 != 0 { t } else { e };
                        value(&vals, *pick)?
                    }
                    Op::Call(func, args) => {
                        let name = self.funcs[*func as usize].name.as_str();
                        let arg = |k: usize| -> Result<u64, String> {
                            value(&vals, *args.get(k).ok_or(format!("{name}: argument {k}"))?)
                        };
                        if name == "dx.op.legacyF16ToF32" {
                            let h = arg(1)? as u32 & 0xFFFF;
                            let (sign, exp, man) = (h >> 15 << 31, h >> 10 & 0x1F, h & 0x3FF);
                            let bits = match (exp, man) {
                                (0, 0) => sign,
                                // A denormal half is m * 2^-24: exact in f32 (a normal).
                                (0, m) => sign | (m as f32 * 2f32.powi(-24)).to_bits(),
                                (31, m) => sign | 0x7F80_0000 | m << 13,
                                (e, m) => sign | (e + 112) << 23 | m << 13,
                            };
                            u64::from(bits)
                        } else if name.starts_with("dx.op.storeOutput.") {
                            out.push((arg(1)? as u32, arg(3)? as u8, arg(4)? as u32));
                            0
                        } else if name == "dx.op.tertiary.f32" {
                            let (a, b, c) = (f(arg(1)?), f(arg(2)?), f(arg(3)?));
                            u64::from((a * b + c).to_bits())
                        } else if name.starts_with("dx.op.loadInput.")
                            || name.starts_with("dx.op.attributeAtVertex.")
                        {
                            let given = (1..args.len()).map(arg).collect::<Result<Vec<_>, _>>()?;
                            EVAL_INPUTS
                                .with(|i| i.borrow().as_ref().and_then(|i| i(name, &given)))
                                .ok_or(format!("{name}{given:?} without a test input"))?
                        } else {
                            return Err(format!("a call to {name}"));
                        }
                    }
                    other => return Err(format!("{other:?}")),
                };
                vals.insert(i, r);
            }
            prev = b;
            b = match block.term {
                Some(Term::Ret) => return Ok(out),
                Some(Term::Br(n)) => n,
                Some(Term::CondBr(c, t, e)) => {
                    if value(&vals, c)? & 1 != 0 {
                        t
                    } else {
                        e
                    }
                }
                None => return Err(format!("block {b} has no terminator")),
            };
        }
        Err("no return within 100,000 blocks".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vbr_and_blocks() {
        let mut w = Writer::default();
        w.vbr(5, 6);
        w.vbr(100, 6); // two chunks: 100 = 0b1100100 -> 0b100100 | 32, then 3
        assert_eq!(w.cur, 5 | (0b10_0100 << 6) | (3 << 12));
        let mut w = Writer::default();
        w.enter(8, 3);
        w.record(1, &[1]);
        w.exit();
        let bytes = w.finish();
        // header word, length word, one record word, end word.
        assert_eq!(bytes.len() % 4, 0);
        assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 1);
        assert_eq!(signed(-3), 7);
        assert_eq!(signed(2), 4);
    }

    /// A structured shader's shape: `stages` if/else diamonds in a row, each
    /// merge with one phi per register (as the lowering makes them), then a
    /// loop, and a tail that reads only the first `read` registers.
    fn synthetic(regs: usize, stages: usize, read: usize) -> Module {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        let f = m.function("dx.op.synthetic", fty, Some(Attr::ReadNone), false);
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let mut b = m.new_block();
        let mut cur: Vec<V> = (0..regs).map(|r| m.i32(r as u32)).collect();
        for s in 0..stages {
            let c = m.cmp(b, pred::EQ, cur[0], cur[s % regs]);
            let (t, e, j) = (m.new_block(), m.new_block(), m.new_block());
            m.terminate(b, Term::CondBr(c, t, e));
            let x = m.call(t, f, vec![cur[s % regs], cur[(s + 1) % regs]]);
            m.terminate(t, Term::Br(j));
            m.terminate(e, Term::Br(j));
            cur = (0..regs)
                .map(|r| {
                    let p = m.phi(j, i32t);
                    let tv = if r == s % regs { x } else { cur[r] };
                    m.set_phi(p, vec![(tv, t), (cur[r], e)]);
                    p
                })
                .collect();
            b = j;
        }
        // A loop: header phis fed back from an empty latch (which is folded).
        let (head, body, latch, exit) =
            (m.new_block(), m.new_block(), m.new_block(), m.new_block());
        m.terminate(b, Term::Br(head));
        let phis: Vec<V> = (0..regs).map(|_| m.phi(head, i32t)).collect();
        let one = m.i32(1);
        let stepped: Vec<V> = phis
            .iter()
            .map(|&p| m.bin(body, Bin::Add, p, one))
            .collect();
        let c = m.cmp(body, pred::IULT, stepped[0], cur[0]);
        m.terminate(head, Term::Br(body));
        m.terminate(body, Term::CondBr(c, latch, exit));
        m.terminate(latch, Term::Br(head));
        for r in 0..regs {
            m.set_phi(phis[r], vec![(cur[r], b), (stepped[r], latch)]);
        }
        let mut acc = stepped[0];
        for &v in &stepped[1..read.max(1)] {
            acc = m.bin(exit, Bin::Add, acc, v);
        }
        let _ = m.call(exit, f, vec![acc, cur[0]]);
        m.terminate(exit, Term::Ret);
        m
    }

    /// A mesh program's shape for [`Module::hoist_vertex_stores`]: the entry
    /// sets the output counts and reads the thread index, then branches on
    /// `c` to `work` (which makes `v`, and with `two_made` also `w` on the
    /// other side) or `skip`; the merge has phi(v, 0 or w); the export block
    /// (under a second condition) stores the phi's high half, converted, to
    /// channel 0 and `v`'s low bits to channel 1 (twice with `twice`).
    fn mesh_shape(two_made: bool, twice: bool) -> (Module, [usize; 5]) {
        let mut m = Module::default();
        let i32t = m.int(32);
        let f32t = m.float();
        let void = m.void();
        let counts_ty = m.func_ty(void, vec![i32t, i32t, i32t]);
        let counts = m.function("dx.op.setMeshOutputCounts", counts_ty, Some(Attr::NoUnwind), false);
        let flat_ty = m.func_ty(i32t, vec![i32t]);
        let flat = m.function("dx.op.flattenedThreadIdInGroup.i32", flat_ty, Some(Attr::ReadNone), false);
        let half_ty = m.func_ty(f32t, vec![i32t, i32t]);
        let half = m.function("dx.op.legacyF16ToF32", half_ty, Some(Attr::ReadNone), false);
        let i8t = m.int(8);
        let store_ty = m.func_ty(void, vec![i32t, i32t, i32t, i8t, f32t, i32t]);
        let store = m.function("dx.op.storeVertexOutput.f32", store_ty, Some(Attr::NoUnwind), false);
        let store_i_ty = m.func_ty(void, vec![i32t, i32t, i32t, i8t, i32t, i32t]);
        let store_i = m.function("dx.op.storeVertexOutput.i32", store_i_ty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let entry = m.new_block();
        let (work, skip, merge, export, done) =
            (m.new_block(), m.new_block(), m.new_block(), m.new_block(), m.new_block());
        let k = |m: &mut Module, x: u32| m.i32(x);
        let (c168, c128) = (k(&mut m, 168), k(&mut m, 128));
        m.call(entry, counts, vec![c168, c128, c128]);
        let c96 = k(&mut m, 96);
        let t = m.call(entry, flat, vec![c96]);
        let one = k(&mut m, 1);
        let c = m.cmp(entry, pred::EQ, t, one);
        m.terminate(entry, Term::CondBr(c, work, skip));
        let v = m.bin(work, Bin::Mul, t, t);
        m.terminate(work, Term::Br(merge));
        let other = if two_made { m.bin(skip, Bin::Add, t, one) } else { k(&mut m, 0) };
        m.terminate(skip, Term::Br(merge));
        let p = m.phi(merge, i32t);
        m.set_phi(p, vec![(v, work), (other, skip)]);
        let d = m.cmp(merge, pred::IULT, p, c128);
        m.terminate(merge, Term::CondBr(d, export, done));
        let c16 = k(&mut m, 16);
        let hi = m.bin(export, Bin::LShr, p, c16);
        let c131 = k(&mut m, 131);
        let h = m.call(export, half, vec![c131, hi]);
        let (c171, z) = (k(&mut m, 171), k(&mut m, 0));
        let (ch0, ch1) = (m.i8(0), m.i8(1));
        m.call(export, store, vec![c171, z, z, ch0, h, t]);
        let mask = k(&mut m, 0xff);
        let low = m.bin(export, Bin::And, v, mask);
        m.call(export, store_i, vec![c171, one, z, ch1, low, t]);
        if twice {
            m.call(export, store_i, vec![c171, one, z, ch1, low, t]);
        }
        m.terminate(export, Term::Br(done));
        m.terminate(done, Term::Ret);
        (m, [work, skip, merge, export, done])
    }

    fn stores_in(m: &Module, b: usize) -> usize {
        m.blocks[b]
            .body
            .iter()
            .filter(|&&i| matches!(&m.insts[i as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name.starts_with("dx.op.storeVertexOutput")))
            .count()
    }

    #[test]
    fn vertex_stores_move_to_their_values() {
        let (mut m, [work, skip, _, export, _]) = mesh_shape(false, false);
        assert_eq!(m.hoist_vertex_stores(), 2);
        // Channel 0 (the phi's half): after `v` in work, the constant's on the skip edge;
        // channel 1 (`v`'s low bits): after `v` in work.
        assert_eq!(stores_in(&m, work), 2);
        assert_eq!(stores_in(&m, skip), 1);
        assert_eq!(stores_in(&m, export), 0);
        // The conversions only the stores read went with them.
        assert!(m.blocks[export].body.is_empty(), "{:?}", m.blocks[export].body);
        // The moved store follows the value it stores.
        let body = &m.blocks[work].body;
        let v = body.iter().position(|&i| matches!(m.insts[i as usize].op, Op::Bin(Bin::Mul, ..))).unwrap();
        let first_store = body.iter().position(|&i| matches!(&m.insts[i as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name.starts_with("dx.op.storeVertexOutput"))).unwrap();
        assert!(v < first_store);
        let _ = m.write();
    }

    #[test]
    fn vertex_stores_stay_when_moving_is_not_sure() {
        // Two made values into the phi: each stored on its edge, after its making.
        let (mut m, [work, skip, _, export, _]) = mesh_shape(true, false);
        assert_eq!(m.hoist_vertex_stores(), 2);
        assert_eq!((stores_in(&m, work), stores_in(&m, skip), stores_in(&m, export)), (2, 1, 0));
        let skip_body = &m.blocks[skip].body;
        let made = skip_body.iter().position(|&i| matches!(m.insts[i as usize].op, Op::Bin(Bin::Add, ..))).unwrap();
        let stored = skip_body.iter().position(|&i| matches!(&m.insts[i as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name.starts_with("dx.op.storeVertexOutput"))).unwrap();
        assert!(made < stored);
        let _ = m.write();
        // A channel stored twice: it stays (channel 0 still moves).
        let (mut m, [work, skip, _, export, _]) = mesh_shape(false, true);
        assert_eq!(m.hoist_vertex_stores(), 1);
        assert_eq!((stores_in(&m, work), stores_in(&m, skip), stores_in(&m, export)), (1, 1, 2));
        let _ = m.write();
    }

    /// FNV-1a, to pin a written module's exact bytes.
    fn fnv(bytes: &[u8]) -> u64 {
        bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
            (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
        })
    }

    /// Liveness as `write` computed it before the worklist: whole passes over
    /// the instructions until one changes nothing.
    fn live_by_passes(m: &Module) -> Vec<bool> {
        let mut live = vec![false; m.insts.len()];
        for b in &m.blocks {
            for &i in &b.body {
                live[i as usize] = true;
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = b.term {
                live[c as usize] = true;
            }
        }
        let mut changed = true;
        while changed {
            changed = false;
            for (i, inst) in m.insts.iter().enumerate() {
                if live[i] {
                    for_each_operand(&inst.op, |v| {
                        if let V::Inst(j) = v
                            && !live[j as usize]
                        {
                            live[j as usize] = true;
                            changed = true;
                        }
                    });
                }
            }
        }
        live
    }

    #[test]
    fn worklist_liveness_matches_passes() {
        for (regs, stages, read) in [(1, 0, 1), (1, 1, 1), (4, 3, 1), (8, 17, 3), (16, 40, 16)] {
            let m = synthetic(regs, stages, read);
            let live = m.live();
            assert_eq!(live, live_by_passes(&m), "{regs} regs x {stages} stages");
        }
    }

    #[test]
    fn unread_phis_are_dropped() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let (entry, join) = (m.new_block(), m.new_block());
        let (a, b) = (m.i32(1), m.i32(2));
        m.terminate(entry, Term::Br(join));
        let read = m.phi(join, i32t);
        let unread = m.phi(join, i32t);
        // A cycle of phis that only feed each other stays dead.
        let cyc_a = m.phi(join, i32t);
        let cyc_b = m.phi(join, i32t);
        m.set_phi(read, vec![(a, entry)]);
        m.set_phi(unread, vec![(b, entry)]);
        m.set_phi(cyc_a, vec![(cyc_b, entry)]);
        m.set_phi(cyc_b, vec![(cyc_a, entry)]);
        let sum = m.bin(join, Bin::Add, read, b);
        m.terminate(join, Term::Ret);
        let ids = |v: V| match v {
            V::Inst(i) => i as usize,
            _ => unreachable!(),
        };
        let live = m.live();
        assert!(live[ids(read)] && live[ids(sum)]);
        assert!(!live[ids(unread)] && !live[ids(cyc_a)] && !live[ids(cyc_b)]);
        assert_eq!(live, live_by_passes(&m));
    }

    #[test]
    fn empty_latch_with_dead_phis_is_folded() {
        // Two identical loops except one has an unread phi in its empty latch;
        // both must fold the latch and emit identical bitcode.
        let build = |with_dead_phi: bool| {
            let mut m = Module::default();
            let i32t = m.int(32);
            let void = m.void();
            let fty = m.func_ty(void, vec![i32t]);
            let f = m.function("sink", fty, Some(Attr::NoUnwind), false);
            let main_ty = m.func_ty(void, vec![]);
            m.function("main", main_ty, None, true);
            let (entry, head, body, latch, exit) = (
                m.new_block(),
                m.new_block(),
                m.new_block(),
                m.new_block(),
                m.new_block(),
            );
            let (z, one, ten) = (m.i32(0), m.i32(1), m.i32(10));
            m.terminate(entry, Term::Br(head));
            let i = m.phi(head, i32t);
            m.terminate(head, Term::Br(body));
            let next = m.bin(body, Bin::Add, i, one);
            let cond = m.cmp(body, pred::IULT, next, ten);
            m.terminate(body, Term::CondBr(cond, latch, exit));
            if with_dead_phi {
                let dead = m.phi(latch, i32t);
                m.set_phi(dead, vec![(next, body)]);
            }
            m.terminate(latch, Term::Br(head));
            m.set_phi(i, vec![(z, entry), (next, latch)]);
            let _ = m.call(exit, f, vec![next]);
            m.terminate(exit, Term::Ret);
            m.write()
        };
        assert_eq!(build(false), build(true));
    }

    #[test]
    fn successors_of_each_terminator() {
        assert!(successors(None).is_empty());
        assert!(successors(Some(Term::Ret)).is_empty());
        assert_eq!(&*successors(Some(Term::Br(7))), &[7]);
        assert_eq!(&*successors(Some(Term::CondBr(V::Const(0), 3, 5))), &[3, 5]);
    }

    /// The written bytes are pinned to what the writer produced before the
    /// worklist and the reused record buffers.
    #[test]
    fn written_bytes_unchanged() {
        for ((regs, stages, read), len, hash) in [
            ((64, 64, 64), 38_916, 0x9586_730c_f953_4a45),
            ((128, 256, 32), 295_952, 0x89e5_de2d_64f0_8785),
        ] {
            let bytes = synthetic(regs, stages, read).write();
            assert_eq!((bytes.len(), fnv(&bytes)), (len, hash), "{regs}x{stages}");
        }
    }

    #[test]
    #[ignore = "benchmark: cargo test --release -p victory-shader bitcode -- --ignored --nocapture"]
    fn bench_write() {
        for (regs, stages, read) in [(64, 64, 64), (128, 256, 32), (256, 512, 256)] {
            let m = synthetic(regs, stages, read);
            let bytes = m.write();
            let runs = 5;
            let t = std::time::Instant::now();
            for _ in 0..runs {
                std::hint::black_box(m.write());
            }
            let per = t.elapsed() / runs;
            println!(
                "write {regs} regs x {stages} stages ({} insts): {per:?}, {} bytes, fnv {:#018x}",
                m.insts.len(),
                bytes.len(),
                fnv(&bytes)
            );
        }
    }
}
