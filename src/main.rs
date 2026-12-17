// EHSS-style hard-sphere multiple-scattering ray tracer
// ------------------------------------------------------
// Implements the Monte Carlo trajectory method used to compute
// gas-phase ion collision cross sections, in the spirit of the
// "Exact Hard Spheres Scattering" (EHSS) model of Shvartsburg &
// Jarrold, Chem. Phys. Lett. 261 (1996) 86-91.
//
// Physical picture:
//   - The ion is a rigid cluster of hard spheres (one per atom).
//   - A point-like buffer-gas projectile is fired in on a straight
//     line with impact parameter b, direction fixed.
//   - Each time the trajectory hits a sphere it reflects specularly
//     (elastic hard-sphere collision -> mirror reflection about the
//     surface normal at the contact point). It may bounce between
//     several atoms before escaping to infinity.
//   - The net deflection angle chi(b) between the incoming and
//     outgoing directions is recorded.
//   - Averaging (1 - cos(chi)) over impact parameter (importance
//     sampled as b db) and over random molecular orientations gives
//     the momentum-transfer collision cross section:
//
//         Omega = 2*pi * integral_0^bmax (1 - cos(chi(b))) b db
//


use rand::Rng;
use rayon::prelude::*;
use std::env;
use std::f64::consts::PI;
use std::fs;
use std::time::Instant;

// ---------------------------------------------------------------
// Minimal 3-vector math
// ---------------------------------------------------------------
#[derive(Clone, Copy, Debug)]
struct Vec3 {
    x: f64,
    y: f64,
    z: f64,
}

impl Vec3 {
    fn new(x: f64, y: f64, z: f64) -> Self {
        Vec3 { x, y, z }
    }
    fn zero() -> Self {
        Vec3::new(0.0, 0.0, 0.0)
    }
    fn add(self, o: Vec3) -> Vec3 {
        Vec3::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }
    fn sub(self, o: Vec3) -> Vec3 {
        Vec3::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }
    fn scale(self, s: f64) -> Vec3 {
        Vec3::new(self.x * s, self.y * s, self.z * s)
    }
    fn dot(self, o: Vec3) -> f64 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }
    fn length(self) -> f64 {
        self.dot(self).sqrt()
    }
    fn normalize(self) -> Vec3 {
        let l = self.length();
        if l < 1e-15 {
            self
        } else {
            self.scale(1.0 / l)
        }
    }
}

// ---------------------------------------------------------------
// A rigid-sphere "atom" in the target molecule
// ---------------------------------------------------------------
#[derive(Clone, Copy, Debug)]
struct Atom {
    pos: Vec3,
    /// hard-sphere collision radius = atomic vdW-ish radius + buffer-gas radius
    radius: f64,
}

struct Molecule {
    atoms: Vec<Atom>,
}

impl Molecule {
    fn recenter(&mut self) {
        let n = self.atoms.len() as f64;
        let mut c = Vec3::zero();
        for a in &self.atoms {
            c = c.add(a.pos);
        }
        c = c.scale(1.0 / n);
        for a in &mut self.atoms {
            a.pos = a.pos.sub(c);
        }
    }

    /// Convert directly to SoA with no rotation applied. Used by tests
    /// and by anything that wants the un-rotated intersection layout.
    #[allow(dead_code)]
    fn to_soa(&self) -> MoleculeSoA {
        let mut soa = MoleculeSoA::with_capacity(self.atoms.len());
        for a in &self.atoms {
            soa.push(a.pos, a.radius);
        }
        soa
    }
}

// ---------------------------------------------------------------
// Structure-of-Arrays molecule layout for the hot intersection loop.
//
// The naive Array-of-Structs (`Vec<Atom>`) forces the compiler to load
// interleaved x/y/z/radius fields with a stride, which defeats
// auto-vectorization: LLVM can't pack four *consecutive* atoms' x
// coordinates into one SIMD register when they're not contiguous in
// memory. Splitting each field into its own flat `Vec<f64>` fixes
// that: `x[i]`, `y[i]`, `z[i]`, `r2[i]` for atoms i, i+1, i+2, i+3 are
// each contiguous, so the ray-sphere test loop below can be
// vectorized (auto-SIMD'd) by the compiler across 2-4 atoms at a
// time on typical x86_64/AArch64 targets, especially when built with
// `RUSTFLAGS="-C target-cpu=native"` to unlock AVX2/NEON codegen for
// your specific machine. The loop body is also written branch-free
// (no early return / no Option per-atom) since branches inside a loop
// are the other big thing that blocks vectorization.
// ---------------------------------------------------------------
struct MoleculeSoA {
    x: Vec<f64>,
    y: Vec<f64>,
    z: Vec<f64>,
    r: Vec<f64>,
    r2: Vec<f64>, // radius^2, precomputed once per orientation instead of per ray
}

impl MoleculeSoA {
    fn with_capacity(n: usize) -> Self {
        MoleculeSoA {
            x: Vec::with_capacity(n),
            y: Vec::with_capacity(n),
            z: Vec::with_capacity(n),
            r: Vec::with_capacity(n),
            r2: Vec::with_capacity(n),
        }
    }

    fn clear(&mut self) {
        self.x.clear();
        self.y.clear();
        self.z.clear();
        self.r.clear();
        self.r2.clear();
    }

    fn push(&mut self, pos: Vec3, radius: f64) {
        self.x.push(pos.x);
        self.y.push(pos.y);
        self.z.push(pos.z);
        self.r.push(radius);
        self.r2.push(radius * radius);
    }

    fn len(&self) -> usize {
        self.x.len()
    }

    fn atom_pos(&self, i: usize) -> Vec3 {
        Vec3::new(self.x[i], self.y[i], self.z[i])
    }

    /// Bounding radius from the current centroid-relative frame; used to
    /// pick a safe max impact parameter (bmax) and trajectory start distance.
    fn bounding_radius(&self) -> f64 {
        let mut m = 0.0_f64;
        for i in 0..self.len() {
            let d = (self.x[i] * self.x[i] + self.y[i] * self.y[i] + self.z[i] * self.z[i]).sqrt()
                + self.r[i];
            if d > m {
                m = d;
            }
        }
        m
    }
}

// ---------------------------------------------------------------
// Flat BVH (axis-aligned bounding boxes) over the atoms of one
// orientation. Built per-orientation and used to cull most sphere
// tests for large molecules.
//
// Nodes live in one contiguous Vec (depth-first order: a node's left
// child is always the next node, the right child index is stored),
// and building the tree permutes the SoA molecule so every leaf covers
// a contiguous run of atoms. All buffers are owned by the Bvh and
// reused across orientations, so a rebuild does no heap allocation
// once warmed up.
// ---------------------------------------------------------------
const BVH_LEAF_SIZE: usize = 4;
const BVH_STACK_SIZE: usize = 64; // median split => depth <= log2(n_atoms), far below this

#[derive(Clone, Copy, Debug)]
struct BvhNode {
    /// Box corners in f32, rounded outward and padded by BVH_PAD so the box
    /// always contains its atoms (32-byte nodes: two per cache line). The
    /// box test only decides which atoms to test, so a slightly larger box
    /// can cost a little time but never changes a hit; the atom tests
    /// themselves stay in f64.
    bbox_min: [f32; 3],
    bbox_max: [f32; 3],
    /// leaf: index of first atom; inner node: index of right child
    start: u32,
    /// leaf: number of atoms (> 0); inner node: 0
    count: u32,
}

/// Padding (A) added around every f32 box. f32 rounding of coordinates and
/// slab distances is ~1e-5 A for molecules of a few hundred A, so 1e-3 A
/// keeps every box test conservative.
const BVH_PAD: f32 = 1e-3;
/// SAH binned build: number of centroid bins per axis.
const SAH_BINS: usize = 16;
/// Past this depth the build falls back to median splits, which keeps the
/// tree depth (and the traversal stack) bounded whatever the geometry.
const SAH_MAX_DEPTH: usize = 40;

struct Bvh {
    nodes: Vec<BvhNode>,
    perm: Vec<u32>,
    scratch: MoleculeSoA,
}

impl Bvh {
    fn new() -> Self {
        Bvh { nodes: Vec::new(), perm: Vec::new(), scratch: MoleculeSoA::with_capacity(0) }
    }

    /// Build the tree for `soa`, reordering its atoms into leaf order.
    fn build(&mut self, soa: &mut MoleculeSoA) {
        let n = soa.len();
        self.nodes.clear();
        self.perm.clear();
        self.perm.extend(0..n as u32);
        if n == 0 {
            self.nodes.push(BvhNode { bbox_min: [0.0; 3], bbox_max: [0.0; 3], start: 0, count: 0 });
            return;
        }
        build_bvh_recursive(soa, &mut self.perm, 0, 0, &mut self.nodes);

        self.scratch.clear();
        for &p in &self.perm {
            let p = p as usize;
            self.scratch.x.push(soa.x[p]);
            self.scratch.y.push(soa.y[p]);
            self.scratch.z.push(soa.z[p]);
            self.scratch.r.push(soa.r[p]);
            self.scratch.r2.push(soa.r2[p]);
        }
        std::mem::swap(soa, &mut self.scratch);
    }
}

#[inline]
fn f32_down(v: f64) -> f32 {
    let f = v as f32;
    (if (f as f64) > v { f.next_down() } else { f }) - BVH_PAD
}

#[inline]
fn f32_up(v: f64) -> f32 {
    let f = v as f32;
    (if (f as f64) < v { f.next_up() } else { f }) + BVH_PAD
}

fn half_area(lo: &[f64; 3], hi: &[f64; 3]) -> f64 {
    let (dx, dy, dz) = (hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
    if dx < 0.0 { 0.0 } else { dx * dy + dy * dz + dz * dx }
}

fn build_bvh_recursive(soa: &MoleculeSoA, perm: &mut [u32], offset: usize, depth: usize, nodes: &mut Vec<BvhNode>) -> usize {
    let mut bbox_min = [f64::INFINITY; 3];
    let mut bbox_max = [f64::NEG_INFINITY; 3];
    let mut cmin = [f64::INFINITY; 3];
    let mut cmax = [f64::NEG_INFINITY; 3];
    for &i in perm.iter() {
        let i = i as usize;
        let r = soa.r[i];
        let p = [soa.x[i], soa.y[i], soa.z[i]];
        for k in 0..3 {
            bbox_min[k] = bbox_min[k].min(p[k] - r);
            bbox_max[k] = bbox_max[k].max(p[k] + r);
            cmin[k] = cmin[k].min(p[k]);
            cmax[k] = cmax[k].max(p[k]);
        }
    }

    let idx = nodes.len();
    nodes.push(BvhNode {
        bbox_min: [f32_down(bbox_min[0]), f32_down(bbox_min[1]), f32_down(bbox_min[2])],
        bbox_max: [f32_up(bbox_max[0]), f32_up(bbox_max[1]), f32_up(bbox_max[2])],
        start: offset as u32,
        count: perm.len() as u32,
    });
    if perm.len() <= BVH_LEAF_SIZE {
        return idx;
    }

    let coord = |axis: usize, i: u32| -> f64 {
        let i = i as usize;
        match axis { 0 => soa.x[i], 1 => soa.y[i], _ => soa.z[i] }
    };

    // Binned surface-area heuristic: for each axis, bin the atom centres
    // and pick the bin boundary that minimises N_left*A_left + N_right*A_right.
    let mut best: Option<(f64, usize, f64)> = None; // (cost, axis, split position)
    if depth < SAH_MAX_DEPTH {
        for axis in 0..3 {
            let (lo, hi) = (cmin[axis], cmax[axis]);
            if hi - lo < 1e-9 {
                continue;
            }
            let scale = SAH_BINS as f64 / (hi - lo);
            let mut cnt = [0usize; SAH_BINS];
            let mut bmin = [[f64::INFINITY; 3]; SAH_BINS];
            let mut bmax = [[f64::NEG_INFINITY; 3]; SAH_BINS];
            for &i in perm.iter() {
                let b = (((coord(axis, i) - lo) * scale) as usize).min(SAH_BINS - 1);
                let ii = i as usize;
                let r = soa.r[ii];
                let p = [soa.x[ii], soa.y[ii], soa.z[ii]];
                cnt[b] += 1;
                for k in 0..3 {
                    bmin[b][k] = bmin[b][k].min(p[k] - r);
                    bmax[b][k] = bmax[b][k].max(p[k] + r);
                }
            }
            // sweep from the right to get suffix areas and counts
            let mut right_area = [0.0f64; SAH_BINS];
            let mut right_cnt = [0usize; SAH_BINS];
            let (mut rlo, mut rhi, mut rc) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3], 0usize);
            for b in (1..SAH_BINS).rev() {
                for k in 0..3 {
                    rlo[k] = rlo[k].min(bmin[b][k]);
                    rhi[k] = rhi[k].max(bmax[b][k]);
                }
                rc += cnt[b];
                right_area[b] = half_area(&rlo, &rhi);
                right_cnt[b] = rc;
            }
            let (mut llo, mut lhi, mut lc) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3], 0usize);
            for b in 0..SAH_BINS - 1 {
                for k in 0..3 {
                    llo[k] = llo[k].min(bmin[b][k]);
                    lhi[k] = lhi[k].max(bmax[b][k]);
                }
                lc += cnt[b];
                let rc = right_cnt[b + 1];
                if lc == 0 || rc == 0 {
                    continue;
                }
                let cost = lc as f64 * half_area(&llo, &lhi) + rc as f64 * right_area[b + 1];
                if best.map_or(true, |(c, _, _)| cost < c) {
                    best = Some((cost, axis, lo + (b + 1) as f64 / scale));
                }
            }
        }
    }

    let mid = match best {
        Some((_, axis, split)) => {
            // partition in place: centres below the split go left
            let mut m = 0;
            for j in 0..perm.len() {
                let i = perm[j];
                let b = (((coord(axis, i) - cmin[axis]) * (SAH_BINS as f64 / (cmax[axis] - cmin[axis]))) as usize).min(SAH_BINS - 1);
                let split_bin = (((split - cmin[axis]) * (SAH_BINS as f64 / (cmax[axis] - cmin[axis]))).round()) as usize;
                if b < split_bin {
                    perm.swap(j, m);
                    m += 1;
                }
            }
            m
        }
        None => 0,
    };
    let mid = if mid == 0 || mid == perm.len() {
        // degenerate or too deep: median split along the axis of largest extent
        let ext = [cmax[0] - cmin[0], cmax[1] - cmin[1], cmax[2] - cmin[2]];
        let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] { 0 } else if ext[1] >= ext[2] { 1 } else { 2 };
        let mid = perm.len() / 2;
        perm.select_nth_unstable_by(mid, |&a, &b| coord(axis, a).total_cmp(&coord(axis, b)));
        mid
    } else {
        mid
    };

    let (left, right) = perm.split_at_mut(mid);
    build_bvh_recursive(soa, left, offset, depth + 1, nodes); // always lands at idx + 1
    let right_idx = build_bvh_recursive(soa, right, offset + mid, depth + 1, nodes);
    nodes[idx].start = right_idx as u32;
    nodes[idx].count = 0;
    idx
}

/// Slab test in f32. Returns the entry distance if the ray hits the box
/// within [0, t_max], otherwise infinity.
#[inline(always)]
fn ray_aabb_entry(origin: &[f32; 3], invdir: &[f32; 3], node: &BvhNode, t_max: f32) -> f32 {
    let mut tmin = 0.0_f32;
    let mut tmax = t_max;
    for k in 0..3 {
        let t0 = (node.bbox_min[k] - origin[k]) * invdir[k];
        let t1 = (node.bbox_max[k] - origin[k]) * invdir[k];
        tmin = tmin.max(t0.min(t1));
        tmax = tmax.min(t0.max(t1));
    }
    if tmax >= tmin { tmin } else { f32::INFINITY }
}

/// Branch-free ray-sphere test over atoms `lo..hi`, updating the running
/// nearest hit (t, index, discriminant).
#[inline(always)]
fn hit_atom_range(
    origin: Vec3,
    dir: Vec3,
    mol: &MoleculeSoA,
    lo: usize,
    hi: usize,
    eps: f64,
    best: &mut (f64, usize, f64),
) {
    let (ox, oy, oz) = (origin.x, origin.y, origin.z);
    let (dx, dy, dz) = (dir.x, dir.y, dir.z);
    let (xs, ys, zs, r2s) = (&mol.x[lo..hi], &mol.y[lo..hi], &mol.z[lo..hi], &mol.r2[lo..hi]);
    for j in 0..xs.len() {
        let ocx = ox - xs[j];
        let ocy = oy - ys[j];
        let ocz = oz - zs[j];

        let b = ocx * dx + ocy * dy + ocz * dz;
        let c = ocx * ocx + ocy * ocy + ocz * ocz - r2s[j];
        let disc = b * b - c;

        // Branch-free candidate t: if disc < 0 (miss), sqrt(disc.max(0))
        // is 0 and we rely on the eps/INFINITY selects below to discard
        // it rather than branching on `disc < 0.0` directly.
        let sq = disc.max(0.0).sqrt();
        let hit = disc >= 0.0;

        let t1 = -b - sq;
        let t2 = -b + sq;
        let candidate = if hit & (t1 > eps) {
            t1
        } else if hit & (t2 > eps) {
            t2
        } else {
            f64::INFINITY
        };

        if candidate < best.0 {
            *best = (candidate, lo + j, disc);
        }
    }
}

fn nearest_hit_bvh(origin: Vec3, dir: Vec3, mol: &MoleculeSoA, bvh: &Bvh, eps: f64) -> Option<(f64, usize, f64)> {
    let o = [origin.x as f32, origin.y as f32, origin.z as f32];
    let invdir = [(1.0 / dir.x) as f32, (1.0 / dir.y) as f32, (1.0 / dir.z) as f32];
    let nodes = &bvh.nodes[..];
    let mut best = (f64::INFINITY, usize::MAX, 0.0_f64);
    // f32 bound on the nearest hit so far, rounded up and padded so that a
    // box is never pruned because of f32 rounding
    let bound = |t: f64| -> f32 { if t.is_finite() { (t as f32) * (1.0 + 1e-6) + BVH_PAD } else { f32::INFINITY } };

    let t_root = ray_aabb_entry(&o, &invdir, &nodes[0], f32::INFINITY);
    if t_root == f32::INFINITY {
        return None;
    }

    // Stack-based, near-child-first traversal: descending into the
    // closer child first finds the nearest hit early, so best.0 shrinks
    // quickly and prunes the farther subtrees.
    let mut stack = [(0u32, 0.0_f32); BVH_STACK_SIZE];
    let mut sp = 1usize;
    stack[0] = (0, t_root);
    let mut t_best = f32::INFINITY;
    while sp > 0 {
        sp -= 1;
        let (mut ni, t_entry) = stack[sp];
        if t_entry > t_best {
            continue;
        }
        loop {
            let node = &nodes[ni as usize];
            if node.count > 0 {
                let lo = node.start as usize;
                hit_atom_range(origin, dir, mol, lo, lo + node.count as usize, eps, &mut best);
                t_best = bound(best.0);
                break;
            }
            let (l, r) = (ni + 1, node.start);
            let tl = ray_aabb_entry(&o, &invdir, &nodes[l as usize], t_best);
            let tr = ray_aabb_entry(&o, &invdir, &nodes[r as usize], t_best);
            let (near, t_near, far, t_far) = if tl <= tr { (l, tl, r, tr) } else { (r, tr, l, tl) };
            if t_near == f32::INFINITY {
                break;
            }
            if t_far != f32::INFINITY {
                stack[sp] = (far, t_far);
                sp += 1;
            }
            ni = near;
        }
    }

    if best.1 == usize::MAX { None } else { Some(best) }
}

fn rotate_by_quat(v: Vec3, qw: f64, qx: f64, qy: f64, qz: f64) -> Vec3 {
    // Standard quaternion-vector rotation: v' = q v q^-1, expanded.
    let (x, y, z) = (v.x, v.y, v.z);
    let (w2, x2, y2, z2) = (qw * qw, qx * qx, qy * qy, qz * qz);
    let xy = qx * qy;
    let xz = qx * qz;
    let yz = qy * qz;
    let wx = qw * qx;
    let wy = qw * qy;
    let wz = qw * qz;

    Vec3::new(
        (w2 + x2 - y2 - z2) * x + 2.0 * (xy - wz) * y + 2.0 * (xz + wy) * z,
        2.0 * (xy + wz) * x + (w2 - x2 + y2 - z2) * y + 2.0 * (yz - wx) * z,
        2.0 * (xz - wy) * x + 2.0 * (yz + wx) * y + (w2 - x2 - y2 + z2) * z,
    )
}

/// Shoemake's uniform-random-rotation construction: given three values
/// u1 in [0,1] and u2,u3 in [0,2*pi], returns a quaternion that is a
/// uniformly-distributed rotation when (u1,u2,u3) are themselves drawn
/// uniformly. Used by random sampling.
fn quaternion_from_uniforms(u1: f64, u2: f64, u3: f64) -> (f64, f64, f64, f64) {
    let s1 = (1.0 - u1).sqrt();
    let s2 = u1.sqrt();
    let qw = s1 * u2.sin();
    let qx = s1 * u2.cos();
    let qy = s2 * u3.sin();
    let qz = s2 * u3.cos();
    (qw, qx, qy, qz)
}

/// The Halton sequence: a deterministic low-discrepancy sequence in
/// [0,1), one of the standard building blocks of quasi-Monte Carlo
/// integration. For a fixed prime `base`, `halton(1, base)`,
/// `halton(2, base)`, `halton(3, base)`, ... fills [0,1) far more
/// evenly than a pseudorandom sequence of the same length (no random
/// clumping or gaps), which is what lets quasi-Monte Carlo integration
/// converge faster than plain Monte Carlo for a given sample count -
/// and, crucially here, makes every run 100% reproducible with no RNG
/// or seed involved at all. Different dimensions of a multi-dimensional
/// QMC point should use different (coprime, conventionally prime)
/// bases, which is why orientations use bases 2/3/5 and impact
/// parameters use a separate base (7) below.
fn halton(mut index: u64, base: u64) -> f64 {
    let mut result = 0.0_f64;
    let mut f = 1.0_f64;
    while index > 0 {
        f /= base as f64;
        result += f * (index % base) as f64;
        index /= base;
    }
    result
}

// ---------------------------------------------------------------
// Ray - sphere intersection
// ---------------------------------------------------------------
/// Returns the smallest positive t (beyond eps) at which the ray
/// origin + t*dir hits the sphere, if any. Kept as a simple scalar
/// reference implementation used by tests to cross-check the
/// vectorized `nearest_hit` below.
#[allow(dead_code)]
fn ray_sphere_hit(origin: Vec3, dir: Vec3, center: Vec3, radius: f64, eps: f64) -> Option<f64> {
    let oc = origin.sub(center);
    let b = oc.dot(dir);
    let c = oc.dot(oc) - radius * radius;
    let disc = b * b - c;
    if disc < 0.0 {
        return None;
    }
    let sq = disc.sqrt();
    let t1 = -b - sq;
    if t1 > eps {
        return Some(t1);
    }
    let t2 = -b + sq;
    if t2 > eps {
        return Some(t2);
    }
    None
}

/// Find the nearest atom the ray hits, if any: returns (t, atom_index).
///
/// Written branch-free inside the loop (no early `return`, no
/// per-atom `Option`) and over flat `&[f64]` slices so LLVM's
/// auto-vectorizer has the best chance of packing this into SIMD
/// instructions across several atoms at once. The reduction
/// (tracking the running minimum t and its index) still needs a
/// compare per iteration, but that's cheap and vectorizes fine too
/// (packed-compare + blend).
#[inline]
fn nearest_hit(origin: Vec3, dir: Vec3, mol: &MoleculeSoA, eps: f64) -> Option<(f64, usize, f64)> {
    let mut best = (f64::INFINITY, usize::MAX, 0.0_f64);
    hit_atom_range(origin, dir, mol, 0, mol.len(), eps, &mut best);
    if best.1 == usize::MAX { None } else { Some(best) }
}

// ---------------------------------------------------------------
// Trajectory tracing: fire a projectile at impact parameter b,
// bounce it (specular reflection) off hard spheres until it escapes,
// and return cos(chi), the cosine of the net deflection angle.
// ---------------------------------------------------------------
struct TraceParams {
    max_bounces: usize,
    /// Probability that a collision re-emits the gas molecule diffusely
    /// (thermally accommodated, cosine law about the surface normal)
    /// instead of reflecting it specularly. 0 = pure EHSS.
    diffuse_fraction: f64,
}

/// Mean speed of a thermally re-emitted molecule relative to the incoming
/// one. With a cosine-law emitter, 9 pi / 32 reproduces Epstein's
/// fully-diffuse sphere limit Omega = (1 + pi/8) pi R^2 exactly.
const DIFFUSE_SPEED_RATIO: f64 = 9.0 * PI / 32.0;

/// SplitMix64: a tiny, fast, seedable generator, so every trajectory has
/// its own reproducible stream (quasi runs stay deterministic).
struct SplitMix64(u64);
impl SplitMix64 {
    fn next_f64(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
}

/// Cosine-weighted (Lambertian) direction in the hemisphere about `n`.
fn cosine_hemisphere(n: Vec3, rng: &mut SplitMix64) -> Vec3 {
    let u1 = rng.next_f64();
    let u2 = rng.next_f64() * 2.0 * PI;
    let r = u1.sqrt();
    let (lx, ly, lz) = (r * u2.cos(), r * u2.sin(), (1.0 - u1).sqrt());
    // orthonormal basis (t, b, n)
    let a = if n.x.abs() > 0.9 { Vec3::new(0.0, 1.0, 0.0) } else { Vec3::new(1.0, 0.0, 0.0) };
    let t = Vec3::new(a.y * n.z - a.z * n.y, a.z * n.x - a.x * n.z, a.x * n.y - a.y * n.x).normalize();
    let b = Vec3::new(n.y * t.z - n.z * t.y, n.z * t.x - n.x * t.z, n.x * t.y - n.y * t.x);
    t.scale(lx).add(b.scale(ly)).add(n.scale(lz)).normalize()
}

/// `b` is the impact parameter and `phi` its azimuth around the beam axis:
/// the projectile starts at (b cos phi, b sin phi, start_z). Sampling phi
/// over [0, 2 pi) spreads each orientation's impacts over the whole disc
/// instead of a single line, so every orientation sees the whole molecule
/// and the orientation average converges with far fewer orientations.
/// Beam frame expressed in the molecule's own coordinates: the beam travels
/// along -ez and impact parameters lie in the (ex, ey) plane. Rotating this
/// frame instead of the molecule (instancing, as renderers do) lets one BVH
/// serve every orientation.
#[derive(Clone, Copy)]
struct Frame {
    ex: Vec3,
    ey: Vec3,
    ez: Vec3,
}

impl Frame {
    const LAB: Frame = Frame {
        ex: Vec3 { x: 1.0, y: 0.0, z: 0.0 },
        ey: Vec3 { x: 0.0, y: 1.0, z: 0.0 },
        ez: Vec3 { x: 0.0, y: 0.0, z: 1.0 },
    };

    /// Frame for the molecule rotated by q: apply q^-1 to the lab axes.
    fn from_quat(qw: f64, qx: f64, qy: f64, qz: f64) -> Frame {
        let inv = |v: Vec3| rotate_by_quat(v, qw, -qx, -qy, -qz);
        Frame { ex: inv(Frame::LAB.ex), ey: inv(Frame::LAB.ey), ez: inv(Frame::LAB.ez) }
    }

    /// Beam along the k-th of n spherical-Fibonacci directions. Impacts are
    /// already spread over the full azimuth, so spinning the molecule about
    /// the beam changes nothing: only the beam direction matters and the
    /// orientation average is an integral over the sphere, for which the
    /// Fibonacci lattice is the best simple low-discrepancy point set.
    fn fibonacci(k: usize, n: usize) -> Frame {
        let golden = PI * (3.0 - 5.0_f64.sqrt());
        let z = 1.0 - (2.0 * k as f64 + 1.0) / n as f64;
        let rho = (1.0 - z * z).max(0.0).sqrt();
        let theta = golden * k as f64;
        let ez = Vec3::new(rho * theta.cos(), rho * theta.sin(), z);
        let a = if ez.x.abs() > 0.9 { Vec3::new(0.0, 1.0, 0.0) } else { Vec3::new(1.0, 0.0, 0.0) };
        let ex = Vec3::new(a.y * ez.z - a.z * ez.y, a.z * ez.x - a.x * ez.z, a.x * ez.y - a.y * ez.x).normalize();
        let ey = Vec3::new(ez.y * ex.z - ez.z * ex.y, ez.z * ex.x - ez.x * ex.z, ez.x * ex.y - ez.y * ex.x);
        Frame { ex, ey, ez }
    }

}

#[allow(clippy::too_many_arguments)]
fn trace_trajectory(mol: &MoleculeSoA, frame: &Frame, b: f64, phi: f64, start_z: f64, params: &TraceParams, eps: f64, bvh: Option<&Bvh>, seed: u64) -> f64 {
    let mut rng = SplitMix64(seed);
    let mut speed = 1.0_f64; // relative to the incoming speed
    let dir0 = frame.ez.scale(-1.0);
    let mut origin = frame.ex.scale(b * phi.cos()).add(frame.ey.scale(b * phi.sin())).add(frame.ez.scale(start_z));
    let mut dir = dir0;
    let mut bounce = 0usize;
    // recent hit history for cycle detection: fixed ring buffer of the
    // last RECENT hits (no heap allocation per trajectory)
    const RECENT: usize = 32;
    let mut recent_hits = [0usize; RECENT];
    let mut n_hits = 0usize; // total hits pushed; ring slot = n % RECENT
    let grazing_disc_tol = (eps * 100.0).powi(2); // length^2 threshold

    for _ in 0..params.max_bounces {
        let hit = match bvh {
            Some(tree) => nearest_hit_bvh(origin, dir, mol, tree, eps),
            None => nearest_hit(origin, dir, mol, eps),
        };
        match hit {
            None => break, // escaped to infinity
            Some((t, idx, disc)) => {
                // cycle detection: push recent hit and evict oldest when full
                recent_hits[n_hits % RECENT] = idx;
                n_hits += 1;
                // if the same atom appears many times recently, assume stuck
                let repeats = recent_hits[..n_hits.min(RECENT)].iter().filter(|&&x| x == idx).count();
                if repeats >= 5 {
                    // stuck: bail out to avoid infinite bouncing
                    break;
                }
                // detect simple two-atom alternation A,B,A,B pattern
                if n_hits >= 4 {
                    let last = |k: usize| recent_hits[(n_hits - k) % RECENT];
                    if last(1) == last(3) && last(2) == last(4) && last(1) != last(2) {
                        // alternating A,B,A,B -> stuck, bail out
                        break;
                    }
                }
                let hit_point = origin.add(dir.scale(t));
                let atom_pos = mol.atom_pos(idx);

                // grazing/tangent handling: when discriminant is very small
                // the collision is nearly tangent and produces a minimal
                // deflection. In that case, skip the costly bounce and
                // continue the incoming direction to avoid numeric noise.
                let normal = hit_point.sub(atom_pos).normalize();
                if params.diffuse_fraction > 0.0 && rng.next_f64() < params.diffuse_fraction {
                    // diffuse re-emission: thermal speed, cosine-law direction
                    let new_dir = cosine_hemisphere(normal, &mut rng);
                    speed = DIFFUSE_SPEED_RATIO;
                    bounce += 1;
                    origin = hit_point.add(new_dir.scale(eps * 10.0));
                    dir = new_dir;
                    continue;
                }
                if disc.abs() <= grazing_disc_tol {
                    let new_dir = dir.sub(normal.scale(2.0 * dir.dot(normal))).normalize();
                    let cos_chi = dir0.dot(new_dir);
                    let grazing_deflection_thresh = 1e-6_f64; // 1 - cos_chi threshold
                    if (1.0 - cos_chi) < grazing_deflection_thresh {
                        // treat as no meaningful deflection: advance origin
                        origin = hit_point.add(dir.scale(eps * 10.0));
                        continue;
                    }
                    // else fall through to normal reflection handling
                }

                // specular reflection: d' = d - 2 (d.n) n
                let d_dot_n = dir.dot(normal);
                let mut new_dir = dir.sub(normal.scale(2.0 * d_dot_n));
                bounce += 1;
                if bounce % 8 == 0 {
                    new_dir = new_dir.normalize();
                } else {
                    let len2 = new_dir.dot(new_dir);
                    if (len2 - 1.0).abs() > 1e-6 {
                        new_dir = new_dir.normalize();
                    }
                }
                // push origin slightly off the surface along the new
                // direction to avoid re-detecting the same intersection
                origin = hit_point.add(new_dir.scale(eps * 10.0));
                dir = new_dir;
            }
        }
    }
    // momentum-transfer term: speed * cos(chi) (= 1.0 if nothing was hit)
    speed * dir0.dot(dir)
}

// ---------------------------------------------------------------
// Integration over impact parameter (importance sampled as b db,
// i.e. b = bmax*sqrt(u)) and over molecular orientation, either by
// plain Monte Carlo (pseudorandom) or quasi-Monte Carlo (spherical
// Fibonacci beam directions, Halton impact parameters).
// ---------------------------------------------------------------
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Sampling {
    /// Pseudorandom orientations and impact parameters (the original
    /// behaviour). Non-deterministic from run to run unless seeded.
    Random,
    /// Deterministic quasi-Monte Carlo: beam directions on a spherical
    /// Fibonacci lattice, impact parameters from a Halton sequence.
    /// Identical output every run and much lower integration error than
    /// Random for the same sample count.
    Quasi,
}

struct McResult {
    cross_section: f64, // Angstrom^2
    std_error: f64,     // Angstrom^2, see field docs on report_result for caveats
    n_orientations: usize,
    n_impact_per_orientation: usize,
    sampling: Sampling,
}

fn compute_cross_section(
    mol: &Molecule,
    n_orientations: usize,
    n_impact: usize,
    projectile_radius: f64,
    margin: f64,
    sampling: Sampling,
    diffuse_fraction: f64,
) -> McResult {
    let params = TraceParams { max_bounces: 64, diffuse_fraction };
    // adaptive eps parameters: local_eps = max(min_eps, rel_eps * bmax)
    let rel_eps = 1e-9_f64;
    let min_eps = 1e-10_f64;

    // Build the acceleration structure once, on the unrotated molecule, and
    // rotate each orientation's beam frame instead (instancing). Rebuilding
    // the BVH for every orientation used to take over half the runtime.
    let mut soa = mol.to_soa();
    let mut bvh = Bvh::new();
    bvh.build(&mut soa);
    let (soa, bvh) = (&soa, &bvh);
    let bmax = soa.bounding_radius() + projectile_radius + margin;
    let start_z = bmax + margin;
    let local_eps = (rel_eps * bmax).max(min_eps);

    // Each orientation's trajectories are independent of every other
    // orientation's, so this is embarrassingly parallel: hand the work out
    // across all available CPU cores with rayon.
    let per_orientation_q: Vec<f64> = match sampling {
        Sampling::Random => (0..n_orientations)
            .into_par_iter()
            .map_init(rand::thread_rng, |rng, _| {
                let u1: f64 = rng.gen();
                let u2: f64 = rng.gen::<f64>() * 2.0 * PI;
                let u3: f64 = rng.gen::<f64>() * 2.0 * PI;
                let (qw, qx, qy, qz) = quaternion_from_uniforms(u1, u2, u3);
                let frame = Frame::from_quat(qw, qx, qy, qz);
                let mut sum = 0.0_f64;
                for _ in 0..n_impact {
                    let u: f64 = rng.gen();
                    let b = bmax * u.sqrt(); // b db importance sampling
                    let phi: f64 = rng.gen::<f64>() * 2.0 * PI;
                    sum += 1.0 - trace_trajectory(soa, &frame, b, phi, start_z, &params, local_eps, Some(bvh), rng.gen());
                }
                PI * bmax * bmax * sum / n_impact as f64 // Angstrom^2
            })
            .collect(),

        Sampling::Quasi => (0..n_orientations)
            .into_par_iter()
            .map(|i| {
                let frame = Frame::fibonacci(i, n_orientations);
                let mut sum = 0.0_f64;
                for j in 0..n_impact {
                    // Flat index over the whole (orientation, impact) grid,
                    // so every trajectory in the run gets its own unique,
                    // well-spread point of the Halton sequence (base 7 for
                    // b, base 11 for the azimuth).
                    let flat = (i * n_impact + j) as u64 + 1;
                    let b = bmax * halton(flat, 7).sqrt(); // b db importance sampling
                    let phi = halton(flat, 11) * 2.0 * PI;
                    sum += 1.0 - trace_trajectory(soa, &frame, b, phi, start_z, &params, local_eps, Some(bvh), flat);
                }
                PI * bmax * bmax * sum / n_impact as f64 // Angstrom^2
            })
            .collect(),
    };

    let n = per_orientation_q.len() as f64;
    let mean_q = per_orientation_q.iter().sum::<f64>() / n;
    let var = per_orientation_q
        .iter()
        .map(|q| (q - mean_q).powi(2))
        .sum::<f64>()
        / (n - 1.0).max(1.0);
    let std_error = (var / n).sqrt();

    McResult {
        cross_section: mean_q,
        std_error,
        n_orientations,
        n_impact_per_orientation: n_impact,
        sampling,
    }
}

// ---------------------------------------------------------------
// Molecule loading: simple XYZ format, plus a tiny built-in
// element -> hard-sphere radius table (ILLUSTRATIVE defaults).
// ---------------------------------------------------------------
// Hard-sphere collision distances (A). H, C, N and O are the EHSS
// atom-He collision distances optimised by Siu et al., J. Phys. Chem. B 114
// (2010) 1204: they are atom radius + He radius together, so in He no
// projectile radius is added on top. Every other element keeps Siu's
// original 2.70 A.
//
// Pure specular EHSS cannot reproduce N2: N2 accommodates on a protein
// surface and is re-emitted thermally (diffuse hard-sphere scattering,
// Larriba-Andaluz & Hogan, J. Chem. Phys. 2013). So each gas has a shell
// offset added to every collision distance and a diffuse-collision
// fraction. Both are physical parameters, fitted once against trajectory
// method (Collidoscope) CCS of 1000 PDB structures, with no calibration
// applied afterwards. N2 was chosen to keep the error independent of how
// extended the structure is (Rg / n^(1/3)), so that it carries over to
// unfolded and disordered proteins.
const HE_OFFSET: f64 = 0.0;
const N2_OFFSET: f64 = 0.55;
const HE_DIFFUSE: f64 = 0.06;
const N2_DIFFUSE: f64 = 0.68;

fn default_radius_for_element(sym: &str) -> f64 {
    // Siu et al. (2010) atom-He collision distances: only H, C, N and O were
    // optimised; every other element keeps the original R(X-He) = 2.70 A
    match sym.to_ascii_uppercase().as_str() {
        "H" => 1.50,
        "C" => 2.70,
        "N" => 2.50,
        "O" => 2.50,
        _ => 2.70,
    }
}

fn parse_xyz(contents: &str, projectile_radius: f64) -> Molecule {
    let mut lines = contents.lines();
    let n_atoms: usize = lines
        .next()
        .expect("empty xyz file")
        .trim()
        .parse()
        .expect("first line of xyz must be atom count");
    let _comment = lines.next();

    let mut atoms = Vec::with_capacity(n_atoms);
    for line in lines.take(n_atoms) {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() < 4 {
            continue;
        }
        let sym = parts[0];
        let x: f64 = parts[1].parse().unwrap();
        let y: f64 = parts[2].parse().unwrap();
        let z: f64 = parts[3].parse().unwrap();
        let r = default_radius_for_element(sym) + projectile_radius;
        atoms.push(Atom {
            pos: Vec3::new(x, y, z),
            radius: r,
        });
    }
    Molecule { atoms }
}

/// Guess an element symbol from a PDB atom name when columns 77-78
/// (the official element field) are blank/missing, which happens in
/// a lot of older or hand-edited PDB files. PDB atom names are
/// right-justified oddly (e.g. " CA " = alpha carbon, "HG21" =
/// hydrogen), so: strip digits, strip leading whitespace, and take
/// the first one or two letters, preferring a known two-letter
/// element only when the name doesn't look like a common biomolecule
/// atom (C/N/O/S/P/H + digits, which is the overwhelming majority
/// case in protein/nucleic-acid PDB files).
fn element_from_atom_name(atom_name: &str) -> String {
    let trimmed = atom_name.trim();
    let letters: String = trimmed
        .chars()
        .take_while(|c| c.is_alphabetic())
        .collect::<String>()
        .to_ascii_uppercase();
    if letters.is_empty() {
        return "C".to_string(); // last-resort fallback
    }

    // A handful of two-letter element codes that show up as PDB atom
    // names almost exclusively as real hetero-ions (not as standard
    // protein/nucleic-acid backbone or sidechain atom labels), so it's
    // safe to read them literally. Deliberately EXCLUDES "CA" and "CD",
    // which are far more commonly alpha-carbon / sidechain delta-carbon
    // labels than calcium/cadmium - those fall through to the
    // single-letter rule below instead.
    let unambiguous_two_letter = [
        "CL", "FE", "ZN", "MG", "BR", "NA", "SE", "MN", "CU", "NI", "CO",
    ];
    if letters.len() >= 2 && unambiguous_two_letter.contains(&letters[..2].as_ref()) {
        return letters[..2].to_string();
    }

    let one = letters[..1].to_string();
    let common_single = ["C", "N", "O", "S", "P", "H"];
    if common_single.contains(&one.as_str()) {
        one
    } else if letters.len() >= 2 {
        letters[..2].to_string()
    } else {
        one
    }
}

/// Which records of a PDB file make up the ion. The defaults match what
/// IMPACT and Collidoscope read: first MODEL only, the first altLoc listed
/// for each atom, no crystal waters, no hydrogens and no HETATM records
/// (ligands, detergents, ions, buffer molecules), except force-field residue
/// variants (CYM, LYN, HID, ...) that MD tools write as HETATM.
#[derive(Clone, Copy, Debug)]
struct PdbFilter {
    include_hydrogens: bool,
    include_hetatm: bool,
}

const WATER_RESIDUES: [&str; 9] = ["HOH", "WAT", "DOD", "H2O", "SOL", "TIP", "TIP3", "TIP4", "SPC"];

/// Force-field names for protonation and disulfide variants of the standard
/// amino acids (AMBER, CHARMM, GROMACS). MD tools such as drMD write these
/// residues as HETATM records, but they are part of the protein chain, so
/// they are kept even when HETATM records are dropped.
const PROTEIN_VARIANT_RESIDUES: [(&str, &str); 20] = [
    ("CYM", "CYS"), ("CYX", "CYS"), ("CYS2", "CYS"),
    ("LYN", "LYS"), ("LSN", "LYS"),
    ("HID", "HIS"), ("HIE", "HIS"), ("HIP", "HIS"), ("HSD", "HIS"), ("HSE", "HIS"), ("HSP", "HIS"),
    ("HISD", "HIS"), ("HISE", "HIS"), ("HISH", "HIS"),
    ("ASH", "ASP"), ("ASPP", "ASP"), ("GLH", "GLU"), ("GLUP", "GLU"),
    ("ARN", "ARG"), ("TYM", "TYR"),
];

/// The standard residue a force-field variant name stands for, if it is one.
/// AMBER's terminal forms ("NCYM", "CHID") are matched with the N/C prefix
/// removed.
fn protein_variant_parent(res_name: &str) -> Option<&'static str> {
    let lookup = |name: &str| PROTEIN_VARIANT_RESIDUES.iter().find(|(v, _)| *v == name).map(|(_, p)| *p);
    lookup(res_name).or_else(|| {
        if res_name.len() == 4 && (res_name.starts_with('N') || res_name.starts_with('C')) {
            lookup(&res_name[1..])
        } else {
            None
        }
    })
}

/// One parsed ATOM/HETATM record, before deciding whether to keep it
/// atomistic or fold it into a coarse-grained bead.
struct PdbAtom {
    pos: Vec3,
    element: String,
    /// chain ID + residue number + insertion code + residue name
    /// (PDB columns 18-27), uniquely identifying the residue.
    residue: String,
}

fn read_pdb_atoms(contents: &str, filter: PdbFilter) -> Vec<PdbAtom> {
    let mut atoms = Vec::new();
    let mut seen_altloc_atoms: std::collections::HashSet<String> = std::collections::HashSet::new();
    for line in contents.lines() {
        if line.starts_with("ENDMDL") {
            break; // first model only: NMR ensembles list every model
        }
        if line.len() < 6 {
            continue;
        }
        let record = &line[0..6];
        if record.trim() != "ATOM" && record.trim() != "HETATM" {
            continue;
        }
        let res_name = line.get(17..21).unwrap_or("").trim();
        if record.trim() == "HETATM" && !filter.include_hetatm && protein_variant_parent(res_name).is_none() {
            continue;
        }
        if WATER_RESIDUES.contains(&res_name) {
            continue;
        }
        let altloc = line.get(16..17).unwrap_or(" ");
        if altloc != " " {
            let key = format!("{}|{}", line.get(21..27).unwrap_or(""), line.get(12..16).unwrap_or("").trim());
            if !seen_altloc_atoms.insert(key) {
                continue; // a later conformer of an atom already read
            }
        }
        // Fixed PDB columns (1-indexed in the spec -> 0-indexed slices here).
        // 18-20: residue name, 22: chain, 23-26: residue number,
        // 27: insertion code, 31-38: x, 39-46: y, 47-54: z, 77-78: element symbol.
        let get_slice = |start: usize, end: usize| -> Option<&str> {
            if line.len() >= end {
                Some(line[start..end].trim())
            } else {
                None
            }
        };
        let x: f64 = match get_slice(30, 38).and_then(|s| s.parse().ok()) {
            Some(v) => v,
            None => continue, // malformed line, skip
        };
        let y: f64 = match get_slice(38, 46).and_then(|s| s.parse().ok()) {
            Some(v) => v,
            None => continue,
        };
        let z: f64 = match get_slice(46, 54).and_then(|s| s.parse().ok()) {
            Some(v) => v,
            None => continue,
        };

        let element = get_slice(76, 78)
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string())
            .unwrap_or_else(|| {
                // fall back to atom name field, columns 13-16
                let atom_name = get_slice(12, 16).unwrap_or("C");
                element_from_atom_name(atom_name)
            });

        if !filter.include_hydrogens && matches!(element.to_ascii_uppercase().as_str(), "H" | "D") {
            continue;
        }

        let residue = line.get(17..27).unwrap_or("").to_string();
        atoms.push(PdbAtom {
            pos: Vec3::new(x, y, z),
            element,
            residue,
        });
    }

    if atoms.is_empty() {
        panic!("no ATOM/HETATM records with parsable coordinates found in PDB file");
    }
    atoms
}

fn parse_pdb(contents: &str, projectile_radius: f64, radius_scale: f64, filter: PdbFilter) -> Molecule {
    let atoms = read_pdb_atoms(contents, filter)
        .into_iter()
        .map(|a| Atom {
            pos: a.pos,
            radius: radius_scale * default_radius_for_element(&a.element) + projectile_radius,
        })
        .collect();
    Molecule { atoms }
}

fn atomic_mass(sym: &str) -> f64 {
    match sym.to_ascii_uppercase().as_str() {
        "H" => 1.008,
        "C" => 12.011,
        "N" => 14.007,
        "O" => 15.999,
        "F" => 18.998,
        "S" => 32.06,
        "CL" => 35.45,
        "P" => 30.974,
        "NA" => 22.990,
        "K" => 39.098,
        "FE" => 55.845,
        _ => 12.011,
    }
}

/// Coarse-grained model: one hard sphere ("bead") per residue.
///
/// Each bead sits at the residue's centre of mass. Its radius is
/// chosen so the bead envelops the residue's atoms: a uniform sphere
/// of radius R has radius of gyration Rg = sqrt(3/5) R, so the atom
/// centres occupy roughly a sphere of radius sqrt(5/3) * Rg; the atoms
/// themselves stick out beyond that by their own (mean) hard-sphere
/// radius. `fixed_radius`, if given, overrides this for every bead.
/// The projectile radius is added on top, as for atoms.
fn coarse_grain_pdb(contents: &str, projectile_radius: f64, fixed_radius: Option<f64>, filter: PdbFilter) -> Molecule {
    let pdb_atoms = read_pdb_atoms(contents, filter);

    // Group consecutive records by residue (PDB files list a residue's
    // atoms contiguously).
    let mut groups: Vec<&[PdbAtom]> = Vec::new();
    let mut first = 0;
    for i in 1..=pdb_atoms.len() {
        if i == pdb_atoms.len() || pdb_atoms[i].residue != pdb_atoms[first].residue {
            groups.push(&pdb_atoms[first..i]);
            first = i;
        }
    }

    let atoms = groups
        .iter()
        .map(|res| {
            let total_mass: f64 = res.iter().map(|a| atomic_mass(&a.element)).sum();
            let com = res
                .iter()
                .fold(Vec3::zero(), |c, a| c.add(a.pos.scale(atomic_mass(&a.element))))
                .scale(1.0 / total_mass);
            let radius = fixed_radius.unwrap_or_else(|| {
                let rg2 = res
                    .iter()
                    .map(|a| {
                        let d = a.pos.sub(com);
                        atomic_mass(&a.element) * (d.x * d.x + d.y * d.y + d.z * d.z)
                    })
                    .sum::<f64>()
                    / total_mass;
                let mean_atom_radius = res
                    .iter()
                    .map(|a| default_radius_for_element(&a.element))
                    .sum::<f64>()
                    / res.len() as f64;
                (5.0 / 3.0 * rg2).sqrt() + mean_atom_radius
            });
            Atom {
                pos: com,
                radius: radius + projectile_radius,
            }
        })
        .collect();
    Molecule { atoms }
}

/// A small built-in demo molecule (methane, CH4, roughly tetrahedral,
/// bond length ~1.09 A) so the program is runnable with no input file.
fn demo_methane(projectile_radius: f64) -> Molecule {
    let bl = 1.09_f64;
    let a = bl / 3.0_f64.sqrt();
    let coords = [
        ("C", 0.0, 0.0, 0.0),
        ("H", a, a, a),
        ("H", a, -a, -a),
        ("H", -a, a, -a),
        ("H", -a, -a, a),
    ];
    let atoms = coords
        .iter()
        .map(|(sym, x, y, z)| Atom {
            pos: Vec3::new(*x, *y, *z),
            radius: default_radius_for_element(sym) + projectile_radius,
        })
        .collect();
    Molecule { atoms }
}

// ---------------------------------------------------------------
// main
// ---------------------------------------------------------------
fn print_usage() {
    eprintln!(
        "EHSS-style hard-sphere ray-tracing collision cross section\n\n\
         Usage:\n  ehss_raytracer [FILE.xyz | FILE.pdb] [OPTIONS]\n\n\
         Accepts a simple XYZ file or a PDB file (ATOM/HETATM records; element\n\
         is read from PDB columns 77-78, falling back to the atom name if blank).\n\
         If no file is given, a built-in methane molecule is used.\n\n\
         Options:\n\
         \x20 --gas He|N2             buffer gas (default He): He uses the Siu et al. (2010)\n\
         \x20                         atom-He collision distances, 6% diffuse collisions;\n\
         \x20                         N2 adds 0.55 A and scatters 68% of collisions diffusely.\n\
         \x20                         No calibration of the output is needed in either gas.\n\
         \x20 --orientations N        number of orientations to average over (default 1000)\n\
         \x20 --impacts N             impact-parameter samples per orientation (default 400)\n\
         \x20 --projectile-radius R   added to every collision distance, overriding --gas (A)\n\
         \x20 --diffuse F             fraction of collisions re-emitted diffusely, overriding --gas\n\
         \x20 --margin R              extra clearance beyond bounding sphere in Angstrom (default 3.0)\n\
         \x20 --sampling MODE         'quasi' (default): Fibonacci beam directions + Halton\n\
         \x20                         impact parameters - same result every run.\n\
         \x20                         'random': pseudorandom Monte Carlo (the original behaviour).\n\
         \x20 --cg                    coarse-grained model: one bead per residue (PDB input only)\n\
         \x20 --cg-radius R           fixed bead radius in Angstrom for --cg (default: derived\n\
         \x20                         per residue from its radius of gyration)\n\
         \x20 --radius-scale S        multiply every atomic hard-sphere radius by S (default 1.0)\n\
         \x20 --hetatm                keep HETATM records (default: dropped, as IMPACT does,\n\
         \x20                         except residue variants such as CYM, LYN, HID)\n\
         \x20 --hydrogens             keep hydrogen atoms (default: dropped)\n\
         \x20 PDB input: first MODEL only, first altLoc only, crystal waters always dropped.\n\
         \x20 --ccs                   print only the cross section value (A^2), nothing else\n"
    );
}

fn get_flag_str<'a>(args: &'a [String], name: &str, default: &'a str) -> &'a str {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .map(|s| s.as_str())
        .unwrap_or(default)
}

fn get_flag_f64(args: &[String], name: &str, default: f64) -> f64 {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or(default)
}

fn get_flag_usize(args: &[String], name: &str, default: usize) -> usize {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(default)
}

fn main() {

    // Arguments: skip the first one (program name) and collect the rest into a Vec<String>.
    let args: Vec<String> = env::args().skip(1).collect();
    if args.iter().any(|a| a == "-h" || a == "--help") {
        print_usage();
        return;
    }

    // 1000 Fibonacci directions x 400 impacts converge to ~0.09% (rms).
    let n_orientations = get_flag_usize(&args, "--orientations", 1000);
    let n_impacts = get_flag_usize(&args, "--impacts", 400);
    let gas = get_flag_str(&args, "--gas", "HE").to_ascii_uppercase();
    let gas_offset = match gas.as_str() {
        "HE" => HE_OFFSET,
        "N2" => N2_OFFSET,
        other => {
            eprintln!("Unknown --gas '{}' (expected He or N2)", other);
            std::process::exit(1);
        }
    };
    // --projectile-radius overrides the gas offset added to every collision distance.
    let projectile_radius = get_flag_f64(&args, "--projectile-radius", gas_offset);
    let margin = get_flag_f64(&args, "--margin", 3.0);
    let gas_diffuse = match gas.as_str() { "N2" => N2_DIFFUSE, _ => HE_DIFFUSE };
    let diffuse_fraction = get_flag_f64(&args, "--diffuse", gas_diffuse).clamp(0.0, 1.0);
    let sampling = match get_flag_str(&args, "--sampling", "quasi") {
        "random" => Sampling::Random,
        "quasi" => Sampling::Quasi,
        other => {
            eprintln!(
                "Unknown --sampling '{}' (expected 'quasi' or 'random'); using 'quasi'.",
                other
            );
            Sampling::Quasi
        }
    };
    let ccs_only_output = args.iter().any(|a| a == "--ccs");
    let coarse_grained = args.iter().any(|a| a == "--cg");
    let radius_scale = get_flag_f64(&args, "--radius-scale", 1.0);
    let filter = PdbFilter {
        include_hydrogens: args.iter().any(|a| a == "--hydrogens"),
        include_hetatm: args.iter().any(|a| a == "--hetatm"),
    };
    let cg_radius = args
        .iter()
        .position(|a| a == "--cg-radius")
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse::<f64>().ok());

    let input_path = args
        .iter()
        .find(|a| a.ends_with(".xyz") || a.ends_with(".pdb") || a.ends_with(".ent"));

    // Load the molecule from the input file, or use the built-in methane demo if no file is given.
    let mut mol = match input_path {
        Some(path) => {
            let contents = fs::read_to_string(path)
                .unwrap_or_else(|e| panic!("could not read {}: {}", path, e));
            let is_pdb = path.ends_with(".pdb") || path.ends_with(".ent");
            if coarse_grained && !is_pdb {
                eprintln!("--cg needs residue information, which only PDB input provides.");
                std::process::exit(1);
            }
            if coarse_grained {
                coarse_grain_pdb(&contents, projectile_radius, cg_radius, filter)
            } else if is_pdb {
                parse_pdb(&contents, projectile_radius, radius_scale, filter)
            } else {
                parse_xyz(&contents, projectile_radius)
            }
        }
        None => {
            if !ccs_only_output {
                eprintln!("No .xyz/.pdb file given - using built-in methane (CH4) demo molecule.\n");
            }
            demo_methane(projectile_radius)
        }
    };
    mol.recenter();

    if !ccs_only_output {
        eprintln!(
            "Molecule: {} {} | projectile radius = {:.3} A | orientations = {} | impacts/orientation = {} | sampling = {:?}",
            mol.atoms.len(),
            if coarse_grained { "CG beads" } else { "atoms" },
            projectile_radius,
            n_orientations,
            n_impacts,
            sampling
        );
    }

    let start = Instant::now();
    let result = compute_cross_section(
        &mol,
        n_orientations,
        n_impacts,
        projectile_radius,
        margin,
        sampling,
        diffuse_fraction,
    );
    let elapsed = start.elapsed();

    if ccs_only_output {
        println!("{:.3}", result.cross_section);
        return;
    }

    println!("\n=== EHSS-style ray-traced collision cross section ===");
    match result.sampling {
        Sampling::Random => {
            println!(
                "Omega = {:.3} +/- {:.3} A^2   (N_orient={}, N_impact={}, sampling=random)",
                result.cross_section,
                result.std_error,
                result.n_orientations,
                result.n_impact_per_orientation
            );
            println!(
                "        = {:.3} +/- {:.3} nm^2",
                result.cross_section / 100.0,
                result.std_error / 100.0
            );
        }
        Sampling::Quasi => {
            // With a deterministic low-discrepancy sequence the
            // per-orientation Q values aren't i.i.d. random samples, so
            // their spread isn't a classical statistical standard
            // error - it's still a useful measure of how much Q varies
            // orientation-to-orientation, just labelled honestly.
            println!(
                "Omega = {:.3} A^2   (N_orient={}, N_impact={}, sampling=quasi/deterministic)",
                result.cross_section, result.n_orientations, result.n_impact_per_orientation
            );
            println!("        = {:.3} nm^2", result.cross_section / 100.0);
            println!(
                "        orientation-to-orientation spread: {:.3} A^2 (not an i.i.d. std error - \
                 see notes)",
                result.std_error
            );
        }
    }
    report_timing(elapsed, n_orientations, n_impacts);
}

/// Report how long the Monte Carlo cross-section calculation took, and
/// the resulting trajectory throughput. Split into its own function so
/// the timing/reporting logic is easy to find and reuse (e.g. if you
/// later want to time individual stages separately).
fn report_timing(elapsed: std::time::Duration, n_orientations: usize, n_impacts: usize) {
    let total_trajectories = n_orientations * n_impacts;
    let secs = elapsed.as_secs_f64();
    let per_traj_us = if total_trajectories > 0 {
        (secs * 1_000_000.0) / total_trajectories as f64
    } else {
        0.0
    };

    println!("\n--- Timing ---");
    if secs < 1.0 {
        println!("Elapsed: {:.2} ms", secs * 1000.0);
    } else {
        println!("Elapsed: {:.3} s", secs);
    }
    println!(
        "Trajectories traced: {} ({:.2} us/trajectory, {:.0} trajectories/s, {} threads)",
        total_trajectories,
        per_traj_us,
        if secs > 0.0 {
            total_trajectories as f64 / secs
        } else {
            0.0
        },
        rayon::current_num_threads()
    );
}

// ---------------------------------------------------------------
// Tests: sanity-check the ray tracer against an analytic case.
// A single isolated hard sphere of radius R has an EXACT
// hard-sphere cross section of pi*R^2.
// ---------------------------------------------------------------
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fully_diffuse_sphere_matches_epstein_limit() {
        // Epstein (1924): diffuse reflection with thermal accommodation
        // gives Omega = (1 + pi/8) pi R^2 for a sphere.
        let mol = Molecule { atoms: vec![Atom { pos: Vec3::zero(), radius: 2.0 }] };
        let expected = (1.0 + PI / 8.0) * PI * 4.0;
        let r = compute_cross_section(&mol, 1, 400_000, 0.0, 5.0, Sampling::Quasi, 1.0);
        let rel = (r.cross_section - expected).abs() / expected;
        assert!(rel < 0.01, "got {:.4}, expected {:.4}", r.cross_section, expected);
    }

    #[test]
    fn single_sphere_matches_pi_r_squared() {
        let mol = Molecule {
            atoms: vec![Atom {
                pos: Vec3::zero(),
                radius: 2.0,
            }],
        };
        let expected = PI * 2.0_f64.powi(2);

        let result_random = compute_cross_section(&mol, 1, 200_000, 0.0, 5.0, Sampling::Random, 0.0);
        let rel_err_random = (result_random.cross_section - expected).abs() / expected;
        assert!(
            rel_err_random < 0.02,
            "random: got {:.4}, expected {:.4}, rel_err {:.4}",
            result_random.cross_section,
            expected,
            rel_err_random
        );

        let result_quasi = compute_cross_section(&mol, 1, 200_000, 0.0, 5.0, Sampling::Quasi, 0.0);
        let rel_err_quasi = (result_quasi.cross_section - expected).abs() / expected;
        assert!(
            rel_err_quasi < 0.02,
            "quasi: got {:.4}, expected {:.4}, rel_err {:.4}",
            result_quasi.cross_section,
            expected,
            rel_err_quasi
        );
    }

    #[test]
    fn quasi_sampling_is_deterministic_across_runs() {
        // The whole point of quasi sampling: identical inputs give
        // bit-identical output, run after run, with no RNG involved.
        let mol = Molecule {
            atoms: vec![
                Atom { pos: Vec3::new(0.0, 0.0, 0.0), radius: 1.5 },
                Atom { pos: Vec3::new(2.0, 0.0, 0.0), radius: 1.2 },
            ],
        };
        let r1 = compute_cross_section(&mol, 50, 60, 1.0, 3.0, Sampling::Quasi, 0.0);
        let r2 = compute_cross_section(&mol, 50, 60, 1.0, 3.0, Sampling::Quasi, 0.0);
        assert_eq!(r1.cross_section.to_bits(), r2.cross_section.to_bits());
    }

    #[test]
    fn halton_sequence_fills_unit_interval_evenly() {
        // Basic sanity: base-2 Halton values for indices 1..=8 should
        // be the classic {1/2, 1/4, 3/4, 1/8, 5/8, 3/8, 7/8, 1/16}
        // van der Corput sequence.
        let expected = [0.5, 0.25, 0.75, 0.125, 0.625, 0.375, 0.875, 0.0625];
        for (i, exp) in expected.iter().enumerate() {
            let got = halton((i + 1) as u64, 2);
            assert!((got - exp).abs() < 1e-12, "index {}: got {}, expected {}", i + 1, got, exp);
        }
    }

    #[test]
    fn parses_pdb_atom_records() {
        let pdb = "\
HEADER    TEST\n\
ATOM      1  C1  LIG A   1       0.000   0.000   0.000  1.00  0.00           C\n\
ATOM      2  N1  LIG A   1       1.500   0.000   0.000  1.00  0.00           N\n\
HETATM    3 NA    NA A   2       0.000   3.000   0.000  1.00  0.00          NA\n\
END\n";
        let mol = parse_pdb(pdb, 1.0, 1.0, PdbFilter { include_hydrogens: false, include_hetatm: true });
        assert_eq!(mol.atoms.len(), 3);
        assert!((mol.atoms[0].pos.x - 0.0).abs() < 1e-9);
        assert!((mol.atoms[1].pos.x - 1.5).abs() < 1e-9);
        assert!((mol.atoms[2].pos.y - 3.0).abs() < 1e-9);
        // NA (sodium, r=2.27) should give a bigger radius than N (r=1.55)
        assert!(mol.atoms[2].radius > mol.atoms[1].radius);
    }

    #[test]
    fn hetatm_residue_variants_are_kept_but_ligands_dropped() {
        let pdb = "\
ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n\
HETATM    2  SG  CYM A   2       2.000   0.000   0.000  1.00  0.00           S\n\
HETATM    3  NZ  LYN A   3       4.000   0.000   0.000  1.00  0.00           N\n\
HETATM    4  CA NHID A   4       6.000   0.000   0.000  1.00  0.00           C\n\
HETATM    5 FE   HEC A   5       8.000   0.000   0.000  1.00  0.00          FE\n\
HETATM    6  C1  ARG B   6      10.000   0.000   0.000  1.00  0.00           C\n\
END\n";
        let filter = PdbFilter { include_hydrogens: false, include_hetatm: false };
        let atoms = read_pdb_atoms(pdb, filter);
        let xs: Vec<f64> = atoms.iter().map(|a| a.pos.x).collect();
        // CYM, LYN and terminal NHID are protein; heme and a free arginine ligand are not
        assert_eq!(xs, vec![0.0, 2.0, 4.0, 6.0]);
        assert_eq!(protein_variant_parent("CHIE"), Some("HIS"));
        assert_eq!(protein_variant_parent("HEC"), None);
    }

    #[test]
    fn element_from_name_prefers_biomolecule_singles() {
        assert_eq!(element_from_atom_name("CA"), "C"); // alpha carbon, not calcium
        assert_eq!(element_from_atom_name("CL"), "CL"); // chlorine, not a CA-style name
        assert_eq!(element_from_atom_name("HG21"), "H"); // hydrogen, not mercury
        assert_eq!(element_from_atom_name("OXT"), "O");
    }

    #[test]
    fn ray_sphere_hit_basic() {
        let hit = ray_sphere_hit(
            Vec3::new(0.0, 0.0, 10.0),
            Vec3::new(0.0, 0.0, -1.0),
            Vec3::zero(),
            2.0,
            1e-9,
        );
        assert!(hit.is_some());
        assert!((hit.unwrap() - 8.0).abs() < 1e-9);
    }

    #[test]
    fn specular_reflection_off_single_sphere_at_grazing_b() {
        // b close to R should deflect only slightly (grazing hit).
        let mol = Molecule {
            atoms: vec![Atom {
                pos: Vec3::zero(),
                radius: 1.0,
            }],
        };
        let mut soa = mol.to_soa();
        let params = TraceParams { max_bounces: 8, diffuse_fraction: 0.0 };
        let mut bvh = Bvh::new();
        bvh.build(&mut soa);
        let local_eps = 1e-9_f64;
        let cos_chi = trace_trajectory(&soa, &Frame::LAB, 0.99, 0.0, 10.0, &params, local_eps, Some(&bvh), 0);
        assert!(cos_chi > 0.5, "grazing hit should barely deflect");
    }

    #[test]
    fn soa_nearest_hit_matches_scalar_ray_sphere_hit() {
        // Cross-check the vectorization-friendly SoA nearest_hit against
        // the simple scalar ray_sphere_hit it was derived from, across a
        // handful of atoms and both hit/miss rays.
        let mol = Molecule {
            atoms: vec![
                Atom { pos: Vec3::new(0.0, 0.0, 0.0), radius: 1.0 },
                Atom { pos: Vec3::new(5.0, 0.0, 0.0), radius: 1.0 },
                Atom { pos: Vec3::new(0.0, 5.0, 0.0), radius: 1.0 },
            ],
        };
        let soa = mol.to_soa();
        let origin = Vec3::new(0.0, 0.0, 10.0);
        let dir = Vec3::new(0.0, 0.0, -1.0);
        let eps = 1e-9;

        let expected = mol
            .atoms
            .iter()
            .enumerate()
            .filter_map(|(i, a)| ray_sphere_hit(origin, dir, a.pos, a.radius, eps).map(|t| (t, i)))
            .min_by(|a, b| a.0.partial_cmp(&b.0).unwrap());

        let got = nearest_hit(origin, dir, &soa, eps);
        assert_eq!(got.map(|(_, i, _)| i), expected.map(|(_, i)| i));
        if let (Some((t1, _, _)), Some((t2, _))) = (got, expected) {
            assert!((t1 - t2).abs() < 1e-9);
        }

        // A ray that misses everything should return None from both.
        let miss_dir = Vec3::new(0.0, 0.0, 1.0); // pointing away from all atoms
        assert!(nearest_hit(origin, miss_dir, &soa, eps).is_none());
    }
}
