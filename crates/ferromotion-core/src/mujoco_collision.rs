//! **MuJoCo's collision pipeline for primitives, as MuJoCo computes it** — the contacts that feed
//! [`crate::solve_contacts_mujoco`], ported routine for routine from `engine_collision_primitive.c`,
//! `engine_collision_box.c` and `engine_collision_driver.c` (MuJoCo 3.13), and pinned against `mj_forward`.
//!
//! What a MuJoCo contact is: a point `pos` **halfway between the two surfaces**, a signed `dist` (negative
//! when penetrating), a frame whose first axis is the normal **from geom 1 toward geom 2**, and the solver
//! parameters of the pair. The pair's parameters come from the two geoms by [`contact_param`]: the higher
//! `priority` wins outright; at equal priority `condim` is the max, `friction` the element-wise max, and
//! `solref`/`solimp` are mixed by `solmix` weights (direct negative `solref` takes the min instead).
//! A pair is a candidate only if its `contype`/`conaffinity` bitmasks cross ([`can_collide`]), the bodies
//! are not welded together, not both dof-less, and not parent and child unless `filterparent` is disabled
//! ([`filter_body_pair`]). Detection uses `margin + gap`; the contact is then **excluded** from the solver
//! when `dist ≥ margin` ([`set_contact`]), so `gap` is a band in which contacts are found but not acted on.
//!
//! Routines carried: plane–{sphere, capsule, cylinder, box}, sphere–{sphere, capsule, cylinder, box},
//! capsule–capsule and MuJoCo's own SAT box–box with its clipped-face multi-contact (up to 8) and its
//! numerical tolerances. Not carried, by name: capsule–box, ellipsoid pairs, height fields, and every
//! mesh pair — MuJoCo runs those through its native GJK/EPA with multi-contact perturbation, whose exact
//! contact sets this crate's own GJK/EPA do not reproduce; a plane–mesh first contact IS carried, because it
//! is a support query any correct hull gives the same answer to.
//!
//! Every expected number in the tests is MuJoCo 3.13.0's (`scripts/mujoco_collision_probe.py`).

use nalgebra::{Matrix3, Vector3};

const MINVAL: f64 = 1e-15;
const MAXVAL: f64 = 1e10;

/// A geom's world pose as MuJoCo holds it: `geom_xpos` and `geom_xmat` (columns are the geom's axes).
#[derive(Clone, Copy, Debug)]
pub struct GeomPose {
    pub pos: Vector3<f64>,
    pub mat: Matrix3<f64>,
}

impl GeomPose {
    /// The geom's local z axis in the world (a plane's normal, a capsule's or cylinder's axis).
    pub fn axis(&self) -> Vector3<f64> {
        self.mat.column(2).into()
    }
}

/// MuJoCo geom types, in MuJoCo's enum order — the pair routines take the lower type first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum GeomType {
    Plane = 0,
    HField = 1,
    Sphere = 2,
    Capsule = 3,
    Ellipsoid = 4,
    Cylinder = 5,
    Box = 6,
    Mesh = 7,
}

/// A raw contact before the pair's parameters are attached (`mjPreContact`).
#[derive(Clone, Copy, Debug)]
pub struct PreContact {
    /// Signed distance, negative when penetrating.
    pub dist: f64,
    /// Halfway between the two surfaces.
    pub pos: Vector3<f64>,
    /// From geom 1 toward geom 2.
    pub normal: Vector3<f64>,
    /// A preferred first tangent (a capsule's axis); zero when the routine states none.
    pub tangent: Vector3<f64>,
}

fn pre(dist: f64, pos: Vector3<f64>, normal: Vector3<f64>, tangent: Vector3<f64>) -> PreContact {
    PreContact { dist, pos, normal, tangent }
}

// ------------------------------------------------------------------------------------------------
// primitive pair routines (engine_collision_primitive.c)
// ------------------------------------------------------------------------------------------------

/// `mjraw_PlaneSphere`: `r2` is the sphere's radius.
pub fn plane_sphere(margin: f64, p1: &GeomPose, p2: &GeomPose, r2: f64) -> Option<PreContact> {
    let n = p1.axis();
    let cdist = dot3(&(p2.pos - p1.pos), &n);
    if cdist > margin + r2 {
        return None;
    }
    let dist = cdist - r2;
    Some(pre(dist, p2.pos + n * (-dist / 2.0 - r2), n, Vector3::zeros()))
}

/// `mjraw_SphereSphere`.
pub fn sphere_sphere(margin: f64, p1: &GeomPose, r1: f64, p2: &GeomPose, r2: f64) -> Option<PreContact> {
    let dif = p1.pos - p2.pos;
    let cdist_sqr = dot3(&dif, &dif);
    // `64156abe`: `(margin + r1) + r2`, then `dist = (sqrt - r1) - r2`.
    let min_dist = if contract_off() { (margin + r1) + r2 } else { margin + r1 + r2 };
    if cdist_sqr > min_dist * min_dist {
        return None;
    }
    let dist = if contract_off() { (cdist_sqr.sqrt() - r1) - r2 } else { cdist_sqr.sqrt() - r1 - r2 };
    let mut normal = p2.pos - p1.pos;
    let len = if contract_off() { ((normal.x * normal.x + normal.y * normal.y) + normal.z * normal.z).sqrt() } else { dot3(&normal, &normal).sqrt() };
    normalize3_mj(&mut normal);
    if len < MINVAL {
        // coincident centres: the cross product of the two z axes, or +x when they are parallel too
        let (a1, a2) = (p1.axis(), p2.axis());
        normal = if contract_off() {
            Vector3::new(a1.y * a2.z - a1.z * a2.y, a1.z * a2.x - a1.x * a2.z, a1.x * a2.y - a1.y * a2.x)
        } else {
            Vector3::new(a1.y.mul_add(a2.z, -(a1.z * a2.y)), a1.z.mul_add(a2.x, -(a1.x * a2.z)), a1.x.mul_add(a2.y, -(a1.y * a2.x)))
        };
        normalize3_mj(&mut normal);
    }
    // witness: `normal * ((dist * 0.5) + r1) + pos1`
    let pos = if contract_off() {
        let s = dist * 0.5 + r1;
        normal * s + p1.pos
    } else {
        normal * (r1 + dist / 2.0) + p1.pos
    };
    Some(pre(dist, pos, normal, Vector3::zeros()))
}

/// `mjc_PlaneCapsule`: `size2 = (radius, half-length)`; each end cap is a plane–sphere test and the
/// capsule's axis is the preferred tangent.
pub fn plane_capsule(margin: f64, p1: &GeomPose, p2: &GeomPose, size2: [f64; 2]) -> Vec<PreContact> {
    let axis = p2.axis();
    let seg = axis * size2[1];
    let mut out = Vec::with_capacity(2);
    for end in [p2.pos + seg, p2.pos - seg] {
        let ep = GeomPose { pos: end, mat: p2.mat };
        if let Some(mut c) = plane_sphere(margin, p1, &ep, size2[0]) {
            c.tangent = axis;
            out.push(c);
        }
    }
    out
}

/// `mjraw_SphereCapsule`: the sphere against the nearest point of the capsule's segment.
pub fn sphere_capsule(margin: f64, p1: &GeomPose, r1: f64, p2: &GeomPose, size2: [f64; 2]) -> Option<PreContact> {
    let axis = p2.axis();
    let x = dot3(&axis, &(p1.pos - p2.pos)).clamp(-size2[1], size2[1]);
    let near = GeomPose { pos: axis * x + p2.pos, mat: p2.mat };
    sphere_sphere(margin, p1, r1, &near, size2[0])
}

/// `mju_clip(x, +0, 1)` as `5491d70f` schedules it: `minsd` against 1, then
/// `cmpltsd` against `+0`. `-0 < +0` is false, so a negative zero inside the
/// interval keeps its sign bit.
fn clip_unit(x: f64) -> f64 {
    if x < 0.0 { 0.0 } else if x > 1.0 { 1.0 } else { x }
}

/// `xorpd` with the `-0` mask at `478d90`.
fn neg_bit(x: f64) -> f64 {
    f64::from_bits(x.to_bits() ^ 0x8000_0000_0000_0000)
}

/// Packed cross of `ab × cd` in `mjc_segWeights`: the xy pair is
/// `[cd.z·ab.y − ab.z·cd.y, cd.x·ab.z − ab.x·cd.z]` and z is `cd.y·ab.x − ab.y·cd.x`.
fn cross_ab_cd(ab: [f64; 3], cd: [f64; 3]) -> [f64; 3] {
    [cd[2] * ab[1] - ab[2] * cd[1], cd[0] * ab[2] - ab[0] * cd[2], cd[1] * ab[0] - ab[1] * cd[0]]
}

/// Packed cross of `cd × ca`: `[ca.z·cd.y − cd.z·ca.y, ca.x·cd.z − cd.x·ca.z]`,
/// z `ca.y·cd.x − cd.y·ca.x`.
fn cross_cd_ca(cd: [f64; 3], ca: [f64; 3]) -> [f64; 3] {
    [ca[2] * cd[1] - cd[2] * ca[1], ca[0] * cd[2] - cd[0] * ca[2], ca[1] * cd[0] - cd[1] * ca[0]]
}

/// `clampSeg`. An in-range `t` is stored as computed, so `-0` survives.
fn clamp_seg(s: f64, t: f64, s0: f64, s1: f64) -> [f64; 2] {
    if t < 0.0 {
        [clip_unit(s0), 0.0]
    } else if t > 1.0 {
        [clip_unit(s1), 1.0]
    } else {
        [s, t]
    }
}

/// `mjc_segWeights` (`5491d70f` / `4849b2dd`). Weights are in `[0, 1]` along
/// `A→B` and `C→D`. Parallel segments (`det <= (dot1·1e-8)·dot2`) return two pairs.
fn seg_weights_4(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> Vec<[f64; 2]> {
    let sub = |u: [f64; 3], v: [f64; 3]| [u[0] - v[0], u[1] - v[1], u[2] - v[2]];
    let ab = sub(b, a);
    let cd = sub(d, c);
    let ca = sub(a, c);
    let dot = |u: [f64; 3], v: [f64; 3]| (u[2] * v[2]) + (u[0] * v[0] + u[1] * v[1]);
    let dot1 = dot(ab, ab);
    let dot2 = dot(cd, cd);
    let dot3 = dot(cd, ca);
    let dot4 = dot(ab, ca);
    let dot5 = dot(ab, cd);
    if dot1 <= MINVAL && dot2 <= MINVAL {
        return vec![[0.0, 0.0]];
    }
    if dot1 <= MINVAL {
        return vec![[0.0, clip_unit(dot3 / dot2)]];
    }
    if dot2 <= MINVAL {
        return vec![[clip_unit(neg_bit(dot4) / dot1), 0.0]];
    }
    let s0 = neg_bit(dot4) / dot1;
    let s1 = (dot5 - dot4) / dot1;
    let cross = cross_ab_cd(ab, cd);
    let det = dot(cross, cross);
    if det > (dot1 * 1e-8) * dot2 {
        let cross_ca = cross_cd_ca(cd, ca);
        let s = clip_unit(dot(cross, cross_ca) / det);
        let t = (dot3 + dot5 * s) / dot2;
        return vec![clamp_seg(s, t, s0, s1)];
    }
    vec![clamp_seg(0.0, dot3 / dot2, s0, s1), clamp_seg(1.0, (dot3 + dot5) / dot2, s0, s1)]
}

fn arr3(v: Vector3<f64>) -> [f64; 3] {
    [v.x, v.y, v.z]
}

/// `mjraw_CapsuleCapsule` on 4.x: segment endpoints, then `mjc_segWeights`, then
/// one sphere-sphere per weight pair. The witness is `start + w·(end − start)`.
fn capsule_capsule_4(margin: f64, p1: &GeomPose, size1: [f64; 2], p2: &GeomPose, size2: [f64; 2]) -> Vec<PreContact> {
    let axis1 = p1.axis() * size1[1];
    let axis2 = p2.axis() * size2[1];
    let a = p1.pos - axis1;
    let b = p1.pos + axis1;
    let c = p2.pos - axis2;
    let d = p2.pos + axis2;
    let lerp = |start: Vector3<f64>, end: Vector3<f64>, w: f64| start + (end - start) * w;
    seg_weights_4(arr3(a), arr3(b), arr3(c), arr3(d))
        .into_iter()
        .filter_map(|[s, t]| sphere_sphere(margin, &GeomPose { pos: lerp(a, b, s), mat: p1.mat }, size1[0], &GeomPose { pos: lerp(c, d, t), mat: p2.mat }, size2[0]))
        .collect()
}

/// `mjraw_CapsuleCapsule`: closest points of the two segments (two contacts when parallel).
pub fn capsule_capsule(margin: f64, p1: &GeomPose, size1: [f64; 2], p2: &GeomPose, size2: [f64; 2]) -> Vec<PreContact> {
    if crate::fp_contract::oracle_4_0_schedules() {
        return capsule_capsule_4(margin, p1, size1, p2, size2);
    }
    let axis1 = p1.axis() * size1[1];
    let axis2 = p2.axis() * size2[1];
    let dif = p1.pos - p2.pos;
    let raw12 = dot3(&axis1, &axis2);
    let raw_u = dot3(&axis1, &dif);
    let ma = dot3(&axis1, &axis1);
    let mb = -raw12;
    let mc = dot3(&axis2, &axis2);
    let u = -raw_u;
    let v = dot3(&axis2, &dif);
    // `64156abe`: `det = (ma mc) - (mb mb)`, then the numerators from the raw dots.
    let det = if contract_off() { ma * mc - mb * mb } else { ma.mul_add(mc, -(mb * mb)) };
    let ss = |p: Vector3<f64>, q: Vector3<f64>| sphere_sphere(margin, &GeomPose { pos: p, mat: p1.mat }, size1[0], &GeomPose { pos: q, mat: p2.mat }, size2[0]);
    if det.abs() >= MINVAL {
        let mut x1 = if contract_off() { (raw12 * v - mc * raw_u) / det } else { mc.mul_add(u, -(mb * v)) / det };
        let mut x2 = if contract_off() { (v * ma - raw12 * raw_u) / det } else { ma.mul_add(v, -(mb * u)) / det };
        if x1 > 1.0 {
            x1 = 1.0;
            x2 = (v - mb) / mc;
        } else if x1 < -1.0 {
            x1 = -1.0;
            x2 = (v + mb) / mc;
        }
        if x2 > 1.0 {
            x2 = 1.0;
            x1 = ((u - mb) / ma).clamp(-1.0, 1.0);
        } else if x2 < -1.0 {
            x2 = -1.0;
            x1 = ((u + mb) / ma).clamp(-1.0, 1.0);
        }
        return ss(axis1 * x1 + p1.pos, axis2 * x2 + p2.pos).into_iter().collect();
    }
    // parallel: both ends of segment 1 against segment 2, then segment 2's ends against segment 1
    let mut out = Vec::with_capacity(2);
    let x2 = ((v - mb) / mc).clamp(-1.0, 1.0);
    out.extend(ss(p1.pos + axis1, axis2 * x2 + p2.pos));
    let x2 = ((v + mb) / mc).clamp(-1.0, 1.0);
    out.extend(ss(p1.pos - axis1, axis2 * x2 + p2.pos));
    if out.len() >= 2 {
        return out;
    }
    let x1 = ((u - mb) / ma).clamp(-1.0, 1.0);
    out.extend(ss(axis1 * x1 + p1.pos, p2.pos + axis2));
    if out.len() >= 2 {
        return out;
    }
    let x1 = ((u + mb) / ma).clamp(-1.0, 1.0);
    out.extend(ss(axis1 * x1 + p1.pos, p2.pos - axis2));
    out
}

/// `mjc_PlaneCylinder`: `size2 = (radius, half-height)`; up to four contacts on the lower rim.
pub fn plane_cylinder(margin: f64, p1: &GeomPose, p2: &GeomPose, size2: [f64; 2]) -> Vec<PreContact> {
    let normal = p1.axis();
    let mut axis = p2.axis();
    let mut prjaxis = dot3(&normal, &axis);
    if prjaxis > 0.0 {
        axis = -axis;
        prjaxis = -prjaxis;
    }
    let dist0 = dot3(&(p2.pos - p1.pos), &normal);
    // vec = the rim direction most aligned with −normal
    let mut vec = axis * prjaxis - normal;
    let len_sqr = dot3(&vec, &vec);
    if len_sqr >= MINVAL * MINVAL {
        vec *= size2[0] / len_sqr.sqrt();
    } else {
        vec = p2.mat.column(0) * size2[0];
    }
    let prjvec = dot3(&vec, &normal);
    let axis = axis * size2[1];
    prjaxis *= size2[1];
    // `5491d70f` `mji_addToScl3` is `pos + (v·s)`, and `mji_add3` / `mji_addTo3` are
    // separate adds. The published path fuses the scale into the add.
    let four = crate::fp_contract::oracle_4_0_schedules();
    let add3 = |a: Vector3<f64>, b: Vector3<f64>| Vector3::new(a.x + b.x, a.y + b.y, a.z + b.z);
    let sub3 = |a: Vector3<f64>, b: Vector3<f64>| Vector3::new(a.x - b.x, a.y - b.y, a.z - b.z);
    let add_scl = |pos: Vector3<f64>, v: &Vector3<f64>, s: f64| {
        if four {
            Vector3::new(pos.x + v.x * s, pos.y + v.y * s, pos.z + v.z * s)
        } else {
            Vector3::from_fn(|k, _| v[k].mul_add(s, pos[k]))
        }
    };
    let place = |base: Vector3<f64>, d: f64| add_scl(base, &normal, -d * 0.5);
    let mut out = Vec::with_capacity(4);
    let d = dist0 + prjaxis + prjvec;
    if d <= margin {
        let base = if four { add3(add3(p2.pos, vec), axis) } else { p2.pos + vec + axis };
        out.push(pre(d, place(base, d), normal, Vector3::zeros()));
    } else {
        return out;
    }
    let d = dist0 - prjaxis + prjvec;
    if d <= margin {
        let base = if four { sub3(add3(p2.pos, vec), axis) } else { p2.pos + vec - axis };
        out.push(pre(d, place(base, d), normal, Vector3::zeros()));
    }
    let prjvec1 = -prjvec * 0.5;
    let d = dist0 + prjaxis + prjvec1;
    if d <= margin {
        let mut vec1 = if four {
            Vector3::new(vec.y * axis.z - vec.z * axis.y, vec.z * axis.x - vec.x * axis.z, vec.x * axis.y - vec.y * axis.x)
        } else {
            Vector3::new(vec.y.mul_add(axis.z, -(vec.z * axis.y)), vec.z.mul_add(axis.x, -(vec.x * axis.z)), vec.x.mul_add(axis.y, -(vec.y * axis.x)))
        };
        normalize3_mj(&mut vec1);
        vec1 *= size2[0] * 3.0f64.sqrt() / 2.0;
        let side = |signed: Vector3<f64>| {
            if four {
                place(add_scl(add3(signed, axis), &vec, -0.5), d)
            } else {
                add_scl(add_scl(signed + axis, &vec, -0.5), &normal, -d * 0.5)
            }
        };
        out.push(pre(d, side(add3(p2.pos, vec1)), normal, Vector3::zeros()));
        out.push(pre(d, side(sub3(p2.pos, vec1)), normal, Vector3::zeros()));
    }
    out
}

/// `mjc_SphereCylinder`: side, cap or rim, whichever the sphere's centre is nearest.
pub fn sphere_cylinder(margin: f64, p1: &GeomPose, r1: f64, p2: &GeomPose, size2: [f64; 2]) -> Option<PreContact> {
    let (radius, height) = (size2[0], size2[1]);
    let axis = p2.axis();
    let vec = p1.pos - p2.pos;
    let x = dot3(&axis, &vec);
    let a_proj = axis * x;
    let p_proj = vec - a_proj;
    let p_proj_sqr = dot3(&p_proj, &p_proj);
    let mut side = x.abs() < height;
    let mut cap = p_proj_sqr < radius * radius;
    if side && cap {
        // sphere centre inside the cylinder: keep the nearer exit
        if height - x.abs() < radius - p_proj_sqr.sqrt() {
            side = false;
        } else {
            cap = false;
        }
    }
    if side {
        return sphere_sphere(margin, p1, r1, &GeomPose { pos: a_proj + p2.pos, mat: p2.mat }, radius);
    }
    if cap {
        // the cap as a plane facing the sphere, then flip the normal back to geom1 → geom2
        // `mju_addScl3(pos_cap, pos2, axis, ±height)`: fused
        let cap_at = |h: f64| Vector3::from_fn(|k, _| axis[k].mul_add(h, p2.pos[k]));
        let (pos_cap, mat_cap) = if x > 0.0 {
            (cap_at(height), p2.mat)
        } else {
            let m = p2.mat;
            (cap_at(-height), Matrix3::new(-m[(0, 0)], m[(0, 1)], -m[(0, 2)], -m[(1, 0)], m[(1, 1)], -m[(1, 2)], -m[(2, 0)], m[(2, 1)], -m[(2, 2)]))
        };
        let mut c = plane_sphere(margin, &GeomPose { pos: pos_cap, mat: mat_cap }, p1, r1)?;
        c.normal = -c.normal;
        return Some(c);
    }
    // rim: the nearest point of the circular edge, as a zero-radius sphere
    let rim = axis * if x > 0.0 { height } else { -height } + p_proj * (radius / p_proj_sqr.sqrt()) + p2.pos;
    sphere_sphere(margin, p1, r1, &GeomPose { pos: rim, mat: p2.mat }, 0.0)
}

/// `mjc_PlaneBox`: every corner below the plane (at most four), `size2` the half-extents.
pub fn plane_box(margin: f64, p1: &GeomPose, p2: &GeomPose, size2: [f64; 3]) -> Vec<PreContact> {
    let norm = p1.axis();
    let dist = dot3(&(p2.pos - p1.pos), &norm);
    let mut out = Vec::with_capacity(4);
    for i in 0..8 {
        let v = Vector3::new(if i & 1 != 0 { size2[0] } else { -size2[0] }, if i & 2 != 0 { size2[1] } else { -size2[1] }, if i & 4 != 0 { size2[2] } else { -size2[2] });
        let corner = mat_vec(&p2.mat, &v);
        let ldist = dot3(&norm, &corner);
        if dist + ldist > margin || ldist > 0.0 {
            continue;
        }
        let d = dist + ldist;
        out.push(pre(d, corner + p2.pos + norm * (-d / 2.0), norm, Vector3::zeros()));
        if out.len() >= 4 {
            break;
        }
    }
    out
}

/// `mjraw_SphereBox`: the sphere against the nearest point of the box, with MuJoCo's nearest-face rule when
/// the centre is inside.
pub fn sphere_box(margin: f64, p1: &GeomPose, r1: f64, p2: &GeomPose, size2: [f64; 3]) -> Option<PreContact> {
    let center = mat_t_vec(&p2.mat, &(p1.pos - p2.pos));
    let mut clamped = center;
    for i in 0..3 {
        if size2[i] > 0.0 {
            clamped[i] = clamped[i].clamp(-size2[i], size2[i]);
        }
    }
    let mut tmp = clamped - center;
    let mut dist = dot3(&tmp, &tmp).sqrt();
    normalize3_mj(&mut tmp);
    if dist - r1 > margin {
        return None;
    }
    let (pos, normal_local);
    if dist <= MINVAL {
        // centre inside: the nearest face
        let mut closest = (size2[0] + size2[1] + size2[2]) * 2.0;
        let mut k = 0;
        for i in 0..6 {
            let s = if i % 2 == 1 { 1.0 } else { -1.0 };
            let c = (s * size2[i / 2] - center[i / 2]).abs();
            if closest > c {
                closest = c;
                k = i;
            }
        }
        let mut nearest: Vector3<f64> = Vector3::zeros();
        nearest[k / 2] = if k % 2 == 1 { -1.0 } else { 1.0 };
        let f = (r1 - closest) / 2.0;
        // `mji_addToScl3(pos, nearest, (r - closest) / 2)` is `(nearest * f) + center`.
        pos = if contract_off() {
            Vector3::from_fn(|i, _| (nearest[i] * f) + center[i])
        } else {
            Vector3::from_fn(|i, _| nearest[i].mul_add(f, center[i]))
        };
        normal_local = nearest;
        dist = -closest;
    } else {
        // `deepest = (normal * r) + center`, then `pos = (deepest * 0.5) + (clamped * 0.5)`.
        let deepest = if contract_off() {
            Vector3::from_fn(|i, _| (tmp[i] * r1) + center[i])
        } else {
            Vector3::from_fn(|i, _| tmp[i].mul_add(r1, center[i]))
        };
        pos = if contract_off() {
            Vector3::from_fn(|i, _| (deepest[i] * 0.5) + (clamped[i] * 0.5))
        } else {
            Vector3::from_fn(|i, _| deepest[i].mul_add(0.5, clamped[i] * 0.5))
        };
        normal_local = tmp;
    }
    Some(pre(dist - r1, mat_vec(&p2.mat, &pos) + p2.pos, mat_vec(&p2.mat, &normal_local), Vector3::zeros()))
}

// --- box–box (engine_collision_box.c), MuJoCo's double-precision tolerances
const BOXBOX_SEPEPS: f64 = 1e-13;
const BOXBOX_PAREPS: f64 = 1e-16;
const BOXBOX_SGNEPS: f64 = 1e-9;
const BOXBOX_DUPEPS: f64 = 1e-14;
const BOXBOX_EDGEBIAS: f64 = 1e-6;
const BOXBOX_MAXVERT: usize = 12;

fn clip_half_plane(poly: &mut Vec<[f64; 3]>, coord: usize, sign: f64, limit: f64) {
    // `d = sign*coord - limit`, and a crossing is `p + t*(q-p)`.
    let separate = crate::fp_contract::contract_off_line();
    let d: Vec<f64> = poly.iter().map(|p| if separate { sign * p[coord] - limit } else { sign.mul_add(p[coord], -limit) }).collect();
    if d.iter().all(|&x| x <= 0.0) {
        return;
    }
    let mut out: Vec<[f64; 3]> = Vec::with_capacity(BOXBOX_MAXVERT);
    let n = poly.len();
    for k in 0..n {
        let k1 = if k + 1 == n { 0 } else { k + 1 };
        let (dp, dq) = (d[k], d[k1]);
        if dp <= 0.0 && out.len() < BOXBOX_MAXVERT {
            out.push(poly[k]);
        }
        if ((dp < 0.0 && dq > 0.0) || (dp > 0.0 && dq < 0.0)) && out.len() < BOXBOX_MAXVERT {
            let t = dp / (dp - dq);
            let (p, q) = (poly[k], poly[k1]);
            let hit = |k: usize| if separate { p[k] + t * (q[k] - p[k]) } else { t.mul_add(q[k] - p[k], p[k]) };
            out.push([hit(0), hit(1), hit(2)]);
        }
    }
    *poly = out;
}

// The primitive colliders' arithmetic, contracted as clang contracts MuJoCo's C on arm64 (see
// `mujoco_ccd`): the LEFT product of `a*b + c*d` fused, each later product of a chain fused into the sum.

fn contract_off() -> bool {
    crate::fp_contract::contract_off_line()
}

/// `mju_dot3`: `(az bz) + (ax bx + ay by)`.
fn dot3(a: &Vector3<f64>, b: &Vector3<f64>) -> f64 {
    if contract_off() {
        (a.z * b.z) + (a.x * b.x + a.y * b.y)
    } else {
        a.z.mul_add(b.z, a.x.mul_add(b.x, a.y * b.y))
    }
}

/// `mju_mulMatVec3` (`0x14d790`). Rows 0 and 1 are `(m2 vz) + (m0 vx + m1 vy)`,
/// except row 1's pair is `(m11 vy + m10 vx)`. Row 2 is `(m21 vy + m20 vx) + (m22 vz)`.
fn mat_vec(m: &Matrix3<f64>, v: &Vector3<f64>) -> Vector3<f64> {
    if contract_off() {
        Vector3::new(
            (m[(0, 2)] * v.z) + (m[(0, 0)] * v.x + m[(0, 1)] * v.y),
            (m[(1, 2)] * v.z) + (m[(1, 1)] * v.y + m[(1, 0)] * v.x),
            (m[(2, 1)] * v.y + m[(2, 0)] * v.x) + (m[(2, 2)] * v.z),
        )
    } else {
        Vector3::from_fn(|r, _| m[(r, 2)].mul_add(v.z, m[(r, 0)].mul_add(v.x, m[(r, 1)] * v.y)))
    }
}

/// `mju_mulMatTVec3` (`0x14d810`): `(m2 vz) + (m1 vy + m0 vx)` on each column.
fn mat_t_vec(m: &Matrix3<f64>, v: &Vector3<f64>) -> Vector3<f64> {
    if contract_off() {
        mat_t_vec_sep(m, v)
    } else {
        Vector3::from_fn(|c, _| m[(2, c)].mul_add(v.z, m[(0, c)].mul_add(v.x, m[(1, c)] * v.y)))
    }
}

/// `mju_mulMatTMat3` (`0x14d9f0`): `(a2 b2) + (a1 b1 + a0 b0)`.
fn mat_t_mat(a: &Matrix3<f64>, b: &Matrix3<f64>) -> Matrix3<f64> {
    if contract_off() {
        mat_t_mat_sep(a, b)
    } else {
        Matrix3::from_fn(|i, j| a[(2, i)].mul_add(b[(2, j)], a[(0, i)].mul_add(b[(0, j)], a[(1, i)] * b[(1, j)])))
    }
}

/// `mji_mulMatTVec3` as inlined in `mjc_BoxBox` (`64156abe`): `(m2 v2) + (m1 v1 + m0 v0)`.
fn mat_t_vec_sep(m: &Matrix3<f64>, v: &Vector3<f64>) -> Vector3<f64> {
    Vector3::from_fn(|c, _| (m[(2, c)] * v.z) + (m[(1, c)] * v.y + m[(0, c)] * v.x))
}

/// `mju_mulMatTMat3` (`0x14d9f0`): `(a2 b2) + (a1 b1 + a0 b0)` per element of `aᵀ b`.
fn mat_t_mat_sep(a: &Matrix3<f64>, b: &Matrix3<f64>) -> Matrix3<f64> {
    Matrix3::from_fn(|i, j| (a[(2, i)] * b[(2, j)]) + (a[(1, i)] * b[(1, j)] + a[(0, i)] * b[(0, j)]))
}

/// `mju_normalize3`: below `mjMINVAL` the x axis; otherwise multiplied by the reciprocal of the norm.
fn normalize3_mj(v: &mut Vector3<f64>) {
    // `mju_normalize3` sums `(y y + x x) + z z`, not `mju_dot3`.
    let norm = if contract_off() { ((v.y * v.y + v.x * v.x) + v.z * v.z).sqrt() } else { dot3(v, v).sqrt() };
    if norm < MINVAL {
        *v = Vector3::x();
    } else {
        *v *= 1.0 / norm;
    }
}

/// `mjc_BoxBox`: separating-axis test over 15 axes, then either one edge–edge contact or the incident
/// face clipped to the reference face (up to 8 contacts).
pub fn box_box(margin: f64, p1: &GeomPose, size1: [f64; 3], p2: &GeomPose, size2: [f64; 3]) -> Vec<PreContact> {
    let separate = crate::fp_contract::contract_off_line();
    let (pos21, pos12, rot) = if separate {
        (mat_t_vec_sep(&p1.mat, &(p2.pos - p1.pos)), mat_t_vec_sep(&p2.mat, &(p1.pos - p2.pos)), mat_t_mat_sep(&p1.mat, &p2.mat))
    } else {
        (mat_t_vec(&p1.mat, &(p2.pos - p1.pos)), mat_t_vec(&p2.mat, &(p1.pos - p2.pos)), mat_t_mat(&p1.mat, &p2.mat))
    };
    let r = |i: usize, j: usize| rot[(i, j)];
    let rotabs = rot.abs();
    // Face radii and the stored witness depth follow `mjc_BoxBox` in libmujoco 64156abe
    // (`-ffp-contract=off -mno-fma`, recorded in the oracle recipe). Products are separate
    // and sums are left-associated. The published path keeps the fused form.
    let extent = size1[0] + size1[1] + size1[2] + size2[0] + size2[1] + size2[2];
    let septol = if separate { margin + BOXBOX_SEPEPS * extent } else { BOXBOX_SEPEPS.mul_add(extent, margin) };
    let mut sep_best = -MAXVAL;
    let mut code: i32 = -1;
    for i in 0..3 {
        // `radius2 = |R_i0|*s0 + |R_i1|*s1 + |R_i2|*s2`, then `sep = |p| - size - radius2`.
        let radius2 = if separate {
            // `(s2 |R_i2|) + (s0 |R_i0| + s1 |R_i1|)`
            (rotabs[(i, 2)] * size2[2]) + (rotabs[(i, 0)] * size2[0] + rotabs[(i, 1)] * size2[1])
        } else {
            rotabs[(i, 2)].mul_add(size2[2], rotabs[(i, 0)].mul_add(size2[0], rotabs[(i, 1)] * size2[1]))
        };
        let sep = (pos21[i].abs() - size1[i]) - radius2;
        if sep > septol {
            return Vec::new();
        }
        if sep > sep_best {
            sep_best = sep;
            code = i as i32;
        }
    }
    for j in 0..3 {
        let radius1 = if separate {
            // `(s2 |R_2j|) + (s1 |R_1j| + s0 |R_0j|)`
            (rotabs[(2, j)] * size1[2]) + (rotabs[(1, j)] * size1[1] + rotabs[(0, j)] * size1[0])
        } else {
            rotabs[(2, j)].mul_add(size1[2], rotabs[(0, j)].mul_add(size1[0], rotabs[(1, j)] * size1[1]))
        };
        let sep = (pos12[j].abs() - size2[j]) - radius1;
        if sep > septol {
            return Vec::new();
        }
        if sep > sep_best {
            sep_best = sep;
            code = 3 + j as i32;
        }
    }
    let sep_face = sep_best;
    let code_face = code;
    for i in 0..3 {
        for j in 0..3 {
            let (i1, i2) = ((i + 1) % 3, (i + 2) % 3);
            let mut ax1 = -r(i2, j);
            let mut ax2 = r(i1, j);
            // `64156abe` squares the unnegated component second: `(ax2 ax2) + (ax1 ax1)`.
            let norm2 = if separate { ax2 * ax2 + ax1 * ax1 } else { ax1.mul_add(ax1, ax2 * ax2) };
            if norm2 < BOXBOX_PAREPS {
                continue;
            }
            let inv = 1.0 / norm2.sqrt();
            ax1 *= inv;
            ax2 *= inv;
            let radius1 = if separate { size1[i2] * ax2.abs() + size1[i1] * ax1.abs() } else { size1[i1].mul_add(ax1.abs(), size1[i2] * ax2.abs()) };
            let (j1, j2) = ((j + 1) % 3, (j + 2) % 3);
            let a2_1 = if separate { ax2 * r(i2, j1) + ax1 * r(i1, j1) } else { ax1.mul_add(r(i1, j1), ax2 * r(i2, j1)) };
            let a2_2 = if separate { ax2 * r(i2, j2) + ax1 * r(i1, j2) } else { ax1.mul_add(r(i1, j2), ax2 * r(i2, j2)) };
            let radius2 = if separate { size2[j2] * a2_2.abs() + size2[j1] * a2_1.abs() } else { size2[j1].mul_add(a2_1.abs(), size2[j2] * a2_2.abs()) };
            let sep = if separate { (ax2 * pos21[i2] + ax1 * pos21[i1]).abs() - radius1 - radius2 } else { ax1.mul_add(pos21[i1], ax2 * pos21[i2]).abs() - radius1 - radius2 };
            if sep > septol {
                return Vec::new();
            }
            let biased = if separate { (-BOXBOX_EDGEBIAS) * sep.abs() + sep } else { (-BOXBOX_EDGEBIAS).mul_add(sep.abs(), sep) };
            if biased > sep_best && sep > sep_face {
                sep_best = sep;
                code = 6 + 3 * i as i32 + j as i32;
            }
        }
    }
    if code < 0 {
        return Vec::new();
    }
    // the separating axis of an edge pair (i, j), in box1's frame
    let edge_axis = |i: usize, j: usize| -> Vector3<f64> {
        let (i1, i2) = ((i + 1) % 3, (i + 2) % 3);
        let mut axis = Vector3::zeros();
        axis[i1] = -r(i2, j);
        axis[i2] = r(i1, j);
        normalize3_mj(&mut axis);
        axis
    };
    if code >= 6 {
        // an edge axis nearly parallel to the best face normal, and barely better: prefer the face
        let axis = edge_axis(((code - 6) / 3) as usize, ((code - 6) % 3) as usize);
        let face_dot = if code_face < 3 {
            axis[code_face as usize].abs()
        } else {
            let f = (code_face - 3) as usize;
            axis[2].mul_add(r(2, f), axis[0].mul_add(r(0, f), axis[1] * r(1, f))).abs()
        };
        if face_dot > 0.99 && sep_best < 0.05f64.mul_add(sep_face.abs(), sep_face) + MINVAL {
            code = code_face;
        }
    }
    if code >= 6 {
        let i = ((code - 6) / 3) as usize;
        let j = ((code - 6) % 3) as usize;
        let (i1, i2) = ((i + 1) % 3, (i + 2) % 3);
        let (j1, j2) = ((j + 1) % 3, (j + 2) % 3);
        let mut axis = edge_axis(i, j);
        if dot3(&axis, &pos21) < 0.0 {
            axis = -axis;
        }
        let a2 = if separate {
            Vector3::from_fn(|c, _| (axis[2] * r(2, c)) + (axis[1] * r(1, c) + axis[0] * r(0, c)))
        } else {
            Vector3::from_fn(|c, _| axis[2].mul_add(r(2, c), axis[0].mul_add(r(0, c), axis[1] * r(1, c))))
        };
        let ambig = BOXBOX_SGNEPS;
        let amb1: Option<usize> = if axis[i1].abs() < ambig { Some(i1) } else if axis[i2].abs() < ambig { Some(i2) } else { None };
        let amb2: Option<usize> = if a2[j1].abs() < ambig { Some(j1) } else if a2[j2].abs() < ambig { Some(j2) } else { None };
        let d2 = Vector3::new(r(0, j), r(1, j), r(2, j));
        let b = d2[i];
        // `denom = 1 - b*b`, `s = (d1e - b*d2e) / denom`, `t = b*s - d2e`, then `s = d1e + b*t`.
        let denom = if separate { 1.0 - b * b } else { (-b).mul_add(b, 1.0) };
        let (mut w1, mut w2) = (Vector3::zeros(), Vector3::zeros());
        let mut best_d2 = MAXVAL;
        for v1 in 0..if amb1.is_some() { 2 } else { 1 } {
            for v2 in 0..if amb2.is_some() { 2 } else { 1 } {
                let mut c1 = Vector3::zeros();
                c1[i1] = if axis[i1] >= 0.0 { size1[i1] } else { -size1[i1] };
                c1[i2] = if axis[i2] >= 0.0 { size1[i2] } else { -size1[i2] };
                if let (Some(a), 1) = (amb1, v1) {
                    c1[a] = -c1[a];
                }
                let mut cc = Vector3::zeros();
                cc[j1] = if a2[j1] >= 0.0 { -size2[j1] } else { size2[j1] };
                cc[j2] = if a2[j2] >= 0.0 { -size2[j2] } else { size2[j2] };
                if let (Some(a), 1) = (amb2, v2) {
                    cc[a] = -cc[a];
                }
                // `mji_mulMatVec3` then `mji_addTo3`. `64156abe` (`-mno-fma`) sums a row as
                // `(m2 v2) + (m1 v1 + m0 v0)`, then `pos +` that.
                let c2 = if separate {
                    Vector3::from_fn(|r, _| pos21[r] + ((rot[(r, 2)] * cc[2]) + (rot[(r, 1)] * cc[1] + rot[(r, 0)] * cc[0])))
                } else {
                    mat_vec(&rot, &cc) + pos21
                };
                let e = c2 - c1;
                let d1e = e[i];
                let d2e = dot3(&d2, &e);
                let mut s = if denom < MINVAL {
                    0.0
                } else if separate {
                    (d1e - b * d2e) / denom
                } else {
                    (-b).mul_add(d2e, d1e) / denom
                };
                s = s.clamp(-size1[i], size1[i]);
                let t_raw = if separate { b * s - d2e } else { b.mul_add(s, -d2e) };
                let t = t_raw.clamp(-size2[j], size2[j]);
                s = if separate { d1e + b * t } else { b.mul_add(t, d1e) };
                s = s.clamp(-size1[i], size1[i]);
                let mut p1c = c1;
                p1c[i] += s;
                let p2c = if separate { Vector3::from_fn(|k, _| c2[k] + d2[k] * t) } else { Vector3::from_fn(|k, _| d2[k].mul_add(t, c2[k])) };
                let gap = p2c - p1c;
                let gap2 = dot3(&gap, &gap);
                if gap2 < best_d2 {
                    best_d2 = gap2;
                    w1 = p1c;
                    w2 = p2c;
                }
            }
        }
        let dist = dot3(&(w2 - w1), &axis);
        if dist > septol {
            return Vec::new();
        }
        let mid = Vector3::new(0.5 * (w1[0] + w2[0]), 0.5 * (w1[1] + w2[1]), 0.5 * (w1[2] + w2[2]));
        return vec![pre(dist, mat_vec(&p1.mat, &mid) + p1.pos, mat_vec(&p1.mat, &axis), Vector3::zeros())];
    }
    // face contact: clip the incident face of the other box against the reference face
    let ref1 = code < 3;
    let a = if ref1 { code } else { code - 3 } as usize;
    let sizeref = if ref1 { size1 } else { size2 };
    let sizeinc = if ref1 { size2 } else { size1 };
    let (posref, matref) = if ref1 { (p1.pos, p1.mat) } else { (p2.pos, p2.mat) };
    let posoi = if ref1 { pos21 } else { pos12 };
    let rinc = if ref1 { rot } else { rot.transpose() };
    let sgn = if posoi[a] >= 0.0 { 1.0 } else { -1.0 };
    let mut binc = 0;
    for k in 1..3 {
        if rinc[(a, k)].abs() > rinc[(a, binc)].abs() {
            binc = k;
        }
    }
    let tinc = if sgn * rinc[(a, binc)] > 0.0 { -1.0 } else { 1.0 };
    let (ax, ay) = ((a + 1) % 3, (a + 2) % 3);
    let (bu, bv) = ((binc + 1) % 3, (binc + 2) % 3);
    let (mut cx, mut du, mut dv) = ([0.0; 3], [0.0; 3], [0.0; 3]);
    for rr in 0..3 {
        let c = if rr == 0 { ax } else if rr == 1 { ay } else { a };
        // `cx = pos + (tinc*size)*R`. The witness depth is this center, then `cx + su*du + sv*dv`.
        cx[rr] = if separate {
            posoi[c] + (tinc * sizeinc[binc]) * rinc[(c, binc)]
        } else {
            (tinc * sizeinc[binc]).mul_add(rinc[(c, binc)], posoi[c])
        };
        du[rr] = sizeinc[bu] * rinc[(c, bu)];
        dv[rr] = sizeinc[bv] * rinc[(c, bv)];
    }
    cx[2] = if separate { sgn * cx[2] - sizeref[a] } else { sgn.mul_add(cx[2], -sizeref[a]) };
    du[2] *= sgn;
    dv[2] *= sgn;
    let corner_sign = [[1.0f64, 1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]];
    let corner = |su: f64, sv: f64, k: usize| {
        if separate { (cx[k] + su * du[k]) + sv * dv[k] } else { sv.mul_add(dv[k], su.mul_add(du[k], cx[k])) }
    };
    let mut poly: Vec<[f64; 3]> = corner_sign.iter().map(|[su, sv]| [corner(*su, *sv, 0), corner(*su, *sv, 1), corner(*su, *sv, 2)]).collect();
    clip_half_plane(&mut poly, 0, 1.0, sizeref[ax]);
    clip_half_plane(&mut poly, 0, -1.0, sizeref[ax]);
    clip_half_plane(&mut poly, 1, 1.0, sizeref[ay]);
    clip_half_plane(&mut poly, 1, -1.0, sizeref[ay]);
    let dupe2 = if separate { ((sizeref[ax] * sizeref[ax]) + (sizeref[ay] * sizeref[ay])) * BOXBOX_DUPEPS } else { BOXBOX_DUPEPS * sizeref[ax].mul_add(sizeref[ax], sizeref[ay] * sizeref[ay]) };
    let mut accepted: Vec<[f64; 3]> = Vec::new();
    for v in &poly {
        if v[2] > margin {
            continue;
        }
        if accepted.iter().any(|q| {
            let (dx, dy) = (q[0] - v[0], q[1] - v[1]);
            (if separate { dy * dy + dx * dx } else { dx.mul_add(dx, dy * dy) }) < dupe2
        }) {
            continue;
        }
        accepted.push(*v);
    }
    let nsign = if ref1 { sgn } else { -sgn };
    let normal = Vector3::new(nsign * matref[(0, a)], nsign * matref[(1, a)], nsign * matref[(2, a)]);
    accepted
        .iter()
        .map(|v| {
            let mut posc = Vector3::zeros();
            posc[ax] = v[0];
            posc[ay] = v[1];
            // `sgn * (size + 0.5*depth)`. Depth itself is the polygon z, already `con.dist`.
            posc[a] = if separate { sgn * (sizeref[a] + 0.5 * v[2]) } else { sgn * 0.5f64.mul_add(v[2], sizeref[a]) };
            pre(v[2], mat_vec(&matref, &posc) + posref, normal, Vector3::zeros())
        })
        .collect()
}

/// `mjraw_CapsuleBox`, MuJoCo's dedicated capsule–box routine: the closest feature of the box to the
/// capsule's segment (a face, or the closest of the twelve edges with both parameters clamped), a sphere–box
/// contact there, and — when the segment lies along the box within 45° — a second sphere–box contact at the
/// far point of the overlap, so a lying capsule reports both ends. Ported branch for branch, including its
/// `bestdist − mjMINVAL` acceptance and the case table on the corner/edge/axis-direction bit codes.
pub fn capsule_box(margin: f64, p1: &GeomPose, size1: [f64; 2], p2: &GeomPose, size2: [f64; 3]) -> Vec<PreContact> {
    let halflength = size1[1];
    let mut secondpos = -4.0; // no second contact until set (valid values lie in [−1, 1])
    // the capsule in the box frame
    let pos = mat_t_vec(&p2.mat, &(p1.pos - p2.pos));
    let axis = mat_t_vec(&p2.mat, &p1.axis());
    let halfaxis = axis * halflength;
    // `mji_addToScl3` in `64156abe` is `(halfaxis * s) + pos`, each product rounded before the add.
    let along = |s: f64| {
        if contract_off() {
            Vector3::from_fn(|k, _| (halfaxis[k] * s) + pos[k])
        } else {
            Vector3::from_fn(|k, _| halfaxis[k].mul_add(s, pos[k]))
        }
    };
    let mut axisdir = 0;
    if halfaxis[0] > 0.0 {
        axisdir += 1;
    }
    if halfaxis[1] > 0.0 {
        axisdir += 2;
    }
    if halfaxis[2] > 0.0 {
        axisdir += 4;
    }
    let bestdistmax = margin + 2.0 * (size1[0] + halflength + size2[0] + size2[1] + size2[2]);
    let mut bestdist = bestdistmax;
    let mut bestsegmentpos = 0.0;
    let mut bestboxpos = 0.0;
    let mut cltype: i32 = -4;
    let mut clface: i32 = 0;
    let mut clcorner: i32 = 0;
    let mut cledge: usize = 0;

    // a face of the box closest to one of the capsule's ends
    for i in [-1.0f64, 1.0] {
        let mut tmp1 = along(i);
        let tmp2 = tmp1;
        let (mut c1, mut c2) = (0, -1i32);
        for j in 0..3 {
            if tmp1[j] < -size2[j] {
                c1 += 1;
                c2 = j as i32;
                tmp1[j] = -size2[j];
            } else if tmp1[j] > size2[j] {
                c1 += 1;
                c2 = j as i32;
                tmp1[j] = size2[j];
            }
        }
        if c1 > 1 {
            continue;
        }
        let diff = tmp1 - tmp2;
        let dist = dot3(&diff, &diff);
        if dist < bestdist {
            bestdist = dist;
            bestsegmentpos = i;
            cltype = -2 + i as i32;
            clface = c2;
        }
    }

    // an edge of the box closest to the segment (line–line distance with both parameters clamped)
    for j in 0..3 {
        for i in 0..8i32 {
            if (i & (1 << j)) != 0 {
                continue;
            }
            let mut tmp3 = Vector3::new(if i & 1 != 0 { size2[0] } else { -size2[0] }, if i & 2 != 0 { size2[1] } else { -size2[1] }, if i & 4 != 0 { size2[2] } else { -size2[2] });
            tmp3[j] = 0.0;
            let dif = tmp3 - pos;
            let ma = size2[j] * size2[j];
            let mb = -size2[j] * halfaxis[j];
            let mc = size1[1] * size1[1];
            let u = -size2[j] * dif[j];
            let v = dot3(&halfaxis, &dif);
            // `(ma·mc) − (mb·mb)`, then `((mc·u) − (mb·v)) · idet` and `((ma·v) − (mb·u)) · idet`.
            let det = if contract_off() { (ma * mc) - (mb * mb) } else { ma.mul_add(mc, -(mb * mb)) };
            if det.abs() < MINVAL {
                continue;
            }
            let idet = 1.0 / det;
            let mut x1 = if contract_off() { ((mc * u) - (mb * v)) * idet } else { mc.mul_add(u, -(mb * v)) * idet };
            let mut x2 = if contract_off() { ((ma * v) - (mb * u)) * idet } else { ma.mul_add(v, -(mb * u)) * idet };
            let (mut s1, mut s2) = (1, 1);
            if x1 > 1.0 {
                x1 = 1.0;
                s1 = 2;
                x2 = (v - mb) * (1.0 / mc);
            } else if x1 < -1.0 {
                x1 = -1.0;
                s1 = 0;
                x2 = (v + mb) * (1.0 / mc);
            }
            if x2 > 1.0 {
                x2 = 1.0;
                s2 = 2;
                x1 = (u - mb) * (1.0 / ma);
                if x1 > 1.0 {
                    x1 = 1.0;
                    s1 = 2;
                } else if x1 < -1.0 {
                    x1 = -1.0;
                    s1 = 0;
                }
            } else if x2 < -1.0 {
                x2 = -1.0;
                s2 = 0;
                x1 = (u + mb) * (1.0 / ma);
                if x1 > 1.0 {
                    x1 = 1.0;
                    s1 = 2;
                } else if x1 < -1.0 {
                    x1 = -1.0;
                    s1 = 0;
                }
            }
            let dif0 = tmp3 - pos;
            // `mji_addToScl3(dif, halfaxis, -x2)` then `dif[j] += size2[j] * x1`.
            let mut dif = if contract_off() {
                Vector3::from_fn(|k, _| (halfaxis[k] * -x2) + dif0[k])
            } else {
                Vector3::from_fn(|k, _| halfaxis[k].mul_add(-x2, dif0[k]))
            };
            dif[j] = if contract_off() { (size2[j] * x1) + dif[j] } else { size2[j].mul_add(x1, dif[j]) };
            let d2 = dot3(&dif, &dif);
            let c1 = s1 * 3 + s2;
            // the −MINVAL fixes an axis numerically parallel to the box (MuJoCo's comment)
            if d2 < bestdist - MINVAL {
                bestdist = d2;
                bestsegmentpos = x2;
                bestboxpos = x1;
                let c2 = c1 / 6;
                clcorner = i + (1 << j) * c2;
                cledge = j;
                cltype = c1;
            }
        }
    }
    // (MuJoCo's source carries a dead block here that recomputes a 2-D candidate and touches only variables
    // that are reassigned before use; it has no effect on the result and is not reproduced)

    if cltype == -4 {
        return Vec::new();
    }
    let mut skip = false;
    if cltype >= 0 && cltype / 3 != 1 {
        // closest to a corner of the box
        let mut c1 = axisdir ^ clcorner;
        if c1 == 0 || c1 == 7 {
            skip = true; // pointing to or away from the corner: no second contact
        } else {
            let (mul, de, dp);
            if c1 == 1 || c1 == 2 || c1 == 4 {
                mul = 1.0;
                de = 1.0 - bestsegmentpos;
                dp = 1.0 + bestsegmentpos;
            } else {
                mul = -1.0;
                c1 = 7 - c1;
                dp = 1.0 - bestsegmentpos;
                de = 1.0 + bestsegmentpos;
            }
            let (ax, ax1, ax2) = match c1 {
                1 => (0, 1, 2),
                2 => (1, 2, 0),
                _ => (2, 0, 1),
            };
            if axis[ax] * axis[ax] > 0.5 {
                // second point along the edge of the box
                secondpos = de;
                let e1 = 2.0 * size2[ax] / halfaxis[ax].abs();
                if e1 < secondpos {
                    secondpos = e1;
                }
                secondpos *= mul;
            } else {
                // second point along a face of the box
                secondpos = dp;
                let e1 = 2.0 * size2[ax1] / halfaxis[ax1].abs();
                if e1 < secondpos {
                    secondpos = e1;
                }
                let e1 = 2.0 * size2[ax2] / halfaxis[ax2].abs();
                if e1 < secondpos {
                    secondpos = e1;
                }
                secondpos *= -mul;
            }
        }
    } else if cltype >= 0 {
        // on the box's edge: a T configuration gives no more contacts, a cross does
        let mut c1 = axisdir ^ clcorner;
        c1 &= 7 - (1 << cledge);
        if c1 != 1 && c1 != 2 && c1 != 4 {
            skip = true;
        } else {
            let ax = cledge;
            let (mut ax1, mut ax2) = match cledge {
                0 => (1, 2),
                1 => (2, 0),
                _ => (0, 1),
            };
            // the face the capsule makes the lower angle with
            if axis[ax1].abs() > axis[ax2].abs() {
                ax1 = ax2;
            }
            ax2 = 3 - ax - ax1;
            let mul;
            if c1 & (1 << ax2) != 0 {
                mul = 1.0;
                secondpos = 1.0 - bestsegmentpos;
            } else {
                mul = -1.0;
                secondpos = 1.0 + bestsegmentpos;
            }
            let e1 = 2.0 * size2[ax2] / halfaxis[ax2].abs();
            if e1 < secondpos {
                secondpos = e1;
            }
            let e2 = if ((axisdir & (1 << ax)) != 0) == ((c1 & (1 << ax2)) != 0) { 1.0 - bestboxpos } else { 1.0 + bestboxpos };
            let e1 = size2[ax] * e2 / halfaxis[ax].abs();
            if e1 < secondpos {
                secondpos = e1;
            }
            secondpos *= mul;
        }
    } else {
        // one end of the capsule closest to a face: the other end's reach over the box
        if clface == -1 {
            skip = true; // the closest point is inside the box
        } else {
            let mul = if cltype == -3 { 1.0 } else { -1.0 };
            secondpos = 2.0;
            let tmp1 = along(-mul);
            for i in 0..3 {
                if i as i32 != clface {
                    let e1 = (size2[i] - tmp1[i]) / halfaxis[i] * mul;
                    if e1 > 0.0 && e1 < secondpos {
                        secondpos = e1;
                    }
                    let e1 = (-size2[i] - tmp1[i]) / halfaxis[i] * mul;
                    if e1 > 0.0 && e1 < secondpos {
                        secondpos = e1;
                    }
                }
            }
            secondpos *= mul;
        }
    }
    let _ = skip;

    // a sphere at the first contact point, in the world
    let mut out = Vec::new();
    let c1 = mat_vec(&p2.mat, &along(bestsegmentpos)) + p2.pos;
    out.extend(sphere_box(margin, &GeomPose { pos: c1, mat: p1.mat }, size1[0], p2, size2));
    if secondpos > -3.0 {
        let c2 = mat_vec(&p2.mat, &along(secondpos + bestsegmentpos)) + p2.pos;
        out.extend(sphere_box(margin, &GeomPose { pos: c2, mat: p1.mat }, size1[0], p2, size2));
    }
    out
}

// ------------------------------------------------------------------------------------------------
// frame, pair parameters, filtering (engine_collision_driver.c)
// ------------------------------------------------------------------------------------------------

/// `mju_makeFrame`: complete `[normal, tangent]` into an orthonormal frame; a zero tangent is replaced by
/// `y` unless the normal is mostly `y`, in which case `z`.
pub fn make_frame(normal: Vector3<f64>, tangent: Vector3<f64>) -> [Vector3<f64>; 3] {
    // Published path: clang fuses `mju_normalize3`, `mju_dot3` and `mji_cross`.
    // `64156abe` is the source: `(x*x + y*y) + z*z`, `(a0*b0 + a1*b1) + a2*b2`, and `a1*b2 - a2*b1`.
    let separate = crate::fp_contract::contract_off_line();
    let dot = |a: &Vector3<f64>, b: &Vector3<f64>| {
        if separate {
            (a.x * b.x + a.y * b.y) + a.z * b.z
        } else {
            a.z.mul_add(b.z, a.x.mul_add(b.x, a.y * b.y))
        }
    };
    let norm = |v: &Vector3<f64>| {
        if separate { (v.x * v.x + v.y * v.y + v.z * v.z).sqrt() } else { dot(v, v).sqrt() }
    };
    let n = normal * (1.0 / norm(&normal));
    let mut t = tangent;
    if dot(&t, &t) < 0.25 {
        t = if n[1] < 0.5 && n[1] > -0.5 { Vector3::y() } else { Vector3::z() };
    }
    t -= n * dot(&n, &t);
    t *= 1.0 / norm(&t);
    let z = if separate {
        Vector3::new(n.y * t.z - n.z * t.y, n.z * t.x - n.x * t.z, n.x * t.y - n.y * t.x)
    } else {
        Vector3::new(n.y.mul_add(t.z, -(n.z * t.y)), n.z.mul_add(t.x, -(n.x * t.z)), n.x.mul_add(t.y, -(n.y * t.x)))
    };
    [n, t, z]
}

/// A geom's contact parameters as MJCF states them (defaults: condim 3, priority 0, solmix 1,
/// solref `0.02 1`, solimp `0.9 0.95 0.001 0.5 2`, friction `1 0.005 0.0001`, margin 0, gap 0,
/// contype 1, conaffinity 1).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GeomParams {
    pub condim: usize,
    pub priority: i32,
    pub solmix: f64,
    pub solref: [f64; 2],
    pub solimp: [f64; 5],
    /// sliding, torsional, rolling
    pub friction: [f64; 3],
    pub margin: f64,
    pub gap: f64,
    pub contype: u32,
    pub conaffinity: u32,
    /// `adhesion` (MuJoCo 3.13): a surface's own attraction; an adhesive contact stays active in the gap
    /// band as a normal-only row.
    pub adhesion: f64,
}

impl Default for GeomParams {
    fn default() -> Self {
        Self { condim: 3, priority: 0, solmix: 1.0, solref: [0.02, 1.0], solimp: [0.9, 0.95, 0.001, 0.5, 2.0], friction: [1.0, 0.005, 0.0001], margin: 0.0, gap: 0.0, contype: 1, conaffinity: 1, adhesion: 0.0 }
    }
}

/// The parameters a contact between two geoms carries.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PairParams {
    pub condim: usize,
    pub solref: [f64; 2],
    pub solimp: [f64; 5],
    /// MuJoCo's unpacked 5-vector: `(slide, slide, spin, roll, roll)`.
    pub friction: [f64; 5],
    /// The two surfaces' adhesion summed, or the higher-priority geom's alone.
    pub adhesion: f64,
}

/// `mj_contactParam`: the higher priority wins outright; otherwise condim max, friction max, solref/solimp
/// mixed by `solmix` (direct negative solref: min), adhesion summed.
pub fn contact_param(a: &GeomParams, b: &GeomParams) -> PairParams {
    let (condim, solref, solimp, fri, adhesion) = if a.priority > b.priority {
        (a.condim, a.solref, a.solimp, a.friction, a.adhesion)
    } else if a.priority < b.priority {
        (b.condim, b.solref, b.solimp, b.friction, b.adhesion)
    } else {
        let mix = if a.solmix >= MINVAL && b.solmix >= MINVAL {
            a.solmix / (a.solmix + b.solmix)
        } else if a.solmix < MINVAL && b.solmix < MINVAL {
            0.5
        } else if a.solmix < MINVAL {
            0.0
        } else {
            1.0
        };
        let solref = if a.solref[0] > 0.0 && b.solref[0] > 0.0 {
            [mix * a.solref[0] + (1.0 - mix) * b.solref[0], mix * a.solref[1] + (1.0 - mix) * b.solref[1]]
        } else {
            [a.solref[0].min(b.solref[0]), a.solref[1].min(b.solref[1])]
        };
        let mut solimp = [0.0; 5];
        for i in 0..5 {
            solimp[i] = mix * a.solimp[i] + (1.0 - mix) * b.solimp[i];
        }
        let fri = [a.friction[0].max(b.friction[0]), a.friction[1].max(b.friction[1]), a.friction[2].max(b.friction[2])];
        (a.condim.max(b.condim), solref, solimp, fri, a.adhesion + b.adhesion)
    };
    PairParams { condim, solref, solimp, friction: [fri[0], fri[0], fri[1], fri[2], fri[2]], adhesion }
}

/// `filterBitmask` inverted: two geoms (or bodies) can collide when either's `contype` meets the other's
/// `conaffinity`.
pub fn can_collide(contype1: u32, conaffinity1: u32, contype2: u32, conaffinity2: u32) -> bool {
    (contype1 & conaffinity2) != 0 || (contype2 & conaffinity1) != 0
}

/// `filterBodyPair` (awake bodies): `true` when the pair is skipped — same weld body, both dof-less, or
/// parent and child (by weld body) unless `filterparent` is disabled.
pub fn filter_body_pair(weldbody1: usize, weldparent1: usize, dofnum1: usize, weldbody2: usize, weldparent2: usize, dofnum2: usize, filterparent: bool) -> bool {
    if weldbody1 == weldbody2 {
        return true;
    }
    if dofnum1 == 0 && dofnum2 == 0 {
        return true;
    }
    if filterparent && weldbody1 != 0 && weldbody2 != 0 && (weldbody1 == weldparent2 || weldbody2 == weldparent1) {
        return true;
    }
    false
}

/// The pair's margin and gap: the sum of the two geoms' (an explicit `<pair>` states its own). MuJoCo
/// DETECTS with `margin + gap` and hands the solver `includemargin = margin`; a contact found in the gap
/// band (`dist >= margin`) is recorded but excluded.
pub fn margin_and_gap(a: &GeomParams, b: &GeomParams) -> (f64, f64) {
    (a.margin + b.margin, a.gap + b.gap)
}

/// A contact as `mjContact` carries it into the solver.
#[derive(Clone, Debug)]
pub struct ContactRecord {
    pub dist: f64,
    pub pos: Vector3<f64>,
    /// `[normal, t1, t2]`, normal from geom 1 toward geom 2.
    pub frame: [Vector3<f64>; 3],
    pub dim: usize,
    pub includemargin: f64,
    pub friction: [f64; 5],
    pub solref: [f64; 2],
    pub solimp: [f64; 5],
    /// `dist ≥ includemargin`: found within the gap band but not handed to the solver.
    pub exclude: bool,
}

/// `mj_setContact`: attach the pair's parameters and complete the frame; `includemargin` is the pair's
/// margin (without the gap).
pub fn set_contact(c: &PreContact, params: &PairParams, includemargin: f64) -> ContactRecord {
    let in_gap = c.dist >= includemargin;
    let adhesive = params.adhesion != 0.0;
    ContactRecord {
        dist: c.dist,
        pos: c.pos,
        frame: make_frame(c.normal, c.tangent),
        // an adhesive contact in the gap has no surface contact, so no friction rows: normal-only
        dim: if adhesive && in_gap { 1 } else { params.condim },
        includemargin,
        friction: params.friction,
        solref: params.solref,
        solimp: params.solimp,
        // adhesive contacts stay active in the gap (their reference acceleration pulls)
        exclude: in_gap && !adhesive,
    }
}

/// One geom for the pair dispatcher: type, pose, MuJoCo `size` (half-extents / radius+half-length), and
/// for a mesh its local vertices.
#[derive(Clone, Debug)]
pub struct CollisionGeom<'a> {
    pub kind: GeomType,
    pub pose: GeomPose,
    pub size: [f64; 3],
    /// A mesh geom's hull data (`MeshHull::new` on the mesh as MuJoCo stores it: centred at its CoM in its
    /// principal frame, vertices `f32`).
    pub hull: Option<&'a crate::mujoco_hull::MeshHull>,
    /// A height-field geom's elevation grid.
    pub hfield: Option<&'a HField>,
}

/// A height field as the compiled model holds it (`hfield_nrow`, `hfield_ncol`, `hfield_size`,
/// `hfield_data`): `size` is `(x half-extent, y half-extent, top, base depth)`, and `data` the elevations
/// normalised to [0, 1], row-major from the `-y` edge (the image's rows reversed).
#[derive(Clone, Debug, PartialEq)]
pub struct HField {
    pub nrow: usize,
    pub ncol: usize,
    pub size: [f64; 4],
    pub data: Vec<f32>,
}

/// `mjc_ConvexHField`: a convex geom against a height field, one CCD penetration per triangular prism of
/// the grid under the geom's box, in the height field's frame. `g2` is the convex geom, `rbound2` its
/// `geom_rbound`.
pub fn hfield_convex(opts: &CollideOptions, margin: f64, hf_pose: &GeomPose, hf: &HField, g2: &CollisionGeom, rbound2: f64) -> Vec<PreContact> {
    use crate::mujoco_ccd::{penetration, CcdConfig, CcdObj};
    let (pos1, mat1) = (hf_pose.pos, hf_pose.mat);
    let [size0, size1, size2, size3] = hf.size;
    let (nrow, ncol) = (hf.nrow as i64, hf.ncol as i64);
    // the geom's centre in the height field's frame, and the box–sphere early exit
    let local_pos = mat_t_vec(&mat1, &(g2.pose.pos - pos1));
    let radius = rbound2 + margin;
    if size0 < local_pos.x - radius || -size0 > local_pos.x + radius || size1 < local_pos.y - radius || -size1 > local_pos.y + radius || size2 < local_pos.z - radius || -size3 > local_pos.z + radius {
        return Vec::new();
    }
    // the geom as a CCD object in the height field's frame; its box from six support points
    let local_mat = mat_t_mat(&mat1, &g2.pose.mat);
    let mut obj2 = CcdObj::new(g2.kind, GeomPose { pos: local_pos, mat: local_mat }, g2.size, g2.hull, 0.0);
    let mut obj1 = CcdObj::new(GeomType::HField, *hf_pose, [size0, size1, size2], None, 0.0);
    let mut extent = [0.0f64; 6];
    for (k, e) in extent.iter_mut().enumerate() {
        let mut dir = Vector3::zeros();
        dir[k / 2] = if k % 2 == 0 { 1.0 } else { -1.0 };
        *e = obj2.support_point(&dir)[k / 2];
    }
    let [xmax, xmin, ymax, ymin, zmax, zmin] = extent;
    if xmin - margin > size0 || xmax + margin < -size0 || ymin - margin > size1 || ymax + margin < -size1 || zmin - margin > size2 || zmax + margin < -size3 {
        return Vec::new();
    }
    // the sub-grid under the box
    // `64156abe`, `4849b2dd`, and `5491d70f` `mjc_ConvexHField`: `2*size` is `size + size`,
    // then `(xmin + size) / that * (ncol - 1)`. The cell is `(dx * c) - size`.
    // The local `contract_off` is the contract-off line, including both 4.x ids.
    let separate = contract_off();
    let two0 = if separate { size0 + size0 } else { 2.0 * size0 };
    let two1 = if separate { size1 + size1 } else { 2.0 * size1 };
    let cmin = (((xmin + size0) / two0 * (ncol - 1) as f64).floor() as i64).max(0);
    let cmax = (((xmax + size0) / two0 * (ncol - 1) as f64).ceil() as i64).min(ncol - 1);
    let rmin = (((ymin + size1) / two1 * (nrow - 1) as f64).floor() as i64).max(0);
    let rmax = (((ymax + size1) / two1 * (nrow - 1) as f64).ceil() as i64).min(nrow - 1);
    obj2.margin = margin;
    let dx = two0 / (ncol - 1) as f64;
    let dy = two1 / (nrow - 1) as f64;
    for p in obj1.prism.iter_mut().take(3) {
        p[2] = -size3;
    }
    // `addPrismVert`: shift the prism by one vertex along the strip, the new one on row r + (1 − i)
    let add = |obj: &mut CcdObj, r: i64, c: i64, i: i64| {
        let pr = &mut obj.prism;
        pr[0] = pr[1];
        pr[1] = pr[2];
        pr[3] = pr[4];
        pr[4] = pr[5];
        let dr = 1 - i;
        let x = if separate { dx * (c as f64) - size0 } else { dx.mul_add(c as f64, -size0) };
        let y = if separate { dy * ((r + dr) as f64) - size1 } else { dy.mul_add((r + dr) as f64, -size1) };
        pr[2][0] = x;
        pr[5][0] = x;
        pr[2][1] = y;
        pr[5][1] = y;
        pr[5][2] = hf.data[((r + dr) * ncol + c) as usize] as f64 * size2;
        pr[5][2] += margin;
    };
    let config = CcdConfig { max_iterations: opts.ccd_iterations, tolerance: opts.ccd_tolerance, max_contacts: 1, dist_cutoff: 0.0 };
    let mut out = Vec::new();
    'grid: for r in rmin..rmax {
        add(&mut obj1, r, cmin, 0);
        add(&mut obj1, r, cmin, 1);
        for c in cmin + 1..=cmax {
            for i in 0..2 {
                add(&mut obj1, r, c, i);
                let pr = obj1.prism;
                if pr[3][2] < zmin && pr[4][2] < zmin && pr[5][2] < zmin {
                    continue;
                }
                if let Some(mut con) = penetration(&config, &mut obj1, &mut obj2, 0.0).into_iter().next() {
                    con.normal = mat_vec(&mat1, &con.normal);
                    con.pos = mat_vec(&mat1, &con.pos) + pos1;
                    out.push(con);
                    if out.len() >= 50 {
                        break 'grid;
                    }
                }
            }
        }
    }
    out
}

/// The `<option>` values the convex pairs read: `ccd_tolerance` (1e-6), `ccd_iterations` (35) and the
/// `multiccd` flag (enabled).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CollideOptions {
    pub ccd_tolerance: f64,
    pub ccd_iterations: usize,
    pub multiccd: bool,
}

impl Default for CollideOptions {
    fn default() -> Self {
        Self { ccd_tolerance: 1e-6, ccd_iterations: 35, multiccd: true }
    }
}

/// `mjCOLLISIONFUNC[type1][type2]` for the pairs carried, with the lower type first (as MuJoCo orders
/// them); an `Err` names a pair this port does not carry. The returned contacts have their normal from the
/// FIRST argument toward the second, so a swapped pair has its normals flipped back.
pub fn collide_pair(margin: f64, g1: &CollisionGeom, g2: &CollisionGeom) -> Result<Vec<PreContact>, String> {
    collide_pair_with(&CollideOptions::default(), margin, g1, g2)
}

/// `collide_pair` with the `<option>` values stated.
pub fn collide_pair_with(opts: &CollideOptions, margin: f64, g1: &CollisionGeom, g2: &CollisionGeom) -> Result<Vec<PreContact>, String> {
    use crate::mujoco_ccd::{convex_pair, plane_convex, CcdObj};
    use GeomType::*;
    let (a, b, swapped) = if g1.kind <= g2.kind { (g1, g2, false) } else { (g2, g1, true) };
    fn obj<'a>(g: &CollisionGeom<'a>) -> Result<CcdObj<'a>, String> {
        if g.kind == GeomType::Mesh && g.hull.is_none() {
            return Err("mesh geom without hull data".to_string());
        }
        Ok(CcdObj::new(g.kind, g.pose, g.size, g.hull, 0.0))
    }
    let cs = match (a.kind, b.kind) {
        (Plane, Sphere) => plane_sphere(margin, &a.pose, &b.pose, b.size[0]).into_iter().collect(),
        (Plane, Capsule) => plane_capsule(margin, &a.pose, &b.pose, [b.size[0], b.size[1]]),
        (Plane, Cylinder) => plane_cylinder(margin, &a.pose, &b.pose, [b.size[0], b.size[1]]),
        (Plane, Box) => plane_box(margin, &a.pose, &b.pose, b.size),
        (Plane, Mesh) | (Plane, Ellipsoid) => plane_convex(margin, &a.pose, &mut obj(b)?),
        (Sphere, Sphere) => sphere_sphere(margin, &a.pose, a.size[0], &b.pose, b.size[0]).into_iter().collect(),
        (Sphere, Capsule) => sphere_capsule(margin, &a.pose, a.size[0], &b.pose, [b.size[0], b.size[1]]).into_iter().collect(),
        (Sphere, Cylinder) => sphere_cylinder(margin, &a.pose, a.size[0], &b.pose, [b.size[0], b.size[1]]).into_iter().collect(),
        (Sphere, Box) => sphere_box(margin, &a.pose, a.size[0], &b.pose, b.size).into_iter().collect(),
        (Capsule, Capsule) => capsule_capsule(margin, &a.pose, [a.size[0], a.size[1]], &b.pose, [b.size[0], b.size[1]]),
        (Capsule, Box) => capsule_box(margin, &a.pose, [a.size[0], a.size[1]], &b.pose, b.size),
        (Box, Box) => box_box(margin, &a.pose, a.size, &b.pose, b.size),
        (HField, _) => {
            let hf = a.hfield.ok_or("a height-field geom without its elevation data")?;
            let rbound = CcdObj::new(b.kind, b.pose, b.size, b.hull, 0.0).rbound();
            hfield_convex(opts, margin, &a.pose, hf, b, rbound)
        }
        (_, HField) => return Err("height fields are not carried by this port".to_string()),
        _ => convex_pair(&mut obj(a)?, &mut obj(b)?, margin, opts.ccd_tolerance, opts.ccd_iterations, opts.multiccd),
    };
    Ok(if swapped {
        cs.into_iter()
            .map(|mut c| {
                c.normal = -c.normal;
                c
            })
            .collect()
    } else {
        cs
    })
}

#[cfg(test)]
// the 7-digit quaternions are the probe's verbatim inputs (MuJoCo normalises them, as nalgebra does here), and
// the expected normals are MuJoCo's printed doubles; replacing either with `FRAC_1_SQRT_2` would test a
// different pose or a different oracle
#[allow(clippy::approx_constant)]
mod tests {
    //! Every expected number is MuJoCo 3.13.0's `mjContact` (`dist`, `pos`, `frame`) from
    //! `scripts/mujoco_collision_probe.py`, with the bodies placed by `pos`/`quat` as stated there.
    use super::*;
    use nalgebra::{Quaternion, UnitQuaternion};

    fn pose(p: [f64; 3], q: [f64; 4]) -> GeomPose {
        let uq = UnitQuaternion::from_quaternion(Quaternion::new(q[0], q[1], q[2], q[3]));
        GeomPose { pos: Vector3::new(p[0], p[1], p[2]), mat: *uq.to_rotation_matrix().matrix() }
    }
    const ID: [f64; 4] = [1.0, 0.0, 0.0, 0.0];
    fn floor() -> GeomPose {
        pose([0.0, 0.0, 0.0], ID)
    }

    fn check(c: &PreContact, dist: f64, pos: [f64; 3], normal: [f64; 3], tol: f64) {
        assert!((c.dist - dist).abs() < tol, "dist {} vs MuJoCo {dist}", c.dist);
        let dp = (c.pos - Vector3::new(pos[0], pos[1], pos[2])).norm();
        assert!(dp < tol, "pos {:?} vs MuJoCo {pos:?} ({dp:.2e})", c.pos);
        let dn = (c.normal - Vector3::new(normal[0], normal[1], normal[2])).norm();
        assert!(dn < tol, "normal {:?} vs MuJoCo {normal:?}", c.normal);
    }

    #[test]
    fn plane_pairs_match_mujoco() {
        let c = plane_sphere(0.0, &floor(), &pose([0.2, 0.3, 0.095], ID), 0.1).unwrap();
        check(&c, -0.0050000000000000044, [0.2, 0.3, -0.0025000000000000022], [0.0, 0.0, 1.0], 1e-15);
        let cap = pose([0.0, 0.0, 0.12], [0.9659258, 0.0, 0.2588190, 0.0]);
        let cs = plane_capsule(0.0, &floor(), &cap, [0.05, 0.2]);
        assert_eq!(cs.len(), 1);
        check(&cs[0], -0.10320508810920316, [-0.09999998726541509, 0.0, -0.05160254405460158], [0.0, 0.0, 1.0], 1e-12);
        assert!((cs[0].tangent - cap.axis()).norm() < 1e-12, "capsule axis is the preferred tangent");
        let cs = plane_cylinder(0.0, &floor(), &pose([0.1, 0.0, 0.14], [0.9848078, 0.1736482, 0.0, 0.0]), [0.1, 0.15]);
        assert_eq!(cs.len(), 1);
        check(&cs[0], -0.0351559086309797, [0.1, -0.04266623573337449, -0.01757795431548985], [0.0, 0.0, 1.0], 1e-12);
        let cs = plane_box(0.0, &floor(), &pose([0.0, 0.0, 0.06], [0.9961947, 0.0871557, 0.0, 0.0]), [0.1, 0.15, 0.05]);
        assert_eq!(cs.len(), 2);
        check(&cs[0], -0.015287602412473095, [-0.1, -0.13903876050577182, -0.007643801206236547], [0.0, 0.0, 1.0], 1e-12);
        check(&cs[1], -0.015287602412473095, [0.1, -0.13903876050577182, -0.007643801206236547], [0.0, 0.0, 1.0], 1e-12);
    }

    #[test]
    fn sphere_pairs_match_mujoco() {
        let c = sphere_sphere(0.0, &pose([0.0, 0.0, 1.0], ID), 0.1, &pose([0.2, 0.1, 1.05], ID), 0.15).unwrap();
        check(&c, -0.020871215252207975, [0.07817821097640076, 0.03908910548820038, 1.0195445527441003], [0.8728715609439697, 0.43643578047198484, 0.2182178902359926], 1e-14);
        let cap = pose([0.0, 0.0, 1.0], [0.7071068, 0.0, 0.7071068, 0.0]);
        let c = sphere_capsule(0.0, &pose([0.1, 0.03, 1.12], ID), 0.1, &cap, [0.05, 0.3]).unwrap();
        check(&c, -0.026306831231470096, [0.10000000000000005, 0.00893660937409168, 1.0357464374963667], [4.487810586786504e-16, -0.24253562503633277, -0.970142500145332], 1e-12);
        let c = sphere_capsule(0.0, &pose([0.36, 0.02, 1.1], ID), 0.1, &cap, [0.05, 0.3]).unwrap();
        check(&c, -0.03167840433800764, [0.3173226861790723, 0.00577422872635742, 1.028871143631787], [-0.5070925528371093, -0.16903085094570325, -0.845154254728517], 1e-12);
        let cyl = pose([0.0, 0.0, 1.0], ID);
        let c = sphere_cylinder(0.0, &pose([0.18, 0.02, 1.05], ID), 0.1, &cyl, [0.1, 0.15]).unwrap();
        check(&c, -0.018892297237251693, [0.09, 0.01, 1.05], [-0.993883734673619, -0.11043152607484656, 0.0], 1e-14);
        let c = sphere_cylinder(0.0, &pose([0.02, 0.03, 1.24], ID), 0.1, &cyl, [0.1, 0.15]).unwrap();
        check(&c, -0.009999999999999926, [0.02, 0.03, 1.145], [0.0, 0.0, -1.0], 1e-14);
        let bx = pose([0.0, 0.0, 1.0], ID);
        let c = sphere_box(0.0, &pose([0.05, 0.02, 1.24], ID), 0.1, &bx, [0.2, 0.3, 0.15]).unwrap();
        check(&c, -0.010000000000000009, [0.05, 0.02, 1.145], [0.0, 0.0, -1.0], 1e-14);
        let c = sphere_box(0.0, &pose([0.26, 0.36, 1.0], ID), 0.1, &bx, [0.2, 0.3, 0.15]).unwrap();
        check(&c, -0.015147186257614298, [0.19464466094067262, 0.29464466094067265, 1.0], [-0.7071067811865476, -0.7071067811865476, 0.0], 1e-14);
    }

    #[test]
    fn capsule_capsule_matches_mujoco_skew_and_parallel() {
        let c1 = pose([0.0, 0.0, 1.0], ID);
        let cs = capsule_capsule(0.0, &c1, [0.05, 0.3], &pose([0.05, 0.02, 1.1], [0.7071068, 0.7071068, 0.0, 0.0]), [0.04, 0.25]);
        assert_eq!(cs.len(), 1);
        check(&cs[0], -0.04, [0.030000000000000002, 0.0, 1.1], [1.0, 0.0, 0.0], 1e-12);
        let cs = capsule_capsule(0.0, &c1, [0.05, 0.3], &pose([0.08, 0.0, 1.1], ID), [0.04, 0.25]);
        assert_eq!(cs.len(), 2, "parallel capsules give two contacts");
        check(&cs[0], -0.010000000000000002, [0.045, 0.0, 1.3], [1.0, 0.0, 0.0], 1e-14);
        check(&cs[1], -0.010000000000000002, [0.045, 0.0, 0.8500000000000001], [1.0, 0.0, 0.0], 1e-14);
    }

    #[test]
    fn box_box_matches_mujoco_face_and_edge() {
        let b1 = pose([0.0, 0.0, 1.0], ID);
        let cs = box_box(0.0, &b1, [0.2, 0.3, 0.15], &pose([0.05, 0.1, 1.24], [0.9961947, 0.0, 0.0, 0.0871557]), [0.1, 0.1, 0.1]);
        assert_eq!(cs.len(), 4, "face contact: the incident face clipped to the reference face");
        let expect = [
            [0.13111596743962825, 0.21584558613228721, 1.145],
            [-0.06584558613228722, 0.18111596743962827, 1.145],
            [-0.03111596743962825, -0.015845586132287218, 1.145],
            [0.1658455861322872, 0.018884032560371758, 1.145],
        ];
        for (c, e) in cs.iter().zip(expect) {
            check(c, -0.010000000000000009, e, [0.0, 0.0, 1.0], 1e-12);
        }
        let cs = box_box(0.0, &b1, [0.2, 0.3, 0.15], &pose([0.25, 0.0, 1.2], [0.9238795, 0.0, 0.3826834, 0.0]), [0.1, 0.1, 0.1]);
        assert_eq!(cs.len(), 2, "an edge resting on a face");
        check(&cs[0], -0.029289321881345337, [0.18964466130227925, -0.1, 1.139644660579066], [0.7071067564945002, 0.0, 0.7071068058785942], 1e-9);
        check(&cs[1], -0.029289321881345337, [0.18964466130227925, 0.10000000000000005, 1.139644660579066], [0.7071067564945002, 0.0, 0.7071068058785942], 1e-9);
    }

    #[test]
    fn frame_completion_is_mujocos() {
        let f = make_frame(Vector3::z(), Vector3::zeros());
        assert!((f[1] - Vector3::y()).norm() < 1e-15 && (f[2] - Vector3::new(-1.0, 0.0, 0.0)).norm() < 1e-15);
        let f = make_frame(Vector3::new(0.8728715609439697, 0.43643578047198484, 0.2182178902359926), Vector3::zeros());
        assert!((f[1] - Vector3::new(-0.4234048992199707, 0.8997354108424372, -0.10585122480499276)).norm() < 1e-14);
        let f = make_frame(Vector3::new(4.487810586786504e-16, -0.24253562503633277, -0.970142500145332), Vector3::zeros());
        assert!((f[1] - Vector3::new(1.121952646696625e-16, 0.970142500145332, -0.2425356250363328)).norm() < 1e-14);
    }

    #[test]
    fn pair_parameters_mix_as_mujoco_mixes_them() {
        let floor = GeomParams { friction: [0.3, 0.005, 0.0001], solref: [0.05, 0.8], solimp: [0.8, 0.9, 0.002, 0.4, 3.0], solmix: 2.0, condim: 3, ..Default::default() };
        let ball = GeomParams { friction: [0.7, 0.005, 0.0001], solref: [0.01, 1.2], solimp: [0.95, 0.99, 0.005, 0.6, 1.0], solmix: 0.5, condim: 4, margin: 0.01, gap: 0.002, ..Default::default() };
        let p = contact_param(&floor, &ball);
        assert_eq!(p.condim, 4);
        assert_eq!(p.friction, [0.7, 0.7, 0.005, 0.0001, 0.0001]);
        assert!((p.solref[0] - 0.042).abs() < 1e-15 && (p.solref[1] - 0.88).abs() < 1e-15);
        let want = [0.8300000000000001, 0.918, 0.0026, 0.44, 2.6];
        for i in 0..5 {
            assert!((p.solimp[i] - want[i]).abs() < 1e-14, "solimp[{i}] {} vs {}", p.solimp[i], want[i]);
        }
        let (margin, gap) = margin_and_gap(&floor, &ball);
        assert_eq!((margin, gap), (0.01, 0.002));
        // detection at margin + gap, inclusion at margin: a ball 5 mm up is found and kept (dist < 0.01)
        let c = plane_sphere(margin + gap, &GeomPose { pos: Vector3::zeros(), mat: Matrix3::identity() }, &GeomPose { pos: Vector3::new(0.0, 0.0, 0.105), mat: Matrix3::identity() }, 0.1).unwrap();
        let rec = set_contact(&c, &p, margin);
        assert!((rec.dist - 0.0049999999999999906).abs() < 1e-15 && !rec.exclude && rec.includemargin == 0.01);
        // priority wins outright, condim included
        let floor = GeomParams { friction: [0.3, 0.005, 0.0001], priority: 1, solref: [0.05, 0.8], condim: 1, ..Default::default() };
        let ball = GeomParams { friction: [0.7, 0.005, 0.0001], solref: [0.01, 1.2], condim: 6, ..Default::default() };
        let p = contact_param(&floor, &ball);
        assert_eq!((p.condim, p.friction[0], p.solref), (1, 0.3, [0.05, 0.8]));
    }

    #[test]
    fn filters_are_mujocos() {
        assert!(can_collide(1, 1, 1, 1));
        assert!(!can_collide(0, 0, 1, 1), "a visual geom (0/0) never collides");
        assert!(can_collide(2, 0, 0, 2), "one side's contype meeting the other's conaffinity is enough");
        assert!(filter_body_pair(3, 1, 1, 3, 1, 1, true), "same weld body");
        assert!(filter_body_pair(0, 0, 0, 4, 0, 0, true), "both dof-less");
        assert!(filter_body_pair(2, 1, 1, 3, 2, 1, true), "parent and child");
        assert!(!filter_body_pair(2, 1, 1, 3, 2, 1, false), "unless filterparent is disabled");
        assert!(!filter_body_pair(0, 0, 0, 3, 2, 1, true), "the world against a moving body");
    }

    #[test]
    fn capsule_box_matches_mujoco_on_face_edge_and_corner() {
        // MuJoCo 3.13.0, box half-sizes (0.2, 0.3, 0.15) at z = 1 (`scripts/mujoco_collision_probe.py`)
        let bx = pose([0.0, 0.0, 1.0], ID);
        let bs = [0.2, 0.3, 0.15];

        // one end over a face: a single contact, the segment's other end clear of the box
        let c = capsule_box(0.0, &pose([0.05, 0.02, 1.27], [0.9659258, 0.2588190, 0.0, 0.0]), [0.04, 0.1], &bx, bs);
        assert_eq!(c.len(), 1, "{c:?}");
        check(&c[0], -0.006602544054601638, [0.05, 0.06999999363270755, 1.1466987279726992], [0.0, 0.0, -1.0], 1e-15);

        // lying along a face: both ends, from the second sphere MuJoCo places at the far end of the overlap
        let c = capsule_box(0.0, &pose([0.04, 0.02, 1.18], [0.7071068, 0.0, 0.7071068, 0.0]), [0.04, 0.1], &bx, bs);
        assert_eq!(c.len(), 2, "{c:?}");
        check(&c[0], -0.010000000000000057, [-0.06000000000000003, 0.02, 1.145], [0.0, 0.0, -1.0], 1e-15);
        check(&c[1], -0.010000000000000057, [0.14000000000000004, 0.02, 1.145], [0.0, 0.0, -1.0], 1e-15);

        // across an edge: two contacts along the capsule, both on the top face
        let c = capsule_box(0.0, &pose([0.2, 0.1, 1.17], [0.7071068, 0.7071068, 0.0, 0.0]), [0.04, 0.15], &bx, bs);
        assert_eq!(c.len(), 2, "{c:?}");
        check(&c[0], -0.020000000000000066, [0.2, 0.25, 1.14], [0.0, 0.0, -1.0], 1e-15);
        check(&c[1], -0.020000000000000066, [0.2, -0.05000000000000002, 1.14], [0.0, 0.0, -1.0], 1e-15);

        // at a corner, pointing away from it: one contact, its normal off the box's side faces
        let c = capsule_box(0.0, &pose([0.21, 0.31, 1.15], [0.8804762, 0.2798481, 0.3647052, 0.1159170]), [0.04, 0.1], &bx, bs);
        assert_eq!(c.len(), 1, "{c:?}");
        check(&c[0], -0.02633974667759746, [0.1934150655599349, 0.2885945538368705, 1.1474118075402184], [-0.49999983072470044, -0.8660255015155565, 0.0], 1e-9);

        // clear of the box: no contact
        assert!(capsule_box(0.0, &pose([0.05, 0.02, 1.4], [0.7071068, 0.0, 0.7071068, 0.0]), [0.04, 0.1], &bx, bs).is_empty());
    }

    #[test]
    fn the_dispatcher_orders_types_and_flips_a_swapped_normal() {
        let floor = CollisionGeom { kind: GeomType::Plane, pose: GeomPose { pos: Vector3::zeros(), mat: Matrix3::identity() }, size: [1.0, 1.0, 0.1], hull: None, hfield: None };
        let ball = CollisionGeom { kind: GeomType::Sphere, pose: pose([0.2, 0.3, 0.095], ID), size: [0.1, 0.0, 0.0], hull: None, hfield: None };
        let a = collide_pair(0.0, &floor, &ball).unwrap();
        let b = collide_pair(0.0, &ball, &floor).unwrap();
        assert_eq!(a.len(), 1);
        assert!((a[0].normal + b[0].normal).norm() < 1e-15 && (a[0].pos - b[0].pos).norm() < 1e-15);
        let mesh = crate::TriMesh3 {
            verts: vec![Vector3::new(-0.1, -0.1, -0.1), Vector3::new(0.1, -0.1, -0.1), Vector3::new(0.0, 0.1, -0.1), Vector3::new(0.0, 0.0, 0.1)],
            tris: vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]],
        };
        let hull = crate::mujoco_hull::MeshHull::new(&mesh).unwrap();
        let tet = CollisionGeom { kind: GeomType::Mesh, pose: pose([0.0, 0.0, 0.05], ID), size: [0.0; 3], hull: Some(&hull), hfield: None };
        let c = collide_pair(0.0, &floor, &tet).unwrap();
        // the deepest vertex first, then the rest of its bottom face (MuJoCo 3.13's `mjc_PlaneConvex`)
        assert_eq!(c.len(), 3);
        // 1.5e-9: the mesh's vertices are stored as `f32`, as MuJoCo stores them (−0.1 → −0.100000001490116)
        for k in &c {
            assert!((k.dist + 0.05).abs() < 2e-9 && (k.pos.z + 0.025).abs() < 2e-9, "{k:?}");
        }
        let bare = CollisionGeom { kind: GeomType::Mesh, pose: tet.pose, size: [0.0; 3], hull: None, hfield: None };
        assert!(collide_pair(0.0, &floor, &bare).is_err(), "a mesh without hull data names itself");
    }
}
