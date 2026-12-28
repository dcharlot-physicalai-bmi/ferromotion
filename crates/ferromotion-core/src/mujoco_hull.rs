//! **A mesh as MuJoCo's collision pipeline sees it** — its convex hull with the adjacency and the merged
//! coplanar polygons that MuJoCo's native CCD walks (`mjCMesh::MakeGraph`, `MakePolygons`,
//! `MakePolygonNormals` in `user_mesh.cc`).
//!
//! MuJoCo hulls with qhull and keeps: the hull's vertices (as indices into the mesh's own vertex list), the
//! hull triangles, and per hull vertex its neighbours (the "graph" its hill-climbing support walks). It then
//! merges hull triangles whose normals round to the same `(θ, φ)` at a 0.01 rad resolution into polygons,
//! traces each polygon's boundary path, and stores the polygon normal (from its first three vertices) and a
//! vertex → polygons map. Those polygons are what `multicontact` clips against each other to produce up to
//! four contact points from a face–face collision, and what `mjc_PlaneConvex` reads to add a face's other
//! corners to the plane's first contact.
//!
//! ⭐ THREE frames, as `mjCMesh::Process` has them. The hull and the polygon merge run on the vertices AS
//! THE FILE STATES THEM (`f32`, before `refpos`, `refquat` and `scale`: `MakeGraph` and `MakePolygons` come
//! first), the polygon normals are recomputed from the FINAL `f64` vertices, CoM-centred in the principal
//! frame, and the collider reads the final vertices rounded to `f32`. 3.13 takes each normal from the
//! polygon's first three vertices and does not reverse the cycle. 4.x (`orient_4`) reverses the tail of
//! each polygon when the scale determinant is negative, then replaces every normal with Newell's method.
//!
//! ⭐ The hull is qhull's own ([`crate::qhull::mesh_graph`], a port verified integer for integer against
//! MuJoCo's `mesh_graph` on all 794 Menagerie collision meshes): the same vertices in the same order, each
//! vertex's neighbours in the same order, the same triangles in the same order and orientation — so the
//! polygons merge from the same faces in the same sequence, and the support function climbs the same graph
//! from the same seeds (`mesh_extrema`). A mesh the port refuses (a qhull path it does not carry) falls back
//! to [`crate::try_convex_hull_3d`]: the same polytope, not the same order.
//!
//! ⭐ And the polygons come out in MuJoCo's ORDER, which is not the faces' order: `MakePolygons` gathers them
//! in a `std::unordered_map` keyed by the rounded normal angles and walks it. The published path is libc++
//! (`libcpp_unordered_order`, with MuJoCo's xor `PairHash`). `64156abe` links libstdc++ and hashes a pair
//! with `hash(a) ^ hash(b)`. `4849b2dd` and `5491d70f` link the same libstdc++ but their `PairHash` is
//! `h1 ^ (h2 + 0x9e3779b9 + (h1 << 6) + (h1 >> 2))`. The collider reads polygons by index — a vertex's
//! polygons are listed in index order and the first of equal candidates wins.

use crate::TriMesh3;
use nalgebra::Vector3;
use std::collections::HashMap;

/// One merged coplanar polygon of the hull: its boundary vertex indices (into the mesh's vertices, in
/// order) and its normal.
#[derive(Clone, Debug)]
pub struct HullPolygon {
    pub verts: Vec<usize>,
    pub normal: Vector3<f64>,
}

/// The hull data MuJoCo's collision code reads from a mesh geom.
#[derive(Clone, Debug)]
pub struct MeshHull {
    /// Every mesh vertex, rounded to `f32` (MuJoCo stores mesh vertices as float).
    pub verts: Vec<Vector3<f64>>,
    /// Indices of the mesh vertices that lie on the hull.
    pub hull_verts: Vec<usize>,
    /// Hull triangles as mesh-vertex indices, wound outward in the FILE's frame — which is inward in the
    /// stored one on a mirrored mesh.
    pub hull_faces: Vec<[usize; 3]>,
    /// `<mesh maxhullvert>` if the model set one. A capped hull does NOT contain every mesh vertex — that is
    /// what the cap buys — so anything checking containment has to know.
    pub max_verts: Option<usize>,
    /// Merged coplanar polygons of the hull.
    pub polygons: Vec<HullPolygon>,
    /// For each mesh vertex, the polygons it belongs to (`mesh_polymap`).
    pub polymap: Vec<Vec<usize>>,
    /// qhull's hull graph as MuJoCo stores it (`mesh_graph`) and the 27 seeds its hill-climbing support
    /// starts from (`mesh_extrema`); `None` when the hull did not come from the qhull port.
    pub graph: Option<MeshGraph>,
}

/// `mesh_graph` split into its arrays, with `mesh_extrema`.
#[derive(Clone, Debug)]
pub struct MeshGraph {
    /// Per hull vertex, where its neighbour list starts in `edge_localid`.
    pub vert_edgeadr: Vec<usize>,
    /// Per hull vertex, its index in the mesh's vertex list.
    pub vert_globalid: Vec<usize>,
    /// Neighbour lists (hull-local indices), each ended by −1.
    pub edge_localid: Vec<i32>,
    /// For the 27 features of a unit cube (`cx, cy, cz ∈ {−1, 0, 1}`, x slowest), the hull vertex furthest
    /// along it, in `f32` as MuJoCo computes it from the stored vertices.
    pub extrema: [usize; 27],
}

/// `mjMESH_HILLCLIMB_MIN`: below this many mesh vertices MuJoCo scans them all instead of climbing.
const HILLCLIMB_MIN: usize = 10;

/// `dot3f` as clang contracts it: `a·b` with the first product fused.
fn dot3f(a: &Vector3<f64>, b: &Vector3<f64>) -> f64 {
    a.z.mul_add(b.z, a.x.mul_add(b.x, a.y * b.y))
}

const MINVAL: f64 = 1e-15;
/// `kAngleTol` in `mjCMesh::MakePolygons`.
const ANGLE_TOL: f64 = 0.01;

/// `MakePolygonNormals` in `5491d70f`: Newell's method. `mjuu_dot3` is `z² + (x² + y²)`, then each
/// component is divided by the norm. A normal shorter than `mjEPS` (1e-14) is `(1, 0, 0)`.
fn newell_normal(verts: &[Vector3<f64>], idx: &[usize]) -> Vector3<f64> {
    let mut n = Vector3::<f64>::zeros();
    let nv = idx.len();
    if nv == 0 || verts.is_empty() {
        return Vector3::<f64>::x();
    }
    for j in 0..nv {
        let v0 = verts[idx[j]];
        let v1 = verts[idx[(j + 1) % nv]];
        n.x += (v0.y - v1.y) * (v0.z + v1.z);
        n.y += (v0.z - v1.z) * (v0.x + v1.x);
        n.z += (v0.x - v1.x) * (v0.y + v1.y);
    }
    let n2: f64 = (n.z * n.z) + (n.x * n.x + n.y * n.y);
    let nrm = n2.sqrt();
    if nrm < 1e-14 {
        Vector3::<f64>::x()
    } else {
        Vector3::<f64>::new(n.x / nrm, n.y / nrm, n.z / nrm)
    }
}

impl MeshHull {
    /// Build from a mesh in its own frame (after `scale`/`refpos`/`refquat`). `None` when the vertices have
    /// no 3-D hull (fewer than four, collinear, coplanar — MuJoCo refuses those meshes at compile time).
    pub fn new(mesh: &TriMesh3) -> Option<Self> {
        Self::with_max_verts(mesh, None)
    }

    /// The same, with MJCF's `<mesh maxhullvert>` — the hull qhull would build under `Q9 TA<n−4>`. A capped
    /// hull is an under-approximation of the mesh and MuJoCo collides against it anyway. The mesh is taken
    /// to be in all three frames at once; see [`MeshHull::from_frames`] for a mesh that is not.
    pub fn with_max_verts(mesh: &TriMesh3, max_verts: Option<usize>) -> Option<Self> {
        Self::from_frames(&mesh.verts, mesh, &mesh.verts, max_verts)
    }

    /// **As `mjCMesh::Process` builds it**, from the vertex list in its three frames (same indices in all
    /// three): `file`, as the file states it, where the hull is built and the polygons merged; `stored`, the
    /// processed mesh MuJoCo keeps (rounded to `f32` here), which the collider reads; and `final_f64`, the
    /// same vertices before that rounding, which the polygon normals are computed from.
    pub fn from_frames(file: &[Vector3<f64>], stored: &TriMesh3, final_f64: &[Vector3<f64>], max_verts: Option<usize>) -> Option<Self> {
        let key_verts: Vec<Vector3<f64>> = file.iter().map(|v| v.map(|x| x as f32 as f64)).collect();
        let verts: Vec<Vector3<f64>> = stored.verts.iter().map(|v| v.map(|x| x as f32 as f64)).collect();
        if key_verts.len() != verts.len() || final_f64.len() != verts.len() {
            return None;
        }
        let pts: Vec<[f64; 3]> = key_verts.iter().map(|v| [v.x, v.y, v.z]).collect();
        let (hull_faces, hull_verts, graph) = match crate::qhull::mesh_graph(&pts, max_verts) {
            Ok(g) => {
                let nv = g[0] as usize;
                let nf = g[1] as usize;
                let vert_edgeadr: Vec<usize> = g[2..2 + nv].iter().map(|&x| x as usize).collect();
                let vert_globalid: Vec<usize> = g[2 + nv..2 + 2 * nv].iter().map(|&x| x as usize).collect();
                let edge_localid: Vec<i32> = g[2 + 2 * nv..2 + 3 * nv + 3 * nf].to_vec();
                let faces: Vec<[usize; 3]> = g[2 + 3 * nv + 3 * nf..].chunks(3).map(|t| [t[0] as usize, t[1] as usize, t[2] as usize]).collect();
                // `mesh_extrema`, from the stored float vertices in float arithmetic
                let mut max_val = [f32::MIN; 27];
                let mut extrema = [0usize; 27];
                for (local, &global) in vert_globalid.iter().enumerate() {
                    let (x, y, z) = (verts[global].x as f32, verts[global].y as f32, verts[global].z as f32);
                    let mut k = 0;
                    for cx in -1..=1 {
                        for cy in -1..=1 {
                            for cz in -1..=1 {
                                let dot = x * cx as f32 + y * cy as f32 + z * cz as f32;
                                if dot > max_val[k] {
                                    max_val[k] = dot;
                                    extrema[k] = local;
                                }
                                k += 1;
                            }
                        }
                    }
                }
                let hull_verts = vert_globalid.clone();
                (faces, hull_verts, Some(MeshGraph { vert_edgeadr, vert_globalid, edge_localid, extrema }))
            }
            Err(_) => {
                let hull = crate::try_convex_hull_3d_capped(&key_verts, max_verts)?;
                // the hull mesh's vertices are a subset of the file's (same coordinates); map each back to its index
                let mut index_of: HashMap<[u64; 3], usize> = HashMap::new();
                for (i, v) in key_verts.iter().enumerate() {
                    index_of.entry([v.x.to_bits(), v.y.to_bits(), v.z.to_bits()]).or_insert(i);
                }
                let back: Vec<usize> = hull.verts.iter().map(|v| index_of[&[v.x.to_bits(), v.y.to_bits(), v.z.to_bits()]]).collect();
                let hull_faces: Vec<[usize; 3]> = hull.tris.iter().map(|t| [back[t[0]], back[t[1]], back[t[2]]]).collect();
                let mut hull_verts: Vec<usize> = back.clone();
                hull_verts.sort_unstable();
                hull_verts.dedup();
                (hull_faces, hull_verts, None)
            }
        };
        let polygons = make_polygons(&key_verts, &hull_faces, final_f64);
        let mut polymap = vec![Vec::new(); verts.len()];
        for (pi, p) in polygons.iter().enumerate() {
            for &v in &p.verts {
                polymap[v].push(pi);
            }
        }
        Some(Self { verts, hull_verts, hull_faces, polygons, polymap, max_verts, graph })
    }

    /// `5491d70f` / `4849b2dd` after `MakePolygons`. A negative scale determinant reverses each polygon's
    /// tail (`reverse(begin+1, end)`), which 3.13 does not. `MakePolygonNormals` then replaces every normal
    /// with Newell's method on the final double vertices, mirrored or not.
    pub fn orient_4(&mut self, final_f64: &[Vector3<f64>], mirrored: bool) {
        for p in &mut self.polygons {
            if mirrored && p.verts.len() >= 2 {
                p.verts[1..].reverse();
            }
            if final_f64.len() == self.verts.len() {
                p.normal = newell_normal(final_f64, &p.verts);
            }
        }
    }

    /// `mjc_meshSupport`: the vertex most along `local_dir` (mesh frame), scanning the hull's vertices from
    /// `-FLT_MAX`, with MuJoCo's tie rule: a cached previous answer (`start`) is compared first and kept on
    /// an exact tie, otherwise the lowest index wins. MuJoCo hill-climbs its vertex graph instead once a mesh
    /// has ten or more vertices; that reaches the same support VALUE and can differ only in which of several
    /// tied vertices it names. Returns `(index, vertex)`.
    pub fn support(&self, local_dir: &Vector3<f64>, start: Option<usize>) -> (usize, Vector3<f64>) {
        let mut best = -(f32::MAX as f64);
        let mut imax = 0;
        if let Some(i) = start.filter(|&i| i < self.verts.len()) {
            imax = i;
            best = local_dir.dot(&self.verts[i]);
        }
        // only hull vertices can be extreme; scanning them (not every mesh vertex) reaches the same value —
        // Menagerie collision meshes run to 23k vertices, of which a few hundred are on the hull
        for &i in &self.hull_verts {
            let d = local_dir.dot(&self.verts[i]);
            if d > best {
                best = d;
                imax = i;
            }
        }
        (imax, self.verts[imax])
    }

    /// **MuJoCo's mesh support, exactly**: `mjc_hillclimbSupport` on the hull graph for a mesh of at least
    /// ten vertices — seeded at `mesh_extrema` for the direction's cube feature, or at the cached `meshindex`
    /// when that is at least as far along — and `mjc_meshSupport`'s scan of every mesh vertex otherwise (from
    /// the cached `vertindex`, first maximum wins). Updates both caches as MuJoCo does; returns the vertex in
    /// the mesh frame.
    pub fn support_mujoco(&self, local_dir: &Vector3<f64>, vertindex: &mut i64, meshindex: &mut i64) -> Vector3<f64> {
        match &self.graph {
            Some(g) if self.verts.len() >= HILLCLIMB_MIN => {
                let c = |x: f64| (x > 0.4) as usize + 1 - (x < -0.4) as usize;
                let grid_idx = g.extrema[c(local_dir.x) * 9 + c(local_dir.y) * 3 + c(local_dir.z)];
                // `dot3f` in `mjc_hillclimbSupport` (`64156abe`): `(x*dx + y*dy) + z*dz`,
                // separate multiplies. The published path stays fused.
                let at = |local: usize| {
                    let v = &self.verts[g.vert_globalid[local]];
                    if crate::fp_contract::contract_off_line() {
                        (local_dir.x * v.x + local_dir.y * v.y) + local_dir.z * v.z
                    } else {
                        dot3f(local_dir, v)
                    }
                };
                let mut imax = if *meshindex >= 0 {
                    let cached = at(*meshindex as usize);
                    let seed = at(grid_idx);
                    if seed > cached {
                        grid_idx
                    } else {
                        *meshindex as usize
                    }
                } else {
                    grid_idx
                };
                let mut max = at(imax);
                let mut prev = usize::MAX;
                while imax != prev {
                    prev = imax;
                    let mut i = g.vert_edgeadr[imax];
                    while g.edge_localid[i] >= 0 {
                        let sub = g.edge_localid[i] as usize;
                        let vdot = at(sub);
                        if vdot > max {
                            max = vdot;
                            imax = sub;
                        }
                        i += 1;
                    }
                }
                *meshindex = imax as i64;
                *vertindex = g.vert_globalid[imax] as i64;
                self.verts[g.vert_globalid[imax]]
            }
            _ => {
                let mut max = -(f32::MAX as f64);
                let mut imax = 0usize;
                if *vertindex >= 0 {
                    imax = *vertindex as usize;
                    let v = &self.verts[imax];
                    max = if crate::fp_contract::contract_off_line() {
                        (local_dir.x * v.x + local_dir.y * v.y) + local_dir.z * v.z
                    } else {
                        dot3f(local_dir, v)
                    };
                }
                for (i, v) in self.verts.iter().enumerate() {
                    let vdot = if crate::fp_contract::contract_off_line() {
                        (local_dir.x * v.x + local_dir.y * v.y) + local_dir.z * v.z
                    } else {
                        dot3f(local_dir, v)
                    };
                    if vdot > max {
                        max = vdot;
                        imax = i;
                    }
                }
                *vertindex = imax as i64;
                self.verts[imax]
            }
        }
    }

    /// `mjCGeom::GetRBound` for a mesh geom: the norm of the half-extents of the vertex bounds, which are
    /// symmetric about the origin only by accident — MuJoCo takes the larger magnitude per axis.
    pub fn rbound(&self) -> f64 {
        let mut h = [0.0f64; 3];
        for v in &self.verts {
            for k in 0..3 {
                h[k] = h[k].max(v[k].abs());
            }
        }
        (h[0] * h[0] + h[1] * h[1] + h[2] * h[2]).sqrt()
    }
}

/// `mjuu_crossvec` as clang contracts it: each component's first product fused.
fn crossvec(b: &Vector3<f64>, c: &Vector3<f64>) -> Vector3<f64> {
    Vector3::new(b.y.mul_add(c.z, -(b.z * c.y)), b.z.mul_add(c.x, -(b.x * c.z)), b.x.mul_add(c.y, -(b.y * c.x)))
}

/// `mjuu_dot3` as clang contracts it.
fn dot3(a: &Vector3<f64>, b: &Vector3<f64>) -> f64 {
    a.z.mul_add(b.z, a.x.mul_add(b.x, a.y * b.y))
}

/// `MeshPolygonKey`: the rounded spherical angles of a face normal, or `None` for a degenerate face.
fn polygon_key(v1: &Vector3<f64>, v2: &Vector3<f64>, v3: &Vector3<f64>) -> Option<(i64, i64)> {
    let n = crossvec(&(v2 - v1), &(v3 - v1));
    let norm = dot3(&n, &n).sqrt();
    if norm < MINVAL {
        return None;
    }
    // `+ 0.0` turns a negative zero positive: atan2 is sensitive to the sign of zero (MuJoCo does the same)
    let n = Vector3::new(n.x / norm + 0.0, n.y / norm + 0.0, n.z / norm + 0.0);
    if n.z.abs() > 1.0 - 1e-7 {
        let rphi = if n.z < 0.0 { (std::f64::consts::PI / ANGLE_TOL).round() } else { 0.0 };
        return Some((0, rphi as i64));
    }
    let rtheta = (n.y.atan2(n.x) / ANGLE_TOL).round();
    let rphi = (n.z.acos() / ANGLE_TOL).round();
    Some((rtheta as i64, rphi as i64))
}

/// `MeshPolygon`: directed boundary edges of a growing coplanar polygon, with island bookkeeping.
/// (The rounded-angle normal MuJoCo's constructor also sets is dropped: `MakePolygonNormals` overwrites it.)
struct MeshPolygon {
    edges: Vec<(usize, usize)>,
    islands: Vec<usize>,
    nisland: usize,
}

impl MeshPolygon {
    fn new(v1: usize, v2: usize, v3: usize) -> Self {
        Self { edges: vec![(v1, v2), (v2, v3), (v3, v1)], islands: vec![0, 0, 0], nisland: 1 }
    }

    fn combine_islands(&mut self, a: &mut usize, b: &mut usize) {
        if *b < *a {
            std::mem::swap(a, b);
        }
        for k in self.islands.iter_mut() {
            if *k == *b {
                *k = *a;
            } else if *k > *b {
                *k -= 1;
            }
        }
    }

    fn insert_face(&mut self, v1: usize, v2: usize, v3: usize) {
        let (mut add1, mut add2, mut add3) = (true, true, true);
        let mut island: Option<usize> = None;
        if let Some(i) = self.edges.iter().position(|e| *e == (v2, v1)) {
            add1 = false;
            island = Some(self.islands[i]);
            self.edges.remove(i);
            self.islands.remove(i);
        }
        if let Some(i) = self.edges.iter().position(|e| *e == (v3, v2)) {
            let mut island2 = self.islands[i];
            match island {
                None => island = Some(island2),
                Some(mut isl) if isl != island2 => {
                    self.nisland -= 1;
                    self.combine_islands(&mut isl, &mut island2);
                    island = Some(isl);
                }
                _ => {}
            }
            add2 = false;
            self.edges.remove(i);
            self.islands.remove(i);
        }
        if let Some(i) = self.edges.iter().position(|e| *e == (v1, v3)) {
            let mut island3 = self.islands[i];
            match island {
                None => island = Some(island3),
                Some(mut isl) if isl != island3 => {
                    self.nisland -= 1;
                    self.combine_islands(&mut isl, &mut island3);
                    island = Some(isl);
                }
                _ => {}
            }
            add3 = false;
            self.edges.remove(i);
            self.islands.remove(i);
        }
        let island = match island {
            Some(i) => i,
            None => {
                self.nisland += 1;
                self.nisland - 1
            }
        };
        if add1 {
            self.edges.push((v1, v2));
            self.islands.push(island);
        }
        if add2 {
            self.edges.push((v2, v3));
            self.islands.push(island);
        }
        if add3 {
            self.edges.push((v3, v1));
            self.islands.push(island);
        }
    }

    fn paths(&self) -> Vec<Vec<usize>> {
        // `64156abe` `MeshPolygon::Paths` returns a triangle as the three edge starts, in the
        // order the edges were stored. `4849b2dd` and `5491d70f` dropped that shortcut and walk
        // the edges, so a triangle whose edges are not stored in cycle order comes out reversed.
        if self.edges.len() == 3 && !crate::fp_contract::oracle_4_0_schedules() {
            return vec![vec![self.edges[0].0, self.edges[1].0, self.edges[2].0]];
        }
        let mut paths = Vec::new();
        for i in 0..self.nisland {
            let mut path: Vec<usize> = Vec::new();
            for (j, e) in self.edges.iter().enumerate() {
                if self.islands[j] == i {
                    path.push(e.0);
                    path.push(e.1);
                    break;
                }
            }
            if path.is_empty() {
                continue;
            }
            let mut next = *path.last().unwrap();
            for _ in 0..self.edges.len() {
                let mut finished = false;
                for k in 1..self.edges.len() {
                    if self.islands[k] == i && self.edges[k].0 == next {
                        next = self.edges[k].1;
                        if next == path[0] {
                            paths.push(path.clone());
                            finished = true;
                            break;
                        }
                        path.push(next);
                        break;
                    }
                }
                if finished {
                    break;
                }
            }
        }
        paths
    }
}

/// `mjCMesh::MakePolygons` + `MakePolygonNormals`: merge hull triangles by rounded normal and trace paths
/// in the file's frame (`verts`), then take each polygon's normal from its first three vertices in the
/// final one (`normal_verts`).
fn make_polygons(verts: &[Vector3<f64>], faces: &[[usize; 3]], normal_verts: &[Vector3<f64>]) -> Vec<HullPolygon> {
    // insertion order matters for the output order; keep it as a Vec keyed by the rounded angles
    let mut keys: Vec<(i64, i64)> = Vec::new();
    let mut polys: Vec<MeshPolygon> = Vec::new();
    for f in faces {
        let (v1, v2, v3) = (f[0], f[1], f[2]);
        let Some(key) = polygon_key(&verts[v1], &verts[v2], &verts[v3]) else { continue };
        match keys.iter().position(|k| *k == key) {
            Some(i) => polys[i].insert_face(v1, v2, v3),
            None => {
                keys.push(key);
                polys.push(MeshPolygon::new(v1, v2, v3));
            }
        }
    }
    // The published path walks polygons in libc++ order, which is what the Apple build does.
    // 3.13 contract-off (`64156abe`) links libstdc++ and hashes a pair with `hash(a) ^ hash(b)`.
    // 4.0.0 and 4.0.1 (`4849b2dd`, `5491d70f`) use the same libstdc++ table, but `PairHash` is
    // `h1 ^ (h2 + 0x9e3779b9 + (h1 << 6) + (h1 >> 2))`. `alignedFaceEdge` keeps the first face.
    let order = if crate::fp_contract::oracle_4_0_schedules() {
        let hashes: Vec<u64> = keys.iter().map(|&(t, p)| libstdcpp_hash_combine(libstdcpp_hash_f64(t as f64), libstdcpp_hash_f64(p as f64))).collect();
        libstdcpp_unordered_order(&hashes)
    } else if crate::fp_contract::contract_off() {
        let hashes: Vec<u64> = keys.iter().map(|&(t, p)| libstdcpp_hash_f64(t as f64) ^ libstdcpp_hash_f64(p as f64)).collect();
        libstdcpp_unordered_order(&hashes)
    } else {
        let hashes: Vec<u64> = keys.iter().map(|&(t, p)| double_hash(t as f64) ^ double_hash(p as f64)).collect();
        libcpp_unordered_order(&hashes)
    };
    let mut out = Vec::new();
    for i in order {
        let p = &polys[i];
        for path in p.paths() {
            if path.len() < 3 {
                continue;
            }
            out.push(HullPolygon { normal: make_normal(&normal_verts[path[0]], &normal_verts[path[1]], &normal_verts[path[2]]), verts: path });
        }
    }
    out
}

/// libc++'s `std::hash<double>` on a 64-bit target: the value's bits, with ±0 hashing to 0.
fn double_hash(x: f64) -> u64 {
    if x == 0.0 {
        0
    } else {
        x.to_bits()
    }
}

/// **The order a libc++ `std::unordered_map` iterates its keys**, given each key's hash in insertion order
/// (keys distinct). libc++ keeps one singly linked list with a bucket array of "node before this bucket's
/// first node" pointers: a key landing in an empty bucket goes to the FRONT of the list; one landing in a
/// used bucket goes right after that bucket's predecessor. The table starts at 2 buckets and, when an insert
/// would exceed a load factor of 1, rehashes to the next prime ≥ `2·buckets + 1` (`__rehash`), relinking the
/// list bucket by bucket (`__do_rehash`). The result is a permutation of `0..hashes.len()`.
fn libcpp_unordered_order(hashes: &[u64]) -> Vec<usize> {
    const NIL: usize = usize::MAX;
    const BB: usize = 0; // the before-begin node; key i is node i + 1
    let n = hashes.len();
    let hash = |node: usize| hashes[node - 1];
    let constrain = |h: u64, bc: usize| -> usize {
        let bc64 = bc as u64;
        if bc & (bc - 1) == 0 {
            (h & (bc64 - 1)) as usize
        } else if h < bc64 {
            h as usize
        } else {
            (h % bc64) as usize
        }
    };
    let is_hash_power2 = |bc: usize| bc > 2 && bc & (bc - 1) == 0;
    let next_prime = |mut k: usize| -> usize {
        let is_prime = |k: usize| k >= 2 && (2..).take_while(|d| d * d <= k).all(|d| !k.is_multiple_of(d));
        while !is_prime(k) {
            k += 1;
        }
        k
    };
    let mut next = vec![NIL; n + 1];
    let mut buckets: Vec<usize> = Vec::new();
    let mut size = 0usize;
    let do_rehash = |nbc: usize, next: &mut Vec<usize>, buckets: &mut Vec<usize>| {
        *buckets = vec![NIL; nbc];
        let mut pp = BB;
        let mut cp = next[BB];
        if cp != NIL {
            let mut phash = constrain(hash(cp), nbc);
            buckets[phash] = pp;
            pp = cp;
            cp = next[cp];
            while cp != NIL {
                let chash = constrain(hash(cp), nbc);
                if chash == phash {
                    pp = cp;
                } else if buckets[chash] == NIL {
                    buckets[chash] = pp;
                    pp = cp;
                    phash = chash;
                } else {
                    next[pp] = next[cp];
                    next[cp] = next[buckets[chash]];
                    let b = buckets[chash];
                    next[b] = cp;
                }
                cp = next[pp];
            }
        }
    };
    for node in 1..=n {
        let bc = buckets.len();
        if (size + 1) as f32 > bc as f32 || bc == 0 {
            let want = (2 * bc + usize::from(!is_hash_power2(bc))).max(((size + 1) as f32).ceil() as usize);
            let nbc = if want == 1 {
                2
            } else if want & (want - 1) != 0 {
                next_prime(want)
            } else {
                want
            };
            if nbc > bc {
                do_rehash(nbc, &mut next, &mut buckets);
            }
        }
        let bc = buckets.len();
        let chash = constrain(hash(node), bc);
        let pn = buckets[chash];
        if pn == NIL {
            next[node] = next[BB];
            next[BB] = node;
            buckets[chash] = BB;
            if next[node] != NIL {
                let h = constrain(hash(next[node]), bc);
                buckets[h] = node;
            }
        } else {
            next[node] = next[pn];
            next[pn] = node;
        }
        size += 1;
    }
    let mut order = Vec::with_capacity(n);
    let mut p = next[BB];
    while p != NIL {
        order.push(p - 1);
        p = next[p];
    }
    order
}

/// 4.0.x `PairHash`: `h1 ^ (h2 + 0x9e3779b9 + (h1 << 6) + (h1 >> 2))`, all `size_t`.
fn libstdcpp_hash_combine(h1: u64, h2: u64) -> u64 {
    h1 ^ h2.wrapping_add(0x9e3779b9).wrapping_add(h1 << 6).wrapping_add(h1 >> 2)
}

/// libstdc++ `std::hash<double>`: `_Hash_bytes` of the IEEE bits, seed `0xc70f6907`, and ±0 hashes to 0.
/// `std::hash<int>` is the identity (`static_cast<size_t>`). The polygon key is a pair of doubles.
fn libstdcpp_hash_f64(x: f64) -> u64 {
    if x == 0.0 {
        return 0;
    }
    libstdcpp_hash_bytes(&x.to_ne_bytes(), 0xc70f6907)
}

fn libstdcpp_hash_bytes(data: &[u8], seed: u64) -> u64 {
    const MUL: u64 = (0xc6a4a793 << 32) + 0x5bd1e995;
    let mut hash = seed ^ (data.len() as u64).wrapping_mul(MUL);
    let mut i = 0;
    while i + 8 <= data.len() {
        let mut w = u64::from_le_bytes(data[i..i + 8].try_into().unwrap());
        w = w.wrapping_mul(MUL);
        w ^= w >> 47;
        w = w.wrapping_mul(MUL);
        hash ^= w;
        hash = hash.wrapping_mul(MUL);
        i += 8;
    }
    hash ^= hash >> 47;
    hash = hash.wrapping_mul(MUL);
    hash ^= hash >> 47;
    hash
}

/// libstdc++ `unordered_map` iteration for unique keys.
///
/// The bucket counts are `__prime_list` in `libstdc++.so.6.0.33` (symbol
/// `_ZNSt8__detail12__prime_listE`, 304 increasing primes). `_M_next_bkt` returns the first prime
/// greater than or equal to its argument; for arguments at most 13 it uses the 14-byte table that
/// sits immediately in front of that list, which is the same sequence. The map is default-constructed
/// (`MakePolygons` does not call `reserve`): the first insert grows from 1 bucket through
/// `_Prime_rehash_policy` with `max_load_factor` 1 and growth 2, so the first real bucket count is 11.
/// A node goes to the head of its bucket, or immediately after `before_begin` when the bucket is empty.
/// Iteration starts at `before_begin._M_nxt`. Checked against g++ 14 on this host.
fn libstdcpp_unordered_order(hashes: &[u64]) -> Vec<usize> {
    const PRIMES: &[u64] = &[
        2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37,
        41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89,
        97, 103, 109, 113, 127, 137, 139, 149, 157, 167, 179, 193,
        199, 211, 227, 241, 257, 277, 293, 313, 337, 359, 383, 409,
        439, 467, 503, 541, 577, 619, 661, 709, 761, 823, 887, 953,
        1031, 1109, 1193, 1289, 1381, 1493, 1613, 1741, 1879, 2029, 2179, 2357,
        2549, 2753, 2971, 3209, 3469, 3739, 4027, 4349, 4703, 5087, 5503, 5953,
        6427, 6949, 7517, 8123, 8783, 9497, 10273, 11113, 12011, 12983, 14033, 15173,
        16411, 17749, 19183, 20753, 22447, 24281, 26267, 28411, 30727, 33223, 35933, 38873,
        42043, 45481, 49201, 53201, 57557, 62233, 67307, 72817, 78779, 85229, 92203, 99733,
        107897, 116731, 126271, 136607, 147793, 159871, 172933, 187091, 202409, 218971, 236897, 256279,
        277261, 299951, 324503, 351061, 379787, 410857, 444487, 480881, 520241, 562841, 608903, 658753,
        712697, 771049, 834181, 902483, 976369, 1056323, 1142821, 1236397, 1337629, 1447153, 1565659, 1693859,
        1832561, 1982627, 2144977, 2320627, 2510653, 2716249, 2938679, 3179303, 3439651, 3721303, 4026031, 4355707,
        4712381, 5098259, 5515729, 5967347, 6456007, 6984629, 7556579, 8175383, 8844859, 9569143, 10352717, 11200489,
        12117689, 13109983, 14183539, 15345007, 16601593, 17961079, 19431899, 21023161, 22744717, 24607243, 26622317, 28802401,
        31160981, 33712729, 36473443, 39460231, 42691603, 46187573, 49969847, 54061849, 58488943, 63278561, 68460391, 74066549,
        80131819, 86693767, 93793069, 101473717, 109783337, 118773397, 128499677, 139022417, 150406843, 162723577, 176048909, 190465427,
        206062531, 222936881, 241193053, 260944219, 282312799, 305431229, 330442829, 357502601, 386778277, 418451333, 452718089, 489790921,
        529899637, 573292817, 620239453, 671030513, 725980837, 785430967, 849749479, 919334987, 994618837, 1076067617, 1164186217, 1259520799,
        1362662261, 1474249943, 1594975441, 1725587117, 1866894511, 2019773507, 2185171673, 2364114217, 2557710269, 2767159799, 2993761039, 3238918481,
        3504151727, 3791104843, 4101556399, 4294967291, 6442450933, 8589934583, 12884901857, 17179869143, 25769803693, 34359738337, 51539607367, 68719476731,
        103079215087, 137438953447, 206158430123, 274877906899, 412316860387, 549755813881, 824633720731, 1099511627689, 1649267441579, 2199023255531, 3298534883309, 4398046511093,
        6597069766607, 8796093022151, 13194139533241, 17592186044399, 26388279066581, 35184372088777, 52776558133177, 70368744177643, 105553116266399, 140737488355213, 211106232532861, 281474976710597,
        562949953421231, 1125899906842597, 2251799813685119, 4503599627370449, 9007199254740881, 18014398509481951, 36028797018963913, 72057594037927931, 144115188075855859, 288230376151711717, 576460752303423433, 1152921504606846883,
        2305843009213693951, 4611686018427387847, 9223372036854775783, 18446744073709551557
    ];
    let next_bkt = |n: usize| -> usize {
        let p = PRIMES[PRIMES.partition_point(|&p| p < n as u64)];
        usize::try_from(p).expect("libstdc++ bucket count exceeds usize")
    };
    let n = hashes.len();
    let nil = usize::MAX;
    let bb = n;
    let mut next = vec![nil; n + 1];
    let mut buckets: Vec<usize> = Vec::new();
    let mut bcount = 1usize;
    let mut next_resize = 0usize;
    let mut size = 0usize;
    let bkt_of = |h: u64, bc: usize| (h % bc as u64) as usize;
    let insert_begin = |bkt: usize, node: usize, bcount: usize, next: &mut [usize], buckets: &mut [usize], hashes: &[u64]| {
        if buckets[bkt] != nil {
            let before = buckets[bkt];
            next[node] = next[before];
            next[before] = node;
        } else {
            next[node] = next[bb];
            next[bb] = node;
            if next[node] != nil {
                let old = next[node];
                let ob = bkt_of(hashes[old], bcount);
                buckets[ob] = node;
            }
            buckets[bkt] = bb;
        }
    };
    for (i, &h) in hashes.iter().enumerate() {
        let mut do_rehash = false;
        let mut nb = 0usize;
        if size + 1 > next_resize {
            let base = if next_resize == 0 { (size + 1).max(11) } else { size + 1 };
            let min_bkts = base as f64;
            if min_bkts >= bcount as f64 {
                let nxtb = (min_bkts.floor() as usize + 1).max(bcount * 2);
                nb = next_bkt(nxtb);
                do_rehash = true;
            } else {
                next_resize = bcount;
            }
        }
        if do_rehash {
            let mut newb = vec![nil; nb];
            let mut p = next[bb];
            next[bb] = nil;
            let mut bbegin = 0usize;
            while p != nil {
                let nx = next[p];
                let bk = bkt_of(hashes[p], nb);
                if newb[bk] == nil {
                    next[p] = next[bb];
                    next[bb] = p;
                    newb[bk] = bb;
                    if next[p] != nil {
                        newb[bbegin] = p;
                    }
                    bbegin = bk;
                } else {
                    let before = newb[bk];
                    next[p] = next[before];
                    next[before] = p;
                }
                p = nx;
            }
            buckets = newb;
            bcount = nb;
            next_resize = bcount;
        }
        if buckets.len() != bcount {
            buckets = vec![nil; bcount];
        }
        next[i] = nil;
        insert_begin(bkt_of(h, bcount), i, bcount, &mut next, &mut buckets, hashes);
        size += 1;
    }
    let mut order = Vec::with_capacity(n);
    let mut p = next[bb];
    while p != nil {
        order.push(p);
        p = next[p];
    }
    order
}

/// `mjuu_makenormal`: the unit normal of `(b − a) × (c − a)`, or `(1, 0, 0)` below `mjEPS` = 1e-14. The
/// winding is whatever the three vertices carry; nothing here reorients it.
fn make_normal(a: &Vector3<f64>, b: &Vector3<f64>, c: &Vector3<f64>) -> Vector3<f64> {
    let (ab, ac) = (b - a, c - a);
    // `mjuu_makenormal` in 64156abe: separate products, then `normal[i] /= nrm`.
    // `mjuu_dot3` is `nz*nz + (nx*nx + ny*ny)`. The published path stays fused.
    let n = if crate::fp_contract::contract_off_line() {
        Vector3::new(ab.y * ac.z - ab.z * ac.y, ab.z * ac.x - ab.x * ac.z, ab.x * ac.y - ab.y * ac.x)
    } else {
        crossvec(&ab, &ac)
    };
    let nrm = if crate::fp_contract::contract_off_line() {
        (n.z * n.z + (n.x * n.x + n.y * n.y)).sqrt()
    } else {
        dot3(&n, &n).sqrt()
    };
    if nrm < 1e-14 {
        return Vector3::x();
    }
    n / nrm
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **libc++'s `unordered_map` iteration order, as MuJoCo's `MakePolygons` walks it** — pinned against a
    /// clang++/libc++ build inserting `std::pair<double, double>` keys under MuJoCo's `PairHash`
    /// (`hash(first) ^ hash(second)`): 15 keys (two rehashes) and 66 keys (six, up to 97 buckets). The
    /// emulation agreed with that build on all 3,000 random key sets tried, up to 800 keys.
    #[test]
    fn polygon_order_is_libcpps_unordered_map_order() {
        const SMALL_KEYS: [(f64, f64); 15] = [(2.0, 4.0), (3.0, 1.0), (0.0, 4.0), (-4.0, 1.0), (2.0, 0.0), (-3.0, 4.0), (-2.0, 3.0), (-2.0, 2.0), (-1.0, 2.0), (4.0, 3.0), (4.0, 0.0), (2.0, 2.0), (-4.0, 3.0), (3.0, 3.0), (0.0, 2.0)];
        const SMALL_ORDER: [usize; 15] = [7, 0, 8, 9, 2, 10, 6, 12, 5, 14, 1, 4, 13, 11, 3];
        const MID_KEYS: [(f64, f64); 66] = [(311.0, 199.0), (180.0, 36.0), (-203.0, 171.0), (96.0, 42.0), (-53.0, 63.0), (261.0, 191.0), (136.0, 60.0), (160.0, 68.0), (269.0, 67.0), (308.0, 268.0), (-210.0, 300.0), (236.0, 97.0), (15.0, 291.0), (206.0, 34.0), (-251.0, 49.0), (190.0, 275.0), (-51.0, 61.0), (-166.0, 256.0), (277.0, 257.0), (68.0, 149.0), (249.0, 214.0), (114.0, 147.0), (118.0, 124.0), (220.0, 37.0), (-253.0, 65.0), (129.0, 111.0), (-305.0, 260.0), (-75.0, 147.0), (107.0, 94.0), (114.0, 222.0), (-213.0, 5.0), (-12.0, 75.0), (-155.0, 111.0), (-257.0, 286.0), (-278.0, 3.0), (240.0, 149.0), (31.0, 109.0), (-186.0, 284.0), (1.0, 130.0), (94.0, 57.0), (98.0, 38.0), (220.0, 261.0), (15.0, 115.0), (50.0, 286.0), (206.0, 13.0), (-155.0, 292.0), (-33.0, 74.0), (-14.0, 302.0), (106.0, 157.0), (-199.0, 156.0), (116.0, 17.0), (270.0, 248.0), (113.0, 14.0), (79.0, 218.0), (-214.0, 103.0), (-129.0, 267.0), (198.0, 33.0), (-184.0, 58.0), (311.0, 1.0), (51.0, 198.0), (108.0, 14.0), (-10.0, 145.0), (11.0, 188.0), (209.0, 260.0), (-70.0, 33.0), (132.0, 259.0)];
        const MID_ORDER: [usize; 66] = [64, 62, 60, 59, 58, 57, 56, 54, 53, 51, 50, 48, 47, 4, 45, 41, 43, 36, 40, 61, 38, 7, 37, 63, 33, 21, 32, 30, 16, 28, 34, 27, 55, 23, 31, 22, 10, 65, 6, 20, 52, 19, 39, 17, 29, 24, 15, 3, 13, 25, 0, 18, 12, 8, 2, 44, 42, 49, 5, 46, 26, 9, 1, 14, 35, 11];
        for (keys, order) in [(&SMALL_KEYS[..], &SMALL_ORDER[..]), (&MID_KEYS[..], &MID_ORDER[..])] {
            let hashes: Vec<u64> = keys.iter().map(|&(t, p)| double_hash(t) ^ double_hash(p)).collect();
            assert_eq!(libcpp_unordered_order(&hashes), order.to_vec());
        }
    }

    /// libstdc++ 14's iteration, pinned against g++ 14 `unordered_map` with MuJoCo's `PairHash`.
    #[test]
    fn polygon_order_is_libstdcpps_unordered_map_order() {
        let keys: [(f64, f64); 20] = [(-7.0, 1.0), (-4.0, 6.0), (-1.0, 11.0), (2.0, 16.0), (5.0, 21.0), (8.0, 26.0), (11.0, 31.0), (14.0, 36.0), (17.0, 41.0), (20.0, 46.0), (23.0, 51.0), (26.0, 56.0), (29.0, 61.0), (32.0, 66.0), (35.0, 71.0), (38.0, 76.0), (41.0, 81.0), (44.0, 86.0), (47.0, 91.0), (50.0, 96.0)];
        let hashes: Vec<u64> = keys.iter().map(|&(t, p)| libstdcpp_hash_f64(t) ^ libstdcpp_hash_f64(p)).collect();
        let order = [18, 17, 15, 13, 0, 1, 19, 12, 7, 3, 4, 5, 2, 6, 16, 9, 14, 10, 8, 11];
        assert_eq!(libstdcpp_unordered_order(&hashes), order.to_vec());
    }

    /// 4.0.x `PairHash` on the same keys, pinned against g++ 14's `unordered_map`.
    #[test]
    fn polygon_order_is_libstdcpp_hash_combine() {
        let keys: [(f64, f64); 20] = [(-7.0, 1.0), (-4.0, 6.0), (-1.0, 11.0), (2.0, 16.0), (5.0, 21.0), (8.0, 26.0), (11.0, 31.0), (14.0, 36.0), (17.0, 41.0), (20.0, 46.0), (23.0, 51.0), (26.0, 56.0), (29.0, 61.0), (32.0, 66.0), (35.0, 71.0), (38.0, 76.0), (41.0, 81.0), (44.0, 86.0), (47.0, 91.0), (50.0, 96.0)];
        let hashes: Vec<u64> = keys.iter().map(|&(t, p)| libstdcpp_hash_combine(libstdcpp_hash_f64(t), libstdcpp_hash_f64(p))).collect();
        let order = [19, 17, 16, 15, 0, 18, 1, 6, 14, 2, 4, 3, 5, 13, 9, 11, 7, 8, 10, 12];
        assert_eq!(libstdcpp_unordered_order(&hashes), order.to_vec());
    }

    fn box_mesh(hx: f64, hy: f64, hz: f64) -> TriMesh3 {
        let mut verts = Vec::new();
        for x in [-hx, hx] {
            for y in [-hy, hy] {
                for z in [-hz, hz] {
                    verts.push(Vector3::new(x, y, z));
                }
            }
        }
        let tris = vec![[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]];
        TriMesh3 { verts, tris }
    }

    #[test]
    fn a_box_mesh_merges_into_six_quads_with_outward_normals() {
        let h = MeshHull::new(&box_mesh(0.1, 0.15, 0.075)).unwrap();
        assert_eq!(h.hull_verts.len(), 8);
        assert_eq!(h.hull_faces.len(), 12);
        assert_eq!(h.polygons.len(), 6, "twelve triangles merge into six faces");
        for p in &h.polygons {
            assert_eq!(p.verts.len(), 4);
            // outward: the normal points away from the centre through the face's first vertex
            assert!(p.normal.dot(&h.verts[p.verts[0]]) > 0.0);
            // an axis normal
            assert!((p.normal.abs().max() - 1.0).abs() < 1e-12);
        }
        assert!(h.polymap.iter().all(|m| m.len() == 3), "every corner sits on three faces");
        // the support along +z is a top vertex, at MuJoCo's f32-rounded height
        let (_, v) = h.support(&Vector3::z(), None);
        assert_eq!(v.z, 0.075f32 as f64);
    }

    #[test]
    fn an_octahedron_keeps_its_eight_triangles() {
        let r = 0.12;
        let verts = vec![Vector3::new(r, 0.0, 0.0), Vector3::new(-r, 0.0, 0.0), Vector3::new(0.0, r, 0.0), Vector3::new(0.0, -r, 0.0), Vector3::new(0.0, 0.0, r), Vector3::new(0.0, 0.0, -r)];
        let tris = vec![[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]];
        let h = MeshHull::new(&TriMesh3 { verts, tris }).unwrap();
        assert_eq!(h.polygons.len(), 8);
        assert!(h.polygons.iter().all(|p| p.verts.len() == 3));
        assert!(h.polymap.iter().all(|m| m.len() == 4));
    }

    #[test]
    fn a_flat_mesh_is_refused() {
        let verts = vec![Vector3::new(0.0, 0.0, 0.0), Vector3::new(1.0, 0.0, 0.0), Vector3::new(0.0, 1.0, 0.0), Vector3::new(1.0, 1.0, 0.0)];
        assert!(MeshHull::new(&TriMesh3 { verts, tris: vec![[0, 1, 2], [1, 3, 2]] }).is_none());
    }
}

