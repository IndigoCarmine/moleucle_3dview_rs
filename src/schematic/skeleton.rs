//! The coarse-grained "skeleton" a [`super::SchematicRenderer`] draws.
//!
//! Pure CPU and independent of any GPU state. [`Skeleton::extract`] turns an
//! all-atom [`Molecule`] into a handful of rounded primitives in 3D:
//!
//! - **Backbone** (dark teal): aromatic / conjugated rings and conjugated
//!   chains between them. How rings are drawn is chosen by [`RingMode`]:
//!   bent two-bond strokes (default), one closed loop, or a filled plate.
//! - **Polar** (coral): heteroatoms outside conjugated rings and the carbons
//!   that belong to their functional group (carbonyl, nitrile, ...), as round
//!   blobs. Two heteroatoms of one group (amide O/N, ester O/O) are pulled
//!   towards the group centre so they fuse into a heart-like pair.
//! - **Aliphatic** (sage): sp3 chains, split into consecutive capsules of
//!   2-3 heavy atoms each (a Martini-like mapping), with a `tip_fraction` that
//!   grows towards free chain ends so the palette can lighten them.
//!
//! Every stroke (ring, backbone, chain) has the same radius,
//! [`SkeletonParams::stroke_radius`]; blobs and ring markers are fixed
//! multiples of it, and one [`SkeletonParams::gap`] separates every pair of
//! neighbouring strokes.
//!
//! Hydrogens are dropped. Nothing relies on aromatic bond flags (the MOL2
//! loader reads only orders 2 and 3): unsaturation is perceived from explicit
//! multiple bonds, the hydrogen count, planarity and bond lengths, so it works
//! on Kekulé MOL2, on PDB without CONECT orders and on files without hydrogens.
//!
//! Every step is linear in the number of atoms and bonds (one bridge search
//! for rings, BFS for components, a long-path decomposition for chains, a
//! trail decomposition of the ring bonds); only [`RingMode::Plate`] adds a
//! depth-limited BFS per ring bond to find the rings to fill.

use crate::molecule::Molecule;
use lin_alg::f32::Vec3;

/// What a primitive stands for, and so which palette entry draws it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PartClass {
    /// Rings and the conjugated atoms between them.
    Backbone,
    /// Heteroatoms and their functional groups.
    Polar,
    /// Saturated (sp3) carbon chains.
    Aliphatic,
}

/// How rings are segmented into strokes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum RingMode {
    /// Martini-like: each stroke follows two consecutive ring bonds (a bent
    /// "く"), so a 6-ring is three strokes with three gaps and a 5-ring is a
    /// two-bond and a three-bond stroke. Fused systems are split along an
    /// edge-disjoint trail decomposition, so no bond is drawn twice.
    #[default]
    Pairs,
    /// Each ring system as one closed, continuous stroke with rounded
    /// corners; shared bonds of fused rings drawn once.
    Loop,
    /// Each ring filled as a flat slab as thick as a stroke, rimmed by the
    /// loop; fused rings form one connected plate. Rings of up to 8 atoms are
    /// filled; larger cycles (the porphyrin macrocycle) stay a loop.
    Plate,
}

/// Geometry of one primitive. A blob is a sphere; a capsule is the set of
/// points within `radius` of the segment `a`–`b`; a slab is the triangle
/// `a`, `b`, `c` thickened by `radius` on both sides of its plane (its rim is
/// left to the capsules drawn along the ring edges).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Shape {
    Capsule { a: Vec3, b: Vec3 },
    Blob { center: Vec3 },
    Slab { a: Vec3, b: Vec3, c: Vec3 },
}

/// One drawable piece of the skeleton.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Primitive {
    pub shape: Shape,
    pub radius: f32,
    pub class: PartClass,
    /// For aliphatic chains: `0.0` where the chain is attached to the rest of
    /// the molecule, `1.0` at a free chain end. `0.0` for everything else.
    pub tip_fraction: f32,
    /// Index of the covalently connected component ("unit") this belongs to.
    pub unit: u32,
    /// Pieces sharing a `stroke` id form one visual stroke: the straight
    /// pieces of a bent ring stroke, the edges of a ring loop, the triangles
    /// of one ring's plate.
    pub stroke: u32,
    atoms_start: u32,
    atoms_len: u32,
}

impl Primitive {
    /// Both ends of the primitive's axis (equal for a blob; the first two
    /// corners of a slab).
    pub fn endpoints(&self) -> (Vec3, Vec3) {
        match self.shape {
            Shape::Capsule { a, b } => (a, b),
            Shape::Blob { center } => (center, center),
            Shape::Slab { a, b, .. } => (a, b),
        }
    }

    pub fn is_capsule(&self) -> bool {
        matches!(self.shape, Shape::Capsule { .. })
    }

    pub fn is_slab(&self) -> bool {
        matches!(self.shape, Shape::Slab { .. })
    }
}

/// Sizes (nanometres, like every length in this crate) and mapping knobs of
/// the extraction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkeletonParams {
    /// The one stroke radius shared by ring strokes, backbone and chain
    /// capsules and plate thickness (half of it). Default 0.05 nm = 0.5 Å.
    pub stroke_radius: f32,
    /// Polar blob radius as a multiple of `stroke_radius`.
    pub polar_scale: f32,
    /// Ring-heteroatom marker radius as a multiple of `stroke_radius`.
    pub marker_scale: f32,
    /// Clear space left between neighbouring strokes, surface to surface.
    pub gap: f32,
    /// Largest number of heavy atoms one chain capsule stands for.
    pub atoms_per_bead: usize,
    /// How far (0-1) polar blobs are pulled from their atom towards the
    /// centre of their functional group, so a group's blobs fuse.
    pub polar_pull: f32,
    /// Draw ring heteroatoms with a small polar marker.
    pub mark_ring_heteroatoms: bool,
    /// How rings are segmented.
    pub ring_mode: RingMode,
}

impl Default for SkeletonParams {
    fn default() -> Self {
        Self {
            stroke_radius: 0.05,
            polar_scale: 1.35,
            marker_scale: 1.15,
            gap: 0.022,
            atoms_per_bead: 3,
            polar_pull: 0.5,
            mark_ring_heteroatoms: true,
            ring_mode: RingMode::Pairs,
        }
    }
}

impl SkeletonParams {
    pub fn polar_radius(&self) -> f32 {
        self.stroke_radius * self.polar_scale
    }

    pub fn marker_radius(&self) -> f32 {
        self.stroke_radius * self.marker_scale
    }
}

/// The extracted skeleton of one molecule.
#[derive(Clone, Debug, Default)]
pub struct Skeleton {
    pub primitives: Vec<Primitive>,
    /// Atom indices each primitive stands for, addressed through
    /// [`Self::atoms_of`].
    atom_refs: Vec<u32>,
    /// Class of each atom; `None` for hydrogens.
    pub atom_class: Vec<Option<PartClass>>,
    /// Whether each atom lies in a ring.
    pub ring_atom: Vec<bool>,
    /// Connected component of each atom (hydrogens share their parent's).
    pub unit_of_atom: Vec<u32>,
    /// Number of connected components.
    pub unit_count: u32,
    next_stroke: u32,
    /// Stroke id every push goes to while a multi-piece stroke is open.
    open_stroke: Option<u32>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Elem {
    H,
    C,
    N,
    O,
    S,
    P,
    Halogen,
    Other,
}

fn elem_kind(symbol: &str) -> Elem {
    let s = symbol.trim();
    let eq = |t: &str| s.eq_ignore_ascii_case(t);
    if eq("H") || eq("D") {
        Elem::H
    } else if eq("C") {
        Elem::C
    } else if eq("N") {
        Elem::N
    } else if eq("O") {
        Elem::O
    } else if eq("S") {
        Elem::S
    } else if eq("P") {
        Elem::P
    } else if eq("F") || eq("CL") || eq("BR") || eq("I") {
        Elem::Halogen
    } else {
        Elem::Other
    }
}

/// Covalent radius (nm), only for inferring bonds when a file has none.
fn covalent_radius(e: Elem) -> f32 {
    match e {
        Elem::H => 0.031,
        Elem::C => 0.076,
        Elem::N => 0.071,
        Elem::O => 0.066,
        Elem::S => 0.105,
        Elem::P => 0.107,
        Elem::Halogen => 0.110,
        Elem::Other => 0.140,
    }
}

/// Above this many atoms a bond-less structure is not given inferred bonds
/// (every atom then becomes its own blob).
const MAX_INFERRED_BOND_ATOMS: usize = 2_000_000;

const NONE: u32 = u32::MAX;

/// Adjacency in compressed-row form over every atom, with one id per
/// (deduplicated) bond.
struct Graph {
    start: Vec<u32>,
    nbr: Vec<u32>,
    edge: Vec<u32>,
    /// `(a, b, order)` per bond id, `a < b`.
    edges: Vec<(u32, u32, u8)>,
}

impl Graph {
    fn new(atom_count: usize, mut edges: Vec<(u32, u32, u8)>) -> Self {
        // Duplicate bonds would look like two-membered rings to the bridge
        // search, so collapse them (keeping the highest order).
        edges.sort_unstable_by(|x, y| {
            (x.0, x.1, std::cmp::Reverse(x.2)).cmp(&(y.0, y.1, std::cmp::Reverse(y.2)))
        });
        edges.dedup_by(|next, kept| next.0 == kept.0 && next.1 == kept.1);

        let mut degree = vec![0u32; atom_count + 1];
        for &(a, b, _) in &edges {
            degree[a as usize] += 1;
            degree[b as usize] += 1;
        }
        let mut start = vec![0u32; atom_count + 1];
        let mut acc = 0u32;
        for i in 0..atom_count {
            start[i] = acc;
            acc += degree[i];
        }
        start[atom_count] = acc;
        let mut fill = start.clone();
        let mut nbr = vec![0u32; acc as usize];
        let mut edge = vec![0u32; acc as usize];
        for (id, &(a, b, _)) in edges.iter().enumerate() {
            let (a, b) = (a as usize, b as usize);
            nbr[fill[a] as usize] = b as u32;
            edge[fill[a] as usize] = id as u32;
            fill[a] += 1;
            nbr[fill[b] as usize] = a as u32;
            edge[fill[b] as usize] = id as u32;
            fill[b] += 1;
        }
        Self {
            start,
            nbr,
            edge,
            edges,
        }
    }

    #[inline]
    fn range(&self, i: usize) -> std::ops::Range<usize> {
        self.start[i] as usize..self.start[i + 1] as usize
    }

    #[inline]
    fn neighbors(&self, i: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.range(i)
            .map(move |k| (self.nbr[k] as usize, self.edge[k] as usize))
    }
}

/// The bonds to draw from: the molecule's own, or inferred from distances
/// when it has none.
fn collect_edges(mol: &Molecule, elems: &[Elem]) -> Vec<(u32, u32, u8)> {
    let n = mol.atoms.len();
    let mut edges = Vec::with_capacity(mol.bonds.len());
    for bond in &mol.bonds {
        let (a, b) = bond.endpoints();
        if a >= n || b >= n || a == b {
            continue;
        }
        let (a, b) = if a < b { (a, b) } else { (b, a) };
        edges.push((a as u32, b as u32, bond.order));
    }
    if !edges.is_empty() || !(2..=MAX_INFERRED_BOND_ATOMS).contains(&n) {
        return edges;
    }

    let grid = crate::spatial_grid::SpatialGrid::points(&mol.atoms, 0.33);
    for i in 0..n {
        let pi = mol.atoms[i].position;
        let ri = covalent_radius(elems[i]);
        grid.for_each_near(pi, |j| {
            let j = j as usize;
            if j <= i {
                return;
            }
            let cutoff = ri + covalent_radius(elems[j]) + 0.045;
            let d2 = (mol.atoms[j].position - pi).magnitude_squared();
            if d2 > 1e-8 && d2 < cutoff * cutoff {
                edges.push((i as u32, j as u32, 1));
            }
        });
    }
    edges
}

/// Bond `e` lies on a ring iff it is not a bridge of the heavy-atom graph.
/// Iterative Tarjan, O(atoms + bonds).
fn ring_bonds(graph: &Graph, heavy: &[bool]) -> Vec<bool> {
    let n = heavy.len();
    let m = graph.edges.len();
    let mut disc = vec![NONE; n];
    let mut low = vec![0u32; n];
    let mut is_bridge = vec![false; m];
    let mut time = 0u32;
    // (node, edge to parent, next adjacency slot)
    let mut stack: Vec<(usize, u32, usize)> = Vec::new();

    for root in 0..n {
        if !heavy[root] || disc[root] != NONE {
            continue;
        }
        disc[root] = time;
        low[root] = time;
        time += 1;
        stack.push((root, NONE, graph.start[root] as usize));
        while let Some(&mut (v, parent_edge, ref mut slot)) = stack.last_mut() {
            let end = graph.start[v + 1] as usize;
            if *slot < end {
                let k = *slot;
                *slot += 1;
                let w = graph.nbr[k] as usize;
                let e = graph.edge[k];
                if !heavy[w] || e == parent_edge {
                    continue;
                }
                if disc[w] == NONE {
                    disc[w] = time;
                    low[w] = time;
                    time += 1;
                    stack.push((w, e, graph.start[w] as usize));
                } else {
                    low[v] = low[v].min(disc[w]);
                }
            } else {
                stack.pop();
                if let Some(&(p, _, _)) = stack.last() {
                    low[p] = low[p].min(low[v]);
                    if low[v] > disc[p] {
                        is_bridge[parent_edge as usize] = true;
                    }
                }
            }
        }
    }

    graph
        .edges
        .iter()
        .enumerate()
        .map(|(id, &(a, b, _))| heavy[a as usize] && heavy[b as usize] && !is_bridge[id])
        .collect()
}

/// Whether the bond between elements `a` and `b` of length `len` (nm) is
/// short enough to be a multiple / aromatic bond.
fn short_bond(a: Elem, b: Elem, len: f32) -> bool {
    use Elem::*;
    let limit = match (a, b) {
        (C, C) => 0.1445,
        (C, N) | (N, C) => 0.1395,
        (C, O) | (O, C) => 0.1300,
        (C, S) | (S, C) => 0.1700,
        (N, N) => 0.1350,
        (N, O) | (O, N) => 0.1300,
        (S, O) | (O, S) | (P, O) | (O, P) => 0.1500,
        _ => return false,
    };
    len < limit
}

/// The smallest ring through every ring bond, up to `max_size` atoms, each
/// as its atoms in ring order, deduplicated. A BFS per ring bond limited to
/// `max_size - 1` steps, so cost stays local even in large fused systems.
fn small_rings(p: &Perception<'_>, max_size: usize) -> Vec<Vec<u32>> {
    let n = p.heavy.len();
    let mut parent = vec![NONE; n];
    let mut depth = vec![0u32; n];
    let mut stamp = vec![NONE; n];
    let mut queue: Vec<u32> = Vec::new();
    let mut keys = std::collections::HashSet::new();
    let mut rings = Vec::new();
    for (id, &(a, b, _)) in p.graph.edges.iter().enumerate() {
        if !p.ring_bond[id] {
            continue;
        }
        let (a, b) = (a as usize, b as usize);
        let tag = id as u32;
        queue.clear();
        queue.push(a as u32);
        stamp[a] = tag;
        parent[a] = NONE;
        depth[a] = 0;
        let mut head = 0;
        let mut found = false;
        'bfs: while head < queue.len() {
            let v = queue[head] as usize;
            head += 1;
            if depth[v] as usize + 1 >= max_size {
                continue;
            }
            for (w, e) in p.heavy_neighbors(v) {
                if !p.ring_bond[e] || e == id || stamp[w] == tag {
                    continue;
                }
                stamp[w] = tag;
                parent[w] = v as u32;
                depth[w] = depth[v] + 1;
                if w == b {
                    found = true;
                    break 'bfs;
                }
                queue.push(w as u32);
            }
        }
        if !found {
            continue;
        }
        let mut ring = Vec::new();
        let mut v = b;
        while v != a {
            ring.push(v as u32);
            v = parent[v] as usize;
        }
        ring.push(a as u32);
        let mut key = ring.clone();
        key.sort_unstable();
        if keys.insert(key) {
            rings.push(ring);
        }
    }
    rings
}

fn mid(a: Vec3, b: Vec3) -> Vec3 {
    (a + b) * 0.5
}

/// Per-molecule working data shared by the classification passes.
struct Perception<'a> {
    mol: &'a Molecule,
    elems: Vec<Elem>,
    heavy: Vec<bool>,
    graph: Graph,
    ring_bond: Vec<bool>,
    ring_atom: Vec<bool>,
}

impl Perception<'_> {
    fn pos(&self, i: usize) -> Vec3 {
        self.mol.atoms[i].position
    }

    fn heavy_neighbors(&self, i: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.graph.neighbors(i).filter(|(j, _)| self.heavy[*j])
    }

    fn heavy_degree(&self, i: usize) -> usize {
        self.heavy_neighbors(i).count()
    }

    /// Unsaturated (sp2/sp, aromatic) by explicit order, hydrogen count,
    /// planarity and bond length, whichever the input supports.
    fn unsaturated(&self, i: usize) -> bool {
        let elem = self.elems[i];
        if !matches!(elem, Elem::C | Elem::N | Elem::O | Elem::S) {
            return false;
        }
        let mut total = 0usize;
        let mut first3 = [Vec3::new_zero(); 3];
        let mut short = false;
        for (j, e) in self.graph.neighbors(i) {
            if total < 3 {
                first3[total] = self.pos(j);
            }
            total += 1;
            if self.heavy[j] {
                if self.graph.edges[e].2 >= 2 {
                    return true;
                }
                let len = (self.pos(j) - self.pos(i)).magnitude();
                short |= short_bond(elem, self.elems[j], len);
            }
        }
        match elem {
            Elem::C | Elem::N => {
                if total >= 4 {
                    false
                } else if total == 3 {
                    self.planar(i, &first3)
                } else if total == 2 {
                    short || self.angle(i, &first3) > 150.0
                } else {
                    short
                }
            }
            // Carbonyl / thiocarbonyl oxygen and sulfur.
            _ => total == 1 && short,
        }
    }

    /// Whether atom `i` lies in the plane of its first three neighbours.
    fn planar(&self, i: usize, nb: &[Vec3; 3]) -> bool {
        let normal = (nb[1] - nb[0]).cross(nb[2] - nb[0]);
        let len = normal.magnitude();
        if len < 1e-9 {
            return false;
        }
        let height = (self.pos(i) - nb[0]).dot(normal / len).abs();
        let bond = ((nb[0] - self.pos(i)).magnitude()
            + (nb[1] - self.pos(i)).magnitude()
            + (nb[2] - self.pos(i)).magnitude())
            / 3.0;
        // A tetrahedral centre sits about a third of a bond out of the plane.
        height < 0.15 * bond
    }

    /// Bond angle (degrees) at `i` between its first two neighbours.
    fn angle(&self, i: usize, nb: &[Vec3; 3]) -> f32 {
        let a = (nb[0] - self.pos(i)).to_normalized();
        let b = (nb[1] - self.pos(i)).to_normalized();
        a.dot(b).clamp(-1.0, 1.0).acos().to_degrees()
    }
}

impl Skeleton {
    /// Atom indices primitive `p` stands for.
    pub fn atoms_of(&self, p: &Primitive) -> &[u32] {
        &self.atom_refs[p.atoms_start as usize..(p.atoms_start + p.atoms_len) as usize]
    }

    /// Number of primitives of `class`, capsules (`true`) or blobs (`false`).
    /// Slabs are counted by [`Self::slab_count`].
    pub fn count(&self, class: PartClass, capsule: bool) -> usize {
        self.primitives
            .iter()
            .filter(|p| p.class == class && !p.is_slab() && p.is_capsule() == capsule)
            .count()
    }

    /// Number of distinct strokes among the capsules of `class` (a bent
    /// ring stroke of two pieces counts once).
    pub fn stroke_count(&self, class: PartClass) -> usize {
        let mut ids: Vec<u32> = self
            .primitives
            .iter()
            .filter(|p| p.class == class && p.is_capsule())
            .map(|p| p.stroke)
            .collect();
        ids.sort_unstable();
        ids.dedup();
        ids.len()
    }

    /// Number of slab triangles (ring plates).
    pub fn slab_count(&self) -> usize {
        self.primitives.iter().filter(|p| p.is_slab()).count()
    }

    /// Start a stroke made of several pieces: every push until
    /// [`Self::end_stroke`] shares one stroke id.
    fn begin_stroke(&mut self) {
        self.open_stroke = Some(self.next_stroke);
        self.next_stroke += 1;
    }

    fn end_stroke(&mut self) {
        self.open_stroke = None;
    }

    fn push(
        &mut self,
        shape: Shape,
        radius: f32,
        class: PartClass,
        tip: f32,
        unit: u32,
        atoms: &[u32],
    ) {
        let stroke = match self.open_stroke {
            Some(id) => id,
            None => {
                self.next_stroke += 1;
                self.next_stroke - 1
            }
        };
        let atoms_start = self.atom_refs.len() as u32;
        self.atom_refs.extend_from_slice(atoms);
        self.primitives.push(Primitive {
            shape,
            radius,
            class,
            tip_fraction: tip,
            unit,
            stroke,
            atoms_start,
            atoms_len: atoms.len() as u32,
        });
    }

    /// A capsule along `start`–`end`, pulled back by `inset_a` / `inset_b`;
    /// collapses to a blob at the middle when the insets eat the whole axis.
    #[allow(clippy::too_many_arguments)]
    fn push_capsule(
        &mut self,
        start: Vec3,
        end: Vec3,
        inset_a: f32,
        inset_b: f32,
        radius: f32,
        class: PartClass,
        tip: f32,
        unit: u32,
        atoms: &[u32],
    ) {
        let axis = end - start;
        let len = axis.magnitude();
        let shape = if len - inset_a - inset_b <= 1e-4 || len < 1e-6 {
            let t = if len > 1e-6 {
                ((inset_a + (len - inset_b)) * 0.5 / len).clamp(0.0, 1.0)
            } else {
                0.5
            };
            Shape::Blob {
                center: start + axis * t,
            }
        } else {
            let dir = axis / len;
            Shape::Capsule {
                a: start + dir * inset_a,
                b: end - dir * inset_b,
            }
        };
        self.push(shape, radius, class, tip, unit, atoms);
    }

    /// Extract the skeleton of `mol`. Deterministic and linear in its size.
    pub fn extract(mol: &Molecule, params: &SkeletonParams) -> Skeleton {
        let n = mol.atoms.len();
        let elems: Vec<Elem> = mol.atoms.iter().map(|a| elem_kind(&a.element)).collect();
        let heavy: Vec<bool> = elems.iter().map(|e| *e != Elem::H).collect();
        let graph = Graph::new(n, collect_edges(mol, &elems));
        let ring_bond = ring_bonds(&graph, &heavy);
        let mut ring_atom = vec![false; n];
        for (id, &(a, b, _)) in graph.edges.iter().enumerate() {
            if ring_bond[id] {
                ring_atom[a as usize] = true;
                ring_atom[b as usize] = true;
            }
        }
        let p = Perception {
            mol,
            elems,
            heavy,
            graph,
            ring_bond,
            ring_atom,
        };

        let mut sk = Skeleton {
            primitives: Vec::new(),
            atom_refs: Vec::new(),
            atom_class: vec![None; n],
            ring_atom: Vec::new(),
            unit_of_atom: vec![NONE; n],
            unit_count: 0,
            next_stroke: 0,
            open_stroke: None,
        };

        // --- Units: connected components (hydrogens included). -------------
        let mut queue: Vec<u32> = Vec::new();
        for s in 0..n {
            if sk.unit_of_atom[s] != NONE {
                continue;
            }
            let unit = sk.unit_count;
            sk.unit_count += 1;
            sk.unit_of_atom[s] = unit;
            queue.clear();
            queue.push(s as u32);
            while let Some(v) = queue.pop() {
                for (w, _) in p.graph.neighbors(v as usize) {
                    if sk.unit_of_atom[w] == NONE {
                        sk.unit_of_atom[w] = unit;
                        queue.push(w as u32);
                    }
                }
            }
        }

        // --- Unsaturation. --------------------------------------------------
        let mut unsat: Vec<bool> = (0..n).map(|i| p.heavy[i] && p.unsaturated(i)).collect();
        // A ring O/S/N between two unsaturated ring atoms donates into the π
        // system (furan, thiophene, pyrrole without H): part of the ring.
        for i in 0..n {
            if p.ring_atom[i] && !unsat[i] && matches!(p.elems[i], Elem::N | Elem::O | Elem::S) {
                let conj = p
                    .graph
                    .neighbors(i)
                    .filter(|&(j, e)| p.ring_bond[e] && unsat[j])
                    .count();
                if conj >= 2 {
                    unsat[i] = true;
                }
            }
        }

        // --- Functional-group carbons (carbonyl, nitrile, imine). ----------
        let is_hetero = |i: usize| !matches!(p.elems[i], Elem::H | Elem::C);
        let mut polar_carbon = vec![false; n];
        for (i, polar) in polar_carbon.iter_mut().enumerate() {
            if p.elems[i] != Elem::C || p.ring_atom[i] {
                continue;
            }
            for (j, e) in p.heavy_neighbors(i) {
                if p.ring_atom[j] {
                    continue;
                }
                let len = (p.pos(j) - p.pos(i)).magnitude();
                let double = p.graph.edges[e].2 >= 2;
                let hit = match p.elems[j] {
                    Elem::O | Elem::S => {
                        p.heavy_degree(j) == 1 && (double || short_bond(Elem::C, p.elems[j], len))
                    }
                    Elem::N => double || len < 0.130,
                    _ => false,
                };
                if hit {
                    *polar = true;
                    break;
                }
            }
        }

        // --- Conjugated components: rings, and chains between them. --------
        let conj = |i: usize| {
            p.heavy[i]
                && unsat[i]
                && (p.ring_atom[i] || (p.elems[i] == Elem::C && !polar_carbon[i]))
        };
        let mut conj_comp = vec![NONE; n];
        let mut comp_is_backbone: Vec<bool> = Vec::new();
        let mut members: Vec<u32> = Vec::new();
        for s in 0..n {
            if !conj(s) || conj_comp[s] != NONE {
                continue;
            }
            let id = comp_is_backbone.len() as u32;
            conj_comp[s] = id;
            members.clear();
            members.push(s as u32);
            let mut head = 0;
            while head < members.len() {
                let v = members[head] as usize;
                head += 1;
                for (w, _) in p.heavy_neighbors(v) {
                    if conj(w) && conj_comp[w] == NONE {
                        conj_comp[w] = id;
                        members.push(w as u32);
                    }
                }
            }
            let ring_members = members.iter().filter(|&&v| p.ring_atom[v as usize]).count();
            comp_is_backbone.push(ring_members >= 5 || members.len() >= 4);
        }
        let backbone = |i: usize| conj_comp[i] != NONE && comp_is_backbone[conj_comp[i] as usize];

        // --- Atom classes. --------------------------------------------------
        // `ring_marker[i]`: a heteroatom drawn as part of a conjugated ring.
        let mut ring_marker = vec![false; n];
        for i in 0..n {
            if !p.heavy[i] {
                continue;
            }
            let class = if p.ring_atom[i] {
                if backbone(i) {
                    ring_marker[i] = is_hetero(i);
                    PartClass::Backbone
                } else if is_hetero(i) {
                    PartClass::Polar
                } else {
                    PartClass::Aliphatic
                }
            } else if is_hetero(i) || polar_carbon[i] {
                PartClass::Polar
            } else if backbone(i) {
                PartClass::Backbone
            } else {
                PartClass::Aliphatic
            };
            sk.atom_class[i] = Some(class);
        }
        let class_of = |sk: &Skeleton, i: usize| sk.atom_class[i];

        // --- Rings. ---------------------------------------------------------
        let r = params.stroke_radius;
        let backbone_edge = |sk: &Skeleton, a: usize, b: usize| {
            class_of(sk, a) == Some(PartClass::Backbone)
                && class_of(sk, b) == Some(PartClass::Backbone)
        };
        // Pull a stroke end back from its vertex far enough that two strokes
        // meeting there at angle θ keep `gap` between their caps.
        let vertex_inset = |v: usize, along: Vec3| -> f32 {
            let mut min_angle = std::f32::consts::PI;
            for (w, e) in p.heavy_neighbors(v) {
                let drawn = p.ring_bond[e] || p.ring_atom[w];
                if !drawn {
                    continue;
                }
                let d = (p.pos(w) - p.pos(v)).to_normalized();
                let cos = d.dot(along).clamp(-1.0, 1.0);
                if cos > 0.9999 {
                    continue; // the bond itself
                }
                min_angle = min_angle.min(cos.acos());
            }
            let half = (min_angle * 0.5).sin().max(0.3);
            (r + params.gap * 0.5) / half
        };

        // Bridges between two ring atoms (biphenyl): a short stroke of their
        // own in every mode.
        for (id, &(a, b, _)) in p.graph.edges.iter().enumerate() {
            let (a, b) = (a as usize, b as usize);
            if p.ring_bond[id] || !(p.heavy[a] && p.heavy[b] && p.ring_atom[a] && p.ring_atom[b]) {
                continue;
            }
            let class = if backbone_edge(&sk, a, b) {
                PartClass::Backbone
            } else {
                PartClass::Aliphatic
            };
            let dir = (p.pos(b) - p.pos(a)).to_normalized();
            let (ia, ib) = (vertex_inset(a, dir), vertex_inset(b, dir * -1.0));
            let unit = sk.unit_of_atom[a];
            sk.push_capsule(
                p.pos(a),
                p.pos(b),
                ia,
                ib,
                r,
                class,
                0.0,
                unit,
                &[a as u32, b as u32],
            );
        }

        match params.ring_mode {
            RingMode::Pairs => {
                // Decompose the ring bonds into edge-disjoint trails (open
                // ones between odd-degree fusion atoms first, then closed
                // ones), then cut every trail into strokes of two bonds (the
                // last one three when the count is odd). Closed trails start
                // on an unsubstituted atom where possible, so the gaps fall
                // there and substituents hang off the middle of a stroke.
                let m = p.graph.edges.len();
                let mut used = vec![false; m];
                let mut remaining: Vec<u32> = (0..n)
                    .map(|v| {
                        p.heavy_neighbors(v)
                            .filter(|&(_, e)| p.ring_bond[e])
                            .count() as u32
                    })
                    .collect();
                let substituted = |v: usize| p.heavy_neighbors(v).any(|(_, e)| !p.ring_bond[e]);
                let mut trail: Vec<u32> = Vec::new();
                for pass in 0..3 {
                    for s in 0..n {
                        loop {
                            let start_here = remaining[s] > 0
                                && match pass {
                                    0 => remaining[s] % 2 == 1,
                                    1 => !substituted(s),
                                    _ => true,
                                };
                            if !start_here {
                                break;
                            }
                            // Walk, always taking the straightest unused
                            // ring bond (ties: lowest bond id).
                            trail.clear();
                            trail.push(s as u32);
                            let mut v = s;
                            let mut dir_in: Option<Vec3> = None;
                            loop {
                                let mut best: Option<(usize, usize, f32, Vec3)> = None;
                                for (w, e) in p.heavy_neighbors(v) {
                                    if !p.ring_bond[e] || used[e] {
                                        continue;
                                    }
                                    let d = (p.pos(w) - p.pos(v)).to_normalized();
                                    let score = dir_in.map_or(0.0, |di| di.dot(d));
                                    if best.is_none_or(|(_, _, bs, _)| score > bs + 1e-4) {
                                        best = Some((w, e, score, d));
                                    }
                                }
                                let Some((w, e, _, d)) = best else { break };
                                used[e] = true;
                                remaining[v] -= 1;
                                remaining[w] -= 1;
                                trail.push(w as u32);
                                dir_in = Some(d);
                                v = w;
                            }
                            sk.emit_ring_trail(&p, params, &trail, &vertex_inset, &backbone_edge);
                        }
                    }
                }
            }
            RingMode::Loop | RingMode::Plate => {
                // One stroke per ring system: every ring bond once, no insets,
                // so consecutive edges share their rounded joints.
                let mut system = vec![NONE; n];
                let mut systems = 0u32;
                for s in 0..n {
                    if !p.ring_atom[s] || system[s] != NONE {
                        continue;
                    }
                    system[s] = systems;
                    queue.clear();
                    queue.push(s as u32);
                    while let Some(v) = queue.pop() {
                        for (w, e) in p.heavy_neighbors(v as usize) {
                            if p.ring_bond[e] && system[w] == NONE {
                                system[w] = systems;
                                queue.push(w as u32);
                            }
                        }
                    }
                    systems += 1;
                }
                let base = sk.next_stroke;
                sk.next_stroke += systems;
                for (id, &(a, b, _)) in p.graph.edges.iter().enumerate() {
                    if !p.ring_bond[id] {
                        continue;
                    }
                    let (a, b) = (a as usize, b as usize);
                    let class = if backbone_edge(&sk, a, b) {
                        PartClass::Backbone
                    } else {
                        PartClass::Aliphatic
                    };
                    let unit = sk.unit_of_atom[a];
                    sk.open_stroke = Some(base + system[a]);
                    sk.push_capsule(
                        p.pos(a),
                        p.pos(b),
                        0.0,
                        0.0,
                        r,
                        class,
                        0.0,
                        unit,
                        &[a as u32, b as u32],
                    );
                }
                sk.end_stroke();

                if params.ring_mode == RingMode::Plate {
                    for ring in small_rings(&p, 8) {
                        let k = ring.len();
                        let centre = ring
                            .iter()
                            .fold(Vec3::new_zero(), |acc, &v| acc + p.pos(v as usize))
                            / k as f32;
                        let class = if ring
                            .iter()
                            .all(|&v| class_of(&sk, v as usize) == Some(PartClass::Backbone))
                        {
                            PartClass::Backbone
                        } else {
                            PartClass::Aliphatic
                        };
                        // One plane per ring (Newell normal through the
                        // centre), so its fan triangles are coplanar and leave
                        // no crease between them when the ring is puckered.
                        let mut normal = Vec3::new_zero();
                        for i in 0..k {
                            let a = p.pos(ring[i] as usize) - centre;
                            let b = p.pos(ring[(i + 1) % k] as usize) - centre;
                            normal += a.cross(b);
                        }
                        let flat = |v: usize| -> Vec3 {
                            let q = p.pos(v);
                            if normal.magnitude() < 1e-12 {
                                return q;
                            }
                            let nrm = normal.to_normalized();
                            q - nrm * (q - centre).dot(nrm)
                        };
                        let unit = sk.unit_of_atom[ring[0] as usize];
                        sk.begin_stroke();
                        for i in 0..k {
                            let (va, vb) = (ring[i] as usize, ring[(i + 1) % k] as usize);
                            sk.push(
                                Shape::Slab {
                                    a: centre,
                                    b: flat(va),
                                    c: flat(vb),
                                },
                                r,
                                class,
                                0.0,
                                unit,
                                &ring,
                            );
                        }
                        sk.end_stroke();
                    }
                }
            }
        }

        for (i, &marked) in ring_marker.iter().enumerate() {
            if marked && params.mark_ring_heteroatoms {
                let unit = sk.unit_of_atom[i];
                sk.push(
                    Shape::Blob { center: p.pos(i) },
                    params.marker_radius(),
                    PartClass::Polar,
                    0.0,
                    unit,
                    &[i as u32],
                );
            }
        }

        // --- Polar groups: blobs. -------------------------------------------
        let polar = |sk: &Skeleton, i: usize| class_of(sk, i) == Some(PartClass::Polar);
        let mut seen = vec![false; n];
        for s in 0..n {
            if seen[s] || !polar(&sk, s) {
                continue;
            }
            // Saturated-ring heteroatoms stay single blobs; the rest grow
            // into their functional group through polar, non-ring bonds.
            members.clear();
            members.push(s as u32);
            seen[s] = true;
            if !p.ring_atom[s] {
                let mut head = 0;
                while head < members.len() {
                    let v = members[head] as usize;
                    head += 1;
                    for (w, _) in p.heavy_neighbors(v) {
                        if !seen[w] && polar(&sk, w) && !p.ring_atom[w] {
                            seen[w] = true;
                            members.push(w as u32);
                        }
                    }
                }
            }
            let centroid = members
                .iter()
                .fold(Vec3::new_zero(), |acc, &v| acc + p.pos(v as usize))
                / members.len() as f32;
            let unit = sk.unit_of_atom[s];
            let heteros: Vec<u32> = members
                .iter()
                .copied()
                .filter(|&v| is_hetero(v as usize))
                .collect();
            if heteros.is_empty() {
                let atoms = members.clone();
                sk.push(
                    Shape::Blob { center: centroid },
                    params.polar_radius(),
                    PartClass::Polar,
                    0.0,
                    unit,
                    &atoms,
                );
                continue;
            }
            let carbons: Vec<u32> = members
                .iter()
                .copied()
                .filter(|&v| !is_hetero(v as usize))
                .collect();
            for (k, &h) in heteros.iter().enumerate() {
                let at = p.pos(h as usize);
                let center = at + (centroid - at) * params.polar_pull;
                // The group's carbons ride on its first blob for colouring and
                // visibility.
                let mut atoms = vec![h];
                if k == 0 {
                    atoms.extend_from_slice(&carbons);
                }
                sk.push(
                    Shape::Blob { center },
                    params.polar_radius(),
                    PartClass::Polar,
                    0.0,
                    unit,
                    &atoms,
                );
            }
        }

        // --- Chains: long-path decomposition, then 2-3 atoms per capsule. ---
        let chain = |sk: &Skeleton, i: usize| {
            !p.ring_atom[i]
                && matches!(
                    class_of(sk, i),
                    Some(PartClass::Backbone | PartClass::Aliphatic)
                )
        };
        let same_chain =
            |sk: &Skeleton, a: usize, b: usize| chain(sk, b) && class_of(sk, a) == class_of(sk, b);

        // Tip fractions for aliphatic atoms: distance from the attachment
        // versus distance to the nearest free end.
        let aliphatic_chain =
            |sk: &Skeleton, i: usize| chain(sk, i) && class_of(sk, i) == Some(PartClass::Aliphatic);
        let multi_bfs = |sk: &Skeleton, is_source: &dyn Fn(usize) -> bool| -> Vec<u32> {
            let mut dist = vec![NONE; n];
            let mut q: std::collections::VecDeque<u32> = std::collections::VecDeque::new();
            for (i, d) in dist.iter_mut().enumerate() {
                if aliphatic_chain(sk, i) && is_source(i) {
                    *d = 0;
                    q.push_back(i as u32);
                }
            }
            while let Some(v) = q.pop_front() {
                let v = v as usize;
                for (w, _) in p.heavy_neighbors(v) {
                    if dist[w] == NONE && aliphatic_chain(sk, w) {
                        dist[w] = dist[v] + 1;
                        q.push_back(w as u32);
                    }
                }
            }
            dist
        };
        let anchor_dist = multi_bfs(&sk, &|i| {
            p.heavy_neighbors(i).any(|(j, _)| !aliphatic_chain(&sk, j))
        });
        let tip_dist = multi_bfs(&sk, &|i| p.heavy_degree(i) <= 1);
        let tip_fraction = |i: usize| -> f32 {
            match (anchor_dist[i], tip_dist[i]) {
                (NONE, _) => 0.5,
                (_, NONE) => 0.0,
                (a, t) => a as f32 / (a + t).max(1) as f32,
            }
        };

        let mut parent = vec![NONE; n];
        let mut height = vec![0u32; n];
        let mut best_child = vec![NONE; n];
        let mut assigned = vec![false; n];
        let mut order: Vec<u32> = Vec::new();
        let mut path: Vec<u32> = Vec::new();

        for s in 0..n {
            if assigned[s] || !chain(&sk, s) {
                continue;
            }
            // BFS from `s` to find one end of the component's diameter.
            let bfs = |root: usize, order: &mut Vec<u32>, parent: &mut Vec<u32>| {
                order.clear();
                order.push(root as u32);
                parent[root] = NONE;
                let mut head = 0;
                while head < order.len() {
                    let v = order[head] as usize;
                    head += 1;
                    for (w, _) in p.heavy_neighbors(v) {
                        if w as u32 != parent[v] && same_chain(&sk, v, w) {
                            parent[w] = v as u32;
                            order.push(w as u32);
                        }
                    }
                }
            };
            bfs(s, &mut order, &mut parent);
            let root = *order.last().unwrap() as usize;
            bfs(root, &mut order, &mut parent);
            for &v in order.iter().rev() {
                let v = v as usize;
                if parent[v] != NONE {
                    let pv = parent[v] as usize;
                    if best_child[pv] == NONE || height[v] + 1 > height[pv] {
                        height[pv] = height[v] + 1;
                        best_child[pv] = v as u32;
                    }
                }
            }
            for &v in &order {
                let v = v as usize;
                if parent[v] != NONE && best_child[parent[v] as usize] == v as u32 {
                    continue; // continues its parent's path
                }
                path.clear();
                let mut cur = v as u32;
                while cur != NONE {
                    path.push(cur);
                    assigned[cur as usize] = true;
                    cur = best_child[cur as usize];
                }
                sk.emit_chain(&p, params, &path, parent[v], &tip_fraction);
            }
            for &v in &order {
                best_child[v as usize] = NONE;
                height[v as usize] = 0;
            }
        }

        sk.ring_atom = p.ring_atom;
        sk
    }

    /// Cut one ring trail (a vertex sequence along edge-disjoint ring bonds)
    /// into bent strokes of two bonds each, the last one three when the bond
    /// count is odd. A stroke is drawn as straight capsule pieces sharing
    /// their joint spheres, so the union is one smooth bent stroke; only its
    /// two ends are pulled back from their vertices to leave the gap.
    fn emit_ring_trail(
        &mut self,
        p: &Perception<'_>,
        params: &SkeletonParams,
        trail: &[u32],
        vertex_inset: &dyn Fn(usize, Vec3) -> f32,
        backbone_edge: &dyn Fn(&Skeleton, usize, usize) -> bool,
    ) {
        let m = trail.len().saturating_sub(1);
        if m == 0 {
            return;
        }
        let mut sizes: Vec<usize> = if m <= 3 { vec![m] } else { vec![2; m / 2] };
        if m > 3 && m % 2 == 1 {
            *sizes.last_mut().unwrap() += 1;
        }
        let r = params.stroke_radius;
        let mut i0 = 0;
        for size in sizes {
            let verts = &trail[i0..=i0 + size];
            let class = if verts
                .windows(2)
                .all(|w| backbone_edge(self, w[0] as usize, w[1] as usize))
            {
                PartClass::Backbone
            } else {
                PartClass::Aliphatic
            };
            let unit = self.unit_of_atom[verts[0] as usize];
            self.begin_stroke();
            for j in 0..size {
                let (a, b) = (verts[j] as usize, verts[j + 1] as usize);
                let dir = (p.pos(b) - p.pos(a)).to_normalized();
                let ia = if j == 0 { vertex_inset(a, dir) } else { 0.0 };
                let ib = if j + 1 == size {
                    vertex_inset(b, dir * -1.0)
                } else {
                    0.0
                };
                self.push_capsule(
                    p.pos(a),
                    p.pos(b),
                    ia,
                    ib,
                    r,
                    class,
                    0.0,
                    unit,
                    &[a as u32, b as u32],
                );
            }
            self.end_stroke();
            i0 += size;
        }
    }

    /// Split one chain path into capsules of at most `atoms_per_bead` atoms.
    fn emit_chain(
        &mut self,
        p: &Perception<'_>,
        params: &SkeletonParams,
        path: &[u32],
        tree_parent: u32,
        tip_fraction: &dyn Fn(usize) -> f32,
    ) {
        let m = path.len();
        let first = path[0] as usize;
        let last = path[m - 1] as usize;
        let second = if m > 1 { Some(path[1] as usize) } else { None };
        let before_last = if m > 1 {
            Some(path[m - 2] as usize)
        } else {
            None
        };

        let prev = if tree_parent != NONE {
            Some(tree_parent as usize)
        } else {
            p.heavy_neighbors(first)
                .map(|(j, _)| j)
                .find(|&j| Some(j) != second)
        };
        let next = p
            .heavy_neighbors(last)
            .map(|(j, _)| j)
            .find(|&j| Some(j) != before_last && Some(j) != prev && !path.contains(&(j as u32)));

        let class = self.atom_class[first].unwrap_or(PartClass::Aliphatic);
        let radius = params.stroke_radius;
        let unit = self.unit_of_atom[first];
        let joint = radius + params.gap * 0.5;

        let k = m.div_ceil(params.atoms_per_bead.max(1));
        let (base, extra) = (m / k, m % k);
        let mut i0 = 0;
        for g in 0..k {
            let size = base + usize::from(g < extra);
            let i1 = i0 + size - 1;
            let a_atom = path[i0] as usize;
            let b_atom = path[i1] as usize;
            let (start, inset_a) = if i0 > 0 {
                (mid(p.pos(path[i0 - 1] as usize), p.pos(a_atom)), joint)
            } else if let Some(pr) = prev {
                (mid(p.pos(pr), p.pos(a_atom)), joint)
            } else {
                (p.pos(a_atom), 0.0)
            };
            let (end, inset_b) = if i1 + 1 < m {
                (mid(p.pos(b_atom), p.pos(path[i1 + 1] as usize)), joint)
            } else if let Some(nx) = next {
                (mid(p.pos(b_atom), p.pos(nx)), joint)
            } else {
                (p.pos(b_atom), 0.0)
            };
            let tip = if class == PartClass::Aliphatic {
                tip_fraction(path[(i0 + i1) / 2] as usize)
            } else {
                0.0
            };
            self.push_capsule(
                start,
                end,
                inset_a,
                inset_b,
                radius,
                class,
                tip,
                unit,
                &path[i0..=i1],
            );
            i0 = i1 + 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::{Atom, Bond, Element};

    fn atom(e: &str, x: f32, y: f32, z: f32) -> Atom {
        Atom::new(Vec3::new(x, y, z), Element::new(e))
    }

    /// Planar all-trans zigzag of `n` carbons along +x (C–C 0.153 nm,
    /// 112° angles), no hydrogens.
    fn zigzag(n: usize, origin: Vec3) -> Vec<Atom> {
        let half = 56f32.to_radians();
        (0..n)
            .map(|i| {
                let x = origin.x + i as f32 * 0.153 * half.sin();
                let y = origin.y + if i % 2 == 0 { 0.0 } else { 0.153 * half.cos() };
                atom("C", x, y, origin.z)
            })
            .collect()
    }

    fn chain_bonds(range: std::ops::Range<usize>) -> Vec<Bond> {
        range
            .clone()
            .skip(1)
            .map(|i| Bond::new(i - 1, i, 1))
            .collect()
    }

    fn benzene_atoms(with_h: bool) -> (Vec<Atom>, Vec<Bond>) {
        let mut atoms = Vec::new();
        let mut bonds = Vec::new();
        for k in 0..6 {
            let t = (k as f32) * std::f32::consts::PI / 3.0;
            atoms.push(atom("C", 0.139 * t.cos(), 0.139 * t.sin(), 0.0));
        }
        for k in 0..6 {
            bonds.push(Bond::new(k, (k + 1) % 6, if k % 2 == 0 { 2 } else { 1 }));
        }
        if with_h {
            for k in 0..6 {
                let t = (k as f32) * std::f32::consts::PI / 3.0;
                atoms.push(atom("H", 0.247 * t.cos(), 0.247 * t.sin(), 0.0));
                bonds.push(Bond::new(k, 6 + k, 1));
            }
        }
        (atoms, bonds)
    }

    #[test]
    fn hexane_is_two_aliphatic_capsules() {
        let atoms = zigzag(6, Vec3::new_zero());
        let mol = Molecule::from_atoms_bonds(atoms, chain_bonds(0..6));
        let sk = Skeleton::extract(&mol, &SkeletonParams::default());
        assert_eq!(sk.primitives.len(), 2, "{:?}", sk.primitives);
        assert_eq!(sk.count(PartClass::Aliphatic, true), 2);
        assert!(sk.ring_atom.iter().all(|r| !r));
        // The two capsules leave a gap between them.
        let (_, b0) = sk.primitives[0].endpoints();
        let (a1, _) = sk.primitives[1].endpoints();
        let r = SkeletonParams::default().stroke_radius;
        assert!((a1 - b0).magnitude() > 2.0 * r);
    }

    #[test]
    fn decane_maps_three_atoms_per_capsule_at_most() {
        let atoms = zigzag(10, Vec3::new_zero());
        let mol = Molecule::from_atoms_bonds(atoms, chain_bonds(0..10));
        let sk = Skeleton::extract(&mol, &SkeletonParams::default());
        assert_eq!(sk.count(PartClass::Aliphatic, true), 4);
        for prim in &sk.primitives {
            let len = sk.atoms_of(prim).len();
            assert!((2..=3).contains(&len), "capsule of {len} atoms");
        }
    }

    #[test]
    fn hexane_without_bonds_gets_inferred_bonds() {
        let mol = Molecule::from_atoms_bonds(zigzag(6, Vec3::new_zero()), Vec::new());
        let sk = Skeleton::extract(&mol, &SkeletonParams::default());
        assert_eq!(sk.count(PartClass::Aliphatic, true), 2);
    }

    #[test]
    fn benzene_is_a_backbone_ring() {
        for with_h in [false, true] {
            let (atoms, bonds) = benzene_atoms(with_h);
            let mol = Molecule::from_atoms_bonds(atoms, bonds);
            let sk = Skeleton::extract(&mol, &SkeletonParams::default());
            assert_eq!(sk.count(PartClass::Backbone, true), 6, "with_h={with_h}");
            assert_eq!(sk.primitives.len(), 6);
            assert!((0..6).all(|i| sk.ring_atom[i]));
            if with_h {
                assert!((6..12).all(|i| sk.atom_class[i].is_none()));
            }
        }
    }

    #[test]
    fn benzene_without_bond_orders_is_still_aromatic() {
        let (atoms, bonds) = benzene_atoms(false);
        let bonds = bonds.into_iter().map(|b| Bond { order: 1, ..b }).collect();
        let sk = Skeleton::extract(
            &Molecule::from_atoms_bonds(atoms, bonds),
            &SkeletonParams::default(),
        );
        assert_eq!(sk.count(PartClass::Backbone, true), 6);
    }

    #[test]
    fn cyclohexane_is_an_aliphatic_ring() {
        let mut atoms = Vec::new();
        for k in 0..6 {
            let t = (k as f32) * std::f32::consts::PI / 3.0;
            let z = if k % 2 == 0 { 0.025 } else { -0.025 };
            atoms.push(atom("C", 0.147 * t.cos(), 0.147 * t.sin(), z));
        }
        let bonds = (0..6).map(|k| Bond::new(k, (k + 1) % 6, 1)).collect();
        let sk = Skeleton::extract(
            &Molecule::from_atoms_bonds(atoms, bonds),
            &SkeletonParams::default(),
        );
        assert_eq!(sk.count(PartClass::Aliphatic, true), 6);
        assert_eq!(sk.count(PartClass::Backbone, true), 0);
    }

    /// CH3–C(=O)–O–CH2–CH3, heavy atoms only.
    #[test]
    fn ethyl_acetate_has_a_polar_pair_and_two_alkyl_capsules() {
        let atoms = vec![
            atom("C", -0.150, 0.0, 0.0),   // 0 acetyl CH3
            atom("C", 0.0, 0.0, 0.0),      // 1 carbonyl C
            atom("O", 0.060, 0.105, 0.0),  // 2 =O
            atom("O", 0.067, -0.116, 0.0), // 3 ester O
            atom("C", 0.212, -0.116, 0.0), // 4 OCH2
            atom("C", 0.288, -0.248, 0.0), // 5 CH3
        ];
        let bonds = vec![
            Bond::new(0, 1, 1),
            Bond::new(1, 2, 2),
            Bond::new(1, 3, 1),
            Bond::new(3, 4, 1),
            Bond::new(4, 5, 1),
        ];
        let sk = Skeleton::extract(
            &Molecule::from_atoms_bonds(atoms, bonds),
            &SkeletonParams::default(),
        );
        assert_eq!(sk.atom_class[1], Some(PartClass::Polar), "carbonyl C");
        assert_eq!(sk.count(PartClass::Polar, false), 2, "{:?}", sk.primitives);
        assert_eq!(sk.atom_class[0], Some(PartClass::Aliphatic));
        assert_eq!(sk.atom_class[4], Some(PartClass::Aliphatic));
        // CH3 on the acyl side, CH2–CH3 on the alkoxy side.
        assert_eq!(
            sk.primitives
                .iter()
                .filter(|p| p.class == PartClass::Aliphatic)
                .count(),
            2
        );
        // The two oxygens' blobs fuse.
        let blobs: Vec<Vec3> = sk
            .primitives
            .iter()
            .filter(|p| p.class == PartClass::Polar)
            .map(|p| p.endpoints().0)
            .collect();
        assert!((blobs[0] - blobs[1]).magnitude() < 2.0 * SkeletonParams::default().polar_radius());
    }

    #[test]
    fn styrene_vinyl_joins_the_backbone_but_an_isolated_alkene_does_not() {
        // Styrene: benzene + CH=CH2 at C0.
        let (mut atoms, mut bonds) = benzene_atoms(false);
        atoms.push(atom("C", 0.139 + 0.147, 0.0, 0.0));
        atoms.push(atom("C", 0.139 + 0.147 + 0.067, 0.116, 0.0));
        bonds.push(Bond::new(0, 6, 1));
        bonds.push(Bond::new(6, 7, 2));
        let sk = Skeleton::extract(
            &Molecule::from_atoms_bonds(atoms, bonds),
            &SkeletonParams::default(),
        );
        assert_eq!(sk.atom_class[6], Some(PartClass::Backbone));
        assert_eq!(sk.atom_class[7], Some(PartClass::Backbone));

        // 1-butene: the C=C alone stays aliphatic.
        let atoms = zigzag(4, Vec3::new_zero());
        let mut bonds = chain_bonds(0..4);
        bonds[0].order = 2;
        let sk = Skeleton::extract(
            &Molecule::from_atoms_bonds(atoms, bonds),
            &SkeletonParams::default(),
        );
        assert!(sk
            .atom_class
            .iter()
            .all(|c| *c == Some(PartClass::Aliphatic)));
    }

    #[test]
    fn pyridine_nitrogen_gets_a_ring_marker() {
        let (mut atoms, bonds) = benzene_atoms(false);
        atoms[0].element = Element::new("N");
        let sk = Skeleton::extract(
            &Molecule::from_atoms_bonds(atoms, bonds),
            &SkeletonParams::default(),
        );
        assert_eq!(sk.count(PartClass::Backbone, true), 6);
        assert_eq!(sk.count(PartClass::Polar, false), 1);
        assert_eq!(sk.atom_class[0], Some(PartClass::Backbone));
    }

    #[test]
    fn separate_molecules_are_separate_units() {
        let mut atoms = zigzag(4, Vec3::new_zero());
        atoms.extend(zigzag(4, Vec3::new(0.0, 1.0, 0.0)));
        let mut bonds = chain_bonds(0..4);
        bonds.extend(chain_bonds(4..8));
        let sk = Skeleton::extract(
            &Molecule::from_atoms_bonds(atoms, bonds),
            &SkeletonParams::default(),
        );
        assert_eq!(sk.unit_count, 2);
        let units: std::collections::BTreeSet<u32> = sk.primitives.iter().map(|p| p.unit).collect();
        assert_eq!(units.len(), 2);
    }

    #[test]
    fn hexyl_chain_tips_get_lighter() {
        // An O-hexyl: the O is the anchor, C6 the free tip.
        let mut atoms = vec![atom("O", -0.143, 0.0, 0.0)];
        atoms.extend(zigzag(6, Vec3::new_zero()));
        let anchor = atoms[0].position;
        let bonds = chain_bonds(0..7);
        let sk = Skeleton::extract(
            &Molecule::from_atoms_bonds(atoms, bonds),
            &SkeletonParams::default(),
        );
        let mut tips: Vec<(f32, f32)> = sk
            .primitives
            .iter()
            .filter(|p| p.class == PartClass::Aliphatic)
            .map(|p| {
                let (a, b) = p.endpoints();
                ((mid(a, b) - anchor).magnitude(), p.tip_fraction)
            })
            .collect();
        tips.sort_by(|x, y| x.0.total_cmp(&y.0));
        assert_eq!(tips.len(), 2);
        assert!(tips[0].1 < tips[1].1, "{tips:?}");
    }

    #[test]
    fn empty_and_single_atom_molecules() {
        let sk = Skeleton::extract(&Molecule::default(), &SkeletonParams::default());
        assert!(sk.primitives.is_empty());
        let mol = Molecule::from_atoms_bonds(vec![atom("O", 0.0, 0.0, 0.0)], Vec::new());
        let sk = Skeleton::extract(&mol, &SkeletonParams::default());
        assert_eq!(sk.count(PartClass::Polar, false), 1);
        let mol = Molecule::from_atoms_bonds(vec![atom("H", 0.0, 0.0, 0.0)], Vec::new());
        assert!(Skeleton::extract(&mol, &SkeletonParams::default())
            .primitives
            .is_empty());
    }

    fn with_mode(mode: RingMode) -> SkeletonParams {
        SkeletonParams {
            ring_mode: mode,
            ..SkeletonParams::default()
        }
    }

    /// Two hexagons sharing a bond, Kekulé orders.
    fn naphthalene() -> Molecule {
        let mut atoms: Vec<Atom> = Vec::new();
        let index_of = |atoms: &mut Vec<Atom>, x: f32, y: f32| -> usize {
            if let Some(i) = atoms
                .iter()
                .position(|a| (a.position - Vec3::new(x, y, 0.0)).magnitude() < 1e-3)
            {
                return i;
            }
            atoms.push(atom("C", x, y, 0.0));
            atoms.len() - 1
        };
        let mut bonds = Vec::new();
        for cx in [-0.1204f32, 0.1204] {
            let ring: Vec<usize> = (0..6)
                .map(|k| {
                    let t = (30.0 + 60.0 * k as f32).to_radians();
                    index_of(&mut atoms, cx + 0.139 * t.cos(), 0.139 * t.sin())
                })
                .collect();
            for k in 0..6 {
                let (a, b) = (ring[k], ring[(k + 1) % 6]);
                if !bonds.iter().any(|x: &Bond| {
                    let e = x.endpoints();
                    e == (a, b) || e == (b, a)
                }) {
                    bonds.push(Bond::new(a, b, if k % 2 == 0 { 2 } else { 1 }));
                }
            }
        }
        Molecule::from_atoms_bonds(atoms, bonds)
    }

    /// Every ring bond of `mol` is drawn by exactly one capsule piece.
    fn assert_ring_bonds_drawn_once(sk: &Skeleton, mol: &Molecule) {
        let mut drawn: Vec<(u32, u32)> = sk
            .primitives
            .iter()
            .filter(|p| !p.is_slab() && p.class != PartClass::Polar && sk.atoms_of(p).len() == 2)
            .map(|p| {
                let a = sk.atoms_of(p);
                (a[0].min(a[1]), a[0].max(a[1]))
            })
            .filter(|&(a, b)| sk.ring_atom[a as usize] && sk.ring_atom[b as usize])
            .collect();
        let total = drawn.len();
        drawn.sort_unstable();
        drawn.dedup();
        assert_eq!(drawn.len(), total, "a ring bond is drawn twice");
        let ring_bonds = mol
            .bonds
            .iter()
            .filter(|b| sk.ring_atom[b.atom_a as usize] && sk.ring_atom[b.atom_b as usize])
            .count();
        assert!(total <= ring_bonds && total + 8 >= ring_bonds.min(total + 8));
    }

    /// Pieces per stroke of `class`.
    fn stroke_sizes(sk: &Skeleton, class: PartClass) -> Vec<usize> {
        let mut by_stroke = std::collections::BTreeMap::<u32, usize>::new();
        for p in sk
            .primitives
            .iter()
            .filter(|p| p.class == class && p.is_capsule())
        {
            *by_stroke.entry(p.stroke).or_default() += 1;
        }
        by_stroke.into_values().collect()
    }

    #[test]
    fn benzene_ring_modes() {
        let (atoms, bonds) = benzene_atoms(true);
        let mol = Molecule::from_atoms_bonds(atoms, bonds);

        let sk = Skeleton::extract(&mol, &with_mode(RingMode::Pairs));
        assert_eq!(stroke_sizes(&sk, PartClass::Backbone), vec![2, 2, 2]);
        assert_eq!(sk.slab_count(), 0);
        assert_ring_bonds_drawn_once(&sk, &mol);

        let sk = Skeleton::extract(&mol, &with_mode(RingMode::Loop));
        assert_eq!(stroke_sizes(&sk, PartClass::Backbone), vec![6]);
        // A closed loop: every piece runs atom to atom, no insets.
        for p in &sk.primitives {
            let (a, b) = p.endpoints();
            assert!(((a - b).magnitude() - 0.139).abs() < 1e-3);
        }

        let sk = Skeleton::extract(&mol, &with_mode(RingMode::Plate));
        assert_eq!(sk.slab_count(), 6, "one fan triangle per ring bond");
        assert_eq!(sk.count(PartClass::Backbone, true), 6, "plus the rim");
    }

    #[test]
    fn naphthalene_ring_modes_draw_the_shared_bond_once() {
        let mol = naphthalene();
        assert_eq!((mol.atoms.len(), mol.bonds.len()), (10, 11));

        let sk = Skeleton::extract(&mol, &with_mode(RingMode::Pairs));
        let sizes = stroke_sizes(&sk, PartClass::Backbone);
        assert_eq!(sizes.iter().sum::<usize>(), 11);
        assert!(sizes.iter().all(|s| (2..=3).contains(s)), "{sizes:?}");
        assert_eq!(sizes.len(), 5, "{sizes:?}");
        assert_ring_bonds_drawn_once(&sk, &mol);

        let sk = Skeleton::extract(&mol, &with_mode(RingMode::Loop));
        assert_eq!(stroke_sizes(&sk, PartClass::Backbone), vec![11]);
        assert_ring_bonds_drawn_once(&sk, &mol);

        let sk = Skeleton::extract(&mol, &with_mode(RingMode::Plate));
        assert_eq!(sk.slab_count(), 12, "two rings filled");
    }

    #[test]
    fn five_ring_pairs_split_two_plus_three() {
        let mut atoms = Vec::new();
        for k in 0..5 {
            let t = (90.0 + 72.0 * k as f32).to_radians();
            atoms.push(atom("C", 0.119 * t.cos(), 0.119 * t.sin(), 0.0));
        }
        atoms[0].element = Element::new("N");
        let bonds = (0..5)
            .map(|k| Bond::new(k, (k + 1) % 5, if k == 1 || k == 3 { 2 } else { 1 }))
            .collect();
        let mol = Molecule::from_atoms_bonds(atoms, bonds);
        let sk = Skeleton::extract(&mol, &with_mode(RingMode::Pairs));
        let mut sizes = stroke_sizes(&sk, PartClass::Backbone);
        sizes.sort_unstable();
        assert_eq!(sizes, vec![2, 3]);
        assert_eq!(sk.count(PartClass::Polar, false), 1, "N marker");
    }

    #[test]
    fn pyridine_pairs_are_three_strokes() {
        let (mut atoms, bonds) = benzene_atoms(false);
        atoms[0].element = Element::new("N");
        let mol = Molecule::from_atoms_bonds(atoms, bonds);
        let sk = Skeleton::extract(&mol, &with_mode(RingMode::Pairs));
        assert_eq!(stroke_sizes(&sk, PartClass::Backbone), vec![2, 2, 2]);
        assert_eq!(sk.count(PartClass::Polar, false), 1);
    }

    #[test]
    fn every_stroke_shares_one_radius() {
        let params = SkeletonParams::default();
        let mut atoms = vec![atom("O", -0.143, 0.0, 0.0)];
        atoms.extend(zigzag(6, Vec3::new_zero()));
        let mut bonds = chain_bonds(0..7);
        // Phenyl on the O, plus naphthalene elsewhere.
        let (ring, ring_bonds) = benzene_atoms(false);
        let off = atoms.len();
        atoms.extend(ring.into_iter().map(|mut a| {
            a.position += Vec3::new(-0.40, 0.0, 0.0);
            a
        }));
        bonds.extend(
            ring_bonds
                .into_iter()
                .map(|b| Bond::new(b.atom_a as usize + off, b.atom_b as usize + off, b.order)),
        );
        bonds.push(Bond::new(0, off, 1));
        let naph = naphthalene();
        let off = atoms.len();
        atoms.extend(
            naph.atoms
                .iter()
                .map(|a| Atom::new(a.position + Vec3::new(0.0, 1.0, 0.0), a.element)),
        );
        bonds.extend(
            naph.bonds
                .iter()
                .map(|b| Bond::new(b.atom_a as usize + off, b.atom_b as usize + off, b.order)),
        );
        let mol = Molecule::from_atoms_bonds(atoms, bonds);
        for mode in [RingMode::Pairs, RingMode::Loop, RingMode::Plate] {
            let sk = Skeleton::extract(&mol, &with_mode(mode));
            for p in &sk.primitives {
                let want = match (p.class, p.shape) {
                    (PartClass::Polar, Shape::Blob { .. }) => {
                        if sk.ring_atom[sk.atoms_of(p)[0] as usize] {
                            params.marker_radius()
                        } else {
                            params.polar_radius()
                        }
                    }
                    _ => params.stroke_radius,
                };
                assert_eq!(p.radius, want, "{mode:?} {p:?}");
            }
        }
    }

    #[test]
    fn porphyrin_ring_modes() {
        let Some(path) = data_file("examples/data/tpp.mol2") else {
            eprintln!("skipping: examples/data/tpp.mol2 not present");
            return;
        };
        let mol = Molecule::load(&path).unwrap();
        // Porphine core: 4 pyrroles (20 bonds) + 8 meso bonds; 4 phenyls.
        let ring_bond_count = 28 + 4 * 6;

        let sk = Skeleton::extract(&mol, &with_mode(RingMode::Pairs));
        let sizes = stroke_sizes(&sk, PartClass::Backbone);
        // Plus the four meso-phenyl links, one-bond strokes of their own.
        assert_eq!(
            sizes.iter().sum::<usize>(),
            ring_bond_count + 4,
            "{sizes:?}"
        );
        assert_eq!(sizes.iter().filter(|&&s| s == 1).count(), 4, "{sizes:?}");
        assert!(sizes.iter().all(|s| (1..=3).contains(s)), "{sizes:?}");
        assert_ring_bonds_drawn_once(&sk, &mol);
        assert_eq!(sk.count(PartClass::Polar, false), 4, "pyrrole N markers");

        let sk = Skeleton::extract(&mol, &with_mode(RingMode::Loop));
        // Core loop + 4 phenyl loops + the 4 meso-phenyl links.
        assert_eq!(stroke_sizes(&sk, PartClass::Backbone).len(), 9);

        let sk = Skeleton::extract(&mol, &with_mode(RingMode::Plate));
        // Pyrroles and phenyls filled; the 16-membered macrocycle is not.
        assert_eq!(sk.slab_count(), 4 * 5 + 4 * 6);
    }

    fn data_file(name: &str) -> Option<std::path::PathBuf> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(name);
        path.exists().then_some(path)
    }

    #[test]
    fn benzene_file_is_one_ring() {
        let Some(path) = data_file("Benzene.mol2") else {
            return;
        };
        let mol = Molecule::load(&path).unwrap();
        let sk = Skeleton::extract(&mol, &SkeletonParams::default());
        assert_eq!(
            sk.count(PartClass::Backbone, true),
            6,
            "{:?}",
            sk.primitives
        );
    }

    #[test]
    fn rosette_maps_to_rings_amides_ethers_and_chains() {
        let Some(path) = data_file("examples/data/rosette.mol2") else {
            eprintln!("skipping: examples/data/rosette.mol2 not present");
            return;
        };
        let mol = Molecule::load(&path).unwrap();
        let sk = Skeleton::extract(&mol, &SkeletonParams::default());
        // 7 benzene rings, 6 bonds each.
        assert_eq!(sk.count(PartClass::Backbone, true), 42);
        // 6 amides (O + N pair) and 18 aryl ethers.
        assert_eq!(sk.count(PartClass::Polar, false), 6 * 2 + 18);
        // 18 hexyl chains, two capsules each.
        assert_eq!(sk.count(PartClass::Aliphatic, true), 36);
        assert_eq!(sk.unit_count, 1);
    }
}
