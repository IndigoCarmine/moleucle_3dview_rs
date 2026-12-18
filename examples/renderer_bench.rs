//! Frame-time benchmark for the existing `OffscreenRenderer`.
//!
//! Renders synthetic molecules of ~30 / 1k / 50k / 500k atoms in every
//! `RenderStyle`, headless, and reports the CPU wall time of
//! `render_frame_with_state` plus a blocking device poll (so the GPU work is
//! included). The camera orbits a little every frame, so each frame is a real
//! redraw of cached geometry — the interactive steady state.
//!
//! Besides the plain "fit" view it measures:
//!
//! - `close`: the camera close in, so a handful of atoms fill the target (the
//!   case where per-pixel work, not geometry, dominates);
//! - `outline`: the fit view with a 1.5 px outline;
//! - `overlays`: the fit view with the library's built-in overlays registered
//!   (selection, atom groups, atom pairs, simulation cell, axes).
//!
//! This file deliberately uses only API that predates `PresentationRenderer`,
//! so the same file can be dropped into an older checkout to compare.
//!
//! ```text
//! cargo run --release --example renderer_bench [-- --frames 60 --size 1280x800 --res 6 --filter BallStick --atoms 30,1000 --early-depth]
//! ```
// `--res` calls the deprecated (inert) `set_mesh_resolution`, kept so the same
// file still drives the mesh resolution on older checkouts.
#![allow(deprecated)]

use egui_wgpu::wgpu;
use lin_alg::f32::Vec3;
use moleucle_3dview_rs::{
    default_color_fn, new_shared_states, set_state_by_type, Atom, AtomGroup, AtomGroupRender,
    AtomGroupState, AtomPairRender, AtomPairState, AxesRender, AxesState, Bond, Camera, Element,
    Molecule, OffscreenRenderer, OrbitalCamera, Outline, RenderFrameState, RenderStyle,
    SelectedAtomRender, SelectedAtomRenderState, SimulationCellRender, SimulationCellState,
};
use std::time::Instant;

/// A headless render state. With `early_depth` the device also gets
/// `SHADER_EARLY_DEPTH_TEST` when the adapter offers it (an application opts
/// in the same way through its `WgpuConfiguration`).
fn render_state(early_depth: bool) -> egui_wgpu::RenderState {
    let mut config = egui_wgpu::WgpuConfiguration::default();
    if early_depth {
        if let egui_wgpu::WgpuSetup::CreateNew(create) = &mut config.wgpu_setup {
            let base = create.device_descriptor.clone();
            create.device_descriptor = std::sync::Arc::new(move |adapter| {
                let mut descriptor = base(adapter);
                descriptor.required_features |=
                    adapter.features() & wgpu::Features::SHADER_EARLY_DEPTH_TEST;
                descriptor
            });
        }
    }
    let instance = wgpu::Instance::default();
    pollster::block_on(egui_wgpu::RenderState::create(
        &config,
        &instance,
        None,
        egui_wgpu::RendererOptions::default(),
    ))
    .expect("no wgpu adapter")
}

/// A block of bonded zig-zag chains, `n` atoms in all, about 0.15 nm apart.
/// Every fifth bond is a double bond, so bond orders are exercised too.
fn synthetic(n: usize) -> Molecule {
    let chain = 20usize;
    let per_side = ((n / chain) as f32).sqrt().ceil().max(1.0) as usize;
    let mut atoms = Vec::with_capacity(n);
    let mut bonds = Vec::with_capacity(n);
    let elements = ["C", "C", "C", "O", "C", "N", "C", "H"];
    'outer: for gy in 0..per_side {
        for gz in 0..per_side {
            for i in 0..chain {
                if atoms.len() >= n {
                    break 'outer;
                }
                let x = i as f32 * 0.13;
                let y = gy as f32 * 0.45 + if i % 2 == 0 { 0.0 } else { 0.08 };
                let z = gz as f32 * 0.45;
                let index = atoms.len();
                atoms.push(Atom::new(
                    Vec3::new(x, y, z),
                    Element::new(elements[index % elements.len()]),
                ));
                if i > 0 {
                    let order = if i % 5 == 0 { 2 } else { 1 };
                    bonds.push(Bond::new(index - 1, index, order));
                }
            }
        }
    }
    Molecule::from_atoms_bonds(atoms, bonds)
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum View {
    Fit,
    Close,
    Outline,
    Overlays,
}

fn main() {
    let mut frames = 60usize;
    let (mut width, mut height) = (1280u32, 800u32);
    let mut resolution: Option<usize> = None;
    let mut filter: Option<String> = None;
    let mut sizes = vec![30usize, 1_000, 50_000, 500_000];
    let mut early_depth = false;
    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--frames" => {
                frames = args[i + 1].parse().unwrap();
                i += 1;
            }
            "--size" => {
                let (w, h) = args[i + 1].split_once('x').unwrap();
                width = w.parse().unwrap();
                height = h.parse().unwrap();
                i += 1;
            }
            "--res" => {
                resolution = Some(args[i + 1].parse().unwrap());
                i += 1;
            }
            "--filter" => {
                filter = Some(args[i + 1].clone());
                i += 1;
            }
            "--early-depth" => early_depth = true,
            "--atoms" => {
                sizes = args[i + 1].split(',').map(|s| s.parse().unwrap()).collect();
                i += 1;
            }
            _ => {}
        }
        i += 1;
    }

    let state = render_state(early_depth);
    let info = state.adapter.get_info();
    println!(
        "adapter: {} ({:?}), early depth test: {}",
        info.name,
        info.backend,
        state
            .device
            .features()
            .contains(wgpu::Features::SHADER_EARLY_DEPTH_TEST)
    );
    println!(
        "target: {width}x{height}, {frames} timed frames per case, mesh resolution {}",
        resolution.map_or("default".to_string(), |r| r.to_string())
    );
    println!("| view | atoms | style | first frame ms | median ms | min ms |");
    println!("|---|---:|---|---:|---:|---:|");

    for &n in &sizes {
        let molecule = synthetic(n);
        let center = molecule.center();
        let radius = molecule.radius();
        for view in [View::Fit, View::Close, View::Outline, View::Overlays] {
            // Close-ups only where they mean something: a few atoms filling
            // the target.
            if view == View::Close && n > 1_000 {
                continue;
            }
            for style in [
                RenderStyle::BallStick,
                RenderStyle::Circles,
                RenderStyle::Wireframe,
            ] {
                if view == View::Outline && style == RenderStyle::Wireframe {
                    continue;
                }
                let label = format!("{view:?} {n} {style:?}");
                if let Some(f) = &filter {
                    if !label.contains(f.as_str()) {
                        continue;
                    }
                }
                let mut renderer = OffscreenRenderer::new();
                renderer.set_render_style(style);
                if let Some(r) = resolution {
                    renderer.set_mesh_resolution(r);
                }
                if view == View::Outline {
                    renderer.set_outline(Some(Outline::default()));
                }
                let shared = new_shared_states();
                if view == View::Overlays {
                    let count = molecule.atoms.len();
                    renderer.add_additional_render(Box::new(SelectedAtomRender::new()));
                    renderer.add_additional_render(Box::new(AtomGroupRender::new()));
                    renderer.add_additional_render(Box::new(AtomPairRender::new()));
                    renderer.add_additional_render(Box::new(SimulationCellRender::new()));
                    renderer.add_additional_render(Box::new(AxesRender::new()));
                    set_state_by_type(
                        &shared,
                        SelectedAtomRenderState::new(
                            (0..count).step_by(10).collect(),
                            [1.0, 0.8, 0.1, 1.0],
                        ),
                    );
                    set_state_by_type(
                        &shared,
                        AtomGroupState {
                            groups: vec![AtomGroup {
                                atom_indices: (0..count).step_by(7).collect(),
                                color: (0.2, 0.6, 1.0),
                            }],
                            visible: true,
                            opacity: 1.0,
                        },
                    );
                    set_state_by_type(
                        &shared,
                        AtomPairState::new(
                            (0..count.saturating_sub(3))
                                .step_by(13)
                                .map(|a| (a, a + 3))
                                .collect(),
                        ),
                    );
                    set_state_by_type(
                        &shared,
                        SimulationCellState::rectangular(Vec3::new(
                            radius * 1.2,
                            radius * 1.2,
                            radius * 1.2,
                        )),
                    );
                    set_state_by_type(&shared, AxesState::default());
                }
                renderer.ensure_resources(&state, width, height).unwrap();
                let mut camera = OrbitalCamera {
                    center,
                    radius: if view == View::Close {
                        0.45
                    } else {
                        radius * 2.2
                    },
                    near: if view == View::Close { 0.01 } else { 0.1 },
                    far: radius * 10.0 + 100.0,
                    ..OrbitalCamera::default()
                };
                camera.set_aspect(width as f32 / height as f32);

                let mut times = Vec::with_capacity(frames);
                let mut first = 0.0;
                for frame_index in 0..frames + 3 {
                    camera.orbit(0.01, 0.004);
                    let rotation = camera.camera_rotation();
                    let frame = RenderFrameState::new(
                        Some(&molecule),
                        camera.view_projection().data,
                        Some(camera.position()),
                        camera.fov_y(),
                        rotation.rotate_vec(Vec3::new(1.0, 0.0, 0.0)),
                        rotation.rotate_vec(Vec3::new(0.0, 1.0, 0.0)),
                        rotation.rotate_vec(Vec3::new(0.0, 0.0, 1.0)),
                        default_color_fn,
                        Some(&shared),
                        style,
                        renderer.mesh_resolution(),
                        false,
                        1.0,
                    )
                    .with_geometry_revision(1);
                    let t0 = Instant::now();
                    renderer.render_frame_with_state(&state, &frame).unwrap();
                    state
                        .device
                        .poll(wgpu::PollType::Wait {
                            submission_index: None,
                            timeout: None,
                        })
                        .unwrap();
                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                    if frame_index == 0 {
                        first = ms;
                    } else if frame_index >= 3 {
                        times.push(ms);
                    }
                }
                let min = times.iter().cloned().fold(f64::MAX, f64::min);
                println!(
                    "| {view:?} | {n} | {style:?} | {first:.2} | {:.3} | {min:.3} |",
                    median(times)
                );
            }
        }
    }
}
