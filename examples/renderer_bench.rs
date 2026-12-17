//! Frame-time benchmark for the existing `OffscreenRenderer`.
//!
//! Renders synthetic molecules of ~1k / 50k / 500k atoms in every
//! `RenderStyle`, headless, and reports the CPU wall time of
//! `render_frame_with_state` plus a blocking device poll (so the GPU work is
//! included). The camera orbits a little every frame, so each frame is a real
//! redraw of cached geometry — the interactive steady state.
//!
//! This file deliberately uses only API that predates `PresentationRenderer`,
//! so the same file can be dropped into an older checkout to compare.
//!
//! ```text
//! cargo run --release --example renderer_bench [-- --frames 60 --size 1280x800]
//! ```

use egui_wgpu::wgpu;
use lin_alg::f32::Vec3;
use moleucle_3dview_rs::{
    default_color_fn, Atom, Bond, Camera, Element, Molecule, OffscreenRenderer, OrbitalCamera,
    RenderFrameState, RenderStyle,
};
use std::time::Instant;

fn render_state() -> egui_wgpu::RenderState {
    let instance = wgpu::Instance::default();
    pollster::block_on(egui_wgpu::RenderState::create(
        &egui_wgpu::WgpuConfiguration::default(),
        &instance,
        None,
        egui_wgpu::RendererOptions::default(),
    ))
    .expect("no wgpu adapter")
}

/// A block of bonded zig-zag chains, `n` atoms in all, about 0.15 nm apart.
fn synthetic(n: usize) -> Molecule {
    let chain = 20usize;
    let per_side = ((n / chain) as f32).sqrt().ceil() as usize;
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
                    bonds.push(Bond::new(index - 1, index, 1));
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

fn main() {
    let mut frames = 60usize;
    let (mut width, mut height) = (1280u32, 800u32);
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
            _ => {}
        }
        i += 1;
    }

    let state = render_state();
    let info = state.adapter.get_info();
    println!("adapter: {} ({:?})", info.name, info.backend);
    println!("target: {width}x{height}, {frames} timed frames per case");
    println!("| atoms | style | first frame ms | median ms | min ms |");
    println!("|---:|---|---:|---:|---:|");

    for &n in &[1_000usize, 50_000, 500_000] {
        let molecule = synthetic(n);
        let center = molecule.center();
        let radius = molecule.radius();
        for style in [
            RenderStyle::BallStick,
            RenderStyle::BallOnly,
            RenderStyle::Circles,
            RenderStyle::Wireframe,
        ] {
            let mut renderer = OffscreenRenderer::new();
            renderer.set_render_style(style);
            renderer.ensure_resources(&state, width, height).unwrap();
            let mut camera = OrbitalCamera {
                center,
                radius: radius * 2.2,
                far: radius * 10.0 + 100.0,
                ..Default::default()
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
                    None,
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
                "| {n} | {style:?} | {first:.2} | {:.3} | {min:.3} |",
                median(times)
            );
        }
    }
}
