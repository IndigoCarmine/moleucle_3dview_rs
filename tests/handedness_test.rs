//! The view must show the molecule, not its mirror image: a right-handed helix
//! has to look right-handed, and an (S) centre has to look (S).

use lin_alg::f32::{Quaternion, Vec2, Vec3, Vec4};
use moleucle_3dview_rs::scene_types::Vertex;
use moleucle_3dview_rs::{
    default_color_fn, AdditionalRender, Atom, Camera, Element, Entity, FlyCamera,
    ImageExportRequest, InteractiveMoleculeViewport, Mesh, Molecule, MoleculeRenderer,
    OffscreenRenderer, OrbitalCamera, PresentationRenderer, RenderFrameState, RenderStyle, Scene,
    SchematicRenderer, SketchRenderer,
};

const X: Vec3 = Vec3 {
    x: 1.0,
    y: 0.0,
    z: 0.0,
};
const Y: Vec3 = Vec3 {
    x: 0.0,
    y: 1.0,
    z: 0.0,
};
const Z: Vec3 = Vec3 {
    x: 0.0,
    y: 0.0,
    z: 1.0,
};

/// Screen position (x right, y up) and depth (growing away from the viewer).
fn project(camera: &dyn Camera, p: Vec3) -> Vec3 {
    let c = camera.view_projection() * Vec4::new(p.x, p.y, p.z, 1.0);
    Vec3::new(c.x / c.w, c.y / c.w, c.z / c.w)
}

/// Orbital and fly cameras looking at the origin from several sides.
fn cameras() -> Vec<Box<dyn Camera>> {
    let mut out: Vec<Box<dyn Camera>> = Vec::new();
    for (dx, dy) in [(0.0, 0.0), (0.7, -0.3), (-2.1, 0.9), (3.0, 1.4)] {
        let mut orbital = OrbitalCamera {
            aspect: 1.5,
            ..Default::default()
        };
        orbital.orbit(dx, dy);
        out.push(Box::new(FlyCamera::from_orbital(&orbital)));
        out.push(Box::new(orbital));
    }
    out
}

#[test]
fn the_picture_is_not_mirrored() {
    for camera in cameras() {
        let camera = camera.as_ref();
        let o = project(camera, Vec3::new_zero());
        let [x, y, z] = [X, Y, Z].map(|v| {
            let d = project(camera, v * 0.01) - o;
            // Towards the viewer counts as positive: x right, y up and z
            // towards the eye is a right-handed frame.
            Vec3::new(d.x, d.y, -d.z)
        });
        assert!(
            x.cross(y).dot(z) > 0.0,
            "the right-handed axes look left-handed: {x:?} {y:?} {z:?}"
        );
    }
}

#[test]
fn right_up_and_forward_agree_with_the_picture() {
    for camera in cameras() {
        let camera = camera.as_ref();
        let o = project(camera, Vec3::new_zero());
        let right = project(camera, camera.right() * 0.1) - o;
        let up = project(camera, camera.up() * 0.1) - o;
        assert!(right.x > 1e-3 && right.y.abs() < 1e-4, "{right:?}");
        assert!(up.y > 1e-3 && up.x.abs() < 1e-4, "{up:?}");
        assert!(project(camera, camera.forward() * 0.1).z > o.z);
        let cross = camera.forward().cross(camera.up()) - camera.right();
        assert!(cross.magnitude() < 1e-5);
    }
}

#[test]
fn a_picking_ray_goes_through_its_pixel() {
    for camera in cameras() {
        let camera = camera.as_ref();
        let (origin, direction) = camera.ray_from_screen(120.0, 310.0, 600.0, 400.0);
        let p = project(camera, origin + direction * 7.0);
        assert!((p.x - (2.0 * 120.0 / 600.0 - 1.0)).abs() < 1e-3, "{p:?}");
        assert!((p.y - (1.0 - 2.0 * 310.0 / 400.0)).abs() < 1e-3, "{p:?}");
    }
}

#[test]
fn dragging_moves_what_is_under_the_pointer_along() {
    for (dx, dy) in [(0.0, 0.0), (0.7, -0.3)] {
        let start = || {
            let mut camera = OrbitalCamera::default();
            camera.orbit(dx, dy);
            camera
        };
        // The point of the scene that faces the viewer.
        let front = start().forward() * -1.0;
        let mut camera = start();
        camera.orbit(0.1, 0.0);
        assert!(project(&camera, front).x > 1e-3);
        let mut camera = start();
        camera.orbit(0.0, 0.1); // screen y points down
        assert!(project(&camera, front).y < -1e-3);
        let mut camera = start();
        camera.pan(Vec2::new(0.1, 0.0));
        assert!(project(&camera, Vec3::new_zero()).x > 1e-3);
        let mut camera = start();
        camera.pan(Vec2::new(0.0, 0.1));
        assert!(project(&camera, Vec3::new_zero()).y < -1e-3);
    }
}

#[test]
fn flying_turns_and_moves_the_way_it_says() {
    let start = || FlyCamera::from_orbital(&OrbitalCamera::default());
    let ahead = Vec3::new_zero();
    // Turning right or down moves the scene left or up.
    let mut camera = start();
    camera.look(0.1, 0.0);
    assert!(project(&camera, ahead).x < -1e-3);
    let mut camera = start();
    camera.look(0.0, 0.1);
    assert!(project(&camera, ahead).y > 1e-3);
    // So does moving right or down.
    let mut camera = start();
    camera.translate_local(X);
    assert!(project(&camera, ahead).x < -1e-3);
    let mut camera = start();
    camera.translate_local(Z);
    assert!((camera.position().magnitude() - 9.0).abs() < 1e-4);
}

/// Hosts that still pass the camera rotation's +X get the lighting right.
#[test]
fn frame_state_turns_camera_right_to_match_the_projection() {
    let mut camera = OrbitalCamera::default();
    camera.orbit(0.7, -0.3);
    let right = camera.right();
    for given in [right, right * -1.0] {
        let frame = RenderFrameState::new(
            None,
            camera.view_projection().data,
            Some(camera.position()),
            camera.fov_y(),
            given,
            camera.up(),
            camera.forward(),
            default_color_fn,
            None,
            RenderStyle::BallStick,
            16,
            false,
            1.0,
        );
        assert!((frame.camera_right - right).magnitude() < 1e-6);
    }
}

/// `OffscreenRenderer` culls the back of overlay meshes: the crate's own must
/// all be wound the way it expects, clockwise from outside.
#[test]
fn the_sphere_mesh_is_wound_clockwise_from_outside() {
    let mesh = Mesh::new_sphere(1.0, 1);
    for t in mesh.indices.as_chunks::<3>().0 {
        let [a, b, c] = t.map(|i| {
            let [x, y, z] = mesh.vertices[i].position;
            Vec3::new(x, y, z)
        });
        assert!((b - a).cross(c - a).dot(a + b + c) <= 1e-6);
    }
}

fn render_state() -> Option<egui_wgpu::RenderState> {
    let instance = egui_wgpu::wgpu::Instance::default();
    match pollster::block_on(egui_wgpu::RenderState::create(
        &egui_wgpu::WgpuConfiguration::default(),
        &instance,
        None,
        egui_wgpu::RendererOptions::default(),
    )) {
        Ok(state) => Some(state),
        Err(e) => {
            eprintln!("skipping: no wgpu adapter available ({e})");
            None
        }
    }
}

/// Columns of the picture that hold anything, as offsets from its middle.
fn drawn_columns<R: MoleculeRenderer>(state: &egui_wgpu::RenderState, renderer: R) -> (i32, i32) {
    // A chain along x: its middle is the mean of the atoms, so the three
    // crowded at -x put the far end at +x further out.
    let atoms = [-0.20, -0.15, -0.10, 0.05, 0.20, 0.35]
        .map(|x| Atom::new(Vec3::new(x, 0.0, 0.0), Element::new("C")))
        .to_vec();
    let bonds = (0..5)
        .map(|i| moleucle_3dview_rs::Bond::new(i, i + 1, 1))
        .collect();
    let mut viewport = InteractiveMoleculeViewport::with_renderer(renderer);
    viewport.set_molecule(Molecule::from_atoms_bonds(atoms, bonds));
    viewport.focus_on_molecule_center();
    viewport.set_render_style(RenderStyle::BallStick);
    let request = ImageExportRequest {
        width: 320,
        height: 240,
        clear_color: [0.0; 4],
        ..Default::default()
    };
    let image = viewport.render_image(state, &request).expect("image");
    let drawn = |x: &i32| (0..240).any(|y| image.rgba[((y * 320 + x) * 4 + 3) as usize] > 128);
    let left = (0..320).find(drawn).expect("something is drawn");
    let right = (0..320).rev().find(drawn).expect("something is drawn");
    (left - 160, right - 160)
}

/// The default camera looks along +z with y up, so +x is on the left.
#[test]
fn every_renderer_draws_plus_x_on_the_left_when_looking_along_plus_z() {
    let Some(state) = render_state() else { return };
    for (name, (left, right)) in [
        ("offscreen", drawn_columns(&state, OffscreenRenderer::new())),
        (
            "presentation",
            drawn_columns(&state, PresentationRenderer::new()),
        ),
        ("schematic", drawn_columns(&state, SchematicRenderer::new())),
        ("sketch", drawn_columns(&state, SketchRenderer::new())),
    ] {
        assert!(-left > right + 10, "{name}: drawn from {left} to {right}");
    }
}

/// One overlay triangle facing the default camera, its corners clockwise as
/// seen from there, or the other way round.
struct Triangle {
    clockwise: bool,
}

impl AdditionalRender for Triangle {
    fn update_scene(&self, scene: &mut Scene, _: &RenderFrameState<'_>) {
        // Seen along +z: lower right, lower left, top.
        let corners = [[-0.3, -0.3, 0.0], [0.3, -0.3, 0.0], [0.0, 0.3, 0.0]];
        scene.meshes.push(Mesh {
            vertices: corners.map(|p| Vertex::new(p, Z * -1.0)).to_vec(),
            indices: if self.clockwise {
                vec![0, 1, 2]
            } else {
                vec![0, 2, 1]
            },
        });
        scene.entities.push(Entity::new(
            scene.meshes.len() - 1,
            Vec3::new_zero(),
            Quaternion::new_identity(),
            1.0,
            (1.0, 0.0, 0.0, 1.0),
            0.0,
        ));
    }
}

#[test]
fn overlay_meshes_show_their_clockwise_side() {
    let Some(state) = render_state() else { return };
    for clockwise in [true, false] {
        let mut viewport = InteractiveMoleculeViewport::with_renderer(OffscreenRenderer::new());
        viewport.set_molecule(Molecule::from_atoms_bonds(
            [-0.6, 0.6]
                .map(|x| Atom::new(X * x, Element::new("C")))
                .to_vec(),
            Vec::new(),
        ));
        viewport.focus_on_molecule_center();
        viewport.add_additional_render_box(Box::new(Triangle { clockwise }));
        let request = ImageExportRequest {
            width: 160,
            height: 160,
            clear_color: [0.0; 4],
            ..Default::default()
        };
        let image = viewport.render_image(&state, &request).expect("image");
        let red = image
            .rgba
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|p| p[0] > 60 && p[1] < p[0] / 2 && p[3] > 128)
            .count();
        assert_eq!(red > 20, clockwise, "clockwise {clockwise}: {red} px");
    }
}
