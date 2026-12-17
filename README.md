# moleucle_3dview_rs

A lightweight 3D molecule viewer for [egui](https://crates.io/crates/egui), rendering
through `wgpu`.

The crate draws into its own off-screen color/depth textures with hand-written wgpu
pipelines and inline WGSL, then hands the result to egui as a texture — so the 3D view
is just another widget inside an ordinary egui layout, not a separate window.

## Features

- **Three render styles**: ball-and-stick, wireframe, and sphere impostors
  (`Circles`; per-atom radii give space-filling spheres). Balls and sticks are
  ray-traced impostors, not triangle meshes: perfectly round at any zoom, with
  exact per-pixel depth where they meet. The former `BallOnly` is deprecated and
  drawn as `Circles`.
- **Scales to MD-sized systems**: every atom and bond is a few bytes of instance
  data, cached and only rebuilt when an input actually changes. Systems of several
  million atoms render.
- **Trajectory playback**: `update_positions` moves atoms in place, keeping bonds,
  metadata and the camera, and re-uploads only the position-dependent buffers.
- **Periodic boundary conditions**: `set_periodic_images` tiles the molecule
  across its simulation cell, per-axis, for rectangular and triclinic boxes
  alike. The geometry is drawn once per image rather than duplicated, so a
  replica costs one draw and 16 bytes; off-screen images are frustum-culled, and
  picking a replica selects the atom it is a copy of.
- **Partial visibility**: `set_visible_atoms` hides atoms and their bonds
  without renumbering anything, so a host showing a subset does not have to
  maintain a parallel index space.
- **Two camera modes**: orbit (drag to rotate, wheel to zoom, Shift/right drag
  to pan) and a first-person fly mode (`FlyCamera`). Press **F** over the view to
  fly: the cursor is grabbed, moving the mouse turns the camera, **W/A/S/D** move,
  **Space** (or **Enter**) rises, **Shift+Space** descends, and **Esc** returns to orbiting
  without the view jumping. Tune or disable it with `FlySettings`.
- **Transparency**: per-molecule opacity and per-atom RGBA, drawn in a two-phase
  opaque-then-translucent pass.
- **Picking**: CPU ray picking for atoms and bonds, surfaced as viewport events.
- **Overlays**: implement `AdditionalRender` to draw your own geometry in the same
  pass — ray-traced spheres and cylinders, and raw meshes on the triangle or
  wireframe pipeline. Ships with selection, atom-group, atom-pair, simulation-cell,
  axes, sphere-set, point-cloud and debug-ray overlays.
- **Image export**: `render_image` renders off-screen at an arbitrary size with
  optional region cropping and supersampling, independent of the on-screen viewport.
- **File formats**: `.mol2`, `.pdb` and GROMACS `.gro` loaders, plus `AtomRecord`
  for reading and writing PDB `ATOM`/`HETATM` lines.

## Units

**Every length in the public API is in nanometers** — positions, radii, cell edges.
Loaders convert on the way in (PDB and MOL2 store Ångström; GRO already stores
nanometers). The conversion factor is exported as `ANGSTROM_TO_NM` for callers writing
their own parsers, and the `_angstrom` position setters are the only entry points that
take Ångström.

## Usage

`InteractiveMoleculeViewport` is the type applications use: it owns the camera, the
mouse handling, the off-screen renderer and the overlay list.

```rust,no_run
use moleucle_3dview_rs::{InteractiveMoleculeViewport, Molecule, SelectedAtomRender};
use std::path::Path;

struct App {
    viewport: InteractiveMoleculeViewport,
}

impl App {
    fn new(path: &Path) -> Result<Self, String> {
        let mut viewport = InteractiveMoleculeViewport::new();
        viewport.add_additional_render_box(Box::new(SelectedAtomRender::new()));

        viewport.set_molecule(Molecule::load(path)?);
        viewport.focus_on_molecule_center();

        Ok(Self { viewport })
    }

    // Call once per frame from inside an egui layout. `render_state` comes from
    // `eframe::CreationContext::wgpu_render_state`.
    fn ui(&mut self, ui: &mut egui::Ui, render_state: &egui_wgpu::RenderState) {
        if let Err(err) = self.viewport.show(ui, render_state) {
            ui.colored_label(egui::Color32::RED, err);
        }
    }
}
```

eframe must be running on the wgpu backend (`eframe::Renderer::Wgpu`), and
`viewport.free_egui_texture(render_state)` should be called from `App::on_exit`.

`MoleculeViewer` is the lower-level piece the viewport is built on — the molecule, its
appearance overrides and CPU ray picking, with no egui or camera involvement. Reach for
it only when driving `OffscreenRenderer` directly.

## Your background and outline over any look

Besides `OffscreenRenderer`, the crate has three opt-in renderers behind the same
`MoleculeRenderer` trait — `PresentationRenderer` (the `Look` presets),
`SchematicRenderer` and `SketchRenderer` — each with a background and lines of its
own. A host can override both, independently of the look:

| | background: the look's own | background: a colour of yours | outline on | outline off |
|---|---|---|---|---|
| `OffscreenRenderer` | — | opaque `clear_color` | `set_outline(Some(..))` | `set_outline(None)` |
| `PresentationRenderer` | `set_use_look_background(true)` (default) | `set_use_look_background(false)` + opaque `clear_color` | `set_outline(Some(look.outline_when_on()))` | `set_outline(None)` |
| `SchematicRenderer` | `palette.background = Some(..)` (presets) | `palette.background = None` + opaque `clear_color`, or `Some(colour)` | `set_outline(Some(..))` (e.g. in `palette.ink`) | `set_outline(None)` |
| `SketchRenderer` | `SketchBackground::Paper` (default) | `SketchBackground::FrameClearColor` + opaque `clear_color` | positive outline width | negative width (keeps the pixel scale) |

- With a colour of yours the presentation depth cue fades towards it, a backdrop
  shadow (Porcelain, Titanium) darkens it, and the schematic's halos cut to it. The
  sketch draws it flat, without paper texture; its atoms keep their own white paper
  base.
- `Look::outline_when_on` is the look's own line where it has one (Paper, Stage,
  Editorial), otherwise `look::FORCED_OUTLINE_WIDTH_PX` in the theme's ink; glass
  looks draw it too. Editorial's line around every atom *is* its outline: off removes
  it, on brings it back. Outline widths are in output pixels; scale them for an
  export rendered larger, as `render_image` does.
- Exports are transparent whatever the background: a clear colour with zero alpha
  always wins, and the schematic's `export_image` and the sketch while LOD-locked
  ignore the on-screen background.
- With every override left at its default each renderer draws exactly what it did
  before; the interactive `OffscreenRenderer` is untouched.

## Running the example

`examples/simple_viewer.rs` is a complete eframe app with a style picker and
transparency controls (its LOD sliders drive the deprecated, inert mesh settings).

```bash
cargo run --example simple_viewer            # loads A.pdb from the crate root
cargo run --example simple_viewer -- FILE    # or any .mol2 / .pdb / .gro
```

## License

MIT
