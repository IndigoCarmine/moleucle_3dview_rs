use crate::atom_radii::vdw_radius;
use crate::frame_state::RenderFrameState;
use crate::scene_types::{CylinderImpostorInstance, Scene, SphereImpostorInstance};
use lin_alg::f32::Vec3;

/// How an overlay's [`Scene::entities`] (its triangle meshes) are drawn.
///
/// The scene's sphere and cylinder impostors are always drawn as ray-traced
/// impostors, whatever this says; it only decides what happens to the meshes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GpuPipeline {
    /// Lit triangles: arbitrary user meshes.
    #[default]
    Triangles,
    /// The meshes' vertex pairs as unlit lines.
    Wireframe,
    /// Impostors only; meshes are ignored.
    SphereImpostor,
    /// Impostors only; meshes are ignored. The same as `SphereImpostor`, named
    /// for overlays that draw cylinders.
    CylinderImpostor,
}

// for adding rendering works to MoleculeViewer.
pub trait AdditionalRender: Send {
    /// Update the given `scene` using `molecule` and the shared `states` map.
    fn update_scene(&self, scene: &mut Scene, frame: &RenderFrameState<'_>);

    /// Select which GPU pipeline should be used for this render contribution.
    fn gpu_pipeline(&self) -> GpuPipeline {
        GpuPipeline::Triangles
    }

    /// A value that changes whenever this overlay would draw something
    /// different, or `None` if it cannot say.
    ///
    /// `None` — the default — means "rebuild me every frame", which is always
    /// correct. Returning `Some` lets the renderer skip `update_scene`, the
    /// vertex build and the GPU upload entirely while the value holds still,
    /// and redraw the retained buffers instead. For an overlay whose cost
    /// scales with the structure that is the difference between a few
    /// microseconds and several milliseconds of CPU time *per frame*, spent
    /// re-deriving geometry nobody changed.
    ///
    /// Almost every implementation should be
    /// [`RenderFrameState::overlay_revision`] over its own state type, which
    /// folds in the molecule and the render settings as well. Getting this
    /// wrong makes the overlay silently stop updating, so a hand-rolled value
    /// needs to account for every input `update_scene` reads.
    fn revision(&self, _frame: &RenderFrameState<'_>) -> Option<u64> {
        None
    }

    /// Add a sphere, drawn as an exact ray-traced impostor (round at any
    /// zoom, correct depth against the molecule).
    fn add_sphere(
        &self,
        scene: &mut Scene,
        _frame: &RenderFrameState<'_>,
        position: Vec3,
        radius: f32,
        color: (f32, f32, f32, f32),
    ) {
        scene.sphere_impostors.push(SphereImpostorInstance {
            center: [position.x, position.y, position.z],
            radius,
            color: [color.0, color.1, color.2, color.3],
        });
    }

    fn add_sphere_sameas_carbon(
        &self,
        scene: &mut Scene,
        frame: &RenderFrameState<'_>,
        position: Vec3,
        relative_radius: f32,
        color: (f32, f32, f32, f32),
    ) {
        let radius = vdw_radius("C") * relative_radius; // Carbon van der Waals radius for demo
        self.add_sphere(scene, frame, position, radius, color);
    }
    /// Add a solid rod of `radius` from `start` to `end` with flat caps,
    /// drawn as an exact ray-traced cylinder impostor. A zero-length rod is
    /// skipped: it has no axis.
    fn add_cylinder(
        &self,
        scene: &mut Scene,
        start: Vec3,
        end: Vec3,
        radius: f32,
        color: (f32, f32, f32, f32),
    ) {
        if (end - start).magnitude() <= 1e-9 {
            return;
        }
        scene.cylinder_impostors.push(CylinderImpostorInstance::new(
            start,
            end,
            radius,
            [color.0, color.1, color.2, color.3],
        ));
    }
}
