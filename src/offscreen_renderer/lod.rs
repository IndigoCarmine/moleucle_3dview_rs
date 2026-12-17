/// Distance-based mesh level of detail. **No longer used.**
///
/// The renderer used to tessellate spheres and cylinders and coarsen the
/// tessellation with the camera distance. Every atom and bond is now a
/// ray-traced impostor, exact at any distance and cheaper than the coarsest
/// mesh, so there is nothing left to coarsen. The type stays so existing code
/// that builds or stores one still compiles; the renderer only remembers it
/// (see [`super::OffscreenRenderer::set_lod_settings`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LodSettings {
    pub enabled: bool,
    pub distance_check_fps: f32,
    pub high_detail_max_distance: f32,
    pub medium_detail_max_distance: f32,
    pub high_detail_mesh_resolution: usize,
    pub medium_detail_mesh_resolution: usize,
    pub low_detail_mesh_resolution: usize,
}

impl Default for LodSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            distance_check_fps: 12.0,
            high_detail_max_distance: 4.0,
            medium_detail_max_distance: 10.0,
            high_detail_mesh_resolution: 14,
            medium_detail_mesh_resolution: 8,
            low_detail_mesh_resolution: 4,
        }
    }
}
