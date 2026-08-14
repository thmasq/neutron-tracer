use crate::controls::CameraController;
use crate::types::CameraData;
use glam::camera::rh::proj::directx::perspective;

pub struct Viewport {
    pub width: u32,
    pub height: u32,
}

pub fn update_camera(
    viewport: &Viewport,
    controller: &CameraController,
    star_mass: f32,
) -> CameraData {
    #[allow(clippy::cast_precision_loss)]
    let aspect_ratio = viewport.width as f32 / viewport.height as f32;

    let fov = 45.0_f32.to_radians();
    let proj = perspective(fov, aspect_ratio, 0.1, 1000.0);

    let view = controller.get_view_matrix();
    let view_proj = proj * view;
    let inv_view_proj = view_proj.inverse();

    CameraData {
        inv_view_proj: inv_view_proj.to_cols_array(),
        camera_pos: controller.position.to_array(),
        r_bound: 50.0 * star_mass,
        res_x: viewport.width,
        res_y: viewport.height,
        _padding: [0; 2],
    }
}
