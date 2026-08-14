use crate::types::CameraData;
use glam::{
    Vec3,
    camera::rh::{proj::directx::perspective, view::look_at_mat4},
};

pub struct Viewport {
    pub width: u32,
    pub height: u32,
}

pub fn update_camera(
    viewport: &Viewport,
    time: f32,      // Simulation time
    distance: f32,  // Distance from the star
    star_mass: f32, // To calculate R_bound
) -> CameraData {
    #[allow(clippy::cast_precision_loss)]
    let aspect_ratio = viewport.width as f32 / viewport.height as f32;

    // Orbit the camera slowly over time
    let orbit_speed = 0.1;
    let cam_x = distance * (time * orbit_speed).cos();
    let cam_y = distance * (time * orbit_speed).sin();
    let cam_z = distance * 0.2; // Slightly elevated to see the poles
    let camera_pos = Vec3::new(cam_x, cam_y, cam_z);
    let target = Vec3::ZERO;
    let up = Vec3::Z; // Align camera 'up' with the Kerr metric spin axis

    // View Matrix
    let view = look_at_mat4(camera_pos, target, up);

    // Projection Matrix (wgpu uses a 0.0 to 1.0 Z-clip space, unlike OpenGL's -1.0 to 1.0)
    let fov = 45.0_f32.to_radians();
    let proj = perspective(fov, aspect_ratio, 0.1, 1000.0);

    // Calculate the Inverse View-Projection for the compute shader
    let view_proj = proj * view;
    let inv_view_proj = view_proj.inverse();

    CameraData {
        inv_view_proj: inv_view_proj.to_cols_array(),
        camera_pos: camera_pos.to_array(),
        r_bound: 50.0 * star_mass, // Matches the boundary used in your shader
        res_x: viewport.width,
        res_y: viewport.height,
        _padding: [0; 2],
    }
}
