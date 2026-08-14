use glam::{Mat4, Quat, Vec3};
use winit::event::{ElementState, KeyEvent, MouseScrollDelta};
use winit::keyboard::{KeyCode, PhysicalKey};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CameraMode {
    Orbiting,
    Free,
}

pub struct CameraController {
    pub mode: CameraMode,
    pub position: Vec3,
    pub rotation: Quat,
    pub zoom: f32,

    is_forward_pressed: bool,
    is_backward_pressed: bool,
    is_left_pressed: bool,
    is_right_pressed: bool,
    is_up_pressed: bool,
    is_down_pressed: bool,

    speed: f32,
    sensitivity: f32,
}

impl Default for CameraController {
    fn default() -> Self {
        Self {
            mode: CameraMode::Orbiting,
            position: Vec3::new(0.0, 0.0, 0.0),
            rotation: Quat::IDENTITY,
            zoom: 100.0,
            is_forward_pressed: false,
            is_backward_pressed: false,
            is_left_pressed: false,
            is_right_pressed: false,
            is_up_pressed: false,
            is_down_pressed: false,
            speed: 50.0,
            sensitivity: 0.002,
        }
    }
}

impl CameraController {
    pub fn process_keyboard(&mut self, event: &KeyEvent) -> bool {
        let pressed = event.state == ElementState::Pressed;
        let PhysicalKey::Code(key_code) = event.physical_key else {
            return false;
        };

        let mut handled = true;
        match key_code {
            KeyCode::KeyW | KeyCode::ArrowUp => self.is_forward_pressed = pressed,
            KeyCode::KeyS | KeyCode::ArrowDown => self.is_backward_pressed = pressed,
            KeyCode::KeyA | KeyCode::ArrowLeft => self.is_left_pressed = pressed,
            KeyCode::KeyD | KeyCode::ArrowRight => self.is_right_pressed = pressed,
            KeyCode::Space => self.is_up_pressed = pressed,
            KeyCode::ShiftLeft => self.is_down_pressed = pressed,
            KeyCode::KeyR if pressed => {
                self.mode = CameraMode::Orbiting;
            }
            _ => handled = false,
        }

        if handled && pressed && key_code != KeyCode::KeyR {
            self.mode = CameraMode::Free;
        }

        handled
    }

    pub fn process_mouse_motion(&mut self, delta: (f64, f64)) {
        self.mode = CameraMode::Free;

        let yaw_delta = -(delta.0 as f32) * self.sensitivity;
        let pitch_delta = -(delta.1 as f32) * self.sensitivity;

        let yaw_quat = Quat::from_axis_angle(Vec3::Z, yaw_delta);
        let right = self.rotation * Vec3::X;
        let pitch_quat = Quat::from_axis_angle(right, pitch_delta);

        self.rotation = (yaw_quat * pitch_quat * self.rotation).normalize();
    }

    pub fn process_scroll(&mut self, delta: &MouseScrollDelta) {
        let scroll_y = match delta {
            MouseScrollDelta::LineDelta(_, y) => *y,
            MouseScrollDelta::PixelDelta(pos) => pos.y as f32 / 50.0,
        };

        self.zoom -= scroll_y * 10.0;
        self.zoom = self.zoom.clamp(5.0, 500.0);
    }

    pub fn update(&mut self, dt: f32, time: f32) {
        if self.mode == CameraMode::Orbiting {
            let orbit_speed = 0.1;
            let cam_x = self.zoom * (time * orbit_speed).cos();
            let cam_y = self.zoom * (time * orbit_speed).sin();
            let cam_z = self.zoom * 0.2;

            self.position = Vec3::new(cam_x, cam_y, cam_z);

            let forward = (-self.position).normalize();
            let right = forward.cross(Vec3::Z).normalize();
            let up = right.cross(forward).normalize();

            let rot_mat = Mat4::from_cols(
                right.extend(0.0),
                up.extend(0.0),
                (-forward).extend(0.0),
                Vec3::ZERO.extend(1.0),
            );
            self.rotation = Quat::from_mat4(&rot_mat).normalize();
        } else {
            let forward = self.rotation * -Vec3::Z;
            let right = self.rotation * Vec3::X;
            let up = Vec3::Z;

            let mut velocity = Vec3::ZERO;
            if self.is_forward_pressed {
                velocity += forward;
            }
            if self.is_backward_pressed {
                velocity -= forward;
            }
            if self.is_right_pressed {
                velocity += right;
            }
            if self.is_left_pressed {
                velocity -= right;
            }
            if self.is_up_pressed {
                velocity += up;
            }
            if self.is_down_pressed {
                velocity -= up;
            }

            if velocity != Vec3::ZERO {
                self.position += velocity.normalize() * self.speed * dt;
            }
        }
    }

    pub fn get_view_matrix(&self) -> Mat4 {
        let forward = self.rotation * -Vec3::Z;
        let up = self.rotation * Vec3::Y;
        glam::camera::rh::view::look_at_mat4(self.position, self.position + forward, up)
    }
}
