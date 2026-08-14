mod camera;
mod eos;
mod physics;
mod renderer;
mod types;

use renderer::{App, SimulationConfig};
use winit::event_loop::{ControlFlow, EventLoop};

fn main() {
    let config = SimulationConfig {
        target_mass_solar: 1.4,
        spin_hz: 0.735,
        omega_prec: 0.1,
        mag_inclination: 0.785,
        prec_angle: 0.15,
        t_base: 5.0e6,
        t_pole: 1.28e7,
        has_pulsar: 1.0,
        has_accretion: 0.0,
        exposure: 100.0,
        tonemap_mode: 2,
    };

    let event_loop = EventLoop::new().unwrap();
    event_loop.set_control_flow(ControlFlow::Poll);

    let mut app = App::new(config);
    event_loop.run_app(&mut app).unwrap();
}
