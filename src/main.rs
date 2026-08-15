mod camera;
mod controls;
mod eos;
mod physics;
mod renderer;
mod types;

use renderer::{App, SimulationConfig};
use winit::event_loop::{ControlFlow, EventLoop};

fn main() {
    let mut args = std::env::args().skip(1);
    let mut target_nits = 0.0;

    while let Some(arg) = args.next() {
        if arg == "--hdr" {
            if let Some(nits_str) = args.next() {
                target_nits = nits_str.parse().unwrap_or(1000.0);
            } else {
                target_nits = 1000.0;
            }
        }
    }

    let config = SimulationConfig {
        target_mass_solar: 1.9,
        spin_hz: 0.735,
        omega_prec: 0.1,
        mag_inclination: 0.785,
        prec_angle: 0.15,

        t_base: 3000.0,
        t_pole: 6000.0,
        hotspot_size_mult: 10.0,

        max_steps: 2500,
        r_escape_mult: 150.0,

        volumetric_emission_mult: 800.0,
        surface_emission_mult: 2.0,
        sky_emission_mult: 2.0,
        absorption_coeff: 0.1,

        pulsar_density_mult: 5.0,
        accretion_density_mult: 2.0,
        pulsar_gamma: 8.0,
        accretion_gamma_max: 5.0,

        has_pulsar: 1.0,
        has_accretion: 0.0,
        exposure: 100.0,
        target_nits,
    };

    let event_loop = EventLoop::new().unwrap();
    event_loop.set_control_flow(ControlFlow::Poll);

    let mut app = App::new(config);
    event_loop.run_app(&mut app).unwrap();
}
