#![allow(clippy::cast_possible_truncation)]

use crate::eos::{self, Eos};
use crate::types::StarPhysics;

const MSUN_TO_TIME: f32 = 4.925e-6;

pub struct UserInput {
    pub target_mass_solar: f32, // gravitational mass, M_sun
    pub spin_hz: f32,
}

pub fn solve_eos(input: &UserInput) -> StarPhysics {
    let sly = Eos::sly();
    let star = eos::solve_star(&sly, f64::from(input.target_mass_solar));

    let m_grav = (star.mass_g / eos::MSUN_G) as f32;
    let m_km = m_grav * 1.4766;
    let r_base_km = (star.radius_cm / 1.0e5) as f32;

    // Dimensionless Radius (R/M)
    let r_base_geo = r_base_km / m_km;

    // Dimensionless Spin (M * Omega)
    let omega_geo = 2.0 * std::f32::consts::PI * input.spin_hz * MSUN_TO_TIME * m_grav;

    // Dimensionless Moment of Inertia (I / M^3), from the actual Hartle
    // slow-rotation frame-dragging ODE -- not a fit.
    let i_bar = star.i_bar as f32;

    // Dimensionless Angular Momentum (J / M^2 = a/M)
    let j_dimless = i_bar * omega_geo;
    let a_spin = j_dimless;

    // Dimensionless Quadrupole (Q / M^3), from the real Yagi-Yunes I-Q
    // universal relation inverted against i_bar (see eos.rs).
    let q_bar = eos::invert_iq_relation(f64::from(i_bar)) as f32;
    let q_dimless = -q_bar * a_spin.powi(2);

    // Dimensionless Oblateness
    let oblateness = 0.5 * r_base_geo.powi(3) * omega_geo.powi(2);
    let r_eq_geo = r_base_geo * (1.0 + oblateness);

    StarPhysics {
        m: 1.0,
        j: j_dimless,
        q: q_dimless,
        r_eq: r_eq_geo,
        omega: omega_geo,
        _padding: [0.0; 3],
    }
}
