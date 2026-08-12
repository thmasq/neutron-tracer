use crate::StarPhysics;

pub struct UserInput {
    pub rest_mass_solar: f32,
    pub spin_hz: f32,
}

pub fn solve_eos(input: &UserInput) -> StarPhysics {
    let m_grav = input.rest_mass_solar - 0.084 * input.rest_mass_solar.powi(2);
    let m_km = m_grav * 1.4766;
    let r_base_km = 11.5;

    // Dimensionless Radius (R/M)
    let r_base_geo = r_base_km / m_km;

    // Dimensionless Spin (M * Omega)
    const MSUN_TO_TIME: f32 = 4.925e-6;
    let omega_geo = 2.0 * std::f32::consts::PI * input.spin_hz * MSUN_TO_TIME * m_grav;

    // Dimensionless Moment of Inertia (I / M^3)
    let compactness = m_km / r_base_km;
    let i_bar = 0.21 / compactness.powi(2);

    // Dimensionless Angular Momentum (J / M^2 = a/M)
    let j_dimless = i_bar * omega_geo;
    let a_spin = j_dimless; // In M=1 units, a is just J

    // Dimensionless Quadrupole (Q / M^3)
    let q_bar = 0.1 * i_bar.powf(2.0);
    let q_dimless = -q_bar * a_spin.powi(2);

    // Dimensionless Oblateness
    // Formula: 0.5 * (R/M)^3 * (M*Omega)^2  <-- M cancels completely!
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
