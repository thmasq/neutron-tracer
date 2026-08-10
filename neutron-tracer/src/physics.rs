use crate::StarPhysics;

pub struct UserInput {
    pub rest_mass_solar: f32,
    pub spin_hz: f32,
}

pub fn solve_eos(input: &UserInput) -> StarPhysics {
    // 1. Calculate Gravitational Mass (M) from Rest Mass
    // Using a generic binding energy approximation: M = M_rest - 0.084 * M_rest^2
    let m_grav = input.rest_mass_solar - 0.084 * input.rest_mass_solar.powi(2);

    // 2. Base Non-Rotating Radius (for SLy EoS, it's roughly 11.5 km for typical masses)
    // Converted to geometric units scaled by Mass (M ~ 1.47 km per Solar Mass)
    let m_km = m_grav * 1.4766;
    let r_base_km = 11.5;
    let r_base_geo = r_base_km / m_km; // R / M (Compactness)

    // 3. Spin (Omega) in geometric units
    // Omega_geo = 2 * pi * f * (G * M_sun / c^3) * M_grav
    const MSUN_TO_TIME: f32 = 4.925e-6; // Seconds
    let omega_geo = 2.0 * std::f32::consts::PI * input.spin_hz * MSUN_TO_TIME * m_grav;

    // 4. Moment of Inertia (I) using a generic Universal Relation fit
    // I_bar = I / M^3
    let compactness = m_km / r_base_km;
    let i_bar = 0.21 / compactness.powi(2); // Simplified approximation
    let i_geo = i_bar * m_grav.powi(3);

    // 5. Angular Momentum (J) = I * Omega
    let j_geo = i_geo * omega_geo;
    let a_spin = j_geo / m_grav; // Spin parameter 'a'

    // 6. Quadrupole Moment (Q) using I-Love-Q universal relations
    // Q_bar is approximately proportional to I_bar^2 or related polynomials
    let q_bar = 0.1 * i_bar.powf(2.0); // Rough fit for demonstration
    let q_geo = -q_bar * m_grav.powi(3) * (a_spin / m_grav).powi(2);

    // 7. Equatorial Bulge (R_eq) due to rotation
    // R_eq = R_pole * (1 + oblateness)
    let oblateness = (r_base_geo.powi(3) * omega_geo.powi(2)) / (2.0 * m_grav);
    let r_eq_geo = r_base_geo * (1.0 + oblateness);

    StarPhysics {
        m: m_grav,
        j: j_geo,
        q: q_geo,
        r_eq: r_eq_geo,
        omega: omega_geo,
        _padding: [0.0; 3],
    }
}
