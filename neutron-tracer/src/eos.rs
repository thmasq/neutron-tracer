//! This is a one-time CPU shooting solve (bisection on central density x
//! RK4 integration to the surface)
use rayon::prelude::*;
use std::f64::consts::PI;

const G: f64 = 6.674_30e-8; // cm^3 g^-1 s^-2
const C2: f64 = 8.987_551_787e20; // (cm/s)^2
pub const MSUN_G: f64 = 1.988_47e33; // g
const GEO: f64 = G / C2; // cm/g, geometrized length-per-gram

/// One piece of a piecewise polytrope: (P/c^2) = k * rho^gamma for
/// rho in (rho_prev, rho_max]. `a` is the first-law-of-thermodynamics
/// integration constant that keeps energy density continuous across
/// segment boundaries.
#[derive(Clone, Copy)]
struct Segment {
    gamma: f64,
    k: f64, // K_i/c^2, cgs units g^(1-gamma) cm^(3(gamma-1))
    a: f64,
    rho_max: f64, // g/cm^3; f64::INFINITY for the outermost (highest-density) piece
}

fn eps_over_c2(s: &Segment, rho: f64) -> f64 {
    (1.0 + s.a) * rho + s.k / (s.gamma - 1.0) * rho.powf(s.gamma)
}

pub struct Eos {
    segments: Vec<Segment>,
}

impl Eos {
    /// Builds the SLy EOS: the fixed 4-piece low-density fit to the SLy4
    /// crust (Read et al. Table II/III) plus the 3-piece high-density core
    /// fit `(log10 p1, Gamma1, Gamma2, Gamma3) = (34.384, 3.005, 2.988, 2.851)`,
    /// with the two core dividing densities fixed at 10^14.7 and 10^15.0 g/cm^3.
    pub fn sly() -> Self {
        let mut segs: Vec<Segment> = vec![
            Segment {
                gamma: 1.584_25,
                k: 6.801_10e-9,
                a: 0.0,
                rho_max: 2.440_34e7,
            },
            Segment {
                gamma: 1.287_33,
                k: 1.061_86e-6,
                a: 0.0,
                rho_max: 3.783_58e11,
            },
            Segment {
                gamma: 0.622_23,
                k: 5.326_97e1,
                a: 0.0,
                rho_max: 2.627_80e12,
            },
        ];
        for i in 1..segs.len() {
            let prev = segs[i - 1];
            let rho_b = prev.rho_max;
            let eps_prev = eps_over_c2(&prev, rho_b);
            segs[i].a = eps_prev / rho_b
                - 1.0
                - segs[i].k / (segs[i].gamma - 1.0) * rho_b.powf(segs[i].gamma - 1.0);
        }

        // SLy crust polytrope, extended up to where
        // it intersects the core Gamma1 polytrope.
        const GAMMA_SLY: f64 = 1.356_923_95;
        const K_SLY: f64 = 3.998_736_92e-8;
        let prev = *segs.last().unwrap();
        let rho_b = prev.rho_max;
        let eps_prev = eps_over_c2(&prev, rho_b);
        let a_sly =
            eps_prev / rho_b - 1.0 - K_SLY / (GAMMA_SLY - 1.0) * rho_b.powf(GAMMA_SLY - 1.0);

        // Core fit for SLy: (log10 p1, Gamma1, Gamma2, Gamma3).
        const LOG10_P1: f64 = 34.384;
        const GAMMA1: f64 = 3.005;
        const GAMMA2: f64 = 2.988;
        const GAMMA3: f64 = 2.851;
        const RHO1: f64 = 5.011_872_34e14; // 10^14.7 g/cm^3
        const RHO2: f64 = 1.0e15; // g/cm^3

        let p1_over_c2 = 10f64.powf(LOG10_P1) / C2;
        let k1 = p1_over_c2 / RHO1.powf(GAMMA1);
        let k2 = k1 * RHO1.powf(GAMMA1 - GAMMA2); // pressure continuity at RHO1
        let k3 = k2 * RHO2.powf(GAMMA2 - GAMMA3); // pressure continuity at RHO2

        // Crust/core matching density: where the fixed SLy crust polytrope
        // and the core Gamma1 polytrope cross.
        let rho0 = (K_SLY / k1).powf(1.0 / (GAMMA1 - GAMMA_SLY));

        segs.push(Segment {
            gamma: GAMMA_SLY,
            k: K_SLY,
            a: a_sly,
            rho_max: rho0,
        });

        let mut core = vec![
            Segment {
                gamma: GAMMA1,
                k: k1,
                a: 0.0,
                rho_max: RHO1,
            },
            Segment {
                gamma: GAMMA2,
                k: k2,
                a: 0.0,
                rho_max: RHO2,
            },
            Segment {
                gamma: GAMMA3,
                k: k3,
                a: 0.0,
                rho_max: f64::INFINITY,
            },
        ];
        for i in 0..core.len() {
            let prev = if i == 0 {
                *segs.last().unwrap()
            } else {
                core[i - 1]
            };
            let rho_b = prev.rho_max;
            let eps_prev = eps_over_c2(&prev, rho_b);
            core[i].a = eps_prev / rho_b
                - 1.0
                - core[i].k / (core[i].gamma - 1.0) * rho_b.powf(core[i].gamma - 1.0);
        }
        segs.extend(core);

        Eos { segments: segs }
    }

    fn segment_for(&self, rho: f64) -> &Segment {
        self.segments
            .iter()
            .find(|s| rho <= s.rho_max)
            .unwrap_or_else(|| self.segments.last().unwrap())
    }

    fn pbar(&self, rho: f64) -> f64 {
        let s = self.segment_for(rho);
        s.k * rho.powf(s.gamma)
    }

    fn epsbar(&self, rho: f64) -> f64 {
        eps_over_c2(self.segment_for(rho), rho)
    }

    /// Inverts P/c^2 -> rho using the segment that bracketed the previous
    /// step's density (`hint`) -- avoids re-deriving which piece we're on
    /// at every RK4 substep. Clamped to zero so a slight RK overshoot at
    /// the surface can never produce a NaN via powf on a negative base.
    fn rho_of_pbar(&self, pbar: f64, hint: f64) -> f64 {
        let s = self.segment_for(hint);
        (pbar.max(0.0) / s.k).powf(1.0 / s.gamma)
    }
}

struct State {
    m: f64,
    pbar: f64,
    omega_bar: f64,
    beta: f64, // d(omega_bar)/dr
}

struct Deriv {
    dm: f64,
    dpbar: f64,
    domega_bar: f64,
    dbeta: f64,
}

/// Low-rotation frame-dragging derivatives at radius `r` (cm). The frame-dragging equation is
/// d/dr(r^4 j domega_bar/dr) = -4 r^3 (dj/dr) omega_bar,
/// expanded into two first-order ODEs using j'/j (computed analytically
/// from the TOV metric functions, so no separate finite-difference of j is needed).
fn derivatives(eos: &Eos, r: f64, s: &State, rho_hint: f64) -> (Deriv, f64) {
    let rho = eos.rho_of_pbar(s.pbar, rho_hint);
    let epsbar = eos.epsbar(rho);

    let one_minus_2m_r = 1.0 - 2.0 * G * s.m / (r * C2);
    let dm = 4.0 * PI * r * r * epsbar;
    let dpbar = -(G / C2) * (epsbar + s.pbar) * (s.m + 4.0 * PI * r.powi(3) * s.pbar)
        / (r * r * one_minus_2m_r);
    let dphi = (G / C2) * (s.m + 4.0 * PI * r.powi(3) * s.pbar) / (r * r * one_minus_2m_r);
    let dlambda = (G / C2) * (4.0 * PI * r.powi(3) * epsbar - s.m) / (r * r * one_minus_2m_r);
    let dj_over_j = -(dphi + dlambda); // j = e^{-(Phi+lambda)}

    let domega_bar = s.beta;
    let dbeta = -(4.0 / r + 4.0 * dj_over_j) * s.beta - (4.0 * dj_over_j / r) * s.omega_bar;

    (
        Deriv {
            dm,
            dpbar,
            domega_bar,
            dbeta,
        },
        rho,
    )
}

fn advance(s: &State, d: &Deriv, dr: f64, frac: f64) -> State {
    State {
        m: s.m + frac * dr * d.dm,
        pbar: s.pbar + frac * dr * d.dpbar,
        omega_bar: s.omega_bar + frac * dr * d.domega_bar,
        beta: s.beta + frac * dr * d.dbeta,
    }
}

fn rk4_step(eos: &Eos, r: f64, s: &State, dr: f64, rho_hint: f64) -> (State, f64) {
    let (d1, rho1) = derivatives(eos, r, s, rho_hint);
    let s2 = advance(s, &d1, dr, 0.5);
    let (d2, rho2) = derivatives(eos, r + 0.5 * dr, &s2, rho1);
    let s3 = advance(s, &d2, dr, 0.5);
    let (d3, rho3) = derivatives(eos, r + 0.5 * dr, &s3, rho2);
    let s4 = advance(s, &d3, dr, 1.0);
    let (d4, rho4) = derivatives(eos, r + dr, &s4, rho3);

    let new = State {
        m: s.m + dr / 6.0 * (d1.dm + 2.0 * d2.dm + 2.0 * d3.dm + d4.dm),
        pbar: s.pbar + dr / 6.0 * (d1.dpbar + 2.0 * d2.dpbar + 2.0 * d3.dpbar + d4.dpbar),
        omega_bar: s.omega_bar
            + dr / 6.0
                * (d1.domega_bar + 2.0 * d2.domega_bar + 2.0 * d3.domega_bar + d4.domega_bar),
        beta: s.beta + dr / 6.0 * (d1.dbeta + 2.0 * d2.dbeta + 2.0 * d3.dbeta + d4.dbeta),
    };
    (new, rho4)
}

#[derive(Clone)]
pub struct StarSolution {
    pub mass_g: f64,
    pub radius_cm: f64,
    pub i_bar: f64, // I / M^3, dimensionless (G=c=1 units)
}

fn integrate_star(eos: &Eos, rho_c: f64) -> StarSolution {
    let dr = 10.0_f64; // cm; one-time solve, not per-frame
    let mut r = 1.0e-2_f64; // start just off the origin

    let epsbar_c = eos.epsbar(rho_c);
    let mut s = State {
        m: 4.0 / 3.0 * PI * r.powi(3) * epsbar_c,
        pbar: eos.pbar(rho_c),
        omega_bar: 1.0, // arbitrary normalization; cancels in I = J/Omega
        beta: 0.0,      // regularity at the center
    };
    let mut rho_hint = rho_c;
    let pbar_surface = eos.pbar(rho_c) * 1.0e-10;

    loop {
        let (next, next_rho) = rk4_step(eos, r, &s, dr, rho_hint);

        if next.pbar <= pbar_surface {
            let frac = (s.pbar / (s.pbar - next.pbar).max(1e-300)).clamp(0.0, 1.0);
            let radius_cm = r + dr * frac;
            let mass_g = s.m + (next.m - s.m) * frac;
            let omega_bar = s.omega_bar + (next.omega_bar - s.omega_bar) * frac;
            let beta = s.beta + (next.beta - s.beta) * frac;

            // Match omega_bar(r) to the exterior Lense-Thirring field
            // omega(r) = 2GJ/(c^2 r^3) at the surface to extract J, then Omega.
            let j = beta * C2 * radius_cm.powi(4) / (6.0 * G);
            let omega = omega_bar + 2.0 * G * j / (C2 * radius_cm.powi(3));
            let i_cgs = j / omega; // g cm^2
            let i_bar = i_cgs / (mass_g.powi(3) * GEO * GEO);

            return StarSolution {
                mass_g,
                radius_cm,
                i_bar,
            };
        }
        r += dr;
        s = next;
        rho_hint = next_rho;
    }
}

/// Shoots on central density until the gravitational mass matches
/// `target_mass_solar`. Assumes the target lies on the stable
/// (mass-increasing-with-density) branch, true for SLy up to close to its
/// ~2 M_sun maximum -- comfortably covers typical pulsar masses.
pub fn solve_star(eos: &Eos, target_mass_solar: f64) -> StarSolution {
    let mut lo = 3.0e14_f64;
    let mut hi = 3.0e15_f64;
    let target_g = target_mass_solar * MSUN_G;

    let mut best = integrate_star(eos, hi);
    const NUM_POINTS: usize = 16;

    for _ in 0..11 {
        let step = (hi - lo) / (NUM_POINTS as f64);

        // Probe interior points between lo and hi
        let rhos: Vec<f64> = (1..NUM_POINTS).map(|i| lo + step * (i as f64)).collect();

        let solutions: Vec<StarSolution> = rhos
            .par_iter()
            .map(|&rho| integrate_star(eos, rho))
            .collect();

        let mut found_bracket = false;

        // Find the bracket containing our target mass
        for (i, sol) in solutions.iter().enumerate() {
            if sol.mass_g >= target_g {
                hi = rhos[i];
                if i > 0 {
                    lo = rhos[i - 1];
                }
                best = sol.clone();
                found_bracket = true;
                break;
            }
        }

        // If the target is heavier than all tested points,
        // it must be between the last point and `hi`.
        if !found_bracket {
            lo = *rhos.last().unwrap();
            best = solutions.last().unwrap().clone();
        }
    }
    best
}

/// Inverts the I-Q universal relation ln(I_bar) = a + b ln(Q_bar) + c ln(Q_bar)^2 + d ln(Q_bar)^3 + e ln(Q_bar)^4
/// for Q_bar given an I_bar. Coefficients are fit against numerical NS/QS models across six realistic EOSs.
pub fn invert_iq_relation(i_bar: f64) -> f64 {
    const A: f64 = 1.35;
    const B: f64 = 0.697;
    const C: f64 = -0.143;
    const D: f64 = 9.94e-2;
    const E: f64 = -1.24e-2;

    let ln_i = i_bar.ln();
    let f = |x: f64| A + B * x + C * x * x + D * x * x * x + E * x * x * x * x - ln_i;
    let fp = |x: f64| B + 2.0 * C * x + 3.0 * D * x * x + 4.0 * E * x * x * x;

    let mut x = (ln_i - A) / B;
    for _ in 0..30 {
        let step = f(x) / fp(x);
        x -= step;
        if step.abs() < 1e-12 {
            break;
        }
    }
    x.exp()
}
