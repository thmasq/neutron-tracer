import re

import sympy as sp
from sympy.printing.glsl import glsl_code


def _find_matching_paren(s, open_idx):
    depth = 0
    for i in range(open_idx, len(s)):
        if s[i] == "(":
            depth += 1
        elif s[i] == ")":
            depth -= 1
            if depth == 0:
                return i
    raise ValueError("Unbalanced parentheses")


def expand_pow_calls(code):
    pow_re = re.compile(r"pow\(")
    changed = True
    while changed:
        changed = False
        out = []
        i = 0
        n = len(code)
        while i < n:
            m = pow_re.match(code, i)
            if m:
                open_idx = m.end() - 1
                close_idx = _find_matching_paren(code, open_idx)
                inner = code[open_idx + 1 : close_idx]
                depth = 0
                split_at = None
                for j, ch in enumerate(inner):
                    if ch == "(":
                        depth += 1
                    elif ch == ")":
                        depth -= 1
                    elif ch == "," and depth == 0:
                        split_at = j
                        break
                if split_at is not None:
                    base = inner[:split_at].strip()
                    exp_str = inner[split_at + 1 :].strip()
                    try:
                        exp_val = float(exp_str)
                    except ValueError:
                        exp_val = None
                    if exp_val is not None and exp_val == int(exp_val):
                        n_exp = int(exp_val)
                        if n_exp == 0:
                            repl = "1.0"
                        elif n_exp > 0:
                            repl = "(" + "*".join(["(" + base + ")"] * n_exp) + ")"
                        else:
                            repl = (
                                "(1.0/(" + "*".join(["(" + base + ")"] * -n_exp) + "))"
                            )
                        out.append(repl)
                        i = close_idx + 1
                        changed = True
                        continue
            out.append(code[i])
            i += 1
        code = "".join(out)
    return code


def expand_integer_powers(expr):
    subs = {}
    for p in expr.atoms(sp.Pow):
        base, exp = p.as_base_exp()
        if exp.is_Integer and exp != 0:
            n = int(exp)
            mul = sp.Mul(*([base] * abs(n)), evaluate=False)
            subs[p] = mul if n > 0 else sp.Pow(mul, -1, evaluate=False)
    return expr.xreplace(subs)


def format_glsl(expr):
    code = glsl_code(expr.evalf())
    return expand_pow_calls(code)


def main():
    print("Generating Cartesian-Spherical Geodesic Kernel...")

    r, n_z = sp.symbols("r n_z", real=True)
    p_t, p_r, L_sq, L_z = sp.symbols("p_t p_r L_sq L_z", real=True)
    M, J, Q = sp.symbols("M J Q", real=True)

    # ---------------------------------------------------------
    # The Quasi-Kerr Metric (Exact Kerr + Quadrupole Deviation)
    # ---------------------------------------------------------
    a = J / M
    Sigma = r**2 + a**2 * n_z**2
    Delta = r**2 - 2 * M * r + a**2

    # 1. Exact Kerr Inverse Metric components
    g_tt_K = -((r**2 + a**2) ** 2 - a**2 * Delta * (1 - n_z**2)) / (Delta * Sigma)
    g_rr_K = Delta / Sigma
    g_tphi_K = -(2 * a * M * r) / (Delta * Sigma)

    # 2. Quadrupole deviation (Neutron star Q minus Kerr Q)
    Q_K = J**2 / M
    dQ = Q - Q_K
    P2 = sp.Rational(1, 2) * (3 * n_z**2 - 1)
    f = 1 - 2 * M / r

    # 3. Final Inverse Metric components
    g_tt = g_tt_K - (1 / f) * (2 * dQ * P2 / r**3)
    g_rr = g_rr_K - f * (2 * dQ * P2 / r**3)

    # 4. Global Hamiltonian H(r, p_r, n_z, L^2, L_z, p_t)
    H = (
        sp.Rational(1, 2) * g_tt * p_t**2
        + g_tphi_K * p_t * L_z
        + sp.Rational(1, 2) * g_rr * p_r**2
        + sp.Rational(1, 2) * L_sq / Sigma
        - sp.Rational(1, 2) * a**2 / (Delta * Sigma) * L_z**2
    )

    print("Calculating symbolic Hamiltonian derivatives...")
    dp_r = -sp.diff(H, r)
    dx_t = sp.diff(H, p_t)
    F_z = sp.diff(H, n_z)
    Omega = 2 * sp.diff(H, L_sq)
    omega_z = sp.diff(H, L_z)

    expr_list = [g_rr, dp_r, dx_t, F_z, Omega, omega_z]

    print("Normalizing expressions for subexpression matching...")
    all_expressions = [sp.powsimp(sp.together(expr), force=True) for expr in expr_list]
    all_expressions = [expand_integer_powers(expr) for expr in all_expressions]

    print("Performing Common Subexpression Elimination (CSE)...")
    replacements, reduced_exprs = sp.cse(all_expressions, optimizations="basic")

    glsl_source = """#version 450
const float EPS = 1e-5;
const float PI = 3.14159265359;

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 0) uniform StarPhysics {
    float M;
    float J;
    float Q;
    float R_eq;
    float Omega;
} star;

struct RayState {
    vec4 x; // [t, r, n_x, n_y]
    vec4 p; // [p_t, p_r, n_z, L_x]
    vec4 radiance_transmittance; // xyz = radiance, w = transmittance
    float active_flag;
    float doppler;
    vec2 extra; // [L_y, L_z]
};

layout(std430, set = 0, binding = 1) buffer RayBuffer {
    RayState rays[];
};

layout(set = 0, binding = 2) uniform ShadingData {
    float Omega_spin;
    float Omega_prec;
    float simTime;
    float magInclination;
    float precAngle;
    float T_base;
    float T_pole;
    float has_pulsar;
    float has_accretion;
    uint resX;
    uint resY;
    uint _padding;
} shade;

layout(set = 0, binding = 3) uniform texture2D sun_tex;
layout(set = 0, binding = 4) uniform texture2D skybox_tex;
layout(set = 0, binding = 5) uniform sampler tex_sampler;

// --- Unified Physics Evaluator ---
void EvaluatePhysics(float r, float n_z, float p_t, float p_r, float L_sq, float L_z,
                     out float g_rr_out, out float dp_r_out, out float dx_t_out,
                     out float F_z_out, out float Omega_out, out float omega_z_out) {
    float M = star.M;
    float J = star.J;
    float Q = star.Q;

    // CSE Temporary Variables
"""
    for var, expr in replacements:
        glsl_source += "    float " + str(var) + " = " + format_glsl(expr) + ";\n"

    glsl_source += (
        """
    // Resolved Hamiltonian Derivatives
    g_rr_out = """
        + format_glsl(reduced_exprs[0])
        + """;
    dp_r_out = """
        + format_glsl(reduced_exprs[1])
        + """;
    dx_t_out = """
        + format_glsl(reduced_exprs[2])
        + """;
    F_z_out  = """
        + format_glsl(reduced_exprs[3])
        + """;
    Omega_out = """
        + format_glsl(reduced_exprs[4])
        + """;
    omega_z_out = """
        + format_glsl(reduced_exprs[5])
        + """;
}

void main() {
    uint index = gl_GlobalInvocationID.y * gl_NumWorkGroups.x * gl_WorkGroupSize.x + gl_GlobalInvocationID.x;

    RayState ray = rays[index];
    if (ray.active_flag < 0.5) return;

    const int MAX_STEPS = 2500;
    const float R_ESCAPE = 50.0 * star.M;
    const vec3 z_hat = vec3(0.0, 0.0, 1.0);

    for (int step = 0; step < MAX_STEPS; step++) {
        // Load packed 3D state
        float t = ray.x.x;
        float r = ray.x.y;
        vec3 n = vec3(ray.x.z, ray.x.w, ray.p.z);

        float pt = ray.p.x;
        float pr = ray.p.y;
        vec3 L = vec3(ray.p.w, ray.extra.x, ray.extra.y);

        float L_sq = dot(L, L);
        float L_z = L.z;

        float g_rr_val, dp_r_val, dx_t_val, F_z_val, Omega_val, omega_z_val;

        // Evaluate Physics at current position
        EvaluatePhysics(r, n.z, pt, pr, L_sq, L_z, g_rr_val, dp_r_val, dx_t_val, F_z_val, Omega_val, omega_z_val);

        // Linear Step Sizing to seamlessly bridge near and far-field
        float dlambda = 0.02 * r;

        // Symplectic Euler Step A: Update Momenta
        pr += dp_r_val * dlambda;

        vec3 dL = F_z_val * cross(n, z_hat) + omega_z_val * cross(z_hat, L);
        L += dL * dlambda;

        // Prevent accumulated numerical drift before position update
        L -= dot(L, n) * n;

        // Symplectic Euler Step B: Update Positions
        t += dx_t_val * dlambda;
        r += g_rr_val * pr * dlambda;

        vec3 dn = Omega_val * cross(L, n) + omega_z_val * cross(z_hat, n);
        n += dn * dlambda;

        // Re-normalize and snap back to the sphere/tangent manifold
        n = normalize(n);
        L -= dot(L, n) * n;

        // --- Volumetric Jet Integration ---
        float t_spin = shade.Omega_spin * shade.simTime;
        float t_prec = shade.Omega_prec * shade.simTime;

        vec3 M_axis = vec3(
            sin(shade.magInclination) * cos(t_spin),
            sin(shade.magInclination) * sin(t_spin),
            cos(shade.magInclination)
        );
        float cos_chi = cos(shade.precAngle);
        float sin_chi = sin(shade.precAngle);
        vec3 M_tilted = vec3(
            M_axis.x * cos_chi + M_axis.z * sin_chi,
            M_axis.y,
            -M_axis.x * sin_chi + M_axis.z * cos_chi
        );

        float cos_p = cos(t_prec);
        float sin_p = sin(t_prec);
        vec3 mag_pole = normalize(vec3(
            M_tilted.x * cos_p - M_tilted.y * sin_p,
            M_tilted.x * sin_p + M_tilted.y * cos_p,
            M_tilted.z
        ));

        float alignment = dot(n, mag_pole);
        float abs_alignment = abs(alignment);

        float pulsar_density = 0.0;
        if (shade.has_pulsar > 0.5) {
            float beam_width = 0.03;
            pulsar_density = exp(-2.0 * (1.0 - abs_alignment) / (beam_width * beam_width)) * pow(star.R_eq / r, 4.0);
        }

        float accretion_density = 0.0;
        if (shade.has_accretion > 0.5) {
            float jet_width = 0.15;
            accretion_density = exp(-2.0 * (1.0 - abs_alignment) / (jet_width * jet_width)) * pow(star.R_eq / r, 2.5);
        }

        float total_density = pulsar_density * 5.0 + accretion_density * 2.0;

        if (total_density > 1e-4) {
            float Gamma = mix(2.0, 8.0, pulsar_density / (total_density + 1e-5));

            float v_r = sqrt(1.0 - 1.0/(Gamma*Gamma));

            float u_t = Gamma;
            float u_r = Gamma * v_r;
            float u_phi = Gamma * star.Omega;

            float p_dot_u = pt * u_t - pr * u_r - L.z * u_phi;
            float g_factor = abs(pt / (p_dot_u + 1e-6));
            float beaming = pow(g_factor, 3.0);

            float log_g = clamp(log(g_factor), -1.5, 1.5);
            vec3 red_shift = vec3(1.0, 0.05, 0.0);
            vec3 blue_shift = vec3(0.5, 0.5, 1.0);

            vec3 base_pulsar = vec3(0.1, 0.4, 1.0);
            vec3 pulsar_color = log_g < 0.0 ? mix(base_pulsar, red_shift, -log_g/1.5) : mix(base_pulsar, blue_shift, log_g/1.5);

            vec3 base_acc = vec3(1.0, 0.3, 0.05);
            vec3 accretion_color = log_g < 0.0 ? mix(base_acc, red_shift, -log_g/1.5) : mix(base_acc, blue_shift, log_g/1.5);

            vec3 emission = (pulsar_color * pulsar_density + accretion_color * accretion_density) * beaming * 80.0;
            float absorption = total_density * 0.1;

            ray.radiance_transmittance.rgb += ray.radiance_transmittance.a * emission * dlambda;
            ray.radiance_transmittance.a *= exp(-absorption * dlambda);
        }

        // --- Escape Condition (Far-Field Analytical Jet & Skybox) ---
        if (r > R_ESCAPE) {
            vec3 v_ray = normalize(pr * n - cross(n, L) / r);

            float sky_phi = atan(v_ray.y, v_ray.x);
            float sky_theta = acos(v_ray.z);
            vec2 sky_uv = vec2(sky_phi / (2.0 * PI) + 0.5, sky_theta / PI);

            vec3 background_color = texture(sampler2D(skybox_tex, tex_sampler), sky_uv).rgb;

            float sky_alignment = dot(v_ray, mag_pole);
            float abs_sky_alignment = abs(sky_alignment);

            float pulsar_sky = (shade.has_pulsar > 0.5) ? exp(-2.0 * (1.0 - abs_sky_alignment) / (0.03 * 0.03)) : 0.0;
            float acc_sky = (shade.has_accretion > 0.5) ? exp(-2.0 * (1.0 - abs_sky_alignment) / (0.15 * 0.15)) : 0.0;

            vec3 emission_sky = vec3(0.0);
            if (pulsar_sky > 1e-4 || acc_sky > 1e-4) {
                float Gamma = 4.0;
                float v_jet = sqrt(1.0 - 1.0/(Gamma*Gamma));

                float p_dot_u_sky = -Gamma - (Gamma * v_jet);
                float g_factor_sky = abs(-1.0 / (p_dot_u_sky + 1e-6));

                float log_g = clamp(log(g_factor_sky), -1.5, 1.5);
                vec3 red = vec3(1.0, 0.05, 0.0);
                vec3 blue = vec3(0.5, 0.5, 1.0);

                vec3 p_color = log_g < 0.0 ? mix(vec3(0.1, 0.4, 1.0), red, -log_g/1.5) : mix(vec3(0.1, 0.4, 1.0), blue, log_g/1.5);
                vec3 a_color = log_g < 0.0 ? mix(vec3(1.0, 0.3, 0.05), red, -log_g/1.5) : mix(vec3(1.0, 0.3, 0.05), blue, log_g/1.5);

                emission_sky = (p_color * pulsar_sky + a_color * acc_sky) * pow(g_factor_sky, 3.0) * 2.0;
            }

            ray.radiance_transmittance.rgb += ray.radiance_transmittance.a * (background_color + emission_sky);

            ray.active_flag = 0.0;
            ray.doppler = 0.0;
            break;
        }

        // --- Surface Collision & Analytical Doppler ---
        float oblateness = (star.R_eq * star.Omega * star.Omega) / (2.0 * star.M);
        float cth_hit = n.z;
        float R_surf = star.R_eq * (1.0 - oblateness * cth_hit * cth_hit);

        if (r <= R_surf) {
            ray.active_flag = 0.0;

            float r_hit = r;
            float sth2 = 1.0 - cth_hit * cth_hit;

            float a = star.J / star.M;
            float Sigma_cov = r_hit * r_hit + a * a * cth_hit * cth_hit;

		float g_tt_cov = -(1.0 - 2.0 * star.M * r_hit / Sigma_cov);
            float g_tphi_cov = -2.0 * star.M * r_hit * a * sth2 / Sigma_cov;
            float g_phiphi_cov = (r_hit * r_hit + a * a + 2.0 * star.M * r_hit * a * a * sth2 / Sigma_cov) * sth2;

            float Q_K = star.J * star.J / star.M;
            float dQ = star.Q - Q_K;
            float P2_cov = 0.5 * (3.0 * cth_hit * cth_hit - 1.0);
            float f_cov = 1.0 - 2.0 * star.M / r_hit;

            g_tt_cov += f_cov * (2.0 * dQ * P2_cov / (r_hit * r_hit * r_hit));

            float u_t_surf = 1.0 / sqrt(-(g_tt_cov + 2.0 * star.Omega * g_tphi_cov + star.Omega * star.Omega * g_phiphi_cov));

            ray.doppler = pt / (u_t_surf * (pt - star.Omega * L.z));

            float surf_phi = atan(n.y, n.x) - shade.Omega_spin * shade.simTime;
            float surf_theta = acos(n.z);
            vec2 surf_uv = vec2(surf_phi / (2.0 * PI) + 0.5, surf_theta / PI);

            vec3 sun_grayscale = texture(sampler2D(sun_tex, tex_sampler), surf_uv).rgb;

            vec3 surface_color = mix(vec3(0.8, 0.1, 0.0), vec3(1.0, 0.9, 0.5), sun_grayscale.r);

            float g_surf = ray.doppler;
            vec3 emission = surface_color * pow(g_surf, 4.0) * 10.0;

            ray.radiance_transmittance.rgb += ray.radiance_transmittance.a * emission;

            break;
        }

        ray.x.x = t;
        ray.x.y = r;
        ray.x.z = n.x;
        ray.x.w = n.y;

        ray.p.x = pt;
        ray.p.y = pr;
        ray.p.z = n.z;
        ray.p.w = L.x;

        ray.extra.x = L.y;
        ray.extra.y = L.z;
    }

    rays[index] = ray;
}
"""
    )

    with open("neutron-tracer/shaders/compute_kernel.comp", "w") as f:
        f.write(glsl_source)

    print("Success! Generated 'compute_kernel.comp'.")


if __name__ == "__main__":
    main()
