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
                            repl = "(" + "*".join([f"({base})"] * n_exp) + ")"
                        else:
                            repl = "(1.0/(" + "*".join([f"({base})"] * -n_exp) + "))"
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
    print("Generating Final Feature-Complete Vulkan Compute Shader...")

    r, theta = sp.symbols("r theta", real=True, positive=True)
    M, J, Q = sp.symbols("M J Q", real=True)

    # ---------------------------------------------------------
    # The Quasi-Kerr Metric (Exact Kerr + Quadrupole Deviation)
    # ---------------------------------------------------------
    a = J / M
    Sigma = r**2 + a**2 * sp.cos(theta) ** 2
    Delta = r**2 - 2 * M * r + a**2

    # 1. Exact Kerr Inverse Metric components
    g_tt_K = -((r**2 + a**2) ** 2 - a**2 * Delta * sp.sin(theta) ** 2) / (Delta * Sigma)
    g_rr_K = Delta / Sigma
    g_thth_K = 1 / Sigma
    g_phiphi_K = (Sigma - 2 * M * r) / (Delta * Sigma * sp.sin(theta) ** 2)
    g_tphi_K = -(2 * a * M * r) / (Delta * Sigma)

    # 2. Quadrupole deviation (Neutron star Q minus Kerr Q)
    Q_K = J**2 / M
    dQ = Q - Q_K
    P2 = sp.Rational(1, 2) * (3 * sp.cos(theta) ** 2 - 1)
    f = 1 - 2 * M / r

    # 3. Final Inverse Metric components
    g_tt = g_tt_K - (1 / f) * (2 * dQ * P2 / r**3)
    g_rr = g_rr_K - f * (2 * dQ * P2 / r**3)
    g_thth = g_thth_K
    g_phiphi = g_phiphi_K
    g_tphi = g_tphi_K

    metric = [g_tt, g_rr, g_thth, g_phiphi, g_tphi]

    print("Calculating symbolic derivatives...")
    dg_dr = [sp.diff(comp, r) for comp in metric]
    dg_dth = [sp.diff(comp, theta) for comp in metric]

    print("Normalizing expressions for subexpression matching...")
    all_expressions = metric + dg_dr + dg_dth
    all_expressions = [
        sp.powsimp(sp.together(expr), force=True) for expr in all_expressions
    ]
    all_expressions = [expand_integer_powers(expr) for expr in all_expressions]

    print("Performing Common Subexpression Elimination (CSE)...")
    replacements, reduced_exprs = sp.cse(all_expressions, optimizations="basic")

    glsl_source = """#version 450
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 0) uniform StarPhysics {
    float M;
    float J;
    float Q;
    float R_eq;
    float Omega;
} star;

struct RayState {
    vec4 x; // [t, r, theta, phi]
    vec4 p; // [p_t, p_r, p_theta, p_phi]
    float active_flag;
    float doppler; // Stores the final Doppler/redshift color scale
};

layout(std430, set = 0, binding = 1) buffer RayBuffer {
    RayState rays[];
};

// --- Unified Physics Evaluator ---
void EvaluatePhysics(float r, float theta, out float g[5], out float dg_dr[5], out float dg_dth[5]) {
    float M = star.M;
    float J = star.J;
    float Q = star.Q;

    // CSE Temporary Variables
"""
    for var, expr in replacements:
        glsl_source += f"    float {var} = {format_glsl(expr)};\n"

    glsl_source += "\n    // Inverse Metric (g^mu_nu)\n"
    for i in range(5):
        glsl_source += f"    g[{i}] = {format_glsl(reduced_exprs[i])};\n"

    glsl_source += "\n    // Derivatives w.r.t r\n"
    for i in range(5):
        glsl_source += f"    dg_dr[{i}] = {format_glsl(reduced_exprs[i + 5])};\n"

    glsl_source += "\n    // Derivatives w.r.t theta\n"
    for i in range(5):
        glsl_source += f"    dg_dth[{i}] = {format_glsl(reduced_exprs[i + 10])};\n"

    glsl_source += """}

// --- Main Compute Kernel ---
void main() {
    uint index = gl_GlobalInvocationID.y * gl_NumWorkGroups.x * gl_WorkGroupSize.x + gl_GlobalInvocationID.x;

    RayState ray = rays[index];
    if (ray.active_flag < 0.5) return;

    // MAX_STEPS protects the GPU from freezing and OS driver crashes.
    const int MAX_STEPS = 2500;
    
    // The escape radius. Once a ray gets this far away, gravity is negligible.
    const float R_ESCAPE = 50.0 * star.M; 

    for (int step = 0; step < MAX_STEPS; step++) {
        float g[5], dg_dr[5], dg_dth[5];

        // 1. Evaluate Physics at current position
        EvaluatePhysics(ray.x.y, ray.x.z, g, dg_dr, dg_dth);

        float pt = ray.p.x;
        float pr = ray.p.y;
        float pth = ray.p.z;
        float pphi = ray.p.w;

        // 2. Calculate momentum derivatives (dp/dlambda)
        float dp_r = -0.5 * (
            dg_dr[0] * pt * pt +
            dg_dr[1] * pr * pr +
            dg_dr[2] * pth * pth +
            dg_dr[3] * pphi * pphi +
            2.0 * dg_dr[4] * pt * pphi
        );

        float dp_th = -0.5 * (
            dg_dth[0] * pt * pt +
            dg_dth[1] * pr * pr +
            dg_dth[2] * pth * pth +
            dg_dth[3] * pphi * pphi +
            2.0 * dg_dth[4] * pt * pphi
        );

        // 3. Dynamic Step Sizing (Adaptive Integration)
        float dlambda = 0.005 * (ray.x.y * ray.x.y);

        // 4. Symplectic Euler Step A: Update Momentum
        ray.p.y += dp_r * dlambda;
        ray.p.z += dp_th * dlambda;

        float pr_new = ray.p.y;
        float pth_new = ray.p.z;

        // 5. Symplectic Euler Step B: Update Position
        float dx_t   = g[0] * pt + g[4] * pphi;
        float dx_r   = g[1] * pr_new;
        float dx_th  = g[2] * pth_new;
        float dx_phi = g[3] * pphi + g[4] * pt;

        ray.x.x += dx_t * dlambda;
        ray.x.y += dx_r * dlambda;
        ray.x.z += dx_th * dlambda;
        ray.x.w += dx_phi * dlambda;

        // 6. Polar Singularity Protection (Gimbal Lock Fix)
        const float EPS = 1e-5;
        const float PI = 3.14159265359;

        if (ray.x.z < EPS) {
            ray.x.z = EPS;
            ray.p.z *= -1.0;
        } else if (ray.x.z > PI - EPS) {
            ray.x.z = PI - EPS;
            ray.p.z *= -1.0;
        }

        // --- Escape Condition (Fly away into space) ---
        if (ray.x.y > R_ESCAPE) {
            ray.active_flag = 0.0;
            ray.doppler = 0.0; // Flag to the renderer that this is the background
            break;
        }

        // --- 7. Surface Collision & Analytical Doppler ---
        float oblateness = (star.R_eq * star.Omega * star.Omega) / (2.0 * star.M);
        float R_surf = star.R_eq * (1.0 - oblateness * cos(ray.x.z) * cos(ray.x.z));

        if (ray.x.y <= R_surf) {
            ray.active_flag = 0.0;

            float r_hit = ray.x.y;
            float th_hit = ray.x.z;
            float sth = sin(th_hit);
            float cth = cos(th_hit);

            float a = star.J / star.M;
            float Sigma_cov = r_hit * r_hit + a * a * cth * cth;
            
            float g_tt_cov = -(1.0 - 2.0 * star.M * r_hit / Sigma_cov);
            float g_tphi_cov = -2.0 * star.M * r_hit * a * sth * sth / Sigma_cov;
            float g_phiphi_cov = (r_hit * r_hit + a * a + 2.0 * star.M * r_hit * a * a * sth * sth / Sigma_cov) * sth * sth;
            
            float Q_K = star.J * star.J / star.M;
            float dQ = star.Q - Q_K;
            float P2_cov = 0.5 * (3.0 * cth * cth - 1.0);
            float f_cov = 1.0 - 2.0 * star.M / r_hit;
            
            // Apply Quadrupole anomaly
            g_tt_cov += f_cov * (2.0 * dQ * P2_cov / (r_hit * r_hit * r_hit));

            float u_t_surf = 1.0 / sqrt(-(g_tt_cov + 2.0 * star.Omega * g_tphi_cov + star.Omega * star.Omega * g_phiphi_cov));

            ray.doppler = ray.p.x / (u_t_surf * (ray.p.x + star.Omega * ray.p.w));
            break;
        }
    }

    // Write final state back to global memory
    rays[index] = ray;
}
"""

    with open("neutron-tracer/shaders/compute_kernel.comp", "w") as f:
        f.write(glsl_source)

    print("Success! Generated 'compute_kernel.comp'.")


if __name__ == "__main__":
    main()
