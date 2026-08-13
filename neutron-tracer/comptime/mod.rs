use std::fs;

use symbolica::{
    atom::{Atom, AtomCore},
    evaluate::{ExportedInstructions, Instruction, Slot},
    parse, symbol,
};

const TEMPLATE: &str = include_str!("compute_kernel.template.comp");
const PLACEHOLDER: &str = "/* __GENERATED_PHYSICS__ */";
const OUT_PATH: &str = "shaders/compute_kernel.comp";

/// The Hamiltonian's free symbols, lifted to `Atom` up front so the
/// construction below reads as ordinary arithmetic instead of repeated
/// `Atom::var(...)` calls.
pub struct HamiltonianVars {
    pub m: Atom,
    pub j: Atom,
    pub q: Atom,
    pub u: Atom,
    pub n_z: Atom,
    pub p_t: Atom,
    pub p_r: Atom,
    pub l_sq: Atom,
    pub l_z: Atom,
}

impl HamiltonianVars {
    pub fn new() -> Self {
        Self {
            m: parse!("M"),
            j: parse!("J"),
            q: parse!("Q"),
            u: parse!("u"),
            n_z: parse!("n_z"),
            p_t: parse!("p_t"),
            p_r: parse!("p_r"),
            l_sq: parse!("L_sq"),
            l_z: parse!("L_z"),
        }
    }

    /// Params in the order the generated GLSL will expect them. `M`, `J`,
    /// `Q` line up with the locals `EvaluatePhysics` already pulls from the
    /// `star` uniform, so the generated body slots in without changes to
    /// the function signature.
    fn as_params(&self) -> [Atom; 9] {
        [
            self.m.clone(),
            self.j.clone(),
            self.q.clone(),
            self.u.clone(),
            self.n_z.clone(),
            self.p_t.clone(),
            self.p_r.clone(),
            self.l_sq.clone(),
            self.l_z.clone(),
        ]
    }
}

const PARAM_NAMES: [&str; 9] = ["M", "J", "Q", "u", "n_z", "p_t", "p_r", "L_sq", "L_z"];
const OUTPUT_NAMES: [&str; 6] = [
    "g_rr_out",
    "dp_r_out",
    "dx_t_out",
    "F_z_out",
    "Omega_out",
    "omega_z_out",
];

/// The quasi-Kerr metric component used directly by the integrator (not a
/// Hamiltonian derivative) alongside the Hamiltonian itself.
pub struct Metric {
    pub g_rr: Atom,
    pub h: Atom,
}

/// Regenerate shaders/compute_kernel.comp from the symbolic Hamiltonian.
/// Called from build.rs before the .comp -> .spv compilation loop.
pub fn generate_shader() {
    let vars = HamiltonianVars::new();
    let metric = build_hamiltonian(&vars);
    let derived = differentiate(metric, &vars);
    let exported = build_evaluator(&vars, &derived);
    let body = print_glsl_body(&exported);

    let shader = TEMPLATE.replacen(PLACEHOLDER, &body, 1);
    assert_ne!(
        shader, TEMPLATE,
        "placeholder {PLACEHOLDER:?} not found in compute_kernel.template.comp"
    );

    // Skip the write if nothing changed, so we don't bump the file's mtime
    // on every build and cause cargo:rerun-if-changed=shaders to fire on
    // the *next* build for no reason.
    if fs::read_to_string(OUT_PATH)
        .map(|existing| existing == shader)
        .unwrap_or(false)
    {
        return;
    }

    fs::write(OUT_PATH, shader).expect("failed to write generated shaders/compute_kernel.comp");
}

/// Direct port of the metric + Hamiltonian construction in
/// generate_shader.py: exact Kerr inverse-metric components plus the
/// I-Love-Q quadrupole deviation.
pub fn build_hamiltonian(v: &HamiltonianVars) -> Metric {
    let a = v.j.clone() / v.m.clone();

    // Dimensionless modified metric terms
    let sigma_tilde = parse!("1") + a.clone().pow(2) * v.u.clone().pow(2) * v.n_z.clone().pow(2);
    let delta_tilde =
        parse!("1") - v.m.clone() * v.u.clone() * 2 + a.clone().pow(2) * v.u.clone().pow(2);

    // Exact Kerr inverse-metric components
    let g_tt_k = -((parse!("1") + a.clone().pow(2) * v.u.clone().pow(2)).pow(2)
        - a.clone().pow(2)
            * v.u.clone().pow(2)
            * delta_tilde.clone()
            * (v.n_z.clone().pow(2) * -1 + 1))
        / (delta_tilde.clone() * sigma_tilde.clone());
    let g_rr_k = delta_tilde.clone() / sigma_tilde.clone();
    let g_tphi_k = -(a.clone() * v.m.clone() * v.u.clone().pow(3) * 2)
        / (delta_tilde.clone() * sigma_tilde.clone());

    // Quadrupole deviation
    let q_k = v.j.clone().pow(2) / v.m.clone();
    let d_q = v.q.clone() - q_k;
    let p2 = (v.n_z.clone().pow(2) * 3 - 1) / 2;
    let f = parse!("1") - v.m.clone() * v.u.clone() * 2;

    let quad_term = d_q * p2 * 2 * v.u.clone().pow(3);
    let g_tt = g_tt_k - quad_term.clone() / f.clone();
    let g_rr = g_rr_k - quad_term * f;

    let h = g_tt * v.p_t.clone().pow(2) / 2
        + g_tphi_k * v.p_t.clone() * v.l_z.clone()
        + g_rr.clone() * v.p_r.clone().pow(2) / 2
        + v.l_sq.clone() * v.u.clone().pow(2) / sigma_tilde.clone() / 2
        - a.pow(2) * v.u.clone().pow(4) / (delta_tilde.clone() * sigma_tilde.clone())
            * v.l_z.clone().pow(2)
            / 2;

    Metric { g_rr, h }
}

pub struct DerivedFields {
    pub g_rr: Atom,
    pub dp_r: Atom,
    pub dx_t: Atom,
    pub f_z: Atom,
    pub omega: Atom,
    pub omega_z: Atom,
}

/// dp_r = -dH/dr, dx_t = dH/dp_t, F_z = dH/dn_z, Omega = 2 dH/dL_sq,
/// omega_z = dH/dL_z — same as the sp.diff calls in generate_shader.py.
pub fn differentiate(metric: Metric, v: &HamiltonianVars) -> DerivedFields {
    DerivedFields {
        g_rr: metric.g_rr,
        dp_r: metric.h.derivative(symbol!("u")) * v.u.clone().pow(2),
        dx_t: metric.h.derivative(symbol!("p_t")),
        f_z: metric.h.derivative(symbol!("n_z")),
        omega: metric.h.derivative(symbol!("L_sq")) * 2,
        omega_z: metric.h.derivative(symbol!("L_z")),
    }
}

/// Build the joint evaluator for all six outputs, so shared subexpressions
/// between them are computed once. This is the step that replaces
/// sp.cse(all_expressions) — Symbolica's evaluator does Horner factoring
/// and CSE together as part of `.build()`.
pub fn build_evaluator(v: &HamiltonianVars, d: &DerivedFields) -> ExportedInstructions<f64> {
    let params = v.as_params();
    let exprs = [
        d.g_rr.clone(),
        d.dp_r.clone(),
        d.dx_t.clone(),
        d.f_z.clone(),
        d.omega.clone(),
        d.omega_z.clone(),
    ];

    let evaluator = Atom::evaluator_multiple(&exprs, &params)
        .build()
        .unwrap()
        .map_coeff(&|c| c.re.to_f64());

    evaluator.export_instructions()
}

fn slot_name(slot: &Slot) -> String {
    match slot {
        Slot::Param(i) => PARAM_NAMES[*i].to_string(),
        Slot::Const(i) => format!("c{i}"),
        Slot::Temp(i) => format!("t{i}"),
        Slot::Out(i) => format!("o{i}"),
    }
}

/// f64 -> GLSL float literal. `{}` drops the trailing `.0` on whole
/// numbers, which GLSL would then parse as an int — `{:?}` keeps it.
fn fmt_const(x: f64) -> String {
    format!("{x:?}")
}

fn pow_expr(base: &str, exp: i64) -> String {
    match exp {
        0 => "1.0".to_string(),
        e if e > 0 => vec![base; e as usize].join(" * "),
        e => format!("1.0 / ({})", vec![base; (-e) as usize].join(" * ")),
    }
}

/// Render the exported instruction stream as GLSL statements — the direct
/// replacement for the CSE-temp-variable block generate_shader.py prints
/// via format_glsl/expand_pow_calls. Integer powers are expanded to
/// multiplication inline, so there's no separate post-processing pass
/// needed this time.
pub fn print_glsl_body(exported: &ExportedInstructions<f64>) -> String {
    let mut out = String::new();

    for (i, c) in exported.constants.iter().enumerate() {
        out.push_str(&format!("    const float c{i} = {};\n", fmt_const(*c)));
    }
    if !exported.constants.is_empty() {
        out.push('\n');
    }

    for i in 0..exported.temporary_count {
        out.push_str(&format!("    float t{i};\n"));
    }
    for i in 0..OUTPUT_NAMES.len() {
        out.push_str(&format!("    float o{i};\n"));
    }
    out.push('\n');

    for instr in &exported.instructions {
        match instr {
            Instruction::Add(o, args, _) => {
                let rhs = args.iter().map(slot_name).collect::<Vec<_>>().join(" + ");
                out.push_str(&format!("    {} = {rhs};\n", slot_name(o)));
            }
            Instruction::Mul(o, args, _) => {
                let rhs = args.iter().map(slot_name).collect::<Vec<_>>().join(" * ");
                out.push_str(&format!("    {} = {rhs};\n", slot_name(o)));
            }
            Instruction::Pow(o, b, e, _) => {
                out.push_str(&format!(
                    "    {} = {};\n",
                    slot_name(o),
                    pow_expr(&slot_name(b), *e)
                ));
            }
            Instruction::Powf(o, b, e, _) => {
                out.push_str(&format!(
                    "    {} = pow({}, {});\n",
                    slot_name(o),
                    slot_name(b),
                    slot_name(e)
                ));
            }
            Instruction::Assign(o, val) => {
                out.push_str(&format!("    {} = {};\n", slot_name(o), slot_name(val)));
            }
            Instruction::Fun(o, b, _) => {
                let (name, _tags, args) = &**b;
                let arg_list = args.iter().map(slot_name).collect::<Vec<_>>().join(", ");
                let fn_name = name
                    .get_ascii_name()
                    .unwrap_or_else(|| name.get_name().replace("::", "_"));
                out.push_str(&format!("    {} = {fn_name}({arg_list});\n", slot_name(o)));
            }
            Instruction::IfElse(..)
            | Instruction::Goto(..)
            | Instruction::Label(..)
            | Instruction::Join(..) => {
                unimplemented!(
                    "control-flow instruction in a Hamiltonian that shouldn't branch: {instr}"
                );
            }
        }
    }

    out.push('\n');
    for (i, name) in OUTPUT_NAMES.iter().enumerate() {
        out.push_str(&format!("    {name} = o{i};\n"));
    }

    out
}
