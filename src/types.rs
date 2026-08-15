use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct StarPhysics {
    pub m: f32,
    pub j: f32,
    pub q: f32,
    pub r_eq: f32,
    pub omega: f32,
    pub _padding: [f32; 3],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct CameraData {
    pub inv_view_proj: [f32; 16],
    pub camera_pos: [f32; 3],
    pub r_bound: f32,
    pub res_x: u32,
    pub res_y: u32,
    pub _padding: [u32; 2],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct RayState {
    pub x: [f32; 4],
    pub p: [f32; 4],
    pub radiance_transmittance: [f32; 4],
    pub active_flag: f32,
    pub doppler: f32,
    pub extra: [f32; 2],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct ShadingData {
    pub omega_spin: f32,
    pub omega_prec: f32,
    pub sim_time: f32,
    pub mag_inclination: f32,
    pub prec_angle: f32,

    pub t_base: f32,
    pub t_pole: f32,
    pub hotspot_size_mult: f32,

    pub max_steps: u32,
    pub r_escape_mult: f32,

    pub volumetric_emission_mult: f32,
    pub surface_emission_mult: f32,
    pub sky_emission_mult: f32,
    pub absorption_coeff: f32,

    pub pulsar_density_mult: f32,
    pub accretion_density_mult: f32,
    pub pulsar_gamma: f32,
    pub accretion_gamma_max: f32,

    pub has_pulsar: f32,
    pub has_accretion: f32,

    pub res_x: u32,
    pub res_y: u32,
    pub _padding: [u32; 3],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct TonemapParams {
    pub exposure: f32,
    pub target_nits: f32,
    pub color_space: u32,
    pub _padding: u32,
}
