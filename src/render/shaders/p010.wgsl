// P010/HDR10 to SDR conversion shader
// Based on mpv's tone mapping implementation
// P010 is 10-bit semi-planar: Y plane (R16Unorm) + interleaved UV plane (RG16Unorm)

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) tex_coord: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    var positions = array<vec2<f32>, 4>(
        vec2<f32>(-1.0, 1.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(1.0, -1.0),
    );

    var tex_coords = array<vec2<f32>, 4>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(0.0, 1.0),
        vec2<f32>(1.0, 1.0),
    );

    var output: VertexOutput;
    output.position = vec4<f32>(positions[vertex_index], 0.0, 1.0);
    output.tex_coord = tex_coords[vertex_index];
    return output;
}

@group(0) @binding(0) var y_texture: texture_2d<f32>;
@group(0) @binding(1) var uv_texture: texture_2d<f32>;
@group(0) @binding(2) var tex_sampler: sampler;

struct Uniforms {
    transform: vec4<f32>,
};

@group(1) @binding(0) var<uniform> uniforms: Uniforms;

// PQ (ST.2084) constants
const PQ_M1: f32 = 0.1593017578125;
const PQ_M2: f32 = 78.84375;
const PQ_C1: f32 = 0.8359375;
const PQ_C2: f32 = 18.8515625;
const PQ_C3: f32 = 18.6875;

// Reference white (ITU-R BT.2408)
const MP_REF_WHITE: f32 = 203.0;

// PQ EOTF - decode PQ to linear (output: 1.0 = ref white = 203 nits)
fn pq_eotf(pq: f32) -> f32 {
    let pq_c = clamp(pq, 0.0, 1.0);
    let p = pow(pq_c, 1.0 / PQ_M2);
    let num = max(p - PQ_C1, 0.0);
    let den = PQ_C2 - PQ_C3 * p;
    return pow(num / max(den, 1e-6), 1.0 / PQ_M1) * (10000.0 / MP_REF_WHITE);
}

// BT.2020 to BT.709 matrix (column-major)
const BT2020_TO_BT709: mat3x3<f32> = mat3x3<f32>(
    vec3<f32>(1.6605, -0.1246, -0.0182),
    vec3<f32>(-0.5876, 1.1329, -0.1006),
    vec3<f32>(-0.0728, -0.0083, 1.1187)
);

// BT.709 luma coefficients
const LUMA_709: vec3<f32> = vec3<f32>(0.2126, 0.7152, 0.0722);

// mpv's Reinhard with proper scale factor
fn tonemap_reinhard_mpv(sig: vec3<f32>, sig_peak: f32) -> vec3<f32> {
    // contrast = 0.5 (default), offset = (1 - 0.5) / 0.5 = 1.0
    let offset = 1.0;
    let mapped = sig / (sig + vec3<f32>(offset));
    let scale = (sig_peak + offset) / sig_peak;
    return mapped * scale;
}

// Hable/Filmic tone mapping (from mpv)
fn hable_curve(x: vec3<f32>) -> vec3<f32> {
    let A = 0.15;
    let B = 0.50;
    let C = 0.10;
    let D = 0.20;
    let E = 0.02;
    let F = 0.30;
    return (x * (A * x + vec3<f32>(C * B)) + vec3<f32>(D * E)) /
           (x * (A * x + vec3<f32>(B)) + vec3<f32>(D * F)) - vec3<f32>(E / F);
}

fn tonemap_hable(sig: vec3<f32>, sig_peak: f32) -> vec3<f32> {
    let num = hable_curve(max(sig, vec3<f32>(0.0)));
    let den = hable_curve(vec3<f32>(sig_peak)).x;
    return num / den;
}

// sRGB OETF
fn linear_to_srgb(linear: f32) -> f32 {
    let l = clamp(linear, 0.0, 1.0);
    if l <= 0.0031308 {
        return l * 12.92;
    }
    return 1.055 * pow(l, 1.0 / 2.4) - 0.055;
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let uv = input.tex_coord * uniforms.transform.xy + uniforms.transform.zw;

    if uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    // Sample textures
    let y_raw = textureSample(y_texture, tex_sampler, uv).r;
    let uv_sample = textureSample(uv_texture, tex_sampler, uv);
    let u_raw = uv_sample.r;
    let v_raw = uv_sample.g;

    // 10-bit limited range to full range
    let y = (y_raw - 0.0625) * 1.164;
    let cb = (u_raw - 0.5) * 1.138;
    let cr = (v_raw - 0.5) * 1.138;

    // BT.2020 YCbCr to R'G'B' (PQ-encoded)
    let r_pq = y + 1.4746 * cr;
    let g_pq = y - 0.1646 * cb - 0.5714 * cr;
    let b_pq = y + 1.8814 * cb;

    // Decode PQ to linear (1.0 = 203 nits reference white)
    var r_lin = pq_eotf(clamp(r_pq, 0.0, 1.0));
    var g_lin = pq_eotf(clamp(g_pq, 0.0, 1.0));
    var b_lin = pq_eotf(clamp(b_pq, 0.0, 1.0));

    var rgb_lin = vec3<f32>(r_lin, g_lin, b_lin);

    // Convert BT.2020 to BT.709
    rgb_lin = BT2020_TO_BT709 * rgb_lin;

    // Desaturate out-of-gamut colors
    let luma = dot(LUMA_709, rgb_lin);
    let min_c = min(min(rgb_lin.r, rgb_lin.g), rgb_lin.b);
    if min_c < 0.0 {
        let coeff = min_c / (min_c - luma + 1e-6);
        rgb_lin = mix(rgb_lin, vec3<f32>(luma), coeff);
    }

    // Source peak: assume ~600 nits (less aggressive tone mapping)
    let sig_peak = 600.0 / MP_REF_WHITE;

    // Tone map using Hable
    var rgb_tm = tonemap_hable(max(rgb_lin, vec3<f32>(0.0)), sig_peak);

    // Shadow lift - boost dark areas to reveal more detail
    // Using a slight power curve < 1 lifts shadows without blowing highlights
    let shadow_boost = 0.84;
    rgb_tm = pow(rgb_tm, vec3<f32>(shadow_boost));

    // Overall brightness boost (10%)
    rgb_tm = rgb_tm * 1.10;

    // Apply sRGB gamma
    let r_out = linear_to_srgb(rgb_tm.r);
    let g_out = linear_to_srgb(rgb_tm.g);
    let b_out = linear_to_srgb(rgb_tm.b);

    return vec4<f32>(
        clamp(r_out, 0.0, 1.0),
        clamp(g_out, 0.0, 1.0),
        clamp(b_out, 0.0, 1.0),
        1.0
    );
}
