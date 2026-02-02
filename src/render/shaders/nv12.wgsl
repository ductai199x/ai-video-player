// NV12 to RGB conversion shader
// NV12 is semi-planar: Y plane + interleaved UV plane
// Handles BT.709 color space (standard for HD content)

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) tex_coord: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    // Full-screen quad using vertex index
    // Vertices: 0=TL, 1=TR, 2=BL, 3=BR (triangle strip)
    var positions = array<vec2<f32>, 4>(
        vec2<f32>(-1.0, 1.0),   // Top-left
        vec2<f32>(1.0, 1.0),    // Top-right
        vec2<f32>(-1.0, -1.0),  // Bottom-left
        vec2<f32>(1.0, -1.0),   // Bottom-right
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

// Y texture (R8, full resolution)
@group(0) @binding(0) var y_texture: texture_2d<f32>;
// UV texture (RG8, half resolution, interleaved U and V)
@group(0) @binding(1) var uv_texture: texture_2d<f32>;
@group(0) @binding(2) var tex_sampler: sampler;

// Uniform for aspect ratio correction
struct Uniforms {
    // Transform from normalized coords to video coords
    // x: scale_x, y: scale_y, z: offset_x, w: offset_y
    transform: vec4<f32>,
};

@group(1) @binding(0) var<uniform> uniforms: Uniforms;

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    // Apply letterbox/pillarbox transform
    let uv = input.tex_coord * uniforms.transform.xy + uniforms.transform.zw;

    // Check if we're outside the video area (letterbox/pillarbox region)
    if uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0); // Black bars
    }

    // Sample Y plane (full resolution)
    let y_raw = textureSample(y_texture, tex_sampler, uv).r;

    // Sample UV plane (half resolution, hardware handles upscaling)
    // U is in R channel, V is in G channel
    let uv_sample = textureSample(uv_texture, tex_sampler, uv);
    let u_raw = uv_sample.r;
    let v_raw = uv_sample.g;

    // BT.709 limited range (16-235) to full range conversion
    // This is standard for most H.264/web video content
    let y = (y_raw - 0.0625) * 1.1644;  // (Y - 16/255) * (255/219)
    let u = (u_raw - 0.5) * 1.1384;      // (U - 128/255) * (255/224)
    let v = (v_raw - 0.5) * 1.1384;      // (V - 128/255) * (255/224)

    // BT.709 YUV to RGB matrix
    var r = y + 1.5748 * v;
    var g = y - 0.1873 * u - 0.4681 * v;
    var b = y + 1.8556 * u;

    // Slight contrast boost to match typical video player output
    let contrast = 1.05;
    r = (r - 0.5) * contrast + 0.5;
    g = (g - 0.5) * contrast + 0.5;
    b = (b - 0.5) * contrast + 0.5;

    return vec4<f32>(
        clamp(r, 0.0, 1.0),
        clamp(g, 0.0, 1.0),
        clamp(b, 0.0, 1.0),
        1.0
    );
}
