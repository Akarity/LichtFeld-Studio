// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later

#define LFS_APERTURE_GLSL
#include "../../../../rendering/rasterizer/vulkan/shader/src/slang/aperture_layer.inc"

layout(set = 0, binding = 0) uniform sampler2D sceneTexture;
layout(set = 1, binding = 0) uniform sampler2D sceneDepth;
#ifndef AUTOFOCUS_PASS
layout(set = 3, binding = 0) uniform sampler2D focusTexture;
#endif
layout(push_constant) uniform AperturePreviewPush {
    ivec2 origin;
    ivec2 size;
    vec2 depth_coefficients;
    float reciprocal_focus;
    float aperture_pixels;
    float focus_range;
    float falloff;
    int layer_stride;
    int autofocus;
    float focus_step;
    ivec2 splat_size;
    int gather_pass;
    int compare_mesh_depth;
    int has_environment;
    int has_blended_mesh;
} pc;

#ifndef AUTOFOCUS_PASS
// Each band stores premultiplied color and coverage at its own blur scale.
layout(set = 1, binding = 1) uniform sampler2D backgroundColor;
layout(set = 1, binding = 2) uniform sampler2D backgroundDepth;
layout(set = 1, binding = 3) uniform sampler2D splatDepth;
const int band_count = 6;
int band_scale(int band) { return 2 << band; }
int fill_scale() { return clamp(int(round(10.0 * float(pc.size.y) / 1080.0)), 8, 32); }
float band_radius(int band) { return band == band_count - 1 ? 128.0 : 2.5 * float(1 << band); }
float band_start(int band) { return band == 0 ? 0.0 : band_radius(band - 1); }
float radius_limit() { return aperture_radius_limit(float(pc.size.y)); }
int band_width(int band) { return (pc.size.x - 1) / band_scale(band) + 1; }

// Interpolate adjacent kernels in their second moment. With a smoothstep at
// each band centre the apparent radius stalls there during a focus pull.
float radius_fraction(float radius, float lo, float hi) {
    return clamp((radius - lo) * (radius + lo) / ((hi - lo) * (hi + lo)), 0.0, 1.0);
}

float defocused(float radius) { return radius_fraction(radius, 0.5, band_radius(0)); }

float band_weight(float radius, int band) {
    float center = band_radius(band);
    if (radius < center)
        return band == 0 ? defocused(radius) : radius_fraction(radius, band_start(band), center);
    return band == band_count - 1 ? 1.0 : 1.0 - radius_fraction(radius, center, band_radius(band + 1));
}

layout(set = 1, binding = 4) uniform sampler2D lensEnvironment;
layout(set = 1, binding = 5) uniform sampler2D blendedMeshColor;
layout(set = 1, binding = 6) uniform sampler2D blendedMeshDepth;

vec3 scene_color(ivec2 pixel) {
    return texelFetch(sceneTexture, pixel, 0).rgb;
}

float preview_radius(float optical_radius) {
    // Keep optical radii intact until the fixed sample budget needs a soft limit.
    return sign(optical_radius) * aperture_limited_radius(abs(optical_radius), float(pc.size.y));
}

float lens_focus() {
    return pc.autofocus != 0 ? texelFetch(focusTexture, ivec2(0), 0).r : pc.reciprocal_focus;
}

float circle_at_depth(float reciprocal_depth, float focus) {
    float delta = focus - reciprocal_depth;
    if (pc.focus_range == 0.0 && pc.falloff == 0.0)
        return preview_radius(pc.aperture_pixels * delta);
    float focus_distance = 1.0 / focus;
    float half_range = 0.5 * pc.focus_range;
    // Keep a finite near edge when loading a legacy range larger than the focus distance.
    float extent = delta < 0.0 ? min(half_range, 0.5 * focus_distance) : half_range;
    float edge_distance = focus_distance + sign(delta) * extent;
    float edge_focus = 1.0 / max(edge_distance, 1e-8);
    float disparity = max(sign(delta) * (edge_focus - reciprocal_depth), 0.0);
    // Ease the optical slope on both sides. Relative disparity preserves the
    // curve when the scene, pupil and focus distance are scaled together.
    float falloff_width = pc.falloff * edge_focus;
    float eased = disparity * (1.0 - (falloff_width > 0.0 ? exp(-disparity / falloff_width) : 0.0));
    return preview_radius(pc.aperture_pixels * sign(delta) * eased);
}

float circle(ivec2 pixel, float focus) {
    float ndc = texelFetch(sceneDepth, pc.origin + pixel, 0).r;
    float reciprocal_depth = ndc >= 1.0 ? 0.0
        : pc.depth_coefficients.x + ndc * pc.depth_coefficients.y;
    return circle_at_depth(reciprocal_depth, focus);
}
// Two visible color contributions, each premultiplied by its own coverage.
struct LensSample {
    vec4 mesh;
    float mesh_circle;
    vec4 front;
    vec4 back;
    vec4 revealed;
    float front_circle;
    float back_circle;
};
LensSample lens_sample(ivec2 pixel, float focus) {
    vec3 color = scene_color(pixel);
    LensSample s;
    s.mesh = vec4(0.0);
    s.mesh_circle = 0.0;
    if (pc.has_blended_mesh != 0) {
        ivec2 q = pc.origin + pixel;
        s.mesh = texelFetch(blendedMeshColor, q, 0);
        if (s.mesh.a > 0.0) {
            float reciprocal_depth = texelFetch(blendedMeshDepth, q, 0).r / s.mesh.a;
            s.mesh_circle = circle_at_depth(reciprocal_depth, focus);
        }
    }
    float mesh_transmission = 1.0 - s.mesh.a;
    color = clamp(color - s.mesh.rgb, vec3(0), vec3(mesh_transmission));
    s.front = vec4(color, mesh_transmission);
    s.back = vec4(0.0);
    s.revealed = vec4(0.0);
    // The mesh pass depth-tests against the original splat surface. Use its
    // winning depth only at pixels it actually overwrote.
    // Map the viewport pixel centre into the valid (possibly padded) splat image.
    vec2 sample_pos = (vec2(pixel) + 0.5) * vec2(pc.splat_size) / vec2(pc.size);
    bool mesh_visible = false;
    if (pc.compare_mesh_depth != 0) {
        float z = texelFetch(splatDepth, min(ivec2(sample_pos), pc.splat_size - 1), 0).r;
        float window_z = texelFetch(sceneDepth, pc.origin + pixel, 0).r;
        float inv_z = z > 0.0 && z < 1e9 ? 1.0 / z : 0.0;
        float splat_ndc = clamp((inv_z - pc.depth_coefficients.x) / pc.depth_coefficients.y, 0.0, 1.0);
        mesh_visible = window_z + 2.4e-7 < splat_ndc;
    }
    if (pc.splat_size.x == 0 || mesh_visible) {
        s.front_circle = circle(pixel, focus);
        s.back_circle = s.front_circle;
        return s;
    }
    // Each lens texel was evaluated at the even splat pixel in its 2x2 block.
    vec2 grid = clamp((sample_pos - 0.5) * 0.5, vec2(0), vec2((pc.splat_size - 1) / 2));
    vec2 uv = (grid + 0.5) / vec2(textureSize(backgroundColor, 0));
    vec2 color_uv = uv;
    vec4 layer = textureLod(backgroundColor, color_uv, 0.0);
    // Gather the same four samples and weights as the color sampler, even
    // on devices where R32F images only support nearest filtering.
    vec2 t = fract(grid);
    vec4 weights = vec4((1.0-t.x)*t.y, t.x*t.y, t.x*(1.0-t.y), (1.0-t.x)*(1.0-t.y));
    uv = (grid + 0.5) / vec2(textureSize(backgroundDepth, 0));
    float back_inv = dot(textureGather(backgroundDepth, uv, 0), weights);
    float front_mass = dot(textureGather(backgroundDepth, uv + vec2(0.0, 1.0 / 3.0), 0), weights);
    vec4 through = clamp(textureGather(backgroundDepth, uv + vec2(0.0, 2.0 / 3.0), 0), 0.0, 1.0);
    float transmission = dot(through, weights);
    if (pc.has_environment != 0) {
        vec4 covered = weights * (1.0 - through);
        vec3 behind = vec3(dot(textureGather(backgroundColor, color_uv, 0), covered),
                           dot(textureGather(backgroundColor, color_uv, 1), covered),
                           dot(textureGather(backgroundColor, color_uv, 2), covered));
        layer.rgb = behind + transmission * texelFetch(lensEnvironment, pixel, 0).rgb;
    }
    s.front_circle = circle_at_depth(layer.a > 0.0 ? front_mass / layer.a : 0.0, focus);
    float a = layer.a * mesh_transmission;
    s.back_circle = circle_at_depth(back_inv, focus);
    vec3 front = clamp(color - (mesh_transmission - a) * layer.rgb, vec3(0.0), vec3(a));
    s.front = vec4(front, a);
    s.back = vec4(color - front, mesh_transmission - a);
    // An opaque front can hide a surface that never contributed to the
    // rasterizer. Fill unsupported disocclusions from nearby lens samples
    // instead of treating the clear color behind an opaque surface as observed.
    float support = pc.has_environment != 0 ? 1.0 : 1.0 - transmission * layer.a;
    s.revealed = vec4(layer.rgb, 1.0) * support;
    return s;
}
float donor_weight(float c, bool fill, bool near_field, int band) {
    if (fill) return near_field ? 1.0 - defocused(abs(c)) : 1.0;
    return (c < 0.0) == near_field ? band_weight(abs(c), band) : 0.0;
}
#endif
