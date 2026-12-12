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
    int dof_quality;
    ivec2 splat_size;
    int gather_pass;
    int compare_mesh_depth;
    int has_environment;
    int has_blended_mesh;
    int apply_ppisp;
    int separate_response;
    int layer_columns;
    int layer_width;
    int scales[7];
} pc;

layout(set = 1, binding = 5) uniform sampler2D nearestMeshDepth;
layout(set = 1, binding = 6) uniform sampler2D nearestMeshColor;
layout(set = 1, binding = 7) uniform sampler2D rearMeshColor;
layout(set = 1, binding = 8) uniform sampler2D rearMeshDepth;

// Pick the surface that crosses half coverage, in camera depth order.
// The depth attachment already resolves opaque meshes against the splats.
float focus_ndc(ivec2 pixel) {
    ivec2 q = pc.origin + pixel;
    if (pc.has_blended_mesh != 0) {
        float nearest = texelFetch(nearestMeshColor, q, 0).a;
        if (nearest >= 0.5)
            return texelFetch(nearestMeshDepth, q, 0).r;
        float rear = texelFetch(rearMeshColor, q, 0).a;
        if (nearest + (1.0 - nearest) * rear >= 0.5) {
            float reciprocal = texelFetch(rearMeshDepth, q, 0).r / rear;
            return (reciprocal - pc.depth_coefficients.x) / pc.depth_coefficients.y;
        }
    }
    return texelFetch(sceneDepth, q, 0).r;
}

#ifndef AUTOFOCUS_PASS
ivec2 layer_offset(int row, int width) {
    return pc.layer_columns == 2
        ? ivec2((row / 2) * width, (row % 2) * pc.layer_stride)
        : ivec2(0, row * pc.layer_stride);
}

int unpack_layer(inout ivec2 pixel, int width) {
    bool exempt = pc.layer_columns == 2 ? pixel.x >= width : pixel.y >= 2 * pc.layer_stride;
    int row = exempt ? 2 : 0;
    pixel -= layer_offset(row, width);
    if (pixel.y >= pc.layer_stride) {
        ++row;
        pixel.y -= pc.layer_stride;
    }
    return row;
}
#endif

#ifndef AUTOFOCUS_PASS
// Each band stores premultiplied color and coverage at its own blur scale.
layout(set = 1, binding = 1) uniform sampler2D backgroundColor;
layout(set = 1, binding = 2) uniform sampler2D backgroundDepth;
layout(set = 1, binding = 3) uniform sampler2D splatDepth;
const int band_count = 6;
int band_scale(int band) { return pc.scales[band]; }
int fill_scale() {
    // At minimum quality the disocclusion fill also uses 2x2 cells.
    // Rounding up keeps its grid inside the allocated atlas.
    int scale = pc.scales[band_count];
    return pc.dof_quality == 1 ? (scale + 1) & ~1 : scale;
}
float band_radius(int band) {
    return float(band_scale(band)) * (band == band_count - 1 ? 2.0 : 1.25);
}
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
layout(set = 1, binding = 10) uniform sampler2D rawSplatColor;
layout(set = 1, binding = 11) uniform sampler2D pinholeMeshColor;

vec3 scene_color(ivec2 pixel) {
    return texelFetch(sceneTexture, pixel, 0).rgb;
}

vec4 raw_splat_color(vec2 pixel) {
    vec2 sample_pos = clamp(pixel * vec2(pc.splat_size) / vec2(pc.size), vec2(0.5), vec2(pc.splat_size) - 0.5);
    return textureLod(rawSplatColor, sample_pos / vec2(textureSize(rawSplatColor, 0)), 0.0);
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

float inverse_depth(float ndc) {
    return ndc >= 1.0 ? 0.0
        : pc.depth_coefficients.x + ndc * pc.depth_coefficients.y;
}

float circle(ivec2 pixel, float focus) {
    return circle_at_depth(inverse_depth(texelFetch(sceneDepth, pc.origin + pixel, 0).r), focus);
}
// Contributions to the lens resolve, premultiplied by their coverage.
struct LensSample {
    vec4 mesh;
    float mesh_circle;
    vec4 rear_mesh;
    float rear_mesh_circle;
    vec4 front;
    vec4 back;
    vec4 revealed;
    vec4 environment;
    vec4 revealed_environment;
    vec4 exempt_front;
    float front_circle;
    float back_circle;
};
LensSample lens_sample(ivec2 pixel, float focus) {
    vec3 color = scene_color(pixel);
    LensSample s;
    s.mesh = vec4(0.0);
    s.mesh_circle = 0.0;
    s.rear_mesh = vec4(0.0);
    s.rear_mesh_circle = 0.0;
    if (pc.has_blended_mesh != 0) {
        ivec2 q = pc.origin + pixel;
        s.mesh = texelFetch(nearestMeshColor, q, 0);
        if (s.mesh.a > 0.0)
            s.mesh_circle = circle_at_depth(inverse_depth(texelFetch(nearestMeshDepth, q, 0).r), focus);
        s.rear_mesh = texelFetch(rearMeshColor, q, 0);
        vec4 composite = texelFetch(pinholeMeshColor, q, 0);
        if (s.rear_mesh.a > 0.0) {
            float reciprocal_depth = texelFetch(rearMeshDepth, q, 0).r / s.rear_mesh.a;
            s.rear_mesh_circle = circle_at_depth(reciprocal_depth, focus);
            if (s.mesh.a > 0.0) {
                // Preserve the visibility of both surfaces in the mesh pass's
                // pinhole composite, including intersections where draw order
                // and the nearest fragment disagree.
                vec3 nearest = s.mesh.rgb / s.mesh.a;
                vec3 rear = s.rear_mesh.rgb / s.rear_mesh.a;
                vec3 delta = nearest - rear;
                float variance = dot(delta, delta);
                float weight = variance > 1e-6
                    ? dot(composite.rgb - composite.a * rear, delta) / variance
                    : s.mesh.a;
                weight = clamp(weight, s.mesh.a * (1.0 - s.rear_mesh.a), s.mesh.a);
                s.mesh = vec4(min(nearest * weight, composite.rgb), weight);
                // Recover a rear pane together with the splats behind it.
                // Two panes in the same near gather must retain their joint
                // opacity, as must a mesh-only composite with no peeled plate.
                float uncovered = pc.compare_mesh_depth != 0
                    ? defocused(-min(s.mesh_circle, 0.0)) * (1.0 - defocused(-min(s.rear_mesh_circle, 0.0)))
                    : 0.0;
                s.rear_mesh = mix(max(composite - s.mesh, vec4(0.0)), s.rear_mesh, uncovered);
            }
        }
        color -= composite.rgb;
    }
    float mesh_transmission = clamp(1.0 - s.mesh.a - s.rear_mesh.a, 0.0, 1.0);
    color = clamp(color, vec3(0), vec3(mesh_transmission));
    s.front = vec4(color, mesh_transmission);
    s.back = vec4(0.0);
    s.revealed = vec4(0.0);
    s.environment = vec4(0.0);
    s.revealed_environment = vec4(0.0);
    s.exempt_front = vec4(0.0);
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
    // A defocused opaque mesh covers only part of the pupil. Decode the
    // same splat layers on both sides of its silhouette. A median-depth
    // sample would collapse them into one and cut a hard edge into the blur.
    if (mesh_visible && s.mesh.a == 0.0 && s.rear_mesh.a == 0.0) {
        float c = circle(pixel, focus);
        if (c < 0.0) {
            s.mesh = s.front;
            s.mesh_circle = c;
            mesh_visible = false;
        }
    }
    if (pc.splat_size.x == 0 || mesh_visible) {
        s.front_circle = circle(pixel, focus);
        s.back_circle = s.front_circle;
        if (pc.separate_response != 0)
            s.exempt_front = s.front;
        return s;
    }
    // The near gather already accounts for the blurred part of each
    // foreground mesh. Applying its pinhole opacity to the splats as well
    // cuts a sharp contrast step into the background at the original edge.
    if (pc.compare_mesh_depth != 0) {
        float nearest = s.mesh.a * (1.0 - defocused(-min(s.mesh_circle, 0.0)));
        float rear = s.rear_mesh.a * (1.0 - defocused(-min(s.rear_mesh_circle, 0.0)));
        mesh_transmission = clamp(1.0 - nearest - rear, 0.0, 1.0);
    }
    vec3 sky = pc.has_environment != 0 ? texelFetch(lensEnvironment, pixel, 0).rgb : vec3(0.0);
    if (pc.apply_ppisp != 0 || pc.compare_mesh_depth != 0) {
        vec4 raw = raw_splat_color(vec2(pixel) + 0.5);
        color = (pc.has_environment != 0 ? mix(sky, raw.rgb, raw.a) : raw.rgb) * mesh_transmission;
    }
    // Each lens texel was evaluated at the even splat pixel in its 2x2 block.
    vec2 grid = clamp((sample_pos - 0.5) * 0.5, vec2(0), vec2((pc.splat_size - 1) / 2));
    vec2 uv = (grid + 0.5) / vec2(textureSize(backgroundColor, 0));
    vec4 layer = textureLod(backgroundColor, uv, 0.0);
    // Gather the same four samples and weights as the color sampler, even
    // on devices where R32F images only support nearest filtering.
    vec2 t = fract(grid);
    vec4 weights = vec4((1.0-t.x)*t.y, t.x*t.y, t.x*(1.0-t.y), (1.0-t.x)*(1.0-t.y));
    uv = (grid + 0.5) / vec2(textureSize(backgroundDepth, 0));
    vec4 back_depth = textureGather(backgroundDepth, uv, 0);
    float front_mass = dot(textureGather(backgroundDepth, uv + vec2(0.0, 1.0 / 3.0), 0), weights);
    vec4 through = clamp(textureGather(backgroundDepth, uv + vec2(0.0, 2.0 / 3.0), 0), 0.0, 1.0);
    vec4 covered = weights * (1.0 - through);
    float support = dot(covered, vec4(1.0));
    float back_inv = dot(back_depth, covered) / max(support, 1e-6);
    vec3 plate = layer.rgb / max(support, 1e-6);
    s.revealed = vec4(layer.rgb, support);
    if (pc.has_environment != 0) {
        s.revealed_environment = vec4(sky, 1.0) * (1.0 - support);
        s.environment = s.revealed_environment * (1.0 - layer.a) * mesh_transmission;
        plate = layer.rgb + s.revealed_environment.rgb;
    }
    s.front_circle = circle_at_depth(layer.a > 0.0 ? front_mass / layer.a : 0.0, focus);
    float a = layer.a * mesh_transmission;
    s.back_circle = circle_at_depth(back_inv, focus);
    vec3 front = clamp(color - (mesh_transmission - a) * plate, vec3(0.0), vec3(a));
    s.front = vec4(front, a);
    s.environment.rgb = min(s.environment.rgb, max(color - front, vec3(0.0)));
    s.back = max(vec4(color - front, mesh_transmission - a) - s.environment, vec4(0.0));
    return s;
}
float donor_weight(float c, bool fill, bool near_field, int band) {
    if (fill) return near_field ? 1.0 - defocused(abs(c)) : 1.0;
    return (c < 0.0) == near_field ? band_weight(abs(c), band) : 0.0;
}
#endif
