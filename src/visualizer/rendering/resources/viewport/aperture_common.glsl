// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later

layout(set = 0, binding = 0) uniform sampler2D sceneTexture;
layout(set = 1, binding = 0) uniform sampler2D sceneDepth;
layout(push_constant) uniform AperturePreviewPush {
    ivec2 origin;
    ivec2 size;
    vec2 depth_coefficients;
    float reciprocal_focus;
    float aperture_pixels;
    float focus_range;
    float falloff;
    int layer_stride;
} pc;

float preview_radius(float optical_radius) {
    // Keep optical radii intact until the fixed sample budget needs a soft limit.
    float radius = abs(optical_radius);
    float shoulder = 20.0 * float(pc.size.y) / 1080.0;
    float tail = shoulder;
    float excess = max(radius - shoulder, 0.0);
    return sign(optical_radius) * (min(radius, shoulder) + excess / (1.0 + excess / tail));
}

float circle(ivec2 pixel) {
    float ndc = texelFetch(sceneDepth, pc.origin + pixel, 0).r;
    float reciprocal_depth = ndc >= 1.0 ? 0.0
        : pc.depth_coefficients.x + ndc * pc.depth_coefficients.y;
    float delta = pc.reciprocal_focus - reciprocal_depth;
    float distance_from_focus = abs(delta) /
        max(pc.reciprocal_focus * reciprocal_depth, 1e-8);
    float outside_focus = max(distance_from_focus - 0.5 * pc.focus_range, 0.0);
    // Transition width in scene units. Zero retains the natural optical slope.
    float transition = pc.falloff > 0.0
        ? smoothstep(0.0, pc.falloff, outside_focus)
        : float(outside_focus > 0.0);
    float edge = 1.0 / pc.reciprocal_focus + sign(delta) * 0.5 * pc.focus_range;
    float optical_delta = outside_focus > 0.0
        ? 1.0 / max(edge, 1e-8) - reciprocal_depth : 0.0;
    return preview_radius(pc.aperture_pixels * optical_delta * transition);
}
