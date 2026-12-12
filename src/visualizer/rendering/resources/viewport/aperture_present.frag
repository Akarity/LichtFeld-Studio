// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later

#version 450
layout(set = 0, binding = 0) uniform sampler2D sceneTexture;
layout(location = 0) out vec4 FragColor;

layout(push_constant) uniform AperturePush {
    ivec2 origin;
    float chromatic_shift;
    float chromatic_edge_bias;
} pc;

void main() {
    ivec2 pixel = ivec2(gl_FragCoord.xy) - pc.origin;
    vec3 color = texelFetch(sceneTexture, pixel, 0).rgb;
    if (pc.chromatic_shift != 0.0) {
        // Lateral CA is wavelength-dependent magnification plus radial
        // distortion. Anchor green to the camera and keep the corner
        // displacement fixed as the balance between r and r^3 changes.
        vec2 size = vec2(textureSize(sceneTexture, 0));
        vec2 center = 0.5 * size;
        vec2 p = vec2(pixel) + 0.5;
        vec2 radial = p - center;
        float r2 = dot(radial, radial) / dot(center, center);
        vec2 offset = radial * pc.chromatic_shift * mix(1.0, r2, pc.chromatic_edge_bias);
        // Taper only the outward sample before it reaches the last texel.
        // Three shift widths keep the mapping monotone without stretching a
        // single border texel across a strip. Tangential detail is preserved.
        vec2 room = center - 0.5 - abs(radial);
        vec2 outward = offset * smoothstep(vec2(0.0), max(3.0 * abs(offset), vec2(1e-5)), room);
        vec2 red = pc.chromatic_shift > 0.0 ? outward : offset;
        vec2 blue = pc.chromatic_shift > 0.0 ? offset : outward;
        color.r = textureLod(sceneTexture, (p + red) / size, 0.0).r;
        color.b = textureLod(sceneTexture, (p - blue) / size, 0.0).b;
    }
    FragColor = vec4(color, 1.0);
}
