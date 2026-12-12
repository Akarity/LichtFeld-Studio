// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later

#version 450
#extension GL_GOOGLE_include_directive : require
#include "aperture_common.glsl"

layout(set = 2, binding = 0) uniform sampler2D layers;
layout(location = 0) out vec4 FragColor;

vec4 sample_layer(vec2 pixel, int row, int scale, int x_origin) {
    vec2 block = clamp((pixel + 0.5) / float(scale) - 0.5,
                       vec2(0.0), vec2((pc.size - 1) / scale));
    block += vec2(x_origin, row * pc.layer_stride);
    return textureLod(layers, (block + 0.5) / vec2(textureSize(layers, 0)), 0.0);
}

vec4 layer(vec2 pixel, int row, float radius) {
    float coarse_weight = smoothstep(10.0, 26.0, radius);
    if (coarse_weight >= 1.0)
        return sample_layer(pixel, row, 8, (pc.size.x + 1) / 2);
    vec4 fine = sample_layer(pixel, row, 2, 0);
    if (coarse_weight <= 0.0)
        return fine;
    return mix(fine, sample_layer(pixel, row, 8, (pc.size.x + 1) / 2), coarse_weight);
}

void main() {
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    vec3 center = texelFetch(sceneTexture, pixel, 0).rgb;
    float coc = circle(pixel);
    float radius = abs(coc);

    const vec2 taps[12] = vec2[](
        vec2(.23, .0), vec2(-.29, .26), vec2(.04,-.48), vec2(.35,.46),
        vec2(-.65,-.12), vec2(.62,-.39), vec2(-.2,.75), vec2(-.39,-.72),
        vec2(.85,.31), vec2(-.89,.36), vec2(.40,-.88), vec2(.29,.96));

    vec3 blur = center;
    if (radius > 0.5) {
        float center_weight = 1.0 - smoothstep(1.0, 4.0, radius);
        float weights = center_weight;
        float kernel_weight = center_weight;
        vec3 sum = center * center_weight;
        vec3 background_sum = vec3(0.0);
        float background_weight = 0.0;
        for (int i = 0; i < 12; ++i) {
            vec2 offset = taps[i] * radius;
            vec2 neighbor = vec2(pixel) + offset;
            float weight = 1.0 - dot(taps[i], taps[i]) * 0.5;
            int row = coc > 0.0 ? 1 : 0;
            vec4 value = layer(neighbor, row, radius);
            float blend_weight = weight;
            if (coc > 0.0 && value.a > 1e-5) {
                vec4 metadata = layer(neighbor, row + 2, radius);
                float source_radius = metadata.r / max(metadata.a, 1e-5);
                // A far sample should only contribute inside its own footprint.
                float feather = max(1.0, source_radius * 0.3);
                blend_weight *= smoothstep(-0.5, feather, source_radius - length(offset));
            }
            sum += blend_weight * value.rgb;
            weights += blend_weight * value.a;
            kernel_weight += weight;

            // Estimate the newly exposed background at a defocused silhouette
            // from visible samples across the edge, including sharp surfaces.
            if (coc < 0.0 && value.a < 1.0) {
                ivec2 sample_pixel = clamp(ivec2(round(neighbor)), ivec2(0), pc.size - 1);
                float behind = smoothstep(0.5, 2.0, circle(sample_pixel) - coc);
                float sample_weight = weight * (1.0 - value.a) * behind;
                background_sum += texelFetch(sceneTexture, sample_pixel, 0).rgb * sample_weight;
                background_weight += sample_weight;
            }
        }
        vec3 filtered = weights > 0.0 ? sum / weights : center;
        if (background_weight > 0.0) {
            float coverage = clamp(weights / kernel_weight, 0.0, 1.0);
            // Fade in the estimate as support grows so a single crossing tap
            // cannot abruptly replace the background during camera movement.
            float exposed = (1.0 - coverage) * smoothstep(0.0, 1.0, background_weight);
            filtered = mix(filtered, background_sum / background_weight, exposed);
        }
        blur = mix(center, filtered, smoothstep(0.5, 2.0, radius));
    }

    // Sample foreground coverage even on sharp/background pixels. The search
    // extent comes from the lens and is independent of the receiving pixel.
    float foreground_extent = preview_radius(pc.aperture_pixels * pc.depth_coefficients.x);
    if (foreground_extent <= 0.5) {
        FragColor = vec4(blur, 1.0);
        return;
    }
    vec3 near_sum = vec3(0.0);
    float near_weight = 0.0;
    for (int i = 0; i < 12; ++i) {
        float search_extent = i < 4 ? min(foreground_extent, 8.0) : foreground_extent;
        vec2 offset = taps[i] * search_extent;
        vec4 value = layer(vec2(pixel) + offset, 0, search_extent);
        if (value.a <= 1e-5)
            continue;
        vec4 metadata = layer(vec2(pixel) + offset, 2, search_extent);
        float reach = metadata.r / max(metadata.a, 1e-5);
        // Soften the sample footprint over a fraction of the source radius.
        float weight = smoothstep(0.0, max(2.0, reach * 0.35), reach - length(offset));
        weight *= smoothstep(0.0, max(1.0, reach * 0.25), coc + reach);
        near_sum += value.rgb * weight;
        near_weight += value.a * weight;
    }
    if (near_weight > 0.0)
        blur = mix(blur, near_sum / near_weight, clamp(near_weight / 8.0, 0.0, 1.0));
    FragColor = vec4(blur, 1.0);
}
