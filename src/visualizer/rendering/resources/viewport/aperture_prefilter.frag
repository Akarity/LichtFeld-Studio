// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later

#version 450
#extension GL_GOOGLE_include_directive : require
#include "aperture_common.glsl"

layout(location = 0) out vec4 FragColor;

void main() {
    ivec2 out_pixel = ivec2(gl_FragCoord.xy);
    bool near_field = out_pixel.y < pc.layer_stride;
    int x = out_pixel.x;
    int band = 0;
    while (band < band_count && x >= band_width(band)) {
        x -= band_width(band);
        ++band;
    }
    bool fill = band == band_count;
    int scale = fill ? fill_scale() : band_scale(band);
    ivec2 base = ivec2(x, out_pixel.y % pc.layer_stride) * scale;
    if (any(greaterThanEqual(base, pc.size)))
        discard;
    // A band above the largest possible CoC cannot contain contributions.
    float focus = lens_focus();
    float limit = near_field ? radius_limit() : preview_radius(pc.aperture_pixels * focus);
    if (!fill && band > 0 && band_start(band) >= limit) {
        FragColor = vec4(0.0);
        return;
    }
    vec4 sum = vec4(0.0);
    // Cross-fade neighbouring reduction cells. A moving source transfers its
    // energy continuously instead of jumping to the next blur texel at a boundary.
    int overlap = !fill && scale >= 8 ? min(scale / 8, 2) : 0;
    float ramp = 1.0 / float(max(1, 2 * overlap));
    // Classify each color at its own depth, including thin silhouettes.
    for (int y = -overlap; y < scale + overlap; ++y) {
        float wy = min(1.0, (float(min(y, scale - 1 - y) + overlap) + 0.5) * ramp);
        for (int i = -overlap; i < scale + overlap; ++i) {
            float wx = min(1.0, (float(min(i, scale - 1 - i) + overlap) + 0.5) * ramp);
            ivec2 q = clamp(base + ivec2(i, y), ivec2(0), pc.size - 1);
            LensSample sample_data = lens_sample(q, focus);
            float footprint = overlap == 0 ? 1.0 : wx * wy;
            float w0 = donor_weight(sample_data.front_circle, fill, near_field, band);
            float w1 = donor_weight(sample_data.back_circle, fill, near_field, band);
            float wm = donor_weight(sample_data.mesh_circle, fill, near_field, band);
            vec4 value = sample_data.mesh * wm + sample_data.front * w0 + sample_data.back * w1;
            if (pc.splat_size.x > 0 && (fill ? near_field : !near_field)) {
                float uncovered = sample_data.front.a * defocused(-min(0.0, sample_data.front_circle));
                value += sample_data.revealed * (uncovered * w1);
            }
            sum += value * footprint;
        }
    }
    FragColor = sum / float(scale * scale);
}
