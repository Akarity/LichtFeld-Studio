// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later

#version 450
#extension GL_GOOGLE_include_directive : require
#include "aperture_common.glsl"

layout(location = 0) out vec4 FragColor;

void main() {
    ivec2 out_pixel = ivec2(gl_FragCoord.xy);
    int row = unpack_layer(out_pixel, pc.layer_width);
    bool exempt = row >= 2;
    bool near_field = row % 2 == 0;
    int x = out_pixel.x;
    int band = 0;
    while (band < band_count && x >= band_width(band)) {
        x -= band_width(band);
        ++band;
    }
    bool fill = band == band_count;
    int scale = fill ? fill_scale() : band_scale(band);
    ivec2 base = ivec2(x, out_pixel.y) * scale;
    if (any(greaterThanEqual(base, pc.size)))
        discard;
    // A band above the largest possible CoC cannot contain contributions.
    float focus = lens_focus();
    float environment_weight = donor_weight(circle_at_depth(0.0, focus), fill, near_field, band);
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
    // Increase the number of fully sampled bands without changing the
    // optics. Keep the finest band at full resolution for every level.
    // Level 2 matches the former fast preview. Reduced bands use a fixed
    // alternating diagonal in each 2x2 cell, with no frame-dependent jitter.
    int full_bands = pc.dof_quality == 1 ? 1 : pc.dof_quality == 2 ? 2 :
                     pc.dof_quality == 3 ? 4 : band_count;
    bool reduced = fill ? pc.dof_quality == 1 : band >= full_bands;
    // Level 1 sparsely samples wide circles. For widths like 18, put a
    // two-pixel cell after the first ramp so both ramps stay symmetric.
    bool coarse = pc.dof_quality == 1 && !fill && scale >= 16;
    int step_size = coarse ? 4 : reduced ? 2 : 1;
    bool short_cell = coarse && (scale & 2) != 0;
    // Classify each color at its own depth, including thin silhouettes.
    for (int y = -overlap, dy; y < scale + overlap; y += dy) {
        dy = short_cell && y == overlap ? 2 : step_size;
        float wy = min(1.0, (float(min(y, scale - dy - y) + overlap) + 0.5 * float(dy)) * ramp);
        for (int i = -overlap, dx; i < scale + overlap; i += dx) {
            dx = short_cell && i == overlap ? 2 : step_size;
            float wx = min(1.0, (float(min(i, scale - dx - i) + overlap) + 0.5 * float(dx)) * ramp);
            ivec2 cell = ivec2(y, i) + overlap;
            // Rotate the sampling grid and share the same taps across
            // overlapping cells, independent of the frame or focus.
            ivec2 offset = cell >> 1;
            if (coarse) {
                ivec2 grid = (base.yx + cell) >> 2;
                offset = ivec2(grid.x, ~grid.y);
            }
            offset &= ivec2(dx, dy) - 1;
            ivec2 q = clamp(base + ivec2(i, y) + offset, ivec2(0), pc.size - 1);
            LensSample sample_data = lens_sample(q, focus);
            float footprint = overlap == 0 ? 1.0 : wx * wy;
            if (short_cell)
                footprint *= float(dx * dy) / 16.0;
            float w0 = donor_weight(sample_data.front_circle, fill, near_field, band);
            float w1 = donor_weight(sample_data.back_circle, fill, near_field, band);
            float wm = donor_weight(sample_data.mesh_circle, fill, near_field, band);
            float wr = donor_weight(sample_data.rear_mesh_circle, fill, near_field, band);
            // The near bands share a single coverage budget. A defocused
            // mesh exposes the far plate, but its hidden near splats must
            // not contribute a second foreground in the very same pupil.
            if (near_field && !fill && pc.compare_mesh_depth != 0) {
                float covered = sample_data.mesh.a * defocused(-min(sample_data.mesh_circle, 0.0))
                              + sample_data.rear_mesh.a * defocused(-min(sample_data.rear_mesh_circle, 0.0));
                float visible = max(1.0 - sample_data.mesh.a - sample_data.rear_mesh.a, 0.0);
                float transmission = visible / max(visible + covered, 1e-6);
                w0 *= transmission;
                w1 *= transmission;
            }
            vec4 value = sample_data.mesh * wm + sample_data.rear_mesh * wr
                       + (exempt ? sample_data.exempt_front : sample_data.front) * w0
                       + (exempt ? vec4(0.0) : sample_data.back) * w1
                       + sample_data.environment * environment_weight;
            if (pc.splat_size.x > 0 && (fill ? near_field : !near_field)) {
                float uncovered = sample_data.front.a * defocused(-min(0.0, sample_data.front_circle));
                value += uncovered * ((exempt ? vec4(0.0) : sample_data.revealed) * w1 +
                                      sample_data.revealed_environment * environment_weight);
            }
            sum += value * footprint;
        }
    }
    FragColor = sum * (float(step_size * step_size) / float(scale * scale));
}
