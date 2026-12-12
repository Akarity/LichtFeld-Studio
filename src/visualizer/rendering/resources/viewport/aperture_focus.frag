// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later

#version 450
#extension GL_GOOGLE_include_directive : require
#define AUTOFOCUS_PASS
#include "aperture_common.glsl"

layout(location = 0) out vec4 lens;

void main() {
    // Median of valid depths in the central spot rejects isolated near/far splats.
    int spacing = max(1, int(round(float(min(pc.size.x, pc.size.y)) * 0.003)));
    float depths[25];
    int count = 0;
    for (int y = -2; y <= 2; ++y) {
        for (int x = -2; x <= 2; ++x) {
            ivec2 pixel = clamp(pc.size / 2 + ivec2(x, y) * spacing, ivec2(0), pc.size - 1);
            float ndc = focus_ndc(pixel);
            if (!(ndc >= 0.0 && ndc < 1.0))
                continue;
            int i = count++;
            while (i > 0 && ndc < depths[i - 1]) {
                depths[i] = depths[i - 1];
                --i;
            }
            depths[i] = ndc;
        }
    }
    bool tracking = pc.focus_step >= 0.0;
    vec3 previous = tracking ? texelFetch(sceneTexture, ivec2(0), 0).rgb : vec3(pc.reciprocal_focus);
    float target = previous.z;
    if (count >= 5)
        target = pc.depth_coefficients.x + depths[count / 2] * pc.depth_coefficients.y;
    if (tracking && count >= 5) {
        // At a silhouette, keep the current surface until the other one dominates the spot.
        float near_focus = pc.depth_coefficients.x + depths[(count - 1) * 2 / 5] * pc.depth_coefficients.y;
        float far_focus = pc.depth_coefficients.x + depths[(count - 1) * 3 / 5] * pc.depth_coefficients.y;
        if (far_focus > 0.0 && near_focus > far_focus * 1.15)
            target = previous.y > sqrt(near_focus * far_focus) ? near_focus : far_focus;
    }
    if (!(target > 0.0) || abs(target - previous.z) < 0.005 * previous.z)
        target = previous.z;
    // Integrate the elapsed interval using the target observed at its beginning.
    // After an idle viewport or a slow frame, the new measurement starts a pull
    // now instead of moving the lens retroactively during the gap.
    // A cold lens has no previous exposure to integrate, including when
    // the first frame is a single offscreen capture.
    if (!tracking)
        previous = vec3(target);
    float step_time = max(pc.focus_step, 0.0);
    float decay = exp(-step_time);
    vec2 offset = previous.xy - previous.z;
    lens.r = previous.z + (offset.x + step_time * offset.y) * decay;
    lens.g = previous.z + offset.y * decay;
    lens.b = target;
    lens.a = 1.0;
}
