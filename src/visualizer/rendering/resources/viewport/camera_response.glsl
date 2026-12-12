// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later

#define LFS_PPISP_GLSL
#include "../../../../training/include/lfs/kernels/ppisp_response.inc"

vec3 apply_camera_response(vec3 color, ivec2 pixel, ivec2 size) {
    float exposure = ppisp_parameter(LFS_PPISP_EXPOSURE);
    vec2 uv = (vec2(pixel) + 0.5 - vec2(size) * 0.5) / float(max(size.x, size.y));
    if (exposure > 0.0)
        color *= exposure;
    for (int c = 0; c < 3; ++c) {
        int i = LFS_PPISP_VIGNETTE + 5 * c;
        color[c] *= ppisp_vignette(uv.x, uv.y, ppisp_parameter(i), ppisp_parameter(i + 1),
                                  ppisp_parameter(i + 2), ppisp_parameter(i + 3), ppisp_parameter(i + 4));
    }
    if (exposure > 0.0) {
        color = max(color, vec3(0.0));
        float intensity = dot(color, vec3(1.0));
        vec3 rgi = vec3(color.xy, intensity);
        vec3 corrected;
        for (int row = 0; row < 3; ++row) {
            int i = LFS_PPISP_HOMOGRAPHY + 3 * row;
            corrected[row] = dot(vec3(ppisp_parameter(i), ppisp_parameter(i + 1), ppisp_parameter(i + 2)), rgi);
        }
        corrected *= intensity / (max(corrected.z, 0.0) + 1e-5);
        color = vec3(corrected.xy, corrected.z - corrected.x - corrected.y);
    }
    color = clamp(color, vec3(0.0), vec3(1.0));
    for (int c = 0; c < 3; ++c) {
        int i = LFS_PPISP_CRF + 4 * c;
        float gamma = ppisp_parameter(i + 2);
        if (gamma > 0.0)
            color[c] = ppisp_response(color[c], ppisp_parameter(i), ppisp_parameter(i + 1), gamma, ppisp_parameter(i + 3));
    }
    return color;
}
