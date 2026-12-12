// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later

#version 450
#extension GL_GOOGLE_include_directive : require
#include "aperture_common.glsl"

layout(location = 0) out vec4 FragColor;

void main() {
    ivec2 out_pixel = ivec2(gl_FragCoord.xy);
    int row = out_pixel.y / pc.layer_stride;
    bool near_layer = row % 2 == 0;
    int half_width = (pc.size.x + 1) / 2;
    bool coarse = out_pixel.x >= half_width;
    int scale = coarse ? 8 : 2;
    ivec2 block = ivec2(out_pixel.x - (coarse ? half_width : 0), out_pixel.y % pc.layer_stride);
    if (coarse && block.y >= (pc.size.y + 7) / 8)
        discard;

    ivec2 base = block * scale;
    vec3 sum = vec3(0.0);
    float coverage = 0.0;
    float radius_sum = 0.0;
    for (int y = 0; y < scale; ++y) {
        for (int x = 0; x < scale; ++x) {
            ivec2 pixel = min(base + ivec2(x, y), pc.size - 1);
            float coc = circle(pixel);
            float weight = near_layer ? smoothstep(0.5, 1.5, -coc)
                                      : smoothstep(0.5, 1.5, coc);
            if (row >= 2)
                radius_sum += weight * abs(coc);
            else
                sum += texelFetch(sceneTexture, pixel, 0).rgb * weight;
            coverage += weight;
        }
    }
    // Keep coverage independent of the radius. Interpolate each layer's
    // radius premultiplied by coverage, then normalize after sampling.
    FragColor = (row >= 2 ? vec4(radius_sum, 0.0, 0.0, coverage)
                          : vec4(sum, coverage)) / float(scale * scale);
}
