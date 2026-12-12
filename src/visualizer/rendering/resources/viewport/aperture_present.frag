// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later

#version 450
layout(set = 0, binding = 0) uniform sampler2D sceneTexture;
layout(location = 0) out vec4 FragColor;

layout(push_constant) uniform AperturePush {
    ivec2 origin;
} pc;

void main() {
    FragColor = vec4(texelFetch(sceneTexture, ivec2(gl_FragCoord.xy) - pc.origin, 0).rgb,
                     1.0);
}
