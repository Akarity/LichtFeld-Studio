// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later

#ifdef LFS_MESH_ATMOSPHERE
#define float3 vec3
#define float4 vec4
#define frac fract
#define lerp mix
#endif
#include "reveal_noise.inc"

// Camera-relative optical path in scene units. Positive inverse range gives
// exponential haze, negative gives squared exponential fog. Both approach
// 98% of their chosen ceiling one range beyond the clear foreground.
float3 applyAtmosphere(float3 color, float3 delta, float4 air, float4 profile) {
    float distance = length(delta);
    float path = max(distance - profile.y, 0.0) * abs(profile.x);
    if (path <= 0.0) return color;
    if (path >= 6.0) return lerp(color, air.rgb, air.a);
    float3 light = air.rgb;
    float optical = profile.x < 0.0 ? path * path : path;
    if (profile.z > 0.0) {
        // Sample a smooth angular density field, fixed in world directions.
        // Every depth along a ray sees the same multiplier, so extinction
        // stays monotone even while the field drifts across the view.
        float3 ray = delta / distance;
        float3 wind = float3(profile.w, 0.17 * profile.w, -0.31 * profile.w);
        float3 p = ray * (profile.x < 0.0 ? 5.0 : 3.0) + wind;
        float3 billow = lfs_reveal_noise(p);
        float detail = lfs_reveal_noise(p * 2.37 + billow - 0.35 * wind).x;
        float variation = 0.72 * billow.y + 0.28 * detail - 0.5;
        optical *= exp2(profile.z * variation * (profile.x < 0.0 ? 3.0 : 1.8));
        // Dense fog still has softly lit and shaded pockets when transmission
        // is near zero. Converge to the sky at infinity, without clipping or
        // changing hue at the bright end of the picker.
        if (profile.x < 0.0) {
            float relief = profile.z * (1.0 - smoothstep(1.0, 3.0, path));
            float peak = max(light.r, max(light.g, light.b));
            light *= min(1.0 + 0.46 * variation * relief, 1.0 / max(peak, 0.001));
        }
    }
    return lerp(color, light, air.a * (1.0 - exp(-3.912023 * optical)));
}
#ifdef LFS_MESH_ATMOSPHERE
#undef float3
#undef float4
#undef frac
#undef lerp
#endif
