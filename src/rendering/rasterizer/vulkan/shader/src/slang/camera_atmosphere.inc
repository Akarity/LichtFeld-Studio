// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later

#ifdef LFS_GLSL_ATMOSPHERE
#define float3 vec3
#define float4 vec4
#define frac fract
#define lerp mix
#endif
#include "reveal_noise.inc"

// A column belongs to a pixel, never a splat. Integrate the same column at
// each contributing depth, including translucent layers and the rear DOF layer.
struct AtmosphereRay {
    float4 air;
    float4 integral;
    float invRange;
    float start;
    float shade;
};

// Soft cellular kernels. Jitter is limited to 0.22 cells, so no kernel with
// radius < 0.78 can enter or leave the eight-corner stencil with nonzero weight.
float cloudBank(float3 p, float3 wind, float turbulence, float footprint) {
    // Limit each octave to the bandwidth of a pixel. Fade toward the
    // spatial mean before a cell becomes subpixel, without frame jitter.
    const float meanBank = 0.30;
    if (footprint >= 0.65) return meanBank;
    float detailWeight = 1.0 - smoothstep(0.10, 0.40, footprint);
    float3 detail = lfs_reveal_noise(p * 1.83 + wind * (0.38 * turbulence)) - 0.5;
    detail *= detailWeight;
    p += detail * (0.22 + 0.46 * turbulence);
    float3 cell = floor(p);
    float3 f = frac(p);
    float bank = 0.0;
    for (int i = 0; i < 8; ++i) {
        float3 corner = float3(i & 1, (i >> 1) & 1, (i >> 2) & 1);
        float3 jitter = lfs_reveal_hash(cell + corner);
        float3 d = f - corner - 0.44 * (jitter - 0.5);
        float falloff = max(0.0, 1.0 - 1.7 * dot(d, d));
        bank += falloff * falloff * (0.5 + jitter.y);
    }
    float fineWeight = turbulence * (1.0 - smoothstep(0.04, 0.16, footprint));
    if (fineWeight > 0.0)
        bank += fineWeight * 0.34 * (lfs_reveal_noise(4.53 * p - 0.61 * wind).x - 0.5);
    float density = smoothstep(-0.10, 0.94, bank + 0.42 * detail.z);
    return lerp(density, meanBank, smoothstep(0.15, 0.65, footprint));
}

// The four positive density controls form a cubic Bezier along the ray.
// Store its analytic integral to keep the inner blend loop independent of
// the number of noise evaluations. No frame jitter or history is required.
AtmosphereRay atmosphereRay(float3 origin, float3 direction, float4 air, float4 profile, float4 shape) {
    AtmosphereRay column;
    column.air = air;
    column.invRange = profile.x;
    column.start = profile.y;
    column.shade = 0.0;
    column.integral = float4(1.0, 0.0, 0.0, 0.0);
    if (shape.x <= 0.0) return column;

    float frequency = 3.2 / max(shape.z, 0.08);
    float startRange = profile.y * abs(profile.x);
    float cone = shape.w * frequency;
    if ((startRange + 0.125) * cone >= 0.65) return column;
    float3 wind = float3(profile.z, 0.0, profile.w) * frequency;
    float3 base = ((origin + direction * profile.y) * abs(profile.x)) * frequency - wind;
    float3 stepRay = direction * frequency;
    float4 density;
    for (int i = 0; i < 4; ++i) {
        float fraction = 0.125 + 0.25 * float(i);
        float3 p = base + fraction * stepRay;
        density[i] = cloudBank(p, wind, shape.y, (startRange + fraction) * cone);
    }
    float variation = shape.x * (profile.x < 0.0 ? 1.0 : 0.82);
    variation *= 1.0 - smoothstep(0.15, 0.65, (startRange + 0.125) * cone);
    float cover = dot(density, float4(0.22, 0.42, 0.26, 0.10));
    // Approximate soft lighting of the banks. This term belongs to the
    // column, so distant surfaces cannot pick up a second noisy silhouette.
    column.shade = variation * (1.0 - smoothstep(0.06, 0.72, cover)) * 0.20;
    float4 d = 1.0 + variation * (2.32 * density - 0.84);
    column.integral = float4(d.x, 1.5 * (d.y - d.x), d.x - 2.0 * d.y + d.z,
                             0.25 * (d.w - d.x + 3.0 * (d.y - d.z)));
    return column;
}

float atmosphereWeight(float distance, AtmosphereRay column) {
    float path = max(distance - column.start, 0.0) * abs(column.invRange);
    float t = min(path, 1.0);
    float4 c = column.integral;
    float optical = t * (c.x + t * (c.y + t * (c.z + t * c.w))) + (path - t);
    if (column.invRange < 0.0) optical *= path;
    // Uniform air reaches 98% at one range. Preserve texture even after
    // extinction, without overshooting the chosen tint or cutting off at a
    // particular distance. Both extinction and airlight increase smoothly.
    return column.air.a * (1.0 - exp(-3.912023 * optical));
}

float4 applyAtmosphere(float4 rgba, float distance, AtmosphereRay column) {
    float weight = atmosphereWeight(distance, column);
    return float4(lerp(rgba.rgb, column.air.rgb * (rgba.a * (1.0 - column.shade)), weight), rgba.a);
}

#ifdef LFS_GLSL_ATMOSPHERE
#undef float3
#undef float4
#undef frac
#undef lerp
#else
// Viewport-only scratch: hold the covered air fraction separately from
// surface radiance until the display and camera response have been applied.
// Both scalars are in [0,1]. One word per pixel, including across depth waves.
uint packAtmosphere(float mass, float shade) {
    return uint(round(saturate(mass) * 65535.0f)) | (uint(round(saturate(shade) * 65535.0f)) << 16u);
}

float atmosphereMass(uint packed) { return float(packed & 65535u) / 65535.0f; }

float3 atmosphereRGB(uint packed) {
    return float3(packed & 255u, (packed >> 8u) & 255u, (packed >> 16u) & 255u) / 255.0f;
}

AtmosphereRay splatAtmosphere(Uniforms u, float2 pixel) {
    AtmosphereRay column = {};
    if (u.haze_strength > 0.0f) {
        Camera camera = load_camera(u.world_view_transform, u.fx, u.fy, u.cx, u.cy,
                                    int(CameraModel::PINHOLE), u.dist_coeffs, u.camera_height, u.camera_width);
        WorldRay ray = pixel_to_world_ray(pixel + 0.5f, camera);
        float4 shape = float4(atmosphereRGB(u.haze_shape).xy, float(u.haze_shape >> 16u) / 65535.0f,
                              1.0f / max(min(u.fx, u.fy), 1.0f));
        column = atmosphereRay(ray.origin, ray.direction, float4(atmosphereRGB(u.haze_color), u.haze_strength),
                               u.haze_profile, shape);
        // Convert axial depth to optical distance, including the clear zone.
        float cosine = abs(dot(ray.direction, camera.world_view_transform[2].xyz));
        column.invRange /= max(cosine, 1.0e-6f);
        column.start *= cosine;
    }
    return column;
}
#endif
