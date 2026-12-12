// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later
#ifndef LFS_APERTURE_LAYER_INC
#define LFS_APERTURE_LAYER_INC

// Four interleaved back-layer color/transmittance words, then scalar planes.
#define LFS_APERTURE_BACK_INV        4u
#define LFS_APERTURE_FRONT_T         5u
#define LFS_APERTURE_FRONT_INV       6u
#define LFS_APERTURE_FRONT_PRECISION 7u
#define LFS_APERTURE_WORDS           8u
#define LFS_APERTURE_AIR             8u

#ifndef LFS_APERTURE_LAYOUT_ONLY
float aperture_radius_limit(float height) {
    return 120.0f * height / 1080.0f;
}

float aperture_limited_radius(float radius, float height) {
    float shoulder = 0.5f * aperture_radius_limit(height);
    float excess = max(radius - shoulder, 0.0f);
    return min(radius, shoulder) + excess / (1.0f + excess / shoulder);
}
#endif

#if !defined(LFS_APERTURE_LAYOUT_ONLY) && !defined(LFS_APERTURE_GLSL)
// One lens sample per 2x2 block; pinhole color and depth remain full resolution.
uint2 aperture_size(uint2 size) { return (size + 1u) / 2u; }
uint aperture_index(uint2 pixel, uint2 size) { return pixel.y / 2u * aperture_size(size).x + pixel.x / 2u; }
bool aperture_lane(uint2 pixel) { return ((pixel.x | pixel.y) & 1u) == 0u; }

struct ApertureLayer {
    float4 state;
    float inverse_depth_sum;
    float front_transmittance;
    float front_inverse_depth_sum;
    float front_precision_sum;
};

ApertureLayer empty_aperture_layer() {
    ApertureLayer layer = {float4(0, 0, 0, 1), 0.0f, 1.0f, 0.0f, 0.0f};
    return layer;
}

ApertureLayer load_aperture_layer(RWStructuredBuffer<float> data, uint offset, uint count, uint pixel) {
    uint i = offset + pixel * 4u;
    ApertureLayer layer = {float4(data[i], data[i + 1], data[i + 2], data[i + 3]), data[offset + LFS_APERTURE_BACK_INV * count + pixel],
                           data[offset + LFS_APERTURE_FRONT_T * count + pixel], data[offset + LFS_APERTURE_FRONT_INV * count + pixel],
                           data[offset + LFS_APERTURE_FRONT_PRECISION * count + pixel]};
    return layer;
}

void store_aperture_layer(RWStructuredBuffer<float> data, uint offset, uint count, uint pixel, ApertureLayer layer) {
    uint i = offset + pixel * 4u;
    data[i] = layer.state.x;
    data[i + 1] = layer.state.y;
    data[i + 2] = layer.state.z;
    data[i + 3] = layer.state.w;
    data[offset + LFS_APERTURE_BACK_INV * count + pixel] = layer.inverse_depth_sum;
    data[offset + LFS_APERTURE_FRONT_T * count + pixel] = layer.front_transmittance;
    data[offset + LFS_APERTURE_FRONT_INV * count + pixel] = layer.front_inverse_depth_sum;
    data[offset + LFS_APERTURE_FRONT_PRECISION * count + pixel] = layer.front_precision_sum;
}

void blend_aperture_layer(inout ApertureLayer layer, float4 rgba, float z, float aperture_pixels, float image_height, float3 conic, float air, inout float back_air) {
    if (z <= 0.0f || rgba.a <= 0.0f)
        return;
    float inv_z = 1.0f / z;
    float coverage = 1.0f - layer.front_transmittance;
    float front = coverage > 0.0f ? layer.front_inverse_depth_sum / coverage : inv_z;
    // A broad Gaussian cannot resolve sub-footprint lens parallax. Measure
    // separation using its tighter projected axis; a thin spoke stays distinct.
    float difference = conic.x - conic.z;
    float precision = 0.5f * (conic.x + conic.z + sqrt(difference * difference + 4.0f * conic.y * conic.y));
    float gap = aperture_limited_radius(max(aperture_pixels * (front - inv_z), 0.0f), image_height);
    float resolution = sqrt(clamp(precision, 0.0f, 1.0f));
    float front_resolution = coverage > 0.0f ? layer.front_precision_sum / coverage : resolution;
    // Either layer can resolve a thin feature against a broad contributor.
    float split = smoothstep(0.5f, 1.5f, gap * max(front_resolution, resolution));
    // Split optical transmittance, so that compositing the two parts
    // of one Gaussian gives back its original opacity.
    float front_alpha = rgba.a * (1.0f - split);
    float residual = max(1.0f - front_alpha, 1e-6f);
    layer.front_inverse_depth_sum += layer.front_transmittance * front_alpha * inv_z;
    layer.front_precision_sum += layer.front_transmittance * front_alpha * resolution;
    layer.front_transmittance *= residual;
    float back_weight = layer.state.a * (rgba.a - front_alpha) / residual;
    layer.state.rgb += rgba.rgb * (back_weight / rgba.a);
    back_air += back_weight * air;
    layer.inverse_depth_sum += back_weight * inv_z;
    layer.state.a -= back_weight;
}

#endif // LFS_APERTURE_LAYOUT_ONLY
#endif
