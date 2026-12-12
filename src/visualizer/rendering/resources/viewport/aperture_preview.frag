// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later

#version 450
#extension GL_GOOGLE_include_directive : require
#include "aperture_common.glsl"
#define LFS_PPISP_GLSL
#include "../../../../training/include/lfs/kernels/ppisp_response.inc"

layout(set = 2, binding = 0) uniform sampler2D layers;
layout(location = 0) out vec4 FragColor;
layout(set = 1, binding = 9) uniform sampler2D ppispParameters;

float ppisp_parameter(int index) {
    return texelFetch(ppispParameters, ivec2(index, 0), 0).r;
}

vec3 apply_camera_response(vec3 color, ivec2 pixel) {
    float exposure = ppisp_parameter(LFS_PPISP_EXPOSURE);
    vec2 uv = (vec2(pixel) + 0.5 - vec2(pc.size) * 0.5) / float(max(pc.size.x, pc.size.y));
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

vec4 sample_layer(vec2 pixel, int row, int scale, int x_origin) {
    vec2 block = clamp((pixel + 0.5) / float(scale) - 0.5,
                       vec2(0.0), vec2((pc.size - 1) / scale));
    block += vec2(layer_offset(row, pc.layer_width) + ivec2(x_origin, 0));
    return textureLod(layers, (block + 0.5) / vec2(textureSize(layers, 0)), 0.0);
}

vec4 smooth_layer(vec2 pixel, int row, int scale, int x0) {
    vec2 grid = (pixel + 0.5) / float(scale) - 0.5;
    vec2 f = fract(grid), t = 1.0 - f;
    vec2 w0 = t*t*t / 6.0;
    vec2 w1 = (4.0 - 6.0*f*f + 3.0*f*f*f) / 6.0;
    vec2 w2 = (4.0 - 6.0*t*t + 3.0*t*t*t) / 6.0;
    vec2 w3 = f*f*f / 6.0;
    vec2 g = w0 + w1;
    vec2 lo = (floor(grid) - 0.5 + w1/g) * float(scale) - 0.5;
    vec2 hi = (floor(grid) + 1.5 + w3/(w2+w3)) * float(scale) - 0.5;
    return mix(mix(sample_layer(hi, row, scale, x0), sample_layer(vec2(lo.x, hi.y), row, scale, x0), g.x),
               mix(sample_layer(vec2(hi.x, lo.y), row, scale, x0), sample_layer(lo, row, scale, x0), g.x), g.y);
}

// Near and far footprints are smooth signals. Resolve their weighted bands
// once per 2x2 block; pinhole detail and the final coverage stay full size.
vec4 gather_layer(vec2 p, bool near_field, float focus, bool exempt) {
    vec4 sum = vec4(0.0);
    float coverage = 0.0;
    float limit = near_field ? radius_limit() : preview_radius(pc.aperture_pixels * focus);
    int row = near_field ? 0 : 1;
    int end = 0;
    for (int band = 0; band < band_count; ++band)
        end += band_width(band);
    int x0 = end;
    // On the near side the largest circles are closest to the lens. Resolve
    // them first, so a nearly sharp surface cannot cover a blurred silhouette.
    for (int band = band_count - 1; band >= 0; --band) {
        int scale = band_scale(band);
        x0 -= band_width(band);
        if (band_start(band) >= limit)
            continue;
        vec4 layer = vec4(0.0);
        vec4 excluded = vec4(0.0);
        if (band == band_count - 1) {
            for (int i = 0; i < 4; ++i) {
                vec2 offset = (vec2(i & 1, i >> 1) - 0.5) * float(scale);
                layer += 0.25 * smooth_layer(p + offset, row, scale, x0);
                if (exempt)
                    excluded += 0.25 * smooth_layer(p + offset, row + 2, scale, x0);
            }
        } else {
            layer = smooth_layer(p, row, scale, x0);
            if (exempt)
                excluded = smooth_layer(p, row + 2, scale, x0);
        }
        float weight = near_field ? min(1.0, max(1.0 - coverage, 0.0) / max(layer.a, 1e-6)) : 1.0;
        coverage += layer.a * weight;
        sum += (exempt ? excluded : layer) * weight;
    }
    if (near_field) return sum;
    x0 = end;
    vec4 sharp_fill = smooth_layer(p, 0, fill_scale(), x0);
    float behind_coverage = coverage + sharp_fill.a;
    if (exempt)
        sharp_fill = smooth_layer(p, 2, fill_scale(), x0);
    vec4 fill = smooth_layer(p, exempt ? 3 : 1, fill_scale(), x0);
    vec4 behind = sum + sharp_fill;
    // A small residual behind glass is measured transmission. Filling it
    // with the composite repeats the pane's color when focus changes.
    // Sparse splats still need the wider disocclusion transition.
    float support = pc.has_blended_mesh != 0 && pc.splat_size.x == 0 ? 1.0 / 255.0 : 0.1;
    vec4 recovered = mix(fill, behind / max(behind_coverage, 1e-5), smoothstep(0.0, support, behind_coverage));
    vec4 resolved = mix(recovered, sum / max(coverage, 1e-5), smoothstep(0.0, support, coverage));
    float small_coverage = smooth_layer(p, 0, band_scale(0), 0).a;
    return exempt ? resolved : vec4(resolved.rgb, small_coverage);
}

// Resolve small circles directly on the full-resolution image. A wide fill
// texel can span both sides of the bicycle frame even at subpixel defocus.
// Bilinear sampling adds variance of its own: solve for the offset that
// gives the separable three-tap kernel the second moment of a disk.
vec3 small_circle_color(ivec2 pixel, float radius) {
    float moment = 0.5 * radius * radius;
    float cell = floor(sqrt(moment));
    float offset = cell + (moment - cell * cell) / (2.0 * cell + 1.0);
    vec2 extent = vec2(textureSize(sceneTexture, 0));
    vec2 center = vec2(pixel) + 0.5;
    vec3 sum = vec3(0.0);
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            float weight = (x == 0 ? 0.5 : 0.25) * (y == 0 ? 0.5 : 0.25);
            vec2 q = clamp(center + offset * vec2(x, y), vec2(0.5), vec2(pc.size) - 0.5);
            sum += weight * (pc.apply_ppisp != 0 ? raw_splat_color(q).rgb : textureLod(sceneTexture, q / extent, 0.0).rgb);
        }
    }
    return sum;
}

void main() {
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    ivec2 half_size = (pc.size + 1) / 2;
    if (pc.aperture_pixels == 0.0) {
        FragColor = vec4(scene_color(pixel), 1.0);
        return;
    }
    float focus = lens_focus();
    if (pc.gather_pass != 0) {
        int row = unpack_layer(pixel, half_size.x);
        FragColor = gather_layer(min(vec2(pc.size - 1), vec2(pixel * 2) + 0.5), (row % 2) == 0, focus, row >= 2);
        return;
    }
    // Presentation consumes RGB only. Keep the unblurred surface depth
    // alongside the resolved color for point selection, never in the export.
    float reciprocal = inverse_depth(focus_ndc(pixel));
    float pick_depth = reciprocal > 0.0 ? 1.0 / reciprocal : 0.0;
    vec2 grid = clamp((vec2(pixel) + 0.5) * 0.5, vec2(0.5), vec2(half_size) - 0.5);
    vec2 extent = vec2(textureSize(layers, 0));
    vec4 near_color = textureLod(layers, grid / extent, 0.0);
    vec4 background = textureLod(layers, (grid + vec2(layer_offset(1, half_size.x))) / extent, 0.0);
    vec3 base = background.rgb;
    // Filter coverage together with premultiplied color. Subtracting the
    // smallest band's support gives a lower bound on wider foreground cover.
    float alpha = clamp(near_color.a, 0.0, 1.0);
    float wide = max(alpha - background.a, 0.0);
    LensSample ray = lens_sample(pixel, focus);
    float d0 = defocused(abs(ray.front_circle));
    float d1 = defocused(abs(ray.back_circle));
    float revealed = pc.splat_size.x > 0 && ray.front_circle < 0.0 ? ray.front.a * d0 : 0.0;
    vec4 back = ray.back + ray.revealed * revealed;
    float dm = defocused(abs(ray.mesh_circle));
    float dr = defocused(abs(ray.rear_mesh_circle));
    float infinity_radius = circle_at_depth(0.0, focus);
    vec4 sky = ray.environment + ray.revealed_environment * revealed;
    vec4 exempt_sharp = ray.mesh * (1.0 - dm) + ray.rear_mesh * (1.0 - dr)
                      + ray.exempt_front * (1.0 - d0) + sky * (1.0 - defocused(infinity_radius));
    vec4 sharp = exempt_sharp + (ray.front - ray.exempt_front) * (1.0 - d0) + back * (1.0 - d1);
    float visible = 1.0 - alpha;
    // An incoming foreground footprint occludes the entire background,
    // including its defocused fraction. Giving sharp splats first claim
    // on the remaining pupil makes translucent edges brighter than either
    // surface. Keep their share of the transmitted light instead.
    float far_weight = (ray.front_circle > 0.0 ? ray.front.a * d0 : 0.0)
                     + (ray.back_circle > 0.0 ? back.a * d1 : 0.0)
                     + (ray.mesh_circle > 0.0 ? ray.mesh.a * dm : 0.0)
                     + (ray.rear_mesh_circle > 0.0 ? ray.rear_mesh.a * dr : 0.0)
                     + sky.a * defocused(infinity_radius);
    float sharp_scale = visible / max(max(visible, sharp.a + far_weight), 1e-6);
    float fill_weight = max(visible - sharp.a * sharp_scale, 0.0);
    vec3 color = near_color.rgb + base * fill_weight + sharp.rgb * sharp_scale;
    float r0 = abs(ray.front_circle), r1 = abs(ray.back_circle);
    float radius = ray.front.a * r0 + ray.back.a * r1 + ray.environment.a * infinity_radius;
    float local = 1.0 - smoothstep(1.0, band_radius(0) * 1.5, radius);
    float largest = max(max(r0, r1), max(abs(ray.mesh_circle), abs(ray.rear_mesh_circle)));
    if (sky.a > 0.0)
        largest = max(largest, infinity_radius);
    float pinhole = (1.0 - smoothstep(0.125, 0.5, largest)) * (1.0 - smoothstep(0.0, 0.05, alpha));
    if (pc.separate_response != 0) {
        vec4 exempt_near = textureLod(layers, (grid + vec2(layer_offset(2, half_size.x))) / extent, 0.0);
        vec4 exempt_far = textureLod(layers, (grid + vec2(layer_offset(3, half_size.x))) / extent, 0.0);
        vec4 exempt = exempt_near + exempt_far * fill_weight + exempt_sharp * sharp_scale;
        float coverage = 1.0 - clamp(exempt.a, 0.0, 1.0);
        vec3 splats = max(color - exempt.rgb, vec3(0.0)) / max(coverage, 1e-6);
        color = exempt.rgb + apply_camera_response(splats, pixel) * coverage;
        FragColor = vec4(mix(color, scene_color(pixel), pinhole), pick_depth);
        return;
    }
    // The local kernel reads the already-composited image. Fade it out
    // across the aperture coverage so the pinhole silhouette cannot cut
    // through the separated mesh and background contributions.
    float mesh_coverage = ray.mesh.a + ray.rear_mesh.a;
    if (ray.revealed.a > 0.0 && pc.compare_mesh_depth != 0)
        mesh_coverage = max(mesh_coverage, alpha);
    local *= 1.0 - smoothstep(0.0, 0.1, mesh_coverage);
    local *= 1.0 - smoothstep(0.0, 1.0, abs(infinity_radius - radius)) * ray.environment.a;
    if (local > 0.0) {
        vec3 surface = radius < 0.125 && pc.apply_ppisp == 0 ? scene_color(pixel) : small_circle_color(pixel, radius);
        float own = (ray.front_circle < 0.0 ? ray.front.a * d0 : 0.0)
                  + (ray.back_circle < 0.0 ? ray.back.a * d1 : 0.0)
                  + (ray.mesh_circle < 0.0 ? ray.mesh.a * dm : 0.0)
                  + (ray.rear_mesh_circle < 0.0 ? ray.rear_mesh.a * dr : 0.0);
        float own_wide = (ray.front_circle < 0.0 ? ray.front.a * (d0 - band_weight(r0, 0)) : 0.0)
                       + (ray.back_circle < 0.0 ? ray.back.a * (d1 - band_weight(r1, 0)) : 0.0)
                       + (ray.mesh_circle < 0.0 ? ray.mesh.a * (dm - band_weight(abs(ray.mesh_circle), 0)) : 0.0)
                       + (ray.rear_mesh_circle < 0.0 ? ray.rear_mesh.a * (dr - band_weight(abs(ray.rear_mesh_circle), 0)) : 0.0);
        float incoming = max(max(alpha - own, wide - own_wide), 0.0);
        // A foreground footprint replaces its share of the local image once.
        // Mixing the recovered background here as well reveals it a second
        // time and can drag a dark band across a continuous surface on a pull.
        surface = mix(surface, near_color.rgb / max(alpha, 1e-5), incoming);
        color = mix(color, surface, local);
    }
    if (pc.apply_ppisp != 0)
        color = apply_camera_response(color, pixel);
    if (pc.has_blended_mesh != 0 || pc.apply_ppisp != 0)
        color = mix(color, scene_color(pixel), pinhole);
    FragColor = vec4(color, pick_depth);
}
