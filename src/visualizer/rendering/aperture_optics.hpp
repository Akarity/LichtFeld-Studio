/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "rendering/render_constants.hpp"

namespace lfs::vis {
    // Existing projects store the reference pupil radius at 35 mm. At the
    // default calibration one scene unit is one metre, as in a Blender camera.
    constexpr float reference_pupil_scale = rendering::DEFAULT_FOCAL_LENGTH_MM / 2000.0f;

    constexpr float fStopFromReferenceRadius(float radius) {
        return radius > 0.0f ? reference_pupil_scale / radius : 0.0f;
    }

    constexpr float referenceRadiusFromFStop(float f_stop) {
        return f_stop > 0.0f ? reference_pupil_scale / f_stop : 0.0f;
    }

    // Per-channel displacement at the corner, in percent of the image radius.
    inline constexpr float default_chromatic_shift = 0.05f;
    inline constexpr float max_chromatic_shift = 0.8f;
    inline constexpr float default_chromatic_edge_bias = 75.0f;

    constexpr bool hasAtmosphere(const auto& settings) {
        return settings.haze_enabled && settings.haze_strength > 0.0f;
    }

    constexpr bool hasLensEffects(const auto& settings) {
        return hasAtmosphere(settings) || (settings.depth_of_field && settings.aperture_radius > 0.0f) ||
               (settings.chromatic_aberration_enabled && settings.chromatic_shift > 0.0f);
    }

    inline constexpr int default_dof_quality = 2;
    inline constexpr int max_dof_quality = 4;
    inline constexpr float max_aperture_fstop = 128.0f;
    inline constexpr float min_aperture_radius = referenceRadiusFromFStop(max_aperture_fstop);
    inline constexpr float max_aperture_radius = 1.0f;
    inline constexpr float default_aperture_radius = referenceRadiusFromFStop(4.0f);

    constexpr bool validApertureRadius(float radius) {
        return radius >= min_aperture_radius && radius <= max_aperture_radius;
    }

    constexpr float lensFocalLengthMm(float focal_y_pixels, float image_height, float fallback_mm) {
        return focal_y_pixels > 0.0f && image_height > 0.0f
                   ? rendering::SENSOR_HEIGHT_35MM * (focal_y_pixels / image_height)
                   : fallback_mm;
    }

    constexpr float aperturePupilRadius(float reference_radius, float focal_length_mm, float scene_units_per_meter) {
        return reference_radius * (focal_length_mm / rendering::DEFAULT_FOCAL_LENGTH_MM) * scene_units_per_meter;
    }
} // namespace lfs::vis
