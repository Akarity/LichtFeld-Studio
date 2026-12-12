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

    constexpr float lensFocalLengthMm(float focal_y_pixels, float image_height, float fallback_mm) {
        return focal_y_pixels > 0.0f && image_height > 0.0f
                   ? rendering::SENSOR_HEIGHT_35MM * (focal_y_pixels / image_height)
                   : fallback_mm;
    }

    constexpr float aperturePupilRadius(float reference_radius, float focal_length_mm, float scene_units_per_meter) {
        return reference_radius * (focal_length_mm / rendering::DEFAULT_FOCAL_LENGTH_MM) * scene_units_per_meter;
    }
} // namespace lfs::vis
