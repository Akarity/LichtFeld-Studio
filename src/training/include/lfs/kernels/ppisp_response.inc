// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later

#ifndef LFS_PPISP_RESPONSE_INC
#define LFS_PPISP_RESPONSE_INC

#define LFS_PPISP_EXPOSURE        0
#define LFS_PPISP_HOMOGRAPHY      1
#define LFS_PPISP_VIGNETTE        10
#define LFS_PPISP_CRF             25
#define LFS_PPISP_PARAMETER_COUNT 37

#if defined(__CUDACC__) || defined(LFS_PPISP_GLSL)
#ifdef __CUDACC__
#define LFS_PPISP_INLINE    __device__ __forceinline__
#define LFS_PPISP_FMA       __fmaf_rn
#define LFS_PPISP_POW       __powf
#define LFS_PPISP_DIV(x, y) __fdividef(x, y)
#else
#define LFS_PPISP_INLINE
#define LFS_PPISP_FMA       fma
#define LFS_PPISP_POW       pow
#define LFS_PPISP_DIV(x, y) ((x) / (y))
#endif

LFS_PPISP_INLINE float ppisp_vignette(float x, float y, float cx, float cy,
                                      float alpha0, float alpha1, float alpha2) {
    float dx = x - cx;
    float dy = y - cy;
    float r2 = LFS_PPISP_FMA(dx, dx, dy * dy);
    float r4 = r2 * r2;
    float falloff = LFS_PPISP_FMA(alpha2, r4 * r2,
                                  LFS_PPISP_FMA(alpha1, r4, LFS_PPISP_FMA(alpha0, r2, 1.0f)));
#ifdef __CUDACC__
    return fmaxf(0.0f, fminf(1.0f, falloff));
#else
    return clamp(falloff, 0.0, 1.0);
#endif
}

LFS_PPISP_INLINE float ppisp_response(float x, float toe, float shoulder, float gamma, float center) {
    float a = LFS_PPISP_DIV(shoulder * center, LFS_PPISP_FMA(shoulder - toe, center, toe));
    float y = x <= center ? a * LFS_PPISP_POW(LFS_PPISP_DIV(x, center), toe)
                          : 1.0f - (1.0f - a) * LFS_PPISP_POW(LFS_PPISP_DIV(1.0f - x, 1.0f - center), shoulder);
    return LFS_PPISP_POW(y > 0.0f ? y : 0.0f, gamma);
}

#undef LFS_PPISP_INLINE
#undef LFS_PPISP_FMA
#undef LFS_PPISP_POW
#undef LFS_PPISP_DIV
#endif
#endif
