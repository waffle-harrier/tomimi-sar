#ifndef K2_AZIMUTH_FOCUS_REF_HPP
#define K2_AZIMUTH_FOCUS_REF_HPP

#include "rda_params.hpp"
#include <complex>

// Float reference kernel for K2 A/B testbench verification (Section 8; not synthesized)
void k2_azimuth_focus_ref(
    const std::complex<float> *interm_tiled_in,
    const float *rcmc_lut_f32,
    const float *w_az_lut_f32,
    const float *fdc_in,
    const float *ka_in,
    const float *r0_in,
    float prf,
    float inv_2vr_lam,
    float inv_dr,
    float doppler_bw,
    int n_ap,
    std::complex<float> *img_out
);

#endif // K2_AZIMUTH_FOCUS_REF_HPP
