#ifndef K2_AZIMUTH_FOCUS_HPP
#define K2_AZIMUTH_FOCUS_HPP

#include "rda_params.hpp"
#include <hls_stream.h>

void k2_azimuth_focus(
    const axi128_t *interm_in,
    const ap_int<8> *row_exp_in,
    const ap_int<16> *rcmc_lut_in,
    const ap_int<16> *w_az_lut_in,
    hls::stream<range_param_t> &param_in,
    float prf,
    float inv_2vr_lam,   // lambda / (2 * Vr)
    float inv_dr,        // 1.0f / dr
    float doppler_bw,    // effective azimuth processing BW (<= prf)
    int bulk_rcm_bins,   // integer bulk RCM offset (>= 0) removed before differential halo
    axi128_t *img_out,
    ap_int<8> *col_exp_out
);

#endif // K2_AZIMUTH_FOCUS_HPP
