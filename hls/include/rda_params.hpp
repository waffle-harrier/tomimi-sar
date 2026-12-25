#ifndef RDA_PARAMS_HPP
#define RDA_PARAMS_HPP

#include <ap_fixed.h>
#include <ap_int.h>
#include <complex>

// Select size class via compiler flag -DRDA_SIZE_S (default: Size M)
#ifdef RDA_SIZE_S
static constexpr int N_AZ = 256;
static constexpr int N_RANGE = 256;
static constexpr int LOG2_N_AZ = 8;
static constexpr int LOG2_N_RANGE = 8;
static constexpr int N_AP = 63;
static constexpr int G_COLS = 32;
static constexpr int HALO_BINS = 16;
#else
static constexpr int N_AZ = 4096;
static constexpr int N_RANGE = 2048;
static constexpr int LOG2_N_AZ = 12;
static constexpr int LOG2_N_RANGE = 11;
static constexpr int N_AP = 955;
static constexpr int G_COLS = 32;
static constexpr int HALO_BINS = 16;
#endif

static constexpr int TILE_R = 16;
static constexpr int TILE_AZ = 64;
static constexpr int NUM_R_TILES = N_RANGE / TILE_R;
static constexpr int NUM_AZ_TILES = N_AZ / TILE_AZ;
static constexpr int WORDS_PER_RANGE_LINE = N_RANGE / 4;   // 4 complex int16 samples per 128b beat
static constexpr int WORDS_PER_TILE_ROW = TILE_AZ / 4;     // 16 x 128b beats per range bin in tile
static constexpr int TOTAL_INTERM_WORDS = (N_AZ * N_RANGE) / 4;

static constexpr int RCMC_TAPS = 8;
static constexpr int RCMC_PHASES = 32;
static constexpr int REF_LUT_DEPTH = 512;

// HLS fixed-point types matching M4 precision study & hls_fft.h {16, 24}-bit constraints
typedef ap_fixed<24, 1> fft24_t;
typedef std::complex<fft24_t> fft24_cplx_t;

typedef ap_fixed<16, 1, AP_RND_CONV, AP_SAT> iq16_t;
typedef ap_fixed<16, 2, AP_RND_CONV, AP_SAT> coeff16_t;
typedef ap_fixed<32, 16, AP_RND_CONV, AP_SAT> accum32_t;

typedef ap_uint<32> packed_iq16_t;   // [31:16] = imag int16, [15:0] = real int16
typedef ap_uint<64> packed_hr24_t;   // [55:32] = imag 24b, [23:0] = real 24b
typedef ap_uint<128> axi128_t;       // 4 packed complex int16 samples

// Parameter packet streamed from K3 to K2 per range bin
struct range_param_t {
    float f_dc;
    float ka;
    float r0;
};

// Static scalar radar configuration passed to K2 via s_axilite
struct k2_cfg_t {
    float prf;
    float rcm_const;   // lambda^2 / (8 * vr^2 * dr)
    float doppler_bw;
    float inv_nap;     // 1.0f / N_AP (or normalized azimuth filter scale)
};

inline packed_iq16_t pack_iq16(ap_int<16> re, ap_int<16> im) {
#pragma HLS INLINE
    packed_iq16_t w = 0;
    w.range(15, 0) = ap_uint<16>(re);
    w.range(31, 16) = ap_uint<16>(im);
    return w;
}

inline void unpack_iq16(packed_iq16_t w, ap_int<16> &re, ap_int<16> &im) {
#pragma HLS INLINE
    re = ap_int<16>(w.range(15, 0));
    im = ap_int<16>(w.range(31, 16));
}

#endif // RDA_PARAMS_HPP
