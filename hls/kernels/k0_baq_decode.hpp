#ifndef K0_BAQ_DECODE_HPP
#define K0_BAQ_DECODE_HPP

#include "rda_params.hpp"
#include <hls_stream.h>

// Stretch goal (M9 / Section 6.6): Sentinel-1 style 4-bit Block Adaptive Quantization (BAQ) decoder.
// Decodes N_SAMPLES/128 blocks of 4-bit sign-magnitude codes + 8-bit block threshold index into packed int16 I/Q.
void k0_baq_decode(
    const ap_uint<32> *baq_words_in,
    const ap_uint<8> *block_th_idx_in,
    const ap_uint<16> *scale_lut_in,
    int num_blocks,
    hls::stream<packed_iq16_t> &iq_out
);

#endif // K0_BAQ_DECODE_HPP
