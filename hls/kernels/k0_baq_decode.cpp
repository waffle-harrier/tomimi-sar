#include "k0_baq_decode.hpp"

// 4-bit BAQ Gaussian Lloyd-Max normalized reconstruction magnitudes (3 magnitude bits -> 8 levels, Q1.14)
static const ap_uint<16> BAQ4_MAG_LUT[8] = {
    2005, 6113, 10474, 15284, 20767, 27227, 35302, 46603
};

void k0_baq_decode(
    const ap_uint<32> *baq_words_in,
    const ap_uint<8> *block_th_idx_in,
    const ap_uint<16> *scale_lut_in,
    int num_blocks,
    hls::stream<packed_iq16_t> &iq_out
) {
#pragma HLS INTERFACE m_axi port=baq_words_in offset=slave bundle=gmem_baq depth=8192 max_read_burst_length=64
#pragma HLS INTERFACE m_axi port=block_th_idx_in offset=slave bundle=gmem_th depth=256 max_read_burst_length=64
#pragma HLS INTERFACE m_axi port=scale_lut_in offset=slave bundle=gmem_th depth=256 max_read_burst_length=64
#pragma HLS INTERFACE axis port=iq_out
#pragma HLS INTERFACE s_axilite port=baq_words_in
#pragma HLS INTERFACE s_axilite port=block_th_idx_in
#pragma HLS INTERFACE s_axilite port=scale_lut_in
#pragma HLS INTERFACE s_axilite port=num_blocks
#pragma HLS INTERFACE s_axilite port=return

    ap_uint<16> scale_lut[256];
LOAD_SCALE_LUT:
    for (int i = 0; i < 256; ++i) {
#pragma HLS PIPELINE II=1
        scale_lut[i] = scale_lut_in[i];
    }

DECODE_BLOCKS:
    for (int blk = 0; blk < num_blocks; ++blk) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=256
        ap_uint<8> th_idx = block_th_idx_in[blk];
        ap_uint<16> blk_scale = scale_lut[th_idx]; // Q0.16

        // 128 complex samples per block; each sample = 8 bits (4b I + 4b Q) -> 4 samples per 32-bit word -> 32 words
    DECODE_WORDS:
        for (int w = 0; w < 32; ++w) {
            ap_uint<32> word = baq_words_in[blk * 32 + w];
        DECODE_4_SAMPLES:
            for (int s = 0; s < 4; ++s) {
#pragma HLS PIPELINE II=1
                ap_uint<8> code = word.range(s * 8 + 7, s * 8);
                ap_uint<4> i_code = code.range(3, 0);
                ap_uint<4> q_code = code.range(7, 4);

                bool i_sign = i_code[3];
                bool q_sign = q_code[3];
                ap_uint<16> i_mag = BAQ4_MAG_LUT[i_code.range(2, 0)];
                ap_uint<16> q_mag = BAQ4_MAG_LUT[q_code.range(2, 0)];

                ap_int<32> i_val = (ap_int<32>(i_mag) * ap_int<32>(blk_scale)) >> 16;
                ap_int<32> q_val = (ap_int<32>(q_mag) * ap_int<32>(blk_scale)) >> 16;
                ap_int<16> re_s = i_sign ? ap_int<16>(-i_val) : ap_int<16>(i_val);
                ap_int<16> im_s = q_sign ? ap_int<16>(-q_val) : ap_int<16>(q_val);
                iq_out.write(pack_iq16(re_s, im_s));
            }
        }
    }
}
