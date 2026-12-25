#include <cmath>
#include <iostream>
#include <vector>

#include "../kernels/k0_baq_decode.hpp"

int main() {
    const int num_blocks = 4;
    std::vector<ap_uint<16>> scale_lut(256);
    for (int i = 0; i < 256; ++i) {
        scale_lut[i] = static_cast<ap_uint<16>>((i + 1) * 16);
    }

    std::vector<ap_uint<8>> th_idx(num_blocks);
    std::vector<ap_uint<32>> baq_words(num_blocks * 32);
    for (int b = 0; b < num_blocks; ++b) {
        th_idx[b] = static_cast<ap_uint<8>>(10 + b * 20);
        for (int w = 0; w < 32; ++w) {
            ap_uint<32> word = 0;
            for (int s = 0; s < 4; ++s) {
                ap_uint<4> ic = (w + s) & 0xF;
                ap_uint<4> qc = ((w + s) ^ 0x9) & 0xF;
                word.range(s * 8 + 3, s * 8) = ic;
                word.range(s * 8 + 7, s * 8 + 4) = qc;
            }
            baq_words[b * 32 + w] = word;
        }
    }

    hls::stream<packed_iq16_t> iq_out("iq_out");
    k0_baq_decode(baq_words.data(), th_idx.data(), scale_lut.data(), num_blocks, iq_out);

    int count = 0;
    while (!iq_out.empty()) {
        packed_iq16_t p = iq_out.read();
        ap_int<16> re, im;
        unpack_iq16(p, re, im);
        if (count == 0 && (re == 0 || im == 0)) {
            std::cerr << "FAIL: unexpected zero sample" << std::endl;
            return 1;
        }
        ++count;
    }
    if (count != num_blocks * 128) {
        std::cerr << "FAIL: expected " << (num_blocks * 128) << " samples, got " << count << std::endl;
        return 1;
    }
    std::cout << "K0 BAQ decode verified " << count << " samples. PASS" << std::endl;
    return 0;
}
