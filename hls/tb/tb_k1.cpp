#include <cmath>
#include <complex>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <regex>
#include <string>
#include <vector>

#include "../kernels/k1_range_compress.hpp"
#include "k1_range_compress_ref.hpp"

static bool read_bin(const std::string &path, void *dst, size_t bytes) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        std::cerr << "ERROR: cannot open " << path << std::endl;
        return false;
    }
    ifs.read(reinterpret_cast<char *>(dst), static_cast<std::streamsize>(bytes));
    return ifs.good() || ifs.eof();
}

static double read_raw_scale_from_meta(const std::string &path) {
    std::ifstream ifs(path);
    if (!ifs) return 1.0;
    std::string text((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    std::smatch m;
    std::regex re("\"raw_i16_scale\"\\s*:\\s*([0-9eE.+\\-]+)");
    if (std::regex_search(text, m, re)) {
        return std::stod(m[1].str());
    }
    return 1.0;
}

static double nmse_db(const std::vector<std::complex<float>> &test, const std::vector<std::complex<float>> &ref) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double dr = static_cast<double>(test[i].real()) - static_cast<double>(ref[i].real());
        double di = static_cast<double>(test[i].imag()) - static_cast<double>(ref[i].imag());
        num += dr * dr + di * di;
        double rr = static_cast<double>(ref[i].real());
        double ri = static_cast<double>(ref[i].imag());
        den += rr * rr + ri * ri;
    }
    if (den <= 0.0) return 0.0;
    if (num <= 1e-30) return -150.0;
    return 10.0 * std::log10(num / den);
}

int main() {
    std::string vec_dir;
    if (const char *env_dir = std::getenv("RDA_VEC_DIR")) {
        vec_dir = env_dir;
    } else {
        std::string vec_root = "vectors";
        if (const char *env_root = std::getenv("RDA_VEC_ROOT")) {
            vec_root = env_root;
        }
#ifdef RDA_SIZE_S
        vec_dir = vec_root + "/S_S-A";
#else
        vec_dir = vec_root + "/M_S-A";
#endif
    }

    const size_t n_samples = static_cast<size_t>(N_AZ) * static_cast<size_t>(N_RANGE);
    std::vector<int16_t> raw_i16(n_samples * 2);
    std::vector<std::complex<float>> raw_f32(n_samples);
    std::vector<std::complex<float>> hr_f32(N_RANGE);
    std::vector<std::complex<float>> golden_s1(n_samples);

    if (!read_bin(vec_dir + "/raw_i16.bin", raw_i16.data(), raw_i16.size() * sizeof(int16_t)) ||
        !read_bin(vec_dir + "/raw_f32.bin", raw_f32.data(), raw_f32.size() * sizeof(std::complex<float>)) ||
        !read_bin(vec_dir + "/hr_f32.bin", hr_f32.data(), hr_f32.size() * sizeof(std::complex<float>)) ||
        !read_bin(vec_dir + "/stage1_rc_f32.bin", golden_s1.data(), golden_s1.size() * sizeof(std::complex<float>))) {
        return 1;
    }
    double raw_scale = read_raw_scale_from_meta(vec_dir + "/meta.json");

    // 1. Run float reference kernel & verify against Python golden stage 1
    std::vector<std::complex<float>> ref_tiled(n_samples);
    k1_range_compress_ref(raw_f32.data(), hr_f32.data(), ref_tiled.data());

    std::vector<std::complex<float>> ref_untiled(n_samples);
    for (int at = 0; at < NUM_AZ_TILES; ++at) {
        for (int rt = 0; rt < NUM_R_TILES; ++rt) {
            int tile_base = (at * NUM_R_TILES + rt) * TILE_R * TILE_AZ;
            for (int rl = 0; rl < TILE_R; ++rl) {
                int r = rt * TILE_R + rl;
                for (int al = 0; al < TILE_AZ; ++al) {
                    int az = at * TILE_AZ + al;
                    ref_untiled[az * N_RANGE + r] = ref_tiled[tile_base + rl * TILE_AZ + al];
                }
            }
        }
    }
    double ref_nmse = nmse_db(ref_untiled, golden_s1);
    std::cout << "K1 float ref vs golden stage1 NMSE = " << ref_nmse << " dB" << std::endl;

    // 2. Pack inputs for fixed-point HLS kernel
    std::vector<axi128_t> hls_raw(TOTAL_INTERM_WORDS);
    for (int az = 0; az < N_AZ; ++az) {
        for (int w = 0; w < WORDS_PER_RANGE_LINE; ++w) {
            axi128_t beat = 0;
            for (int s = 0; s < 4; ++s) {
                size_t idx = static_cast<size_t>(az) * N_RANGE + w * 4 + s;
                ap_int<16> re_i(raw_i16[idx * 2]);
                ap_int<16> im_i(raw_i16[idx * 2 + 1]);
                beat.range(s * 32 + 15, s * 32) = ap_uint<16>(re_i);
                beat.range(s * 32 + 31, s * 32 + 16) = ap_uint<16>(im_i);
            }
            hls_raw[az * WORDS_PER_RANGE_LINE + w] = beat;
        }
    }

    double hr_max = 0.0;
    for (int k = 0; k < N_RANGE; ++k) {
        hr_max = std::max(hr_max, static_cast<double>(std::abs(hr_f32[k].real())));
        hr_max = std::max(hr_max, static_cast<double>(std::abs(hr_f32[k].imag())));
    }
    if (hr_max <= 0.0) hr_max = 1.0;
    const double hr_norm_scale = 2.0 * hr_max; // maps |hr| <= 0.5 in ap_fixed<24, 1>

    std::vector<packed_hr24_t> hls_hr(N_RANGE);
    for (int k = 0; k < N_RANGE; ++k) {
        fft24_t hr_re(static_cast<double>(hr_f32[k].real()) / hr_norm_scale);
        fft24_t hr_im(static_cast<double>(hr_f32[k].imag()) / hr_norm_scale);
        packed_hr24_t pw = 0;
        pw.range(23, 0) = hr_re.range(23, 0);
        pw.range(55, 32) = hr_im.range(23, 0);
        hls_hr[k] = pw;
    }

    std::vector<axi128_t> hls_interm(TOTAL_INTERM_WORDS);
    std::vector<ap_int<8>> hls_row_exp(N_AZ);

    // 3. Call synthesized HLS kernel
    k1_range_compress(hls_raw.data(), hls_hr.data(), hls_interm.data(), hls_row_exp.data());

    // 4. Un-tile and reconstruct float values using per-row BFP exponents
    std::vector<std::complex<float>> hls_untiled(n_samples);
    const double base_scale = (32768.0 / raw_scale) * hr_norm_scale * 2.0 / static_cast<double>(N_RANGE);
    for (int at = 0; at < NUM_AZ_TILES; ++at) {
        for (int rt = 0; rt < NUM_R_TILES; ++rt) {
            int tile_base = (at * NUM_R_TILES + rt) * TILE_R * WORDS_PER_TILE_ROW;
            for (int rl = 0; rl < TILE_R; ++rl) {
                int r = rt * TILE_R + rl;
                for (int aw = 0; aw < WORDS_PER_TILE_ROW; ++aw) {
                    axi128_t beat = hls_interm[tile_base + rl * WORDS_PER_TILE_ROW + aw];
                    for (int s = 0; s < 4; ++s) {
                        int az = at * TILE_AZ + aw * 4 + s;
                        ap_int<16> rq = ap_int<16>(beat.range(s * 32 + 15, s * 32));
                        ap_int<16> iq = ap_int<16>(beat.range(s * 32 + 31, s * 32 + 16));
                        int exp_val = static_cast<int>(hls_row_exp[az]);
                        double row_scale = base_scale * std::ldexp(1.0, exp_val - 23);
                        hls_untiled[az * N_RANGE + r] = std::complex<float>(
                            static_cast<float>(static_cast<double>(rq) * row_scale),
                            static_cast<float>(static_cast<double>(iq) * row_scale)
                        );
                    }
                }
            }
        }
    }

    double hls_nmse = nmse_db(hls_untiled, golden_s1);
    std::cout << "K1 HLS BFP vs golden stage1 NMSE = " << hls_nmse << " dB" << std::endl;

    if (ref_nmse > -90.0 || hls_nmse > -45.0) {
        std::cerr << "FAIL: K1 accuracy below threshold" << std::endl;
        return 1;
    }
    std::cout << "PASS" << std::endl;
    return 0;
}
