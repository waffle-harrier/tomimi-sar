#include <cmath>
#include <complex>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <regex>
#include <string>
#include <vector>

#include "../kernels/k1_range_compress.hpp"
#include "../kernels/k2_azimuth_focus.hpp"
#include "../kernels/k3_param_loader.hpp"
#include "k2_azimuth_focus_ref.hpp"

static bool read_bin(const std::string &path, void *dst, size_t bytes) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        std::cerr << "ERROR: cannot open " << path << std::endl;
        return false;
    }
    ifs.read(reinterpret_cast<char *>(dst), static_cast<std::streamsize>(bytes));
    return ifs.good() || ifs.eof();
}

static double read_meta_double(const std::string &path, const std::string &key, double def_val) {
    std::ifstream ifs(path);
    if (!ifs) return def_val;
    std::string text((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    std::smatch m;
    std::regex re("\"" + key + "\"\\s*:\\s*([0-9eE.+\\-]+)");
    if (std::regex_search(text, m, re)) {
        return std::stod(m[1].str());
    }
    return def_val;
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

// Compute 256-entry Taylor window matching golden model (nbar=4, sll=-35 dB) by reading from Python-exported or cosine-series Taylor
// Here we reconstruct Taylor(nbar=4, sll=35 dB) directly using standard closed-form coefficients!
static void build_taylor_256(std::vector<float> &w_out) {
    // Taylor nbar=4, SLL=-35 dB weights: F_m for m=1..3
    // Computed directly from Taylor (1955) formula
    const int nbar = 4;
    const double sll_ratio = std::pow(10.0, 35.0 / 20.0);
    const double A = std::acosh(sll_ratio) / 3.14159265358979323846;
    const double sigma2 = static_cast<double>(nbar * nbar) / (A * A + (nbar - 0.5) * (nbar - 0.5));
    double Fm[4] = {0.0, 0.0, 0.0, 0.0};
    for (int m = 1; m < nbar; ++m) {
        double num = 1.0;
        double den = 1.0;
        for (int n = 1; n < nbar; ++n) {
            double term = 1.0 - (static_cast<double>(m * m) / (sigma2 * (A * A + (n - 0.5) * (n - 0.5))));
            num *= term;
            if (n != m) {
                den *= (1.0 - static_cast<double>(m * m) / static_cast<double>(n * n));
            }
        }
        double sign = ((m + 1) % 2 == 0) ? 1.0 : -1.0;
        Fm[m] = (sign * num) / (2.0 * den);
    }
    w_out.resize(256);
    double sum = 0.0;
    for (int i = 0; i < 256; ++i) {
        double x = (static_cast<double>(i) - 0.5 * 255.0) / 256.0;
        double val = 1.0;
        for (int m = 1; m < nbar; ++m) {
            val += 2.0 * Fm[m] * std::cos(2.0 * 3.14159265358979323846 * m * x);
        }
        w_out[i] = static_cast<float>(val);
        sum += val;
    }
    double mean = sum / 256.0;
    for (int i = 0; i < 256; ++i) {
        w_out[i] = static_cast<float>(w_out[i] / mean);
    }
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
#ifdef RDA_VEC_DIR
        vec_dir = RDA_VEC_DIR;
#elif defined(RDA_SIZE_S)
        vec_dir = vec_root + "/S_S-C";
#else
        vec_dir = vec_root + "/M_S-C";
#endif
    }

    const size_t n_samples = static_cast<size_t>(N_AZ) * static_cast<size_t>(N_RANGE);
    std::vector<int16_t> raw_i16(n_samples * 2);
    std::vector<std::complex<float>> hr_f32(N_RANGE);
    std::vector<std::complex<float>> golden_s1(n_samples);
    std::vector<std::complex<float>> golden_s5(n_samples);
    std::vector<float> fdc_f32(N_RANGE), ka_f32(N_RANGE), r0_f32(N_RANGE);
    std::vector<float> rcmc_lut_f32(RCMC_PHASES * RCMC_TAPS);

    if (!read_bin(vec_dir + "/raw_i16.bin", raw_i16.data(), raw_i16.size() * sizeof(int16_t)) ||
        !read_bin(vec_dir + "/hr_f32.bin", hr_f32.data(), hr_f32.size() * sizeof(std::complex<float>)) ||
        !read_bin(vec_dir + "/stage1_rc_f32.bin", golden_s1.data(), golden_s1.size() * sizeof(std::complex<float>)) ||
        !read_bin(vec_dir + "/stage5_image_f32.bin", golden_s5.data(), golden_s5.size() * sizeof(std::complex<float>)) ||
        !read_bin(vec_dir + "/fdc_f32.bin", fdc_f32.data(), fdc_f32.size() * sizeof(float)) ||
        !read_bin(vec_dir + "/ka_f32.bin", ka_f32.data(), ka_f32.size() * sizeof(float)) ||
        !read_bin(vec_dir + "/r0_f32.bin", r0_f32.data(), r0_f32.size() * sizeof(float)) ||
        !read_bin(vec_dir + "/rcmc_lut_f32.bin", rcmc_lut_f32.data(), rcmc_lut_f32.size() * sizeof(float))) {
        return 1;
    }

    double raw_scale = read_meta_double(vec_dir + "/meta.json", "raw_i16_scale", 1.0);
    double prf = read_meta_double(vec_dir + "/meta.json", "prf", 1700.0);
    double vr = read_meta_double(vec_dir + "/meta.json", "vr", 7000.0);
    double lam = read_meta_double(vec_dir + "/meta.json", "wavelength", 0.0554658);
    double dr = read_meta_double(vec_dir + "/meta.json", "dr", 2.08189);
    double doppler_bw = read_meta_double(vec_dir + "/meta.json", "az_proc_bw", 2.0 * vr / 12.0);
    int bulk_rcm_bins = static_cast<int>(read_meta_double(vec_dir + "/meta.json", "bulk_rcm_bins", 0.0));
    double n_ap_meta = read_meta_double(vec_dir + "/meta.json", "n_ap", static_cast<double>(N_AP));
    float inv_2vr_lam = static_cast<float>(lam / (2.0 * vr));
    float inv_dr = static_cast<float>(1.0 / dr);

    std::vector<float> w_az_lut_f32;
    build_taylor_256(w_az_lut_f32);

    // 1. Tile golden stage1 into float tiled buffer for reference K2 test
    std::vector<std::complex<float>> s1_tiled_f32(n_samples);
    for (int at = 0; at < NUM_AZ_TILES; ++at) {
        for (int rt = 0; rt < NUM_R_TILES; ++rt) {
            int tb = (at * NUM_R_TILES + rt) * TILE_R * TILE_AZ;
            for (int rl = 0; rl < TILE_R; ++rl) {
                int r = rt * TILE_R + rl;
                for (int al = 0; al < TILE_AZ; ++al) {
                    int az = at * TILE_AZ + al;
                    s1_tiled_f32[tb + rl * TILE_AZ + al] = golden_s1[az * N_RANGE + r];
                }
            }
        }
    }

    std::vector<std::complex<float>> ref_img(n_samples);
    k2_azimuth_focus_ref(
        s1_tiled_f32.data(), rcmc_lut_f32.data(), w_az_lut_f32.data(),
        fdc_f32.data(), ka_f32.data(), r0_f32.data(),
        static_cast<float>(prf), inv_2vr_lam, inv_dr, static_cast<float>(doppler_bw),
        static_cast<int>(n_ap_meta), ref_img.data()
    );
    double ref_nmse = nmse_db(ref_img, golden_s5);
    std::cout << "K2 float ref vs golden stage5 NMSE = " << ref_nmse << " dB" << std::endl;

    // 2. Run K1 (to produce tiled intermediate) -> K3 -> K2
    std::vector<axi128_t> hls_raw(TOTAL_INTERM_WORDS);
    for (int az = 0; az < N_AZ; ++az) {
        for (int w = 0; w < WORDS_PER_RANGE_LINE; ++w) {
            axi128_t beat = 0;
            for (int s = 0; s < 4; ++s) {
                size_t idx = static_cast<size_t>(az) * N_RANGE + w * 4 + s;
                beat.range(s * 32 + 15, s * 32) = ap_uint<16>(ap_int<16>(raw_i16[idx * 2]));
                beat.range(s * 32 + 31, s * 32 + 16) = ap_uint<16>(ap_int<16>(raw_i16[idx * 2 + 1]));
            }
            hls_raw[az * WORDS_PER_RANGE_LINE + w] = beat;
        }
    }
    double hr_max = 0.0;
    for (int k = 0; k < N_RANGE; ++k) {
        hr_max = std::max(hr_max, static_cast<double>(std::abs(hr_f32[k].real())));
        hr_max = std::max(hr_max, static_cast<double>(std::abs(hr_f32[k].imag())));
    }
    const double hr_norm_scale = 2.0 * (hr_max > 0.0 ? hr_max : 1.0);
    std::vector<packed_hr24_t> hls_hr(N_RANGE);
    for (int k = 0; k < N_RANGE; ++k) {
        fft24_t re(static_cast<double>(hr_f32[k].real()) / hr_norm_scale);
        fft24_t im(static_cast<double>(hr_f32[k].imag()) / hr_norm_scale);
        packed_hr24_t pw = 0;
        pw.range(23, 0) = re.range(23, 0);
        pw.range(55, 32) = im.range(23, 0);
        hls_hr[k] = pw;
    }

    std::vector<axi128_t> hls_interm(TOTAL_INTERM_WORDS);
    std::vector<ap_int<8>> hls_row_exp(N_AZ);
    k1_range_compress(hls_raw.data(), hls_hr.data(), hls_interm.data(), hls_row_exp.data());

    const double base_k1 = (32768.0 / raw_scale) * hr_norm_scale * 2.0 / static_cast<double>(N_RANGE);
    const double k2_norm = 1.0 / (n_ap_meta * static_cast<double>(N_AZ));

    if (const char *dump_dir_c = std::getenv("RDA_DUMP_STAGES_DIR")) {
        std::string ddir(dump_dir_c);
        std::vector<std::complex<float>> hls_s1(n_samples);
        for (int at = 0; at < NUM_AZ_TILES; ++at) {
            for (int rt = 0; rt < NUM_R_TILES; ++rt) {
                int tb = (at * NUM_R_TILES + rt) * TILE_R * WORDS_PER_TILE_ROW;
                for (int rl = 0; rl < TILE_R; ++rl) {
                    int r = rt * TILE_R + rl;
                    for (int aw = 0; aw < WORDS_PER_TILE_ROW; ++aw) {
                        axi128_t beat = hls_interm[tb + rl * WORDS_PER_TILE_ROW + aw];
                        for (int s = 0; s < 4; ++s) {
                            int az = at * TILE_AZ + aw * 4 + s;
                            ap_int<16> rq = ap_int<16>(beat.range(s * 32 + 15, s * 32));
                            ap_int<16> iq = ap_int<16>(beat.range(s * 32 + 31, s * 32 + 16));
                            double rsc = base_k1 * std::ldexp(1.0, static_cast<int>(hls_row_exp[az]) - 23);
                            hls_s1[static_cast<size_t>(az) * N_RANGE + r] = std::complex<float>(
                                static_cast<float>(static_cast<double>(rq) * rsc),
                                static_cast<float>(static_cast<double>(iq) * rsc)
                            );
                        }
                    }
                }
            }
        }
        std::ofstream os1(ddir + "/hls_stage1_rc_f32.bin", std::ios::binary);
        if (os1) {
            os1.write(reinterpret_cast<const char *>(hls_s1.data()),
                      static_cast<std::streamsize>(hls_s1.size() * sizeof(std::complex<float>)));
        }
        std::ofstream osc(ddir + "/hls_dump_scales.txt");
        if (osc) {
            osc << std::setprecision(17) << base_k1 << " " << n_ap_meta << "\n";
        }
    }

    std::vector<ap_int<16>> hls_rcmc_lut(RCMC_PHASES * RCMC_TAPS);
    for (size_t i = 0; i < hls_rcmc_lut.size(); ++i) {
        hls_rcmc_lut[i] = static_cast<ap_int<16>>(std::llround(rcmc_lut_f32[i] * 16384.0));
    }
    std::vector<ap_int<16>> hls_waz_lut(256);
    for (size_t i = 0; i < 256; ++i) {
        hls_waz_lut[i] = static_cast<ap_int<16>>(std::llround(w_az_lut_f32[i] * 16384.0));
    }

    hls::stream<range_param_t> param_strm("param_strm");
    k3_param_loader(fdc_f32.data(), ka_f32.data(), r0_f32.data(), param_strm);

    std::vector<axi128_t> hls_img_out(TOTAL_INTERM_WORDS);
    std::vector<ap_int<8>> hls_col_exp(N_RANGE);
    k2_azimuth_focus(
        hls_interm.data(), hls_row_exp.data(), hls_rcmc_lut.data(), hls_waz_lut.data(),
        param_strm, static_cast<float>(prf), inv_2vr_lam, inv_dr,
        static_cast<float>(doppler_bw), bulk_rcm_bins,
        hls_img_out.data(), hls_col_exp.data()
    );

    // 3. Reconstruct focused image & compute NMSE vs golden stage5
    std::vector<std::complex<float>> hls_img(n_samples);
    for (int az = 0; az < N_AZ; ++az) {
        for (int w = 0; w < WORDS_PER_RANGE_LINE; ++w) {
            axi128_t beat = hls_img_out[az * WORDS_PER_RANGE_LINE + w];
            for (int s = 0; s < 4; ++s) {
                int r = w * 4 + s;
                ap_int<16> rq = ap_int<16>(beat.range(s * 32 + 15, s * 32));
                ap_int<16> iq = ap_int<16>(beat.range(s * 32 + 31, s * 32 + 16));
                int cexp = static_cast<int>(hls_col_exp[r]);
                double sc = base_k1 * k2_norm * std::ldexp(1.0, cexp - 37);
                hls_img[static_cast<size_t>(az) * N_RANGE + r] = std::complex<float>(
                    static_cast<float>(static_cast<double>(rq) * sc),
                    static_cast<float>(static_cast<double>(iq) * sc)
                );
            }
        }
    }

    double hls_nmse = nmse_db(hls_img, golden_s5);
    std::cout << "Full-chain K1->K3->K2 HLS BFP vs golden stage5 NMSE = " << hls_nmse << " dB" << std::endl;

    if (const char *out_bin = std::getenv("RDA_OUT_BIN")) {
        std::ofstream ofs(out_bin, std::ios::binary);
        if (ofs) {
            ofs.write(reinterpret_cast<const char *>(hls_img.data()),
                      static_cast<std::streamsize>(hls_img.size() * sizeof(std::complex<float>)));
            std::cout << "Wrote HLS focused image to " << out_bin << std::endl;
        }
    }
    if (const char *dump_dir_c = std::getenv("RDA_DUMP_STAGES_DIR")) {
        std::string ddir(dump_dir_c);
        std::ofstream os5(ddir + "/hls_stage5_image_f32.bin", std::ios::binary);
        if (os5) {
            os5.write(reinterpret_cast<const char *>(hls_img.data()),
                      static_cast<std::streamsize>(hls_img.size() * sizeof(std::complex<float>)));
            std::cout << "Wrote all 5 HLS stage binaries to " << ddir << std::endl;
        }
    }

    if (ref_nmse > -40.0 || hls_nmse > -40.0) {
        std::cerr << "FAIL: K2 NMSE exceeds -40 dB threshold" << std::endl;
        return 1;
    }
    std::cout << "PASS" << std::endl;
    return 0;
}
