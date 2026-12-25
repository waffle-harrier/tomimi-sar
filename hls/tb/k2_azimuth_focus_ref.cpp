#include "k2_azimuth_focus_ref.hpp"
#include <algorithm>
#include <cmath>
#include <vector>

namespace {

void fft_radix2_az(std::vector<std::complex<double>> &buf, bool inverse) {
    const int n = static_cast<int>(buf.size());
    for (int i = 1, j = 0; i < n; ++i) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            std::swap(buf[i], buf[j]);
        }
    }
    const double sign = inverse ? 1.0 : -1.0;
    const double pi = 3.14159265358979323846;
    for (int len = 2; len <= n; len <<= 1) {
        double ang = sign * 2.0 * pi / static_cast<double>(len);
        std::complex<double> wlen(std::cos(ang), std::sin(ang));
        for (int i = 0; i < n; i += len) {
            std::complex<double> w(1.0, 0.0);
            for (int j = 0; j < len / 2; ++j) {
                std::complex<double> u = buf[i + j];
                std::complex<double> v = buf[i + j + len / 2] * w;
                buf[i + j] = u + v;
                buf[i + j + len / 2] = u - v;
                w *= wlen;
            }
        }
    }
    if (inverse) {
        for (int i = 0; i < n; ++i) {
            buf[i] /= static_cast<double>(n);
        }
    }
}

} // namespace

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
) {
    const size_t n_total = static_cast<size_t>(N_AZ) * static_cast<size_t>(N_RANGE);
    std::vector<std::complex<double>> rd(n_total);

    std::vector<std::complex<double>> col(N_AZ);
    for (int rt = 0; rt < NUM_R_TILES; ++rt) {
        for (int rl = 0; rl < TILE_R; ++rl) {
            int r = rt * TILE_R + rl;
            for (int at = 0; at < NUM_AZ_TILES; ++at) {
                int tile_base = (at * NUM_R_TILES + rt) * TILE_R * TILE_AZ;
                for (int al = 0; al < TILE_AZ; ++al) {
                    int az = at * TILE_AZ + al;
                    col[az] = std::complex<double>(interm_tiled_in[tile_base + rl * TILE_AZ + al]);
                }
            }
            fft_radix2_az(col, false);
            for (int k = 0; k < N_AZ; ++k) {
                rd[static_cast<size_t>(k) * N_RANGE + r] = col[k];
            }
        }
    }

    const double df = static_cast<double>(prf) / static_cast<double>(N_AZ);
    const double half_bw = 0.5 * static_cast<double>(doppler_bw);
    const double pi = 3.14159265358979323846;

    for (int r = 0; r < N_RANGE; ++r) {
        double f_dc = static_cast<double>(fdc_in[r]);
        double ka = static_cast<double>(ka_in[r]);
        double r0 = static_cast<double>(r0_in[r]);
        double beta_c = f_dc * static_cast<double>(inv_2vr_lam);
        double d_fdc = std::sqrt(std::max(1.0 - beta_c * beta_c, 1e-12));
        double inv_ka0 = (d_fdc * d_fdc * d_fdc) / ka;

        for (int k = 0; k < N_AZ; ++k) {
            double f_base = (k < N_AZ / 2) ? (k * df) : ((k - N_AZ) * df);
            double f_dop = f_base + std::round((f_dc - f_base) / prf) * prf;

            double beta = f_dop * static_cast<double>(inv_2vr_lam);
            double d_fac = std::sqrt(std::max(1.0 - beta * beta, 1e-12));
            double shift = r0 * static_cast<double>(inv_dr) * ((1.0 / d_fac) - 1.0);
            int i_floor = static_cast<int>(std::floor(shift));
            double mu = shift - i_floor;
            int p_idx = static_cast<int>(std::llround(mu * RCMC_PHASES));
            if (p_idx >= RCMC_PHASES) {
                p_idx = 0;
                i_floor += 1;
            }

            std::complex<double> acc(0.0, 0.0);
            for (int t = 0; t < RCMC_TAPS; ++t) {
                int idx = r + i_floor + (t - 3);
                if (idx >= 0 && idx < N_RANGE) {
                    acc += static_cast<double>(rcmc_lut_f32[p_idx * RCMC_TAPS + t]) *
                           rd[static_cast<size_t>(k) * N_RANGE + idx];
                }
            }

            double f_rel = f_dop - f_dc;
            std::complex<double> h_az(0.0, 0.0);
            if (std::abs(f_rel) <= half_bw + 1e-6) {
                double u = std::clamp(f_rel / doppler_bw + 0.5, 0.0, 1.0);
                double wp = u * 255.0;
                int wi0 = std::min(static_cast<int>(std::floor(wp)), 254);
                double wf = wp - wi0;
                double w_val = (1.0 - wf) * w_az_lut_f32[wi0] + wf * w_az_lut_f32[wi0 + 1];
                double d_sum = d_fac + d_fdc;
                double cyc = -(f_rel * f_rel * inv_ka0) *
                    (1.0 / d_sum + (beta_c * (beta + beta_c)) / (d_fdc * d_sum * d_sum));
                double phase = 2.0 * pi * cyc;
                h_az = (w_val / static_cast<double>(n_ap)) * std::exp(std::complex<double>(0.0, phase));
            }
            col[k] = acc * h_az;
        }
        fft_radix2_az(col, true);
        for (int az = 0; az < N_AZ; ++az) {
            img_out[static_cast<size_t>(az) * N_RANGE + r] = std::complex<float>(col[az]);
        }
    }
}
