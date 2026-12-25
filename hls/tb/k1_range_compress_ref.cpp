#include "k1_range_compress_ref.hpp"
#include <cmath>
#include <vector>

namespace {

void fft_radix2_f32(std::vector<std::complex<double>> &buf, bool inverse) {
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

void k1_range_compress_ref(
    const std::complex<float> *raw_in,
    const std::complex<float> *hr_in,
    std::complex<float> *interm_tiled_out
) {
    std::vector<std::complex<float>> strip(TILE_AZ * N_RANGE);
    std::vector<std::complex<double>> line(N_RANGE);

    for (int az_tile = 0; az_tile < NUM_AZ_TILES; ++az_tile) {
        for (int al = 0; al < TILE_AZ; ++al) {
            int az = az_tile * TILE_AZ + al;
            for (int r = 0; r < N_RANGE; ++r) {
                line[r] = std::complex<double>(raw_in[az * N_RANGE + r]);
            }
            fft_radix2_f32(line, false);
            for (int k = 0; k < N_RANGE; ++k) {
                line[k] *= std::complex<double>(hr_in[k]);
            }
            fft_radix2_f32(line, true);
            for (int r = 0; r < N_RANGE; ++r) {
                strip[al * N_RANGE + r] = std::complex<float>(line[r]);
            }
        }
        // Write tiled layout (16 range x 64 azimuth)
        for (int rt = 0; rt < NUM_R_TILES; ++rt) {
            int tile_base = (az_tile * NUM_R_TILES + rt) * TILE_R * TILE_AZ;
            for (int rl = 0; rl < TILE_R; ++rl) {
                int r = rt * TILE_R + rl;
                for (int al = 0; al < TILE_AZ; ++al) {
                    interm_tiled_out[tile_base + rl * TILE_AZ + al] = strip[al * N_RANGE + r];
                }
            }
        }
    }
}
