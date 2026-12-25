#include "k2_azimuth_focus.hpp"
#include <cmath>
#include <hls_fft.h>
#ifndef __SYNTHESIS__
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>
#endif

namespace {

#ifndef __SYNTHESIS__
struct HlsStageDumpState {
    bool active = false;
    std::string out_dir;
    double base_k1 = 1.0;
    double n_ap = 1.0;
    int global_max_row_exp = 0;
    std::vector<std::complex<float>> s2;
    std::vector<std::complex<float>> s3;
    std::vector<std::complex<float>> s4;
};

static HlsStageDumpState g_dump;

static void write_cplx_bin(const std::string &path, const std::vector<std::complex<float>> &buf) {
    std::ofstream ofs(path, std::ios::binary);
    if (ofs) {
        ofs.write(reinterpret_cast<const char *>(buf.data()),
                  static_cast<std::streamsize>(buf.size() * sizeof(std::complex<float>)));
    }
}
#endif

struct K2AzFftConfig : hls::ip_fft::params_t {
    static const unsigned input_width = 24;
    static const unsigned output_width = 24;
    static const unsigned log2_transform_length = LOG2_N_AZ;
    static const bool run_time_configurable_transform_length = false;
    static const unsigned channels = 1;
    static const unsigned implementation_options = hls::ip_fft::pipelined_streaming_io;
    static const unsigned phase_factor_width = 24;
    static const unsigned output_ordering = hls::ip_fft::natural_order;
    static const unsigned scaling_options = hls::ip_fft::block_floating_point;
    static const unsigned rounding_modes = hls::ip_fft::convergent_rounding;
    static const bool ovflo = false;
};

// 5 rolling tile slots: 1 prev + 1 curr + 3 next = 80 cols (up to +48 differential halo bins)
static constexpr int RD_SLOTS = 5;
static constexpr int RD_COLS = RD_SLOTS * TILE_R;
static constexpr int W_AZ_LUT_LEN = 256;

typedef ap_uint<64> packed_2iq16_t; // 2 azimuth bins per 64-bit word (saves 50% URAMs)

inline packed_iq16_t read_2iq16_bin(
    const packed_2iq16_t arr[],
    int bin_idx
) {
#pragma HLS INLINE
    packed_2iq16_t w = arr[bin_idx >> 1];
    return (bin_idx & 1) ? packed_iq16_t(w.range(63, 32)) : packed_iq16_t(w.range(31, 0));
}

void run_az_fft_col(
    const packed_2iq16_t tile_col_buf[N_AZ / 2],
    const ap_int<8> row_exp_buf[N_AZ],
    ap_int<8> global_max_row_exp,
    fft24_cplx_t rd_col_out[N_AZ],
    ap_int<8> &az_fwd_exp
) {
#pragma HLS DATAFLOW
    hls::stream<fft24_cplx_t> in_strm("az_in_strm");
    hls::stream<fft24_cplx_t> out_strm("az_out_strm");
#pragma HLS STREAM variable=in_strm depth=64
#pragma HLS STREAM variable=out_strm depth=64

    unsigned blk_exp = 0;

PUSH_AZ_IN:
    for (int az = 0; az < N_AZ; ++az) {
#pragma HLS PIPELINE II=1
        packed_iq16_t w = read_2iq16_bin(tile_col_buf, az);
        ap_int<16> re_i, im_i;
        unpack_iq16(w, re_i, im_i);
        int shift = static_cast<int>(global_max_row_exp - row_exp_buf[az]);
        if (shift < 0) shift = 0;
        if (shift > 23) shift = 23;
        ap_int<24> re24 = (ap_int<24>(re_i) << 8) >> shift;
        ap_int<24> im24 = (ap_int<24>(im_i) << 8) >> shift;
        fft24_t rf = 0, imf = 0;
        rf.range(23, 0) = re24;
        imf.range(23, 0) = im24;
        in_strm.write(fft24_cplx_t(rf, imf));
    }

    hls::fft<K2AzFftConfig>(in_strm, out_strm, true, -1, -1, nullptr, &blk_exp);

PULL_AZ_OUT:
    for (int k = 0; k < N_AZ; ++k) {
#pragma HLS PIPELINE II=1
        rd_col_out[k] = out_strm.read();
    }
    az_fwd_exp = ap_int<8>(blk_exp);
}

void load_and_fft_tile_col(
    const axi128_t *interm_in,
    int r_tile_src,
    int slot,
    const ap_int<8> row_exp_buf[N_AZ],
    ap_int<8> global_max_row_exp,
    packed_2iq16_t rd_buf[RD_COLS][N_AZ / 2],
    ap_int<8> rd_col_exp[RD_COLS],
    ap_int<8> &slot_max_out
) {
    // Packed 2-bin-per-word tile buffer (8 URAMs at Size M instead of 16)
    packed_2iq16_t tile_cols[TILE_R][N_AZ / 2];
#pragma HLS BIND_STORAGE variable=tile_cols type=ram_2p impl=uram

    if (r_tile_src >= 0 && r_tile_src < NUM_R_TILES) {
    READ_AZ_TILES:
        for (int az_tile = 0; az_tile < NUM_AZ_TILES; ++az_tile) {
            const int tile_base = (az_tile * NUM_R_TILES + r_tile_src) * TILE_R * WORDS_PER_TILE_ROW;
        READ_TILE_RL:
            for (int rl = 0; rl < TILE_R; ++rl) {
            READ_TILE_AW:
                for (int aw = 0; aw < WORDS_PER_TILE_ROW; ++aw) {
#pragma HLS PIPELINE II=2
                    axi128_t beat = interm_in[tile_base + rl * WORDS_PER_TILE_ROW + aw];
                    int az_p0 = (az_tile * TILE_AZ + aw * 4) >> 1;
                    tile_cols[rl][az_p0] = beat.range(63, 0);
                    tile_cols[rl][az_p0 + 1] = beat.range(127, 64);
                }
            }
        }
    } else {
    ZERO_OOB_TILE:
        for (int rl = 0; rl < TILE_R; ++rl) {
            for (int kp = 0; kp < N_AZ / 2; ++kp) {
#pragma HLS PIPELINE II=1
                tile_cols[rl][kp] = 0;
            }
        }
    }

    fft24_cplx_t col_rd[N_AZ];
#pragma HLS BIND_STORAGE variable=col_rd type=ram_2p impl=bram

    ap_int<8> slot_max = -127;
FFT_16_COLS:
    for (int rl = 0; rl < TILE_R; ++rl) {
        const int dst_col = slot * TILE_R + rl;
        if (r_tile_src < 0 || r_tile_src >= NUM_R_TILES) {
            rd_col_exp[dst_col] = -127;
        ZERO_RD_COL:
            for (int kp = 0; kp < N_AZ / 2; ++kp) {
#pragma HLS PIPELINE II=1
                rd_buf[dst_col][kp] = 0;
            }
            continue;
        }

        ap_int<8> az_exp = 0;
        run_az_fft_col(tile_cols[rl], row_exp_buf, global_max_row_exp, col_rd, az_exp);

        ap_uint<24> max_mag = 0;
    FIND_RD_MAX:
        for (int k = 0; k < N_AZ; ++k) {
#pragma HLS PIPELINE II=1
            fft24_cplx_t v = col_rd[k];
            ap_int<24> ri = v.real().range(23, 0);
            ap_int<24> ii = v.imag().range(23, 0);
            ap_uint<24> ar = (ri < 0) ? ap_uint<24>(-ri) : ap_uint<24>(ri);
            ap_uint<24> ai = (ii < 0) ? ap_uint<24>(-ii) : ap_uint<24>(ii);
            ap_uint<24> m = (ar > ai) ? ar : ai;
            if (m > max_mag) max_mag = m;
        }
        int rshift = 0;
        if (max_mag > 0) {
            for (int s = 8; s >= 0; --s) {
#pragma HLS UNROLL
                if ((max_mag >> s) <= 32767) rshift = s;
            }
        }
        ap_int<8> col_e = az_exp + ap_int<8>(rshift);
        rd_col_exp[dst_col] = col_e;
        if (col_e > slot_max) slot_max = col_e;

    PACK_RD_COL:
        for (int kp = 0; kp < N_AZ / 2; ++kp) {
#pragma HLS PIPELINE II=1
            packed_2iq16_t pw = 0;
            for (int b = 0; b < 2; ++b) {
#pragma HLS UNROLL
                fft24_cplx_t v = col_rd[kp * 2 + b];
                ap_int<24> ri = v.real().range(23, 0);
                ap_int<24> ii = v.imag().range(23, 0);
                ap_int<24> rr = (rshift > 0) ? ap_int<24>((ri + (1 << (rshift - 1))) >> rshift) : ri;
                ap_int<24> ir = (rshift > 0) ? ap_int<24>((ii + (1 << (rshift - 1))) >> rshift) : ii;
                ap_int<16> rq = (rr > 32767) ? ap_int<16>(32767) : ((rr < -32768) ? ap_int<16>(-32768) : ap_int<16>(rr));
                ap_int<16> iq = (ir > 32767) ? ap_int<16>(32767) : ((ir < -32768) ? ap_int<16>(-32768) : ap_int<16>(ir));
                pw.range(b * 32 + 31, b * 32) = pack_iq16(rq, iq);
#ifndef __SYNTHESIS__
                if (g_dump.active && r_tile_src >= 0 && r_tile_src < NUM_R_TILES) {
                    int abs_r = r_tile_src * TILE_R + rl;
                    int az = kp * 2 + b;
                    double sc2 = g_dump.base_k1 * std::ldexp(1.0, static_cast<int>(global_max_row_exp + col_e) - 31);
                    g_dump.s2[static_cast<size_t>(az) * N_RANGE + abs_r] = std::complex<float>(
                        static_cast<float>(static_cast<double>(rq) * sc2),
                        static_cast<float>(static_cast<double>(iq) * sc2)
                    );
                }
#endif
            }
            rd_buf[dst_col][kp] = pw;
        }
    }
    slot_max_out = slot_max;
}

void rcmc_mf_stream(
    const packed_2iq16_t rd_buf[RD_COLS][N_AZ / 2],
    const ap_int<8> rd_col_exp[RD_COLS],
    int r_tile,
    int rl,
    int bulk_tile_off,
    int slot_prev,
    int slot_curr,
    int slot_next1,
    int slot_next2,
    int slot_next3,
    ap_int<8> col_ref_exp,
    const ap_int<16> rcmc_lut[RCMC_PHASES][RCMC_TAPS],
    const ap_int<16> w_az_lut[W_AZ_LUT_LEN],
    const ap_int<16> cos_lut[REF_LUT_DEPTH],
    const ap_int<16> sin_lut[REF_LUT_DEPTH],
    float f_dc,
    float ka,
    float r0,
    float prf,
    float inv_2vr_lam,
    float inv_dr,
    float doppler_bw,
    hls::stream<fft24_cplx_t> &az_mf_strm
) {
    const float df = prf / static_cast<float>(N_AZ);
    const float inv_prf = 1.0f / prf;
    const float half_bw = 0.5f * doppler_bw;
    const float inv_bw = 1.0f / doppler_bw;
    const float r0_over_dr = r0 * inv_dr;
    const float bulk_cols_f = static_cast<float>(bulk_tile_off * TILE_R);
    const float beta_c = f_dc * inv_2vr_lam;
    const float d_fdc = std::sqrt(1.0f - beta_c * beta_c);
    const float inv_ka0 = (d_fdc * d_fdc * d_fdc) / ka;
    const int curr_col_abs = r_tile * TILE_R + rl;

RCMC_MF_DOPPLER:
    for (int k = 0; k < N_AZ; ++k) {
#pragma HLS PIPELINE II=1
        float f_base = (k < (N_AZ / 2))
            ? (static_cast<float>(k) * df)
            : (static_cast<float>(k - N_AZ) * df);
        // General multi-PRF unwrapping around arbitrary f_dc
        float n_wrap = std::round((f_dc - f_base) * inv_prf);
        float f_dop = f_base + n_wrap * prf;

        // 1. Exact hyperbolic RCMC shift minus bulk tile offset
        float beta = f_dop * inv_2vr_lam;
        float u = beta * beta;
        // 1/sqrt(1 - u) - 1 = 0.5*u + 0.375*u^2 + 0.3125*u^3 (accurate < 1e-8 for all SAR squints)
        float mig_frac = 0.5f * u + 0.375f * (u * u);
        float shift_f = r0_over_dr * mig_frac - bulk_cols_f;
        int i_floor = static_cast<int>(std::floor(shift_f));
        float mu = shift_f - static_cast<float>(i_floor);
        int phase_idx = static_cast<int>(mu * static_cast<float>(RCMC_PHASES) + 0.5f);
        if (phase_idx >= RCMC_PHASES) {
            phase_idx = 0;
            i_floor += 1;
        }

        // 2. 8-tap complex MAC across rolling 5-tile window (-16 .. +63 relative to curr tile start)
        ap_int<36> acc_re = 0;
        ap_int<36> acc_im = 0;
    RCMC_8_TAPS:
        for (int t = 0; t < RCMC_TAPS; ++t) {
#pragma HLS UNROLL
            int k_off = t - 3;
            int rel_col = rl + i_floor + k_off;
            int abs_col = curr_col_abs + bulk_tile_off * TILE_R + i_floor + k_off;
            ap_int<16> sr = 0;
            ap_int<16> si = 0;
            ap_int<8> tap_exp = col_ref_exp;
            if (abs_col >= 0 && abs_col < N_RANGE && rel_col >= -TILE_R && rel_col < 4 * TILE_R) {
                int slot_sel = slot_curr;
                int local_r = rel_col;
                if (rel_col < 0) {
                    slot_sel = slot_prev;
                    local_r = rel_col + TILE_R;
                } else if (rel_col < TILE_R) {
                    slot_sel = slot_curr;
                    local_r = rel_col;
                } else if (rel_col < 2 * TILE_R) {
                    slot_sel = slot_next1;
                    local_r = rel_col - TILE_R;
                } else if (rel_col < 3 * TILE_R) {
                    slot_sel = slot_next2;
                    local_r = rel_col - 2 * TILE_R;
                } else {
                    slot_sel = slot_next3;
                    local_r = rel_col - 3 * TILE_R;
                }
                int buf_col = slot_sel * TILE_R + local_r;
                packed_iq16_t samp = read_2iq16_bin(rd_buf[buf_col], k);
                unpack_iq16(samp, sr, si);
                tap_exp = rd_col_exp[buf_col];
            }
            int d_exp = static_cast<int>(col_ref_exp - tap_exp);
            if (d_exp < 0) d_exp = 0;
            if (d_exp > 16) d_exp = 16;
            ap_int<16> sr_al = sr >> d_exp;
            ap_int<16> si_al = si >> d_exp;
            ap_int<16> w_c = rcmc_lut[phase_idx][t];
            acc_re += ap_int<32>(sr_al) * ap_int<32>(w_c);
            acc_im += ap_int<32>(si_al) * ap_int<32>(w_c);
        }

        ap_int<24> rcmc_re24 = ap_int<24>(acc_re >> 7);
        ap_int<24> rcmc_im24 = ap_int<24>(acc_im >> 7);

        // 3. Beam-center squint-aware azimuth matched filter
        float f_rel = f_dop - f_dc;
        ap_int<16> h_re16 = 0;
        ap_int<16> h_im16 = 0;
        if (f_rel >= -half_bw && f_rel <= half_bw) {
            float u_w = f_rel * inv_bw + 0.5f;
            if (u_w < 0.0f) u_w = 0.0f;
            if (u_w > 1.0f) u_w = 1.0f;
            float w_pos = u_w * static_cast<float>(W_AZ_LUT_LEN - 1);
            int wi0 = static_cast<int>(w_pos);
            if (wi0 >= W_AZ_LUT_LEN - 1) wi0 = W_AZ_LUT_LEN - 2;
            float w_frac = w_pos - static_cast<float>(wi0);
            float w0 = static_cast<float>(w_az_lut[wi0]);
            float w1 = static_cast<float>(w_az_lut[wi0 + 1]);
            float w_val = w0 + w_frac * (w1 - w0);

            // Cancellation-free hyperbolic phase (cycles) matching golden phase_hyp
            float d_f = std::sqrt(1.0f - u);
            float d_sum = d_f + d_fdc;
            float cyc = -(f_rel * f_rel * inv_ka0) *
                (1.0f / d_sum + (beta_c * (beta + beta_c)) / (d_fdc * d_sum * d_sum));
            float cyc_frac = cyc - std::floor(cyc);
            float lut_pos = cyc_frac * static_cast<float>(REF_LUT_DEPTH);
            int pi0 = static_cast<int>(lut_pos) & (REF_LUT_DEPTH - 1);
            int pi1 = (pi0 + 1) & (REF_LUT_DEPTH - 1);
            float p_frac = lut_pos - std::floor(lut_pos);

            float c0 = static_cast<float>(cos_lut[pi0]);
            float c1 = static_cast<float>(cos_lut[pi1]);
            float s0 = static_cast<float>(sin_lut[pi0]);
            float s1 = static_cast<float>(sin_lut[pi1]);
            float cos_v = c0 + p_frac * (c1 - c0);
            float sin_v = s0 + p_frac * (s1 - s0);

            h_re16 = static_cast<ap_int<16>>((w_val * cos_v) * (1.0f / 65536.0f));
            h_im16 = static_cast<ap_int<16>>((w_val * sin_v) * (1.0f / 65536.0f));
        }

        ap_int<40> prod_re = ap_int<40>(rcmc_re24) * ap_int<40>(h_re16) - ap_int<40>(rcmc_im24) * ap_int<40>(h_im16);
        ap_int<40> prod_im = ap_int<40>(rcmc_re24) * ap_int<40>(h_im16) + ap_int<40>(rcmc_im24) * ap_int<40>(h_re16);

        fft24_t y_re = 0, y_im = 0;
        y_re.range(23, 0) = ap_int<24>(prod_re >> 14);
        y_im.range(23, 0) = ap_int<24>(prod_im >> 14);
#ifndef __SYNTHESIS__
        if (g_dump.active) {
            int s3_exp = g_dump.global_max_row_exp + static_cast<int>(col_ref_exp);
            double sc3 = g_dump.base_k1 * std::ldexp(1.0, s3_exp - 38);
            g_dump.s3[static_cast<size_t>(k) * N_RANGE + curr_col_abs] = std::complex<float>(
                static_cast<float>(static_cast<double>(rcmc_re24) * sc3),
                static_cast<float>(static_cast<double>(rcmc_im24) * sc3)
            );
            ap_int<24> yre_i = y_re.range(23, 0);
            ap_int<24> yim_i = y_im.range(23, 0);
            double sc4 = (g_dump.base_k1 / g_dump.n_ap) * std::ldexp(1.0, s3_exp - 37);
            g_dump.s4[static_cast<size_t>(k) * N_RANGE + curr_col_abs] = std::complex<float>(
                static_cast<float>(static_cast<double>(yre_i) * sc4),
                static_cast<float>(static_cast<double>(yim_i) * sc4)
            );
        }
#endif
        az_mf_strm.write(fft24_cplx_t(y_re, y_im));
    }
}

void run_az_ifft_col(
    const packed_2iq16_t rd_buf[RD_COLS][N_AZ / 2],
    const ap_int<8> rd_col_exp[RD_COLS],
    int r_tile,
    int rl,
    int bulk_tile_off,
    int slot_prev,
    int slot_curr,
    int slot_next1,
    int slot_next2,
    int slot_next3,
    ap_int<8> col_ref_exp,
    const ap_int<16> rcmc_lut[RCMC_PHASES][RCMC_TAPS],
    const ap_int<16> w_az_lut[W_AZ_LUT_LEN],
    const ap_int<16> cos_lut[REF_LUT_DEPTH],
    const ap_int<16> sin_lut[REF_LUT_DEPTH],
    float f_dc,
    float ka,
    float r0,
    float prf,
    float inv_2vr_lam,
    float inv_dr,
    float doppler_bw,
    fft24_cplx_t img_col_out[N_AZ],
    ap_int<8> &az_inv_exp
) {
#pragma HLS DATAFLOW
    hls::stream<fft24_cplx_t> az_mf_strm("az_mf_strm");
    hls::stream<fft24_cplx_t> img_strm("img_strm");
#pragma HLS STREAM variable=az_mf_strm depth=64
#pragma HLS STREAM variable=img_strm depth=64

    unsigned blk_exp = 0;

    rcmc_mf_stream(
        rd_buf, rd_col_exp, r_tile, rl, bulk_tile_off,
        slot_prev, slot_curr, slot_next1, slot_next2, slot_next3, col_ref_exp,
        rcmc_lut, w_az_lut, cos_lut, sin_lut,
        f_dc, ka, r0, prf, inv_2vr_lam, inv_dr, doppler_bw, az_mf_strm
    );

    hls::fft<K2AzFftConfig>(az_mf_strm, img_strm, false, -1, -1, nullptr, &blk_exp);

PULL_IMG_OUT:
    for (int az = 0; az < N_AZ; ++az) {
#pragma HLS PIPELINE II=1
        img_col_out[az] = img_strm.read();
    }
    az_inv_exp = ap_int<8>(blk_exp);
}

} // namespace

void k2_azimuth_focus(
    const axi128_t *interm_in,
    const ap_int<8> *row_exp_in,
    const ap_int<16> *rcmc_lut_in,
    const ap_int<16> *w_az_lut_in,
    hls::stream<range_param_t> &param_in,
    float prf,
    float inv_2vr_lam,
    float inv_dr,
    float doppler_bw,
    int bulk_rcm_bins,
    axi128_t *img_out,
    ap_int<8> *col_exp_out
) {
#pragma HLS INTERFACE m_axi port=interm_in offset=slave bundle=gmem_interm depth=TOTAL_INTERM_WORDS max_read_burst_length=256
#pragma HLS INTERFACE m_axi port=row_exp_in offset=slave bundle=gmem_exp depth=N_AZ max_read_burst_length=64
#pragma HLS INTERFACE m_axi port=rcmc_lut_in offset=slave bundle=gmem_lut depth=256 max_read_burst_length=64
#pragma HLS INTERFACE m_axi port=w_az_lut_in offset=slave bundle=gmem_lut depth=256 max_read_burst_length=64
#pragma HLS INTERFACE axis port=param_in
#pragma HLS INTERFACE m_axi port=img_out offset=slave bundle=gmem_img depth=TOTAL_INTERM_WORDS max_write_burst_length=64
#pragma HLS INTERFACE m_axi port=col_exp_out offset=slave bundle=gmem_cexp depth=N_RANGE max_write_burst_length=64
#pragma HLS INTERFACE s_axilite port=interm_in
#pragma HLS INTERFACE s_axilite port=row_exp_in
#pragma HLS INTERFACE s_axilite port=rcmc_lut_in
#pragma HLS INTERFACE s_axilite port=w_az_lut_in
#pragma HLS INTERFACE s_axilite port=prf
#pragma HLS INTERFACE s_axilite port=inv_2vr_lam
#pragma HLS INTERFACE s_axilite port=inv_dr
#pragma HLS INTERFACE s_axilite port=doppler_bw
#pragma HLS INTERFACE s_axilite port=bulk_rcm_bins
#pragma HLS INTERFACE s_axilite port=img_out
#pragma HLS INTERFACE s_axilite port=col_exp_out
#pragma HLS INTERFACE s_axilite port=return

    // Rolling 5-tile Range-Doppler buffer: 80 cols x (N_AZ/2) x 64b -> 40 URAMs at Size M
    packed_2iq16_t rd_buf[RD_COLS][N_AZ / 2];
#pragma HLS BIND_STORAGE variable=rd_buf type=ram_2p impl=uram
#pragma HLS ARRAY_PARTITION variable=rd_buf cyclic factor=8 dim=1

    ap_int<8> rd_col_exp[RD_COLS];
#pragma HLS ARRAY_PARTITION variable=rd_col_exp complete

    ap_int<8> row_exp_buf[N_AZ];
    range_param_t params_buf[N_RANGE];

    ap_int<16> rcmc_lut[RCMC_PHASES][RCMC_TAPS];
#pragma HLS ARRAY_PARTITION variable=rcmc_lut complete dim=2
    ap_int<16> w_az_lut[W_AZ_LUT_LEN];
    ap_int<16> cos_lut[REF_LUT_DEPTH];
    ap_int<16> sin_lut[REF_LUT_DEPTH];

    ap_int<8> global_max_row_exp = -127;
LOAD_ROW_EXP:
    for (int az = 0; az < N_AZ; ++az) {
#pragma HLS PIPELINE II=1
        ap_int<8> e = row_exp_in[az];
        row_exp_buf[az] = e;
        if (e > global_max_row_exp) global_max_row_exp = e;
    }

#ifndef __SYNTHESIS__
    g_dump.active = false;
    if (const char *dump_dir = std::getenv("RDA_DUMP_STAGES_DIR")) {
        std::string dir(dump_dir);
        std::ifstream ifs(dir + "/hls_dump_scales.txt");
        if (ifs >> g_dump.base_k1 >> g_dump.n_ap) {
            g_dump.active = true;
            g_dump.out_dir = dir;
            g_dump.global_max_row_exp = static_cast<int>(global_max_row_exp);
            const size_t n_tot = static_cast<size_t>(N_AZ) * static_cast<size_t>(N_RANGE);
            g_dump.s2.assign(n_tot, std::complex<float>(0.0f, 0.0f));
            g_dump.s3.assign(n_tot, std::complex<float>(0.0f, 0.0f));
            g_dump.s4.assign(n_tot, std::complex<float>(0.0f, 0.0f));
        }
    }
#endif

LOAD_PARAM_STRM:
    for (int r = 0; r < N_RANGE; ++r) {
#pragma HLS PIPELINE II=1
        params_buf[r] = param_in.read();
    }

LOAD_RCMC_LUT:
    for (int p = 0; p < RCMC_PHASES; ++p) {
        for (int t = 0; t < RCMC_TAPS; ++t) {
#pragma HLS PIPELINE II=1
            rcmc_lut[p][t] = rcmc_lut_in[p * RCMC_TAPS + t];
        }
    }
LOAD_WAZ_LUT:
    for (int i = 0; i < W_AZ_LUT_LEN; ++i) {
#pragma HLS PIPELINE II=1
        w_az_lut[i] = w_az_lut_in[i];
    }
INIT_SINCOS_LUT:
    for (int i = 0; i < REF_LUT_DEPTH; ++i) {
#pragma HLS PIPELINE II=1
        float ang = (2.0f * 3.14159265358979323846f) * static_cast<float>(i) / static_cast<float>(REF_LUT_DEPTH);
        float c = std::cos(ang) * 32768.0f;
        float s = std::sin(ang) * 32768.0f;
        cos_lut[i] = static_cast<ap_int<16>>(c > 32767.0f ? 32767.0f : c);
        sin_lut[i] = static_cast<ap_int<16>>(s > 32767.0f ? 32767.0f : s);
    }

    const int bulk_tile_off = (bulk_rcm_bins > 0) ? (bulk_rcm_bins / TILE_R) : 0;

    ap_int<8> slot_max_exp[RD_SLOTS];
#pragma HLS ARRAY_PARTITION variable=slot_max_exp complete
    for (int s = 0; s < RD_SLOTS; ++s) {
#pragma HLS UNROLL
        slot_max_exp[s] = -127;
    }

    // Prime slots 0, 1, 2 (curr, next1, next2) starting at bulk_tile_off
    load_and_fft_tile_col(interm_in, bulk_tile_off + 0, 0, row_exp_buf, global_max_row_exp, rd_buf, rd_col_exp, slot_max_exp[0]);
    load_and_fft_tile_col(interm_in, bulk_tile_off + 1, 1, row_exp_buf, global_max_row_exp, rd_buf, rd_col_exp, slot_max_exp[1]);
    load_and_fft_tile_col(interm_in, bulk_tile_off + 2, 2, row_exp_buf, global_max_row_exp, rd_buf, rd_col_exp, slot_max_exp[2]);

    fft24_cplx_t img_col[N_AZ];
#pragma HLS BIND_STORAGE variable=img_col type=ram_2p impl=bram
    // Packed output strip (8 URAMs at Size M)
    packed_2iq16_t tile_out_cols[TILE_R][N_AZ / 2];
#pragma HLS BIND_STORAGE variable=tile_out_cols type=ram_2p impl=uram

    int slot_curr  = 0;
    int slot_prev  = 4;
    int slot_next1 = 1;
    int slot_next2 = 2;
    int slot_next3 = 3;

PROCESS_R_TILES:
    for (int r_tile = 0; r_tile < NUM_R_TILES; ++r_tile) {
        // Load slot_next3 ahead (r_tile + 3 + bulk_tile_off)
        load_and_fft_tile_col(
            interm_in, bulk_tile_off + r_tile + 3, slot_next3,
            row_exp_buf, global_max_row_exp, rd_buf, rd_col_exp, slot_max_exp[slot_next3]
        );

        ap_int<8> e0 = slot_max_exp[slot_curr];
        ap_int<8> e1 = slot_max_exp[slot_next1];
        ap_int<8> e2 = slot_max_exp[slot_next2];
        ap_int<8> e3 = slot_max_exp[slot_next3];
        ap_int<8> ep = (r_tile > 0) ? slot_max_exp[slot_prev] : ap_int<8>(-127);
        ap_int<8> m01 = (e0 > e1) ? e0 : e1;
        ap_int<8> m23 = (e2 > e3) ? e2 : e3;
        ap_int<8> m03 = (m01 > m23) ? m01 : m23;
        ap_int<8> tile_ref_exp = (m03 > ep) ? m03 : ep;

    FOCUS_16_COLS:
        for (int rl = 0; rl < TILE_R; ++rl) {
            int abs_r = r_tile * TILE_R + rl;
            range_param_t rp = params_buf[abs_r];
            ap_int<8> az_inv_exp = 0;

            run_az_ifft_col(
                rd_buf, rd_col_exp, r_tile, rl, bulk_tile_off,
                slot_prev, slot_curr, slot_next1, slot_next2, slot_next3, tile_ref_exp,
                rcmc_lut, w_az_lut, cos_lut, sin_lut,
                rp.f_dc, rp.ka, rp.r0, prf, inv_2vr_lam, inv_dr, doppler_bw,
                img_col, az_inv_exp
            );

            ap_uint<24> max_mag = 0;
        FIND_IMG_MAX:
            for (int az = 0; az < N_AZ; ++az) {
#pragma HLS PIPELINE II=1
                fft24_cplx_t v = img_col[az];
                ap_int<24> ri = v.real().range(23, 0);
                ap_int<24> ii = v.imag().range(23, 0);
                ap_uint<24> ar = (ri < 0) ? ap_uint<24>(-ri) : ap_uint<24>(ri);
                ap_uint<24> ai = (ii < 0) ? ap_uint<24>(-ii) : ap_uint<24>(ii);
                ap_uint<24> m = (ar > ai) ? ar : ai;
                if (m > max_mag) max_mag = m;
            }
            int rshift = 0;
            if (max_mag > 0) {
                for (int s = 8; s >= 0; --s) {
#pragma HLS UNROLL
                    if ((max_mag >> s) <= 32767) rshift = s;
                }
            }
            col_exp_out[abs_r] = global_max_row_exp + tile_ref_exp + az_inv_exp + ap_int<8>(rshift);

        PACK_IMG_COL:
            for (int kp = 0; kp < N_AZ / 2; ++kp) {
#pragma HLS PIPELINE II=1
                packed_2iq16_t pw = 0;
                for (int b = 0; b < 2; ++b) {
#pragma HLS UNROLL
                    fft24_cplx_t v = img_col[kp * 2 + b];
                    ap_int<24> ri = v.real().range(23, 0);
                    ap_int<24> ii = v.imag().range(23, 0);
                    ap_int<24> rr = (rshift > 0) ? ap_int<24>((ri + (1 << (rshift - 1))) >> rshift) : ri;
                    ap_int<24> ir = (rshift > 0) ? ap_int<24>((ii + (1 << (rshift - 1))) >> rshift) : ii;
                    ap_int<16> rq = (rr > 32767) ? ap_int<16>(32767) : ((rr < -32768) ? ap_int<16>(-32768) : ap_int<16>(rr));
                    ap_int<16> iq = (ir > 32767) ? ap_int<16>(32767) : ((ir < -32768) ? ap_int<16>(-32768) : ap_int<16>(ir));
                    pw.range(b * 32 + 31, b * 32) = pack_iq16(rq, iq);
                }
                tile_out_cols[rl][kp] = pw;
            }
        }

    WRITE_IMG_LINES:
        for (int az = 0; az < N_AZ; ++az) {
            const int row_base = az * WORDS_PER_RANGE_LINE + r_tile * (TILE_R / 4);
        WRITE_IMG_BEATS:
            for (int w = 0; w < TILE_R / 4; ++w) {
#pragma HLS PIPELINE II=1
                axi128_t beat = 0;
                for (int s = 0; s < 4; ++s) {
#pragma HLS UNROLL
                    beat.range(s * 32 + 31, s * 32) = read_2iq16_bin(tile_out_cols[w * 4 + s], az);
                }
                img_out[row_base + w] = beat;
            }
        }

        slot_prev  = slot_curr;
        slot_curr  = slot_next1;
        slot_next1 = slot_next2;
        slot_next2 = slot_next3;
        slot_next3 = (slot_next3 == (RD_SLOTS - 1)) ? 0 : (slot_next3 + 1);
    }

#ifndef __SYNTHESIS__
    if (g_dump.active) {
        write_cplx_bin(g_dump.out_dir + "/hls_stage2_az_fft_f32.bin", g_dump.s2);
        write_cplx_bin(g_dump.out_dir + "/hls_stage3_rcmc_f32.bin", g_dump.s3);
        write_cplx_bin(g_dump.out_dir + "/hls_stage4_az_comp_f32.bin", g_dump.s4);
        g_dump.active = false;
    }
#endif
}
