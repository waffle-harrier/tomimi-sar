#include "k1_range_compress.hpp"
#include <hls_fft.h>
#include <hls_stream.h>

namespace {

struct K1RangeFftConfig : hls::ip_fft::params_t {
    static const unsigned input_width = 24;
    static const unsigned output_width = 24;
    static const unsigned log2_transform_length = LOG2_N_RANGE;
    static const bool run_time_configurable_transform_length = false;
    static const unsigned channels = 1;
    static const unsigned implementation_options = hls::ip_fft::pipelined_streaming_io;
    static const unsigned phase_factor_width = 24;
    static const unsigned output_ordering = hls::ip_fft::natural_order;
    static const unsigned scaling_options = hls::ip_fft::block_floating_point;
    static const unsigned rounding_modes = hls::ip_fft::convergent_rounding;
    static const bool ovflo = false;
};

void load_hr(
    const packed_hr24_t *hr_in,
    fft24_cplx_t hr_buf[N_RANGE]
) {
LOAD_HR_LOOP:
    for (int k = 0; k < N_RANGE; ++k) {
#pragma HLS PIPELINE II=1
        packed_hr24_t w = hr_in[k];
        fft24_t re, im;
        re.range(23, 0) = w.range(23, 0);
        im.range(23, 0) = w.range(55, 32);
        hr_buf[k] = fft24_cplx_t(re, im);
    }
}

void read_raw_line(
    const axi128_t *raw_in,
    int az_idx,
    hls::stream<fft24_cplx_t> &out_strm
) {
    const int base = az_idx * WORDS_PER_RANGE_LINE;
READ_RAW_WORDS:
    for (int w = 0; w < WORDS_PER_RANGE_LINE; ++w) {
#pragma HLS PIPELINE II=4
        axi128_t beat = raw_in[base + w];
        for (int s = 0; s < 4; ++s) {
            ap_int<16> re_i = ap_int<16>(beat.range(s * 32 + 15, s * 32));
            ap_int<16> im_i = ap_int<16>(beat.range(s * 32 + 31, s * 32 + 16));
            fft24_t re_f = 0;
            fft24_t im_f = 0;
            re_f.range(23, 8) = re_i;
            im_f.range(23, 8) = im_i;
            out_strm.write(fft24_cplx_t(re_f, im_f));
        }
    }
}

void multiply_hr_stream(
    hls::stream<fft24_cplx_t> &spec_strm,
    const fft24_cplx_t hr_buf[N_RANGE],
    hls::stream<fft24_cplx_t> &mul_strm
) {
MUL_HR_LOOP:
    for (int k = 0; k < N_RANGE; ++k) {
#pragma HLS PIPELINE II=1
        fft24_cplx_t x = spec_strm.read();
        fft24_cplx_t h = hr_buf[k];
        // Complex multiply; (x * h) in [-2, 2) -> scale by 0.5 to prevent saturation in fft24_t [-1, 1)
        ap_fixed<26, 2, AP_RND_CONV, AP_SAT> xr = x.real();
        ap_fixed<26, 2, AP_RND_CONV, AP_SAT> xi = x.imag();
        ap_fixed<26, 2, AP_RND_CONV, AP_SAT> hr_r = h.real();
        ap_fixed<26, 2, AP_RND_CONV, AP_SAT> hr_i = h.imag();
        ap_fixed<48, 3> pr = xr * hr_r - xi * hr_i;
        ap_fixed<48, 3> pi = xr * hr_i + xi * hr_r;
        fft24_t yr = pr >> 1;
        fft24_t yi = pi >> 1;
        mul_strm.write(fft24_cplx_t(yr, yi));
    }
}

void process_one_range_line(
    const axi128_t *raw_in,
    int az_idx,
    const fft24_cplx_t hr_buf[N_RANGE],
    fft24_cplx_t line_buf[N_RANGE],
    ap_int<8> &total_blk_exp
) {
#pragma HLS DATAFLOW
    hls::stream<fft24_cplx_t> raw_strm("raw_strm");
    hls::stream<fft24_cplx_t> spec_strm("spec_strm");
    hls::stream<fft24_cplx_t> mul_strm("mul_strm");
    hls::stream<fft24_cplx_t> rc_strm("rc_strm");
#pragma HLS STREAM variable=raw_strm depth=64
#pragma HLS STREAM variable=spec_strm depth=64
#pragma HLS STREAM variable=mul_strm depth=64
#pragma HLS STREAM variable=rc_strm depth=64

    unsigned exp_fwd = 0;
    unsigned exp_inv = 0;

    read_raw_line(raw_in, az_idx, raw_strm);
    hls::fft<K1RangeFftConfig>(raw_strm, spec_strm, true, -1, -1, nullptr, &exp_fwd);
    multiply_hr_stream(spec_strm, hr_buf, mul_strm);
    hls::fft<K1RangeFftConfig>(mul_strm, rc_strm, false, -1, -1, nullptr, &exp_inv);

STORE_LINE_LOOP:
    for (int k = 0; k < N_RANGE; ++k) {
#pragma HLS PIPELINE II=1
        line_buf[k] = rc_strm.read();
    }
    total_blk_exp = ap_int<8>(exp_fwd + exp_inv);
}

} // namespace

void k1_range_compress(
    const axi128_t *raw_in,
    const packed_hr24_t *hr_in,
    axi128_t *interm_out,
    ap_int<8> *row_exp_out
) {
#pragma HLS INTERFACE m_axi port=raw_in offset=slave bundle=gmem_raw depth=TOTAL_INTERM_WORDS max_read_burst_length=64
#pragma HLS INTERFACE m_axi port=hr_in offset=slave bundle=gmem_hr depth=N_RANGE max_read_burst_length=64
#pragma HLS INTERFACE m_axi port=interm_out offset=slave bundle=gmem_interm depth=TOTAL_INTERM_WORDS max_write_burst_length=256
#pragma HLS INTERFACE m_axi port=row_exp_out offset=slave bundle=gmem_exp depth=N_AZ max_write_burst_length=64
#pragma HLS INTERFACE s_axilite port=raw_in
#pragma HLS INTERFACE s_axilite port=hr_in
#pragma HLS INTERFACE s_axilite port=interm_out
#pragma HLS INTERFACE s_axilite port=row_exp_out
#pragma HLS INTERFACE s_axilite port=return

    fft24_cplx_t hr_buf[N_RANGE];
#pragma HLS BIND_STORAGE variable=hr_buf type=ram_2p impl=bram

    // On-chip strip buffer for 64 azimuth lines x N_RANGE -> 16 URAMs at Size M (512 KiB)
    packed_iq16_t strip_buf[TILE_AZ][N_RANGE];
#pragma HLS BIND_STORAGE variable=strip_buf type=ram_2p impl=uram

    fft24_cplx_t line_buf[N_RANGE];
#pragma HLS BIND_STORAGE variable=line_buf type=ram_2p impl=bram

    load_hr(hr_in, hr_buf);

AZ_TILE_LOOP:
    for (int az_tile = 0; az_tile < NUM_AZ_TILES; ++az_tile) {
        ap_int<8> strip_exp[TILE_AZ];
        ap_int<8> max_strip_exp = -127;

    COMPUTE_STRIP_LINES:
        for (int al = 0; al < TILE_AZ; ++al) {
            int az_idx = az_tile * TILE_AZ + al;
            ap_int<8> blk_exp = 0;
            process_one_range_line(raw_in, az_idx, hr_buf, line_buf, blk_exp);

            // Find peak magnitude on this range-compressed line for per-line BFP packing
            ap_uint<24> max_mag = 0;
        FIND_MAX_LOOP:
            for (int r = 0; r < N_RANGE; ++r) {
#pragma HLS PIPELINE II=1
                fft24_cplx_t v = line_buf[r];
                ap_int<24> ri = v.real().range(23, 0);
                ap_int<24> ii = v.imag().range(23, 0);
                ap_uint<24> ar = (ri < 0) ? ap_uint<24>(-ri) : ap_uint<24>(ri);
                ap_uint<24> ai = (ii < 0) ? ap_uint<24>(-ii) : ap_uint<24>(ii);
                ap_uint<24> m = (ar > ai) ? ar : ai;
                if (m > max_mag) {
                    max_mag = m;
                }
            }

            // Compute right-shift in [0..8] so max_mag >> rshift fits signed 16-bit [-32768, 32767]
            int rshift = 0;
            if (max_mag > 0) {
                for (int s = 8; s >= 0; --s) {
#pragma HLS UNROLL
                    if ((max_mag >> s) <= 32767) {
                        rshift = s;
                    }
                }
            }
            // Total exponent relative to input int16 scale * hr_scale:
            // line_buf raw integer bits = fft24_t * 2^23, shifted down by rshift -> 2^(blk_exp + rshift)
            ap_int<8> line_exp = blk_exp + ap_int<8>(rshift);
            strip_exp[al] = line_exp;
            row_exp_out[az_idx] = line_exp;

        PACK_STRIP_LOOP:
            for (int r = 0; r < N_RANGE; ++r) {
#pragma HLS PIPELINE II=1
                fft24_cplx_t v = line_buf[r];
                ap_int<24> ri = v.real().range(23, 0);
                ap_int<24> ii = v.imag().range(23, 0);
                ap_int<24> r_round = (rshift > 0) ? ap_int<24>((ri + (1 << (rshift - 1))) >> rshift) : ri;
                ap_int<24> i_round = (rshift > 0) ? ap_int<24>((ii + (1 << (rshift - 1))) >> rshift) : ii;
                ap_int<16> rq = (r_round > 32767) ? ap_int<16>(32767) : ((r_round < -32768) ? ap_int<16>(-32768) : ap_int<16>(r_round));
                ap_int<16> iq = (i_round > 32767) ? ap_int<16>(32767) : ((i_round < -32768) ? ap_int<16>(-32768) : ap_int<16>(i_round));
                strip_buf[al][r] = pack_iq16(rq, iq);
            }
        }

        // Corner-turn tiled write: TILE_R (16) range x TILE_AZ (64) azimuth per tile
    WRITE_R_TILES:
        for (int rt = 0; rt < NUM_R_TILES; ++rt) {
            const int tile_base = (az_tile * NUM_R_TILES + rt) * TILE_R * WORDS_PER_TILE_ROW;
        WRITE_TILE_ROWS:
            for (int rl = 0; rl < TILE_R; ++rl) {
                const int r = rt * TILE_R + rl;
            WRITE_TILE_BEATS:
                for (int aw = 0; aw < WORDS_PER_TILE_ROW; ++aw) {
#pragma HLS PIPELINE II=1
                    axi128_t beat = 0;
                    for (int s = 0; s < 4; ++s) {
#pragma HLS UNROLL
                        beat.range(s * 32 + 31, s * 32) = strip_buf[aw * 4 + s][r];
                    }
                    interm_out[tile_base + rl * WORDS_PER_TILE_ROW + aw] = beat;
                }
            }
        }
    }
}
