#ifndef K1_RANGE_COMPRESS_HPP
#define K1_RANGE_COMPRESS_HPP

#include "rda_params.hpp"

void k1_range_compress(
    const axi128_t *raw_in,
    const packed_hr24_t *hr_in,
    axi128_t *interm_out,
    ap_int<8> *row_exp_out
);

#endif // K1_RANGE_COMPRESS_HPP
