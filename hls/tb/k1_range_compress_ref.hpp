#ifndef K1_RANGE_COMPRESS_REF_HPP
#define K1_RANGE_COMPRESS_REF_HPP

#include "rda_params.hpp"
#include <complex>

// Float reference kernel for A/B testbench verification (Section 8; not synthesized)
void k1_range_compress_ref(
    const std::complex<float> *raw_in,
    const std::complex<float> *hr_in,
    std::complex<float> *interm_tiled_out
);

#endif // K1_RANGE_COMPRESS_REF_HPP
