#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "../kernels/k3_param_loader.hpp"

static bool read_bin_f32(const std::string &path, std::vector<float> &dst) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    ifs.read(reinterpret_cast<char *>(dst.data()), static_cast<std::streamsize>(dst.size() * sizeof(float)));
    return ifs.good() || ifs.eof();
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
        vec_dir = vec_root + "/S_S-C";
    }
    std::vector<float> fdc(N_RANGE), ka(N_RANGE), r0(N_RANGE);
    if (!read_bin_f32(vec_dir + "/fdc_f32.bin", fdc) ||
        !read_bin_f32(vec_dir + "/ka_f32.bin", ka) ||
        !read_bin_f32(vec_dir + "/r0_f32.bin", r0)) {
        std::cerr << "FAIL: cannot read parameter vectors" << std::endl;
        return 1;
    }

    hls::stream<range_param_t> param_out("param_out");
    k3_param_loader(fdc.data(), ka.data(), r0.data(), param_out);

    for (int r = 0; r < N_RANGE; ++r) {
        range_param_t pkt = param_out.read();
        if (std::fabs(pkt.f_dc - fdc[r]) > 1e-6f ||
            std::fabs(pkt.ka - ka[r]) > 1e-4f ||
            std::fabs(pkt.r0 - r0[r]) > 1e-2f) {
            std::cerr << "FAIL at r=" << r << std::endl;
            return 1;
        }
    }
    std::cout << "K3 param loader verified " << N_RANGE << " range bins. PASS" << std::endl;
    return 0;
}
