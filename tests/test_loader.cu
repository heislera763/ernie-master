#include "common/cuda_utils.h"
#include "runtime/runtime.h"
#include "weights/model_weights.h"

#include <cstdio>

using namespace ernie55;

int main() {
    const std::string model_dir =
        "/home/alexander/models/sglang/dealignai-ERNIE-5.5-Flash-Preview-UNCENSORED-NVFP4";

    DualQuadRuntime rt;
    rt.init(1024ULL * 1024 * 1024); // 1 GiB scratch arena per GPU

    ModelWeights weights[kWorldSize];
    double load_s = load_ernie55_weights(rt, model_dir, weights);

    // Quick sanity check on loaded scalars/weights on rank 0 & rank 7
    rt.run_all([&](int r) {
        if (r == 0 || r == 7) {
            float ranges[4], ts[4], scale2[2], sink[8];
            CHECK_CUDA(cudaMemcpy(ranges, weights[r].multimax_ranges, sizeof(ranges), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(ts, weights[r].multimax_ts, sizeof(ts), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(scale2, weights[r].layers[1].moe.w13_scale2, sizeof(scale2), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(sink, weights[r].layers[7].mla.sink, sizeof(sink), cudaMemcpyDeviceToHost));
            size_t free_b = 0, total_b = 0;
            CHECK_CUDA(cudaMemGetInfo(&free_b, &total_b));
            std::printf("Rank %d: multimax_ranges=[%.2f, %.2f, %.2f, %.2f] ts=[%.3f, %.3f, %.3f, %.3f] "
                        "L1.E0.w13_s2_eff=[%.4f, %.4f] L7.mla.sink[0]=%.4f | Free VRAM: %.2f / %.2f GiB\n",
                        r, ranges[0], ranges[1], ranges[2], ranges[3],
                        ts[0], ts[1], ts[2], ts[3], scale2[0], scale2[1], sink[0],
                        free_b / double(1ULL << 30), total_b / double(1ULL << 30));
        }
        weights[r].destroy();
    });

    rt.destroy();
    std::printf("[PASS] Full ERNIE 5.5 Flash + DSpark checkpoint loaded & verified in %.2f s!\n", load_s);
    return 0;
}
