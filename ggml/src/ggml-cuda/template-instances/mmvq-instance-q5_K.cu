#include "../mmvq-templates.cuh"

void mul_mat_vec_q5_K_q8_1_cuda(const mmvq_args & args, cudaStream_t stream) {
    // For large dense multi-column projections (e.g. [2048 -> 12288] attn_qkv/z),
    // barrier-free 1-warp-per-2-rows (packed 4 warps/CTA, zero smem/__syncthreads)
    // beats nwarps=2 on Turing (sm_75, -7.6 us/call) and large Ampere (nsm >= 56, -3.6 us/call).
    if (args.n_tokens_moe == 0 && args.ids_data == nullptr &&
            args.vx_g == nullptr && args.ne2 == 1 &&
            args.ncols_y >= 2 && args.ncols_y <= 4 && args.nrows_x >= 4096) {
        const int dev = ggml_cuda_get_device();
        const int cc  = ggml_cuda_info().devices[dev].cc;
        const int nsm = ggml_cuda_info().devices[dev].nsm;
        if (GGML_CUDA_CC_IS_NVIDIA(cc) && (cc <= CC_TURING || nsm >= 56)) {
            mul_mat_vec_q_cuda_T<GGML_TYPE_Q5_K, 1>(args, stream);
            return;
        }
    }
    mul_mat_vec_q_cuda<GGML_TYPE_Q5_K>(args, stream);
}

