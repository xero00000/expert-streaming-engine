#include "../mmvq-templates.cuh"

void mul_mat_vec_iq4_xs_q8_1_cuda(const mmvq_args & args, cudaStream_t stream) {
    if (args.n_tokens_moe == 0 && args.ids_data == nullptr &&
            args.vx_g == nullptr && args.ne2 == 1 &&
            args.ncols_y >= 2 && args.ncols_y <= 4 && args.nrows_x >= 4096) {
        const int dev = ggml_cuda_get_device();
        const int cc  = ggml_cuda_info().devices[dev].cc;
        const int nsm = ggml_cuda_info().devices[dev].nsm;
        if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= CC_AMPERE && nsm >= 56) {
            mul_mat_vec_q_cuda_T<GGML_TYPE_IQ4_XS, 1>(args, stream);
            return;
        }
    }
    mul_mat_vec_q_cuda<GGML_TYPE_IQ4_XS>(args, stream);
}

