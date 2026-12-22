//
// Copyright (C) 2023-2024 The ggml authors
// Copyright (C) 2024 Iwan Kawrakow
// MIT license
// SPDX-License-Identifier: MIT
//

#include "concat.cuh"

// contiguous kernels
static __global__ void concat_f32_dim0(const uint32_t * x, const uint32_t * y, uint32_t * dst, const int64_t ne0, const int64_t ne00) {
    int nidx = threadIdx.x + blockIdx.x * blockDim.x;
    if (nidx >= ne0) {
        return;
    }

    int offset_dst =
        nidx +
        blockIdx.y * ne0 +
        blockIdx.z * ne0 * gridDim.y;

    if (nidx < ne00) { // src0
        int offset_src =
            nidx +
            blockIdx.y * ne00 +
            blockIdx.z * ne00 * gridDim.y;
        dst[offset_dst] = x[offset_src];
    } else {
        int offset_src =
            (nidx - ne00) +
            blockIdx.y * (ne0 - ne00) +
            blockIdx.z * (ne0 - ne00) * gridDim.y;
        dst[offset_dst] = y[offset_src];
    }
}

// contiguous kernels
static __global__ void concat_f32_dim0(const uint32_t * x, const uint32_t * y, uint32_t * dst, const int64_t ne0, const int64_t ne00,
        int64_t nb02, int64_t nb12, int64_t nb2) {
    int nidx = threadIdx.x + blockIdx.x * blockDim.x;
    if (nidx >= ne0) {
        return;
    }

    int offset_dst =
        nidx +
        blockIdx.y * ne0 +
        blockIdx.z * nb2;

    if (nidx < ne00) { // src0
        int offset_src =
            nidx +
            blockIdx.y * ne00 +
            blockIdx.z * nb02;
        dst[offset_dst] = x[offset_src];
    } else {
        int offset_src =
            (nidx - ne00) +
            blockIdx.y * (ne0 - ne00) +
            blockIdx.z * nb12;
        dst[offset_dst] = y[offset_src];
    }
}

static __global__ void concat_f32_dim1(const uint32_t * x, const uint32_t * y, uint32_t * dst, const int64_t ne0, const int64_t ne01) {
    int nidx = threadIdx.x + blockIdx.x * blockDim.x;
    if (nidx >= ne0) {
        return;
    }

    int offset_dst =
        nidx +
        blockIdx.y * ne0 +
        blockIdx.z * ne0 * gridDim.y;

    if (blockIdx.y < ne01) { // src0
        int offset_src =
            nidx +
            blockIdx.y * ne0 +
            blockIdx.z * ne0 * ne01;
        dst[offset_dst] = x[offset_src];
    } else {
        int offset_src =
            nidx +
            (blockIdx.y - ne01) * ne0 +
            blockIdx.z * ne0 * (gridDim.y - ne01);
        dst[offset_dst] = y[offset_src];
    }
}

static __global__ void concat_f32_dim2(const uint32_t * x, const uint32_t * y, uint32_t * dst, const int64_t ne0, const int64_t ne02) {
    int nidx = threadIdx.x + blockIdx.x * blockDim.x;
    if (nidx >= ne0) {
        return;
    }

    int offset_dst =
        nidx +
        blockIdx.y * ne0 +
        blockIdx.z * ne0 * gridDim.y;

    if (blockIdx.z < ne02) { // src0
        int offset_src =
            nidx +
            blockIdx.y * ne0 +
            blockIdx.z * ne0 * gridDim.y;
        dst[offset_dst] = x[offset_src];
    } else {
        int offset_src =
            nidx +
            blockIdx.y * ne0 +
            (blockIdx.z - ne02) * ne0 *  gridDim.y;
        dst[offset_dst] = y[offset_src];
    }
}

static void concat_f32_cuda(const uint32_t * x, const uint32_t * y, uint32_t * dst, int ne00, int ne01, int ne02, int ne0, int ne1, int ne2, int dim, cudaStream_t stream) {
    int num_blocks = (ne0 + CUDA_CONCAT_BLOCK_SIZE - 1) / CUDA_CONCAT_BLOCK_SIZE;
    if (dim == 0 && ne1 >= 65536) {
        int64_t nstep = (ne1 + 32767)/32768;
        for (int64_t istep = 0; istep < nstep; ++istep) {
            int64_t i1 = 32768*istep;
            int64_t n1 = i1 + 32768 <= ne1 ? 32768 : ne1 - i1;
            dim3 gridDim(num_blocks, n1, ne2);
            const uint32_t * xi = x + i1*ne00;
            const uint32_t * yi = y + i1*(ne0 - ne00);
            uint32_t * dst_i = dst + i1*ne0;
            concat_f32_dim0<<<gridDim, CUDA_CONCAT_BLOCK_SIZE, 0, stream>>>(xi, yi, dst_i, ne0, ne00, ne00*ne01, (ne0-ne00)*ne01, ne0*ne1);
        }
        return;
    }
    dim3 gridDim(num_blocks, ne1, ne2);
    if (dim == 0) {
        concat_f32_dim0<<<gridDim, CUDA_CONCAT_BLOCK_SIZE, 0, stream>>>(x, y, dst, ne0, ne00);
        //concat_f32_dim0<<<gridDim, CUDA_CONCAT_BLOCK_SIZE, 0, stream>>>(x, y, dst, ne0, ne00, ne00*ne01, (ne0-ne00)*ne01, ne0*ne1);
        return;
    }
    if (dim == 1) {
        concat_f32_dim1<<<gridDim, CUDA_CONCAT_BLOCK_SIZE, 0, stream>>>(x, y, dst, ne0, ne01);
        return;
    }
    concat_f32_dim2<<<gridDim, CUDA_CONCAT_BLOCK_SIZE, 0, stream>>>(x, y, dst, ne0, ne02);
}

// non-contiguous kernel (slow)
static __global__ void concat_f32_non_cont(
        const char * src0,
        const char * src1,
              char * dst,
           int64_t   ne00,
           int64_t   ne01,
           int64_t   ne02,
           int64_t   ne03,
          uint64_t   nb00,
          uint64_t   nb01,
          uint64_t   nb02,
          uint64_t   nb03,
           int64_t /*ne10*/,
           int64_t /*ne11*/,
           int64_t /*ne12*/,
           int64_t /*ne13*/,
          uint64_t   nb10,
          uint64_t   nb11,
          uint64_t   nb12,
          uint64_t   nb13,
           int64_t   ne0,
           int64_t /*ne1*/,
           int64_t /*ne2*/,
           int64_t /*ne3*/,
          uint64_t   nb0,
          uint64_t   nb1,
          uint64_t   nb2,
          uint64_t   nb3,
          int32_t   dim) {
    const int64_t i3 = blockIdx.z;
    const int64_t i2 = blockIdx.y;
    const int64_t i1 = blockIdx.x;

    int64_t o[4] = {0, 0, 0, 0};
    o[dim] = dim == 0 ? ne00 : (dim == 1 ? ne01 : (dim == 2 ? ne02 : ne03));

    const uint32_t * x;

    for (int i0 = threadIdx.x; i0 < ne0; i0 += blockDim.x) {
        if (i0 < ne00 && i1 < ne01 && i2 < ne02 && i3 < ne03) {
            x = (const uint32_t *)(src0 + (i3       )*nb03 + (i2       )*nb02 + (i1       )*nb01 + (i0       )*nb00);
        } else {
            x = (const uint32_t *)(src1 + (i3 - o[3])*nb13 + (i2 - o[2])*nb12 + (i1 - o[1])*nb11 + (i0 - o[0])*nb10);
        }

        uint32_t * y = (uint32_t *)(dst + i3*nb3 + i2*nb2 + i1*nb1 + i0*nb0);

        *y = *x;
    }
}


// dim-0 concat whose second source is transposed (one element per row, a whole row per column).
// The generic kernel walks the threads along dim 0, so with such a source every 4-byte read pulls a
// full 32-byte sector - 8x the traffic. The mamba-2 conv input (xBC is {channels, tokens}, the conv
// wants {tokens, channels}) hits exactly this and pays ~3x the time. Transposing through a
// shared-memory tile keeps both the reads and the writes coalesced.
static __global__ void concat_f32_dim0_transposed(
        const char * src0,
        const char * src1,
              char * dst,
        const int64_t ne00,   // rows taken from src0
        const int64_t n_t,    // rows taken from src1 (dst->ne[0] - ne00)
        const int64_t ne1,
        const int64_t nb00, const int64_t nb01,
        const int64_t nb10, const int64_t nb11,
        const int64_t dn0,  const int64_t dn1) {
    __shared__ uint32_t tile[32][33];

    const int64_t c0 = (int64_t) blockIdx.x * 32;
    const int64_t j0 = (int64_t) blockIdx.y * 32;

    // the leading rows come straight out of src0 (the rolling conv state): few elements, so whatever
    // this access pattern costs is noise next to the transposed block below
    if (blockIdx.y == 0 && threadIdx.y == 0) {
        const int64_t c = c0 + threadIdx.x;
        if (c < ne1) {
            for (int64_t i0 = 0; i0 < ne00; ++i0) {
                *(uint32_t *) (dst + c*dn1 + i0*dn0) = *(const uint32_t *) (src0 + c*nb01 + i0*nb00);
            }
        }
    }

    for (int k = 0; k < 32; k += blockDim.y) {
        const int64_t j = j0 + k + threadIdx.y;
        const int64_t c = c0 + threadIdx.x;
        if (j < n_t && c < ne1) {
            tile[k + threadIdx.y][threadIdx.x] = *(const uint32_t *) (src1 + j*nb10 + c*nb11);
        }
    }
    __syncthreads();

    for (int k = 0; k < 32; k += blockDim.y) {
        const int64_t c = c0 + k + threadIdx.y;
        const int64_t j = j0 + threadIdx.x;
        if (j < n_t && c < ne1) {
            *(uint32_t *) (dst + (ne00 + j)*dn0 + c*dn1) = tile[threadIdx.x][k + threadIdx.y];
        }
    }
}

static __global__ void k_concat_contig_u32(
        const uint32_t * __restrict__ src0,
        const uint32_t * __restrict__ src1,
        uint32_t       * __restrict__ dst,
        const size_t n0,
        const size_t total) {
    const size_t i = (size_t) blockIdx.x * (size_t) blockDim.x + (size_t) threadIdx.x;
    if (i >= total) return;
    dst[i] = (i < n0) ? src0[i] : src1[i - n0];
}

void ggml_cuda_op_concat(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    if (src0->type != src1->type) {
        printf("%s: %s is type %s, %s is type %s\n", __func__, src0->name, ggml_type_name(src0->type),
                src1->name, ggml_type_name(src1->type));
    }
    GGML_ASSERT(src0->type == src1->type && src0->type == dst->type);

    cudaStream_t stream = ctx.stream();

    const int32_t dim = ((int32_t *) dst->op_params)[0];

    if (ggml_is_contiguous(src0) && ggml_is_contiguous(src1) &&
        (dim == 3 || (dim == 2 && dst->ne[3] == 1) || (dim == 1 && dst->ne[2]*dst->ne[3] == 1))) {
        const size_t size0 = ggml_nbytes(src0);
        const size_t size1 = ggml_nbytes(src1);
        const size_t total_bytes = size0 + size1;
        // Kernel-only contiguous concat: avoids 2x cudaMemcpyAsync D2D nodes that force
        // CUDA Graph full re-instantiation on address/shape updates!
        if ((size0 & 3u) == 0u && (size1 & 3u) == 0u &&
            (((uintptr_t) dst->data | (uintptr_t) src0->data | (uintptr_t) src1->data) & 3u) == 0u &&
            total_bytes > 0u && (total_bytes >> 2) <= (size_t) INT32_MAX * 256u) {
            const size_t n0    = size0 >> 2;
            const size_t total = total_bytes >> 2;
            constexpr int kBlock = 256;
            const unsigned nblocks = (unsigned) ((total + kBlock - 1u) / kBlock);
            k_concat_contig_u32<<<nblocks, kBlock, 0, stream>>>(
                    (const uint32_t *) src0->data, (const uint32_t *) src1->data,
                    (uint32_t *) dst->data, n0, total);
            return;
        }
        CUDA_CHECK(cudaMemcpyAsync((char *)dst->data,         src0->data, size0, cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync((char *)dst->data + size0, src1->data, size1, cudaMemcpyDeviceToDevice, stream));
        return;
    }

    if (dim == 0 && (dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_I32) && dst->ne[2] == 1 && dst->ne[3] == 1 &&
        ggml_is_contiguous(dst) &&
        src0->nb[0] == sizeof(uint32_t) && src0->ne[2] == 1 && src0->ne[3] == 1 &&
        src1->nb[1] == sizeof(uint32_t) && src1->ne[2] == 1 && src1->ne[3] == 1 &&
        src1->nb[0] >= 32 * sizeof(uint32_t)) {
        const int64_t n_t = dst->ne[0] - src0->ne[0];
        const dim3 block(32, 8);
        const dim3 grid((unsigned) ((dst->ne[1] + 31) / 32), (unsigned) ((n_t + 31) / 32));
        concat_f32_dim0_transposed<<<grid, block, 0, stream>>>(
                (const char *) src0->data, (const char *) src1->data, (char *) dst->data,
                src0->ne[0], n_t, dst->ne[1],
                src0->nb[0], src0->nb[1], src1->nb[0], src1->nb[1], dst->nb[0], dst->nb[1]);
        return;
    }

    if (dim == 0 && src0->nb[0] == ggml_type_size(src0->type) && src1->nb[0] == ggml_type_size(src1->type) &&
            src0->nb[1] % sizeof(uint32_t) == 0 && src1->nb[1] % sizeof(uint32_t) == 0) {
        auto bs = ggml_blck_size(dst->type);
        auto ts = ggml_type_size(dst->type);
        auto ne00_eff = (src0->ne[0]/bs)*ts/sizeof(uint32_t);
        auto ne0_eff  = (dst->ne[0]/bs)*ts/sizeof(uint32_t);
        if (ggml_is_contiguous(src0) && ggml_is_contiguous(src1)) {
            const uint32_t * src0_d = (const uint32_t *)src0->data;
            const uint32_t * src1_d = (const uint32_t *)src1->data;
            uint32_t * dst_d = (uint32_t *)dst->data;
            for (int i3 = 0; i3 < dst->ne[3]; i3++) {
                concat_f32_cuda(
                        src0_d + i3 * (src0->nb[3] / 4),
                        src1_d + i3 * (src1->nb[3] / 4),
                        dst_d + i3 * ( dst->nb[3] / 4),
                        ne00_eff, src0->ne[1], src0->ne[2],
                        ne0_eff, dst->ne[1], dst->ne[2], dim, stream);
            }
        } else {
            auto ne10_eff = (src1->ne[0]/bs)*ts/sizeof(uint32_t);
            dim3 grid_dim(dst->ne[1], dst->ne[2], dst->ne[3]);
            concat_f32_non_cont<<<grid_dim, CUDA_CONCAT_BLOCK_SIZE, 0, stream>>>(
                    (const char *)src0->data,
                    (const char *)src1->data,
                    (      char *)dst->data,
                    ne00_eff, src0->ne[1], src0->ne[2], src0->ne[3],
                    sizeof(uint32_t), src0->nb[1], src0->nb[2], src0->nb[3],
                    ne10_eff, src1->ne[1], src1->ne[2], src1->ne[3],
                    sizeof(uint32_t), src1->nb[1], src1->nb[2], src1->nb[3],
                    ne0_eff,  dst->ne[1],  dst->ne[2],  dst->ne[3],
                    sizeof(uint32_t),  dst->nb[1],  dst->nb[2],  dst->nb[3], dim);
        }
        return;
    }

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_I32);
    GGML_ASSERT(src1->type == src0->type);
    GGML_ASSERT(dst->type  == src0->type);

    if (ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst) && dim == 2 && dst->ne[3] > 1 && src1->ne[2] == 1) {
        uint32_t * dst_d  = (uint32_t *)dst->data;
        const uint32_t * src0_d = (const uint32_t *)src0->data;
        const uint32_t * src1_d = (const uint32_t *)src1->data;
        concat_f32_cuda(src0_d, src1_d, dst_d, src0->ne[0]*src0->ne[1]*src0->ne[2], src0->ne[3], 1, dst->ne[0]*dst->ne[1]*dst->ne[2], dst->ne[3], 1, 0, stream);
        return;
    }

    if (ggml_is_contiguous(src0) && ggml_is_contiguous(src1)) {
        const uint32_t * src0_d = (const uint32_t *)src0->data;
        const uint32_t * src1_d = (const uint32_t *)src1->data;

        uint32_t * dst_d = (uint32_t *)dst->data;

        for (int i3 = 0; i3 < dst->ne[3]; i3++) {
            concat_f32_cuda(
                    src0_d + i3 * (src0->nb[3] / 4),
                    src1_d + i3 * (src1->nb[3] / 4),
                    dst_d + i3 * ( dst->nb[3] / 4),
                    src0->ne[0], src0->ne[1], src0->ne[2],
                    dst->ne[0],  dst->ne[1],  dst->ne[2], dim, stream);
        }
    } else {
        dim3 grid_dim(dst->ne[1], dst->ne[2], dst->ne[3]);
        concat_f32_non_cont<<<grid_dim, CUDA_CONCAT_BLOCK_SIZE, 0, stream>>>(
                (const char *)src0->data,
                (const char *)src1->data,
                (      char *)dst->data,
                src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3],
                src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
                src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3],
                src1->nb[0], src1->nb[1], src1->nb[2], src1->nb[3],
                dst->ne[0],  dst->ne[1],  dst->ne[2],  dst->ne[3],
                dst->nb[0],  dst->nb[1],  dst->nb[2],  dst->nb[3], dim);
    }
}
