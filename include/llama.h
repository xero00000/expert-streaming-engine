//
// Copyright (C) 2023-2025 The llama.cpp authors
// Copyright (C) 2024-2025 Iwan Kawrakow
// MIT license
// SPDX-License-Identifier: MIT
//

#ifndef LLAMA_H
#define LLAMA_H

#include "ggml.h"
#include "ggml-backend.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdbool.h>

#ifdef LLAMA_SHARED
#    if defined(_WIN32) && !defined(__MINGW32__)
#        ifdef LLAMA_BUILD
#            define LLAMA_API __declspec(dllexport)
#        else
#            define LLAMA_API __declspec(dllimport)
#        endif
#    else
#        define LLAMA_API __attribute__ ((visibility ("default")))
#    endif
#else
#    define LLAMA_API
#endif

#ifdef __GNUC__
#    define DEPRECATED(func, hint) func __attribute__((deprecated(hint)))
#elif defined(_MSC_VER)
#    define DEPRECATED(func, hint) __declspec(deprecated(hint)) func
#else
#    define DEPRECATED(func, hint) func
#endif

#define LLAMA_DEFAULT_SEED 0xFFFFFFFF

#define LLAMA_TOKEN_NULL -1

#define LLAMA_FILE_MAGIC_GGLA 0x67676c61u // 'ggla'
#define LLAMA_FILE_MAGIC_GGSN 0x6767736eu // 'ggsn'
#define LLAMA_FILE_MAGIC_GGSQ 0x67677371u // 'ggsq'

#define LLAMA_SESSION_MAGIC   LLAMA_FILE_MAGIC_GGSN
#define LLAMA_SESSION_VERSION 11 // 11: the whole-context blob gained the Mamba-2 conv-state block

#define LLAMA_STATE_SEQ_MAGIC   LLAMA_FILE_MAGIC_GGSQ
#define LLAMA_STATE_SEQ_VERSION 5 // 5: standard Mamba-2 conv state block

#define LLAMA_SERVER_MAGIC 0x6c6d7376u // 'lmsv'
#define LLAMA_SERVER_VERSION 1

#ifdef __cplusplus
extern "C" {
#endif

    //
    // C interface
    //
    // TODO: show sample usage
    //

    struct llama_model;
    struct llama_kv_size_profile;
    struct llama_context;
    struct llama_kv_cache_transaction;

    typedef struct llama_kv_cache_transaction * llama_kv_cache_transaction_t;

    typedef int32_t llama_pos;
    typedef int32_t llama_token;
    typedef int32_t llama_seq_id;

    enum llama_vocab_type {
        LLAMA_VOCAB_TYPE_NONE   = 0, // For models without vocab
        LLAMA_VOCAB_TYPE_SPM    = 1, // LLaMA tokenizer based on byte-level BPE with byte fallback
        LLAMA_VOCAB_TYPE_BPE    = 2, // GPT-2 tokenizer based on byte-level BPE
        LLAMA_VOCAB_TYPE_WPM    = 3, // BERT tokenizer based on WordPiece
        LLAMA_VOCAB_TYPE_UGM    = 4, // T5 tokenizer based on Unigram
        LLAMA_VOCAB_TYPE_RWKV   = 5, // RWKV tokenizer based on greedy tokenization
        LLAMA_VOCAB_TYPE_PLAMO2 = 6, // PLaMo-2 tokenizer based on Aho-Corasick with dynamic programming
    };

    // pre-tokenization types
    //enum llama_vocab_pre_type {
    //    LLAMA_VOCAB_PRE_TYPE_DEFAULT        = 0,
    //    LLAMA_VOCAB_PRE_TYPE_LLAMA3         = 1,
    //    LLAMA_VOCAB_PRE_TYPE_DEEPSEEK_LLM   = 2,
    //    LLAMA_VOCAB_PRE_TYPE_DEEPSEEK_CODER = 3,
    //    LLAMA_VOCAB_PRE_TYPE_FALCON         = 4,
    //    LLAMA_VOCAB_PRE_TYPE_MPT            = 5,
    //    LLAMA_VOCAB_PRE_TYPE_STARCODER      = 6,
    //    LLAMA_VOCAB_PRE_TYPE_GPT2           = 7,
    //    LLAMA_VOCAB_PRE_TYPE_REFACT         = 8,
    //    LLAMA_VOCAB_PRE_TYPE_COMMAND_R      = 9,
    //    LLAMA_VOCAB_PRE_TYPE_STABLELM2      = 10,
    //    LLAMA_VOCAB_PRE_TYPE_QWEN2          = 11,
    //    LLAMA_VOCAB_PRE_TYPE_OLMO           = 12,
    //    LLAMA_VOCAB_PRE_TYPE_DBRX           = 13,
    //    LLAMA_VOCAB_PRE_TYPE_SMAUG          = 14,
    //    LLAMA_VOCAB_PRE_TYPE_PORO           = 15,
    //    LLAMA_VOCAB_PRE_TYPE_CHATGLM3       = 16,
    //    LLAMA_VOCAB_PRE_TYPE_CHATGLM4       = 17,
    //    LLAMA_VOCAB_PRE_TYPE_VIKING         = 18,
    //    LLAMA_VOCAB_PRE_TYPE_JAIS           = 19,
    //    LLAMA_VOCAB_PRE_TYPE_TEKKEN         = 20,
    //    LLAMA_VOCAB_PRE_TYPE_SMOLLM         = 21,
    //    LLAMA_VOCAB_PRE_TYPE_CODESHELL      = 22,
    //    LLAMA_VOCAB_PRE_TYPE_DEEPSEEK3_LLM  = 28, //llama.cpp lists this as 28
    //    LLAMA_VOCAB_PRE_TYPE_GPT4O          = 29,
    //    LLAMA_VOCAB_PRE_TYPE_SUPERBPE       = 30,
    //    LLAMA_VOCAB_PRE_TYPE_TRILLION       = 31,
    //    LLAMA_VOCAB_PRE_TYPE_BAILINGMOE     = 32,
    //    LLAMA_VOCAB_PRE_TYPE_LLAMA4         = 33,
    //    LLAMA_VOCAB_PRE_TYPE_FALCON_3       = 34,
    //    LLAMA_VOCAB_PRE_TYPE_FALCON_E       = 35,
    //    LLAMA_VOCAB_PRE_TYPE_SEED_CODER     = 36, //llama.cpp lists this as 35
    //    LLAMA_VOCAB_PRE_TYPE_HUNYUAN        = 37, //llama.cpp lists this as 36
    //    LLAMA_VOCAB_PRE_TYPE_KIMI_K2        = 38, //llama.cpp lists this as 37
    //};

    enum llama_rope_type {
        LLAMA_ROPE_TYPE_NONE   = -1,
        LLAMA_ROPE_TYPE_NORM   = 0,
        LLAMA_ROPE_TYPE_NEOX   = GGML_ROPE_TYPE_NEOX,
        LLAMA_ROPE_TYPE_MROPE  = GGML_ROPE_TYPE_MROPE,
        LLAMA_ROPE_TYPE_IMROPE = GGML_ROPE_TYPE_IMROPE,
        LLAMA_ROPE_TYPE_VISION = GGML_ROPE_TYPE_VISION,
    };

    enum llama_token_type { //TODO: remove, required until per token attributes are available from GGUF file
        LLAMA_TOKEN_TYPE_UNDEFINED    = 0,
        LLAMA_TOKEN_TYPE_NORMAL       = 1,
        LLAMA_TOKEN_TYPE_UNKNOWN      = 2,
        LLAMA_TOKEN_TYPE_CONTROL      = 3,
        LLAMA_TOKEN_TYPE_USER_DEFINED = 4,
        LLAMA_TOKEN_TYPE_UNUSED       = 5,
        LLAMA_TOKEN_TYPE_BYTE         = 6,
    };

    enum llama_token_attr {
        LLAMA_TOKEN_ATTR_UNDEFINED    = 0,
        LLAMA_TOKEN_ATTR_UNKNOWN      = 1 << 0,
        LLAMA_TOKEN_ATTR_UNUSED       = 1 << 1,
        LLAMA_TOKEN_ATTR_NORMAL       = 1 << 2,
        LLAMA_TOKEN_ATTR_CONTROL      = 1 << 3,  // SPECIAL?
        LLAMA_TOKEN_ATTR_USER_DEFINED = 1 << 4,
        LLAMA_TOKEN_ATTR_BYTE         = 1 << 5,
        LLAMA_TOKEN_ATTR_NORMALIZED   = 1 << 6,
        LLAMA_TOKEN_ATTR_LSTRIP       = 1 << 7,
        LLAMA_TOKEN_ATTR_RSTRIP       = 1 << 8,
        LLAMA_TOKEN_ATTR_SINGLE_WORD  = 1 << 9,
    };

    // model file types
    enum llama_ftype {
        LLAMA_FTYPE_ALL_F32              = 0,
        LLAMA_FTYPE_MOSTLY_F16           = 1,  // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q4_0          = 2,  // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q4_1          = 3,  // except 1d tensors
        // LLAMA_FTYPE_MOSTLY_Q4_1_SOME_F16 = 4,  // tok_embeddings.weight and output.weight are F16
        // LLAMA_FTYPE_MOSTLY_Q4_2       = 5,  // support has been removed
        // LLAMA_FTYPE_MOSTLY_Q4_3       = 6,  // support has been removed
        LLAMA_FTYPE_MOSTLY_Q8_0          = 7,  // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q5_0          = 8,  // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q5_1          = 9,  // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q2_K          = 10, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q3_K_S        = 11, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q3_K_M        = 12, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q3_K_L        = 13, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q4_K_S        = 14, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q4_K_M        = 15, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q5_K_S        = 16, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q5_K_M        = 17, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q6_K          = 18, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ2_XXS       = 19, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ2_XS        = 20, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q2_K_S        = 21, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ3_XS        = 22, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ3_XXS       = 23, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ1_S         = 24, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ4_NL        = 25, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ3_S         = 26, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ3_M         = 27, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ2_S         = 28, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ2_M         = 29, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ4_XS        = 30, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ1_M         = 31, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_BF16          = 32, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_MXFP4         = 38, // except 1d tensors, 38 to be compatible with mainline
        LLAMA_FTYPE_MOSTLY_NVFP4         = 39,
        LLAMA_FTYPE_MOSTLY_Q1_0_G128     = 41, // except 1d tensors, 38 to be compatible with mainline
        LLAMA_FTYPE_MOSTLY_F8_E4M3       = 42,
        //
        LLAMA_FTYPE_MOSTLY_Q6_0          = 135, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ1_BN        = 136, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ2_BN        = 137, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ2_K         = 138, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ3_K         = 139, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ4_K         = 140, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ5_K         = 141, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ6_K         = 142, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ4_KS        = 145, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ3_KL        = 146, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ2_KS        = 147, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ4_KSS       = 148, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q8_KV         = 149, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ5_KS        = 150, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ2_KT        = 151, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ3_KT        = 152, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ4_KT        = 153, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ3_KS        = 154, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ2_KL        = 155, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ1_KT        = 156, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_PQ2_0         = 157, // except 1d tensors (Prism ternary, group-128)
        LLAMA_FTYPE_MOSTLY_PTQ1_0        = 158, // except 1d tensors (Prism ternary, base-3)

        LLAMA_FTYPE_MOSTLY_Q1_0_G128_R8  = 160, // except 1d tensors, 38 to be compatible with mainline
        LLAMA_FTYPE_MOSTLY_PQ2_0_R8      = 161, // except 1d tensors (Prism ternary, group-128)
        LLAMA_FTYPE_MOSTLY_PTQ1_0_R8     = 162, // except 1d tensors (Prism ternary, base-3)
        LLAMA_FTYPE_MOSTLY_TQK6          = 163, // except 1d tensors (trellis, group-128)
        LLAMA_FTYPE_MOSTLY_TQK7          = 164, // except 1d tensors (trellis, group-128)
        LLAMA_FTYPE_MOSTLY_TQ2_T         = 165, // except 1d tensors (trellis, group-128)
        LLAMA_FTYPE_MOSTLY_TQP5          = 166, // except 1d tensors (trellis, group-128)
        LLAMA_FTYPE_MOSTLY_TQP6          = 167, // except 1d tensors (trellis, group-128)
        LLAMA_FTYPE_MOSTLY_TQP7          = 168, // except 1d tensors (trellis, group-128)
        LLAMA_FTYPE_MOSTLY_NVFP4_KS      = 169,
        LLAMA_FTYPE_MOSTLY_F8_E4M3_KS    = 170,
        LLAMA_FTYPE_MOSTLY_F8_E4M3_B128  = 171,
        LLAMA_FTYPE_MOSTLY_Q4_0_R8       = 202, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q8_0_R8       = 207, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q5_0_R4       = 208, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q2_K_R4       = 210, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q3_K_R4       = 211, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q4_K_R4       = 214, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q5_K_R4       = 216, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q6_K_R4       = 218, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ2_XXS_R4    = 219, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ2_XS_R4     = 220, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ3_XXS_R4    = 223, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ1_S_R4      = 224, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ4_NL_R4     = 225, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ3_S_R4      = 226, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ2_M_R4      = 229, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ4_XS_R8     = 230, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ1_M_R4      = 231, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q6_0_R4       = 335, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_BF16_R16      = 232, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ2_BN_R4     = 337, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ2_K_R4      = 338, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ3_K_R4      = 339, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ4_K_R4      = 340, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ5_K_R4      = 341, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ4_KS_R4     = 345, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ4_KS_R16    = 346, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_IQ3_KS_R16    = 347, // except 1d tensors (16-row interleaved iq3ks-class codebook 3-bit)
        LLAMA_FTYPE_MOSTLY_IQ5_KS_R16    = 348, // except 1d tensors (16-row interleaved iq3ks-class codebook 3-bit)
        LLAMA_FTYPE_MOSTLY_IQ5_KS_R4     = 350, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_MXFP4_R8      = 351, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q8_K_R16      = 397, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q8_KV_R8      = 398, // except 1d tensors
        LLAMA_FTYPE_MOSTLY_Q8_K_R8       = 399, // except 1d tensors

        LLAMA_FTYPE_GUESSED = 1024, // not specified in the model file
    };

    enum llama_rope_scaling_type {
        LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED = -1,
        LLAMA_ROPE_SCALING_TYPE_NONE        = 0,
        LLAMA_ROPE_SCALING_TYPE_LINEAR      = 1,
        LLAMA_ROPE_SCALING_TYPE_YARN        = 2,
        LLAMA_ROPE_SCALING_TYPE_LONGROPE    = 3,
        LLAMA_ROPE_SCALING_TYPE_MAX_VALUE   = LLAMA_ROPE_SCALING_TYPE_LONGROPE,
    };

    enum llama_pooling_type {
        LLAMA_POOLING_TYPE_UNSPECIFIED = -1,
        LLAMA_POOLING_TYPE_NONE = 0,
        LLAMA_POOLING_TYPE_MEAN = 1,
        LLAMA_POOLING_TYPE_CLS  = 2,
        LLAMA_POOLING_TYPE_LAST = 3,
    };

    enum llama_attention_type {
        LLAMA_ATTENTION_TYPE_UNSPECIFIED = -1,
        LLAMA_ATTENTION_TYPE_CAUSAL      = 0,
        LLAMA_ATTENTION_TYPE_NON_CAUSAL  = 1,
    };

    enum llama_flash_attn_type {
        LLAMA_FLASH_ATTN_TYPE_AUTO = -1,
        LLAMA_FLASH_ATTN_TYPE_DISABLED = 0,
        LLAMA_FLASH_ATTN_TYPE_ENABLED = 1,
    };

    enum llama_split_mode {
        LLAMA_SPLIT_MODE_NONE    = 0, // single GPU
        LLAMA_SPLIT_MODE_LAYER   = 1, // split layers and KV across GPUs
        LLAMA_SPLIT_MODE_ATTN    = 2, // splits self-attention computations across GPUs
        LLAMA_SPLIT_MODE_GRAPH   = 3, // splits computations across GPUs
    };

    enum llama_expert_storage_backend {
        LLAMA_EXPERT_STORAGE_MMAP = 0,
        LLAMA_EXPERT_STORAGE_PREAD = 1,
        LLAMA_EXPERT_STORAGE_IO_URING = 2,
    };

    enum llama_qwen4exp_ple_mode {
        LLAMA_QWEN4EXP_PLE_AUTO = 0,
        LLAMA_QWEN4EXP_PLE_MMAP = 1,
        LLAMA_QWEN4EXP_PLE_ASYNC = 2,
        LLAMA_QWEN4EXP_PLE_RAM = 3,
    };

    enum llama_mtp_op_type {
        MTP_OP_NONE             = 0,
        MTP_OP_WARMUP           = 1,
        MTP_OP_UPDATE_ACCEPTED  = 2,
        MTP_OP_DRAFT_GEN        = 3,
    };

    typedef struct llama_token_data {
        llama_token id; // token id
        float logit;    // log-odds of the token
        float p;        // probability of the token
    } llama_token_data;

    typedef struct llama_token_data_array {
        llama_token_data * data;
        size_t size;
        int64_t selected; // this is the index in the data array (i.e. not the token id)
        bool sorted;
    } llama_token_data_array;

    typedef bool (*llama_progress_callback)(float progress, void * user_data);

    // Input data for llama_decode
    // A llama_batch object can contain input about one or many sequences
    // The provided arrays (i.e. token, embd, pos, etc.) must have size of n_tokens
    //
    // - token  : the token ids of the input (used when embd is NULL)
    // - embd   : token embeddings (i.e. float vector of size n_embd) (used when token is NULL)
    // - pos    : the positions of the respective token in the sequence
    // - seq_id : the sequence to which the respective token belongs
    // - logits : if zero, the logits (and/or the embeddings) for the respective token will not be output
    //
    typedef struct llama_batch {
        int32_t n_tokens;

        llama_token  *  token;
        float        *  embd;
        llama_pos    *  pos;
        int32_t      *  n_seq_id;
        llama_seq_id ** seq_id;
        int8_t       *  logits; // TODO: rename this to "output"

        // NOTE: helpers for smooth API transition - can be deprecated in the future
        //       for future-proof code, use the above fields instead and ignore everything below
        //
        // pos[i] = all_pos_0 + i*all_pos_1
        //
        llama_pos    all_pos_0;  // used if pos == NULL
        llama_pos    all_pos_1;  // used if pos == NULL
        llama_seq_id all_seq_id; // used if seq_id == NULL
    } llama_batch;

    enum llama_model_kv_override_type {
        LLAMA_KV_OVERRIDE_TYPE_INT,
        LLAMA_KV_OVERRIDE_TYPE_FLOAT,
        LLAMA_KV_OVERRIDE_TYPE_BOOL,
        LLAMA_KV_OVERRIDE_TYPE_STR,
    };

    struct llama_model_kv_override {
        enum llama_model_kv_override_type tag;

        char key[128];

        union {
            int64_t val_i64;
            double  val_f64;
            bool    val_bool;
            char    val_str[128];
        };
    };

    struct llama_model_tensor_buft_override {
        const char * pattern;
        ggml_backend_buffer_type_t buft;
    };

    enum llama_nvfp4_precision {
        LLAMA_NVFP4_PRECISION_AUTO = 0,
        LLAMA_NVFP4_PRECISION_W4A4 = 1,
        LLAMA_NVFP4_PRECISION_INT8 = 2,
    };

    enum llama_fp8_precision {
        LLAMA_FP8_PRECISION_AUTO = 0,
        LLAMA_FP8_PRECISION_W8A16 = 1,
        LLAMA_FP8_PRECISION_W8A8 = 2,
    };

#define LLAMA_EXPERT_CACHE_MAX_DEVICES 16

    struct llama_model_params {
        // comma separated list of devices to use for offloading
        const char* devices;

        int32_t n_gpu_layers; // number of layers to store in VRAM
        int32_t mla;          // MLA implementation to use (only applicable to DeepSeek models at this point)
        enum llama_split_mode split_mode; // how to split the model across multiple GPUs

        // main_gpu interpretation depends on split_mode:
        // LLAMA_SPLIT_NONE: the GPU that is used for the entire model
        // LLAMA_SPLIT_ROW: the GPU that is used for small tensors and intermediate results
        // LLAMA_SPLIT_LAYER: ignored
        int32_t main_gpu;
        int32_t max_gpu;
        int32_t ncmoe;

        enum ggml_type type_k;
        enum ggml_type type_v;
        enum ggml_type type_k_swa;
        enum ggml_type type_v_swa;
        enum ggml_type idx_type_k;
        uint32_t max_ctx_size;
        int32_t  n_seq_max;
        int32_t  n_ubatch;
        int32_t  amb;
        int32_t  fit_margin;
        bool     fit;
        int32_t  worst_graph_tokens;
        enum ggml_type type_k_first;
        enum ggml_type type_k_last;
        enum ggml_type type_v_first;
        enum ggml_type type_v_last;
        int32_t n_k_first;
        int32_t n_k_last;
        int32_t n_v_first;
        int32_t n_v_last;

        enum ggml_type extra_output_type;

        // proportion of the model (layers or rows) to offload to each GPU, size: llama_max_devices()
        const float * tensor_split;

        const int   * fit_margin_array;

        // comma separated list of RPC servers to use for offloading
        const char * rpc_servers;

        // Called with a progress value between 0.0 and 1.0. Pass NULL to disable.
        // If the provided progress_callback returns true, model loading continues.
        // If it returns false, model loading is immediately aborted.
        llama_progress_callback progress_callback;

        // context pointer passed to the progress callback
        void * progress_callback_user_data;

        // override key-value pairs of the model meta data
        const struct llama_model_kv_override * kv_overrides;

        const struct llama_model_tensor_buft_override * tensor_buft_overrides;

        // separate GGUF with the n-gram tables (per-layer token embedding, Engram), NULL if none
        const char * ngram_file;
        enum llama_nvfp4_precision nvfp4_precision;
        enum llama_fp8_precision fp8_precision;

        // Keep the booleans together to avoid misalignment during copy-by-value.
        bool vocab_only;    // only load the vocabulary, no weights
        bool use_mmap;      // use mmap if possible
        bool use_mlock;     // force system to keep model in RAM
        bool check_tensors; // validate model tensor data
        bool repack_tensors;// repack if available
        bool use_thp;       // use transparent huge pages (linux only)
        bool validate_quants; // if true, check for NaNs while loading the model
        bool merge_qkv;     // if true, merge separate Q, K, V tensors into a single, contiguous tensor
        bool merge_up_gate_exps;  // if true, merge ffn_up_exps and ffn_gate_exps tensors into a single, contiguous tensor
        bool mtp;           // if true, load MTP layers if present
        bool dsa;           // if true, load the MiniMax-M3 sparse attention indexer if present
        bool dry_run;       // skip loading tensors
        bool flash_attn;
        bool defer_experts;    // defer expert mmap residency to speed up model loading (Linux only)
        bool defer_ple;        // keep sparse tables (PLE, engram) on the file instead of resident in memory (Linux and Windows only)
        bool swa_compress;     // must match llama_context_params::swa_compress; the fit also assumes that context's n_ubatch
        bool expert_sidecar_only; // fail instead of reading original expert tensors outside the lease hierarchy
        uint64_t expert_ram_cache_bytes;   // bounded resident expert bytes, 0 disables the RAM tier
        uint64_t expert_ram_staging_bytes; // reusable miss staging bound, 0 selects a bounded default
        enum llama_expert_storage_backend expert_storage_backend;
        uint32_t expert_load_workers; // 0: synchronous; 1..8: bounded GPU-route load workers
        uint64_t qwen4exp_ple_cache_bytes; // total bounded PLE page/row cache; 0 selects 256 MiB
        uint32_t qwen4exp_ple_queue_depth; // maximum PLE source batch width; 0 selects 32
        enum llama_qwen4exp_ple_mode qwen4exp_ple_mode;
        uint64_t expert_vram_cache_bytes;  // per-GPU expert VRAM cache cap for heterogeneous split planning; 0 = uncapped
        uint64_t expert_vram_cache_bytes_per_dev[LLAMA_EXPERT_CACHE_MAX_DEVICES]; // optional per-device caps (0 = auto-fit when count > 0)
        uint32_t n_expert_vram_cache_bytes_per_dev; // number of explicit per-device entries (0 = use scalar expert_vram_cache_bytes)
    };

    enum llama_moe_cache_policy {
        LLAMA_MOE_CACHE_POLICY_LRU = 0,
        LLAMA_MOE_CACHE_POLICY_CLASSLRU = 1,
    };

    // NOTE: changing the default values of parameters marked as [EXPERIMENTAL] may cause crashes or incorrect results in certain configurations
    //       https://github.com/ggerganov/llama.cpp/pull/7544
    struct llama_context_params {
        uint32_t seed;              // RNG seed, -1 for random
        uint32_t n_ctx;             // text context, 0 = from model
        uint32_t n_batch;           // logical maximum batch size that can be submitted to llama_decode
        uint32_t n_ubatch;          // physical maximum batch size
        uint32_t n_seq_max;         // max number of sequences (i.e. distinct states for recurrent models)
        uint32_t n_threads;         // number of threads to use for generation
        uint32_t n_threads_batch;   // number of threads to use for batch processing
        int32_t  max_extra_alloc;   // Max. additional VRAM the scheduler is allowed to allocate
        int32_t  worst_case_tokens; // number of tokens to use when reserving worst case graphs
        enum llama_rope_scaling_type rope_scaling_type; // RoPE scaling type, from `enum llama_rope_scaling_type`
        enum llama_pooling_type      pooling_type;      // whether to pool (sum) embedding results by sequence id
        enum llama_attention_type    attention_type;    // attention type to use for embeddings

        // ref: https://github.com/ggerganov/llama.cpp/pull/2054
        float    rope_freq_base;   // RoPE base frequency, 0 = from model
        float    rope_freq_scale;  // RoPE frequency scaling factor, 0 = from model
        float    yarn_ext_factor;  // YaRN extrapolation mix factor, negative = from model
        float    yarn_attn_factor; // YaRN magnitude scaling factor
        float    yarn_beta_fast;   // YaRN low correction dim
        float    yarn_beta_slow;   // YaRN high correction dim
        uint32_t yarn_orig_ctx;    // YaRN original context size
        float    defrag_thold;     // defragment the KV cache if holes/size > thold, < 0 disabled (default)

        ggml_backend_sched_eval_callback cb_eval;
        void * cb_eval_user_data;

        enum ggml_type type_k; // data type for K cache [EXPERIMENTAL]
        enum ggml_type type_v; // data type for V cache [EXPERIMENTAL]
        enum ggml_type type_k_swa; // separate SWA K cache type, GGML_TYPE_COUNT inherits type_k [EXPERIMENTAL]
        enum ggml_type type_v_swa; // separate SWA V cache type, GGML_TYPE_COUNT inherits type_v [EXPERIMENTAL]
        size_t moe_cache_size; // total device-cache budget for host-resident MoE experts, split across GPUs [EXPERIMENTAL]
        enum llama_moe_cache_policy moe_cache_policy; // replacement policy for the MoE cache
        float moe_cache_cpu_share; // fixed fraction of unique cache misses assigned to CPU [EXPERIMENTAL]
        enum ggml_type idx_type_k; // data type for indexer K cache [EXPERIMENTAL]
        enum ggml_type type_reduce; // data type for reduce operations
        enum ggml_type type_graph_attn; // flash-attn precision under -sm graph
        enum ggml_type type_k_first;
        enum ggml_type type_k_last;
        enum ggml_type type_v_first;
        enum ggml_type type_v_last;
        int32_t n_k_first;
        int32_t n_k_last;
        int32_t n_v_first;
        int32_t n_v_last;

        // Exact per-layer cache types [EXPERIMENTAL]. A null pointer with a
        // zero count leaves that side on the base/edge policy. Otherwise the
        // count must equal the model's attention-layer count. The arrays are
        // consumed during llama_new_context_with_model and need not outlive it.
        const enum ggml_type * type_k_layers;
        const enum ggml_type * type_v_layers;
        uint32_t n_type_k_layers;
        uint32_t n_type_v_layers;

        // Keep the booleans together to avoid misalignment during copy-by-value.
        bool logits_all;  // the llama_decode() call computes all logits, not just the last one (DEPRECATED - set llama_batch.logits instead)
        bool embeddings;  // if true, extract embeddings (together with logits)
        bool offload_kqv; // whether to offload the KQV ops (including the KV cache) to GPU
        bool flash_attn;  // whether to use flash attention [EXPERIMENTAL]
        int  mla_attn;    // whether to use MLA attention [EXPERIMENTAL]
        int  attn_max_batch;    // maximum batch size for attention computations [EXPERIMENTAL]
        bool fused_moe_up_gate; // whether to use fused MoE up/gate op
        bool grouped_expert_routing; // whether to use grouped expert routing (BailingMoeV2 arch)
        bool fused_up_gate;     // whether to use fused up/gate op [EXPERIMENTAL]
        bool fused_mmad;        // whether to use fused mul+multi_add op [EXPERIMENTAL]
        bool rope_cache;        // whether to use RoPE cache [EXPERIMENTAL]
        bool graph_reuse;       // whether to reuse graphs when possible [EXPERIMENTAL]
        bool dsa;               // enable GLM DSA sparse attention (off by default) [EXPERIMENTAL]
        bool fused_idx_topk;    // enable the fused indexer topk op (on by default) [EXPERIMENTAL]
        bool swa_compress;      // allocate sliding-window layers at window size instead of n_ctx (off by default) [EXPERIMENTAL]
        bool force_experts_offload_device; // If true, force experts left in RAM to be offloaded to the default GPU for this layer
        int  dsv41_replay_keep; // DeepSeek-V4.1 prefill: run the decoder layers on the last N prompt tokens only, N=0 disables (requires swa_compress) [EXPERIMENTAL]
        bool dsv4_legacy_state; // write DeepSeek-V4 state in the legacy full-slice layout (no MAGIC), byte-identical to main [EXPERIMENTAL]
        int  dsa_top_k;         // DSA top-k override (<0 => model's configured indexer_top_k) [EXPERIMENTAL]
        int  min_experts;
        float thresh_experts;
        int  moe_n_expert_used;   // >0 overrides active MoE experts per token (e.g. 16 on k_train=8 models)
        bool moe_topk_alpha;      // Eq. 4 alpha rescaling: normalize top-k probs by sum(top-k_train) instead of sum(top-k)
        float moe_weight_scale;   // uniform MoE routing weight multiplier (default 1.0f; for residual-scale ablations)
        bool only_active_experts;
        bool prefetch_experts;  // if true, stream mmap'd MoE expert weights into the page cache (Linux only)
        int  prefetch_experts_threads; // number of expert prefetch workers (<=0 = auto)
        bool k_cache_hadamard;  // if true, apply Hadamard transform to K-cache
        bool v_cache_hadamard;  // if true, apply Hadamard transform to V-cache (needs FA)
        bool split_mode_graph_scheduling; // if true, force split mode graph scheduling
        //bool split_mode_f16;    // if true, cast intermediate results to f16 before copying to other GPUs
        bool scheduler_async;   // if true, with split mode "graph" graph evaluation will be done using multiple threads
        bool mtp;   // Activate MTP if supported
        enum llama_mtp_op_type mtp_op_type;

        // Abort callback
        // if it returns true, execution of llama_decode() will be aborted
        // currently works only with CPU execution
        ggml_abort_callback abort_callback;
        void *              abort_callback_data;
        void *              offload_policy;
        void *              cuda_params;
        int32_t             dflash_query_capacity; // internal DFlash query capacity override

        // optional CPU affinity for the CPU worker threads (Linux only); thread t is
        // pinned to cpu_affinity[t % n_cpu_affinity], NULL = no pinning
        const int32_t * cpu_affinity;
        int32_t         n_cpu_affinity;
        uint64_t expert_vram_cache_bytes;   // per-device adaptive expert cache bound
        uint64_t expert_vram_reserve_bytes; // per-device reserve that cache allocation must preserve
        uint64_t expert_prefill_staging_bytes; // separate two-lane whole-layer prefill staging capacity per device
        uint32_t expert_cache_min_observations; // route observations before GPU admission
        uint32_t expert_hybrid_gpu_experts; // decode top-k positions assigned to the GPU branch; 0 disables
        uint64_t expert_hybrid_cpu_ns_per_expert; // conservative calibrated CPU cost used by runtime guard
        uint64_t expert_hybrid_upload_ns_per_expert; // conservative calibrated upload cost used by runtime guard
        uint32_t expert_hybrid_maximum_drift_ppm; // one-way runtime revocation threshold
        uint32_t expert_hybrid_minimum_cpu_calls; // minimum rolling-window CPU samples
        // Per-backend graph arena cap, including old+replacement during growth.
        // 0 uses current CUDA free memory minus expert_vram_reserve_bytes;
        // CPU/other backends remain unlimited. This is not a total context cap.
        uint64_t compute_buffer_budget_bytes;
        // ESE FlashKV live layer-pipelined KV streaming VRAM budget in MiB.
        // 0 disables live streaming (all KV stays resident on GPU as usual).
        // 1 (--flash-kv-stream) streams all eligible attention layers through
        // per-GPU 1- or 2-slot ping-pong VRAM staging; >1 keeps slow-PCIe GPUs
        // resident first and streams overflow layers from fastest-PCIe GPUs.
        uint64_t flash_kv_vram_mib;
        // ESE FlashKV Phase 5A live streaming pinned host RAM budget in MiB.
        // 0 keeps all streamed layers pinned in RAM (Phase 4 behavior).
        // 1 spills all streamed layers to a 4 KiB-aligned NVMe swap ring in flash_kv_swap_dir.
        // >1 keeps hot layers pinned in RAM up to N MiB and spills overflow layers to NVMe.
        uint64_t flash_kv_host_mib;
        // Directory for Phase 5A NVMe live streaming swap file (falls back to --flash-kv-dir).
        const char * flash_kv_swap_dir;
        // Opt-in Phase 5B sparse Top-K page budget per streamed full-attention layer during decode.
        // 0 disables sparse page selection (100% dense bit-exact default).
        uint32_t flash_kv_top_k_pages;
        // Tokens per sparse KV page for Phase 5B (0 = default 32).
        uint32_t flash_kv_sparse_page_tokens;
        // Phase 6D: Gaussian MGF variance-aware page scoring (q^T mu + (beta/(2*sqrt(D))) * sum(q^2 * var))
        // in FlashKV GPU-resident sparse cache (zero extra VRAM/bandwidth vs Quest min/max).
        bool flash_kv_mgf;
        // ESE v2.0.0: Bounded pinned RAM L2 budget in bytes for the 3-tier
        // VRAM L1 -> Pinned RAM L2 -> io_uring O_DIRECT NVMe L3 expert hierarchy.
        // -1 = auto (UVA when experts fit in RAM; bounded pinned L2 when over-RAM),
        //  0 = disable L2 RAM cache, >0 = enforce strict N-byte bounded pinned L2.
        int64_t expert_l2_ram_bytes;
        // ESE v2.0.0 Pillar 3: Elastic Unified CUDA VMM Memory Fabric.
        // Automatically arbitrates VRAM across Expert Cache <-> FlashKV <-> Prefill Scratch
        // without manual --expert-vram-cache-mib / --flash-kv-stream sizing.
        bool auto_vram;
        // ESE v2.12.1: KVBits (2,052 B/tok) shared INT4 cyclic-ring KV codec sidecar.
        // NULL / false disables KVBits completely with zero memory or latency overhead.
        const char * kvbits_path;
        bool kvbits_enabled;
        // Optional per-device expert VRAM cache caps in bytes (index = CUDA device ordinal).
        // When n_expert_vram_cache_bytes_per_dev > 0: non-zero entry caps that device; 0 auto-fits that device.
        uint64_t expert_vram_cache_bytes_per_dev[LLAMA_EXPERT_CACHE_MAX_DEVICES];
        uint32_t n_expert_vram_cache_bytes_per_dev;
        // Store DeltaNet SSM recurrence state matrix (S_t) in BF16 (~47.5% less recurrent state VRAM
        // per concurrent slot) while keeping conv_state, PLE conv state, and all kernel math in F32.
        bool ssm_state_bf16;
        bool ssm_state_q8;
        // ESE Elastic KV ("Don't worry about KV"): start physical KV small and grow live on demand
        // via zero-copy CUDA VMM slabs (linear KV / indexers) + GPU-direct cudaArray grow (bc5_tmu),
        // soft-capped by exact GGUF + free-VRAM prescanning.
        bool     kv_elastic;
        uint32_t kv_elastic_max_ctx; // 0 = auto-prescanned VRAM-safe soft limit
        uint32_t kv_elastic_step;    // 0 = auto smooth growth step
        // LastKV 10L->1L donor KV mode for models carrying embedded `lastkv.*` tensors:
        //   0 = auto (Full-10L when VRAM fits; auto-engage LastKV under VRAM pressure / -np >= 128)
        //   1 = force on (--lastkv / ESE_LASTKV=1)
        //  -1 = force off (--no-lastkv / ESE_LASTKV_OFF=1)
        int32_t  lastkv_mode;
    };

    enum llama_expert_hybrid_guard_status {
        LLAMA_EXPERT_HYBRID_GUARD_DISABLED = 0,
        LLAMA_EXPERT_HYBRID_GUARD_MONITORING,
        LLAMA_EXPERT_HYBRID_GUARD_REVOKED_FALLBACK,
        LLAMA_EXPERT_HYBRID_GUARD_REVOKED_CPU_DRIFT,
        LLAMA_EXPERT_HYBRID_GUARD_REVOKED_UPLOAD_DRIFT,
    };

    // model quantization parameters
    struct quantize_user_data;
    typedef struct llama_model_quantize_params {
        int32_t nthread;                     // number of threads to use for quantizing, if <=0 will use std::thread::hardware_concurrency()
        enum llama_ftype ftype;              // quantize to this llama_ftype
        enum ggml_type output_tensor_type;   // output tensor type
        enum ggml_type token_embedding_type; // token embeddings tensor type
        enum ggml_type per_layer_token_embedding_type; // token embeddings tensor type
        enum ggml_type attn_q_type;          // attention query tensor type
        enum ggml_type attn_k_type;          // attention key tensor type
        enum ggml_type attn_v_type;          // attention value tensor type
        enum ggml_type attn_qkv_type;        // attention query-key-value tensor type
        enum ggml_type attn_output_type;     // attention output tensor type
        enum ggml_type ffn_gate_type;        // feedforward network gate type
        enum ggml_type ffn_down_type;        // feedforward network down type
        enum ggml_type ffn_up_type;          // feedforward network up type
        enum ggml_type ffn_gate_inp_type;    // routed experts probabilities type (relevant for MoE models only)
        enum ggml_type extra_output_type;    // routed experts probabilities type (relevant for MoE models only)
        bool allow_requantize;               // allow quantizing non-f32/f16 tensors
        bool quantize_output_tensor;         // quantize output.weight
        bool only_copy;                      // only copy tensors - ftype, allow_requantize and quantize_output_tensor are ignored
        bool pure;                           // quantize all tensors to the default type
        bool keep_split;                     // quantize to the same number of shards
        bool ignore_imatrix_rules;           // If set to true, the built-in rules for refusing to quantize into certain quants without imatrix are ignored
        bool only_repack;                    // Only repack tensors
        bool dry_run;                        //
        bool partial_requant;                // quantize only missing split files in the split quantized .gguf destination directory
        bool estimate_imatrix;               // If true, use an estimated imatrix, possibly combining with the input imatrix
        size_t slab_size;                    // tensors larger than this many bytes of f32 are processed in slabs of up to this size (at least one slice or row group), 0 = never
        bool cuda_quantize;                  // quantize IQ4_KT, IQ3_KT, IQ2_KT, IQ1_KT, IQ3_KS, IQ4_KS, IQ4_KS_R4, IQ4_KS_R16, IQ5_KS, and IQ5_KS_R4 on a CUDA device
        int  cuda_quantize_device;           // CUDA device index used by --cuda-quantize (default 0)
        int  cuda_quantize_n_devices;        // row-split device count, 0 = off
        int  cuda_quantize_devices[16];      // row-split ordinals (-dev CUDA0,CUDA1,CUDA2)
        float cuda_quantize_split[16];       // row-split shares, sum 1 (-ts 3,3,2)
        void * imatrix;                      // pointer to importance matrix data
        void * kv_overrides;                 // pointer to vector containing overrides
        void * custom_quants;                // pointer to vector containing custom quantization rules
        void * repack_pattern;               // pointer to a vector containing regexes to be used for matching tensor names. Can be null
        struct quantize_user_data * user_data; // so we can pass extra data to the quantization functions
    } llama_model_quantize_params;

    // grammar types
    struct llama_grammar;



    // performance timing information
    struct llama_timings {
        double t_start_ms;
        double t_end_ms;
        double t_load_ms;
        double t_sample_ms;
        double t_p_eval_ms;
        double t_eval_ms;

        int32_t n_sample;
        int32_t n_p_eval;
        int32_t n_eval;
    };

    // used in chat template
    typedef struct llama_chat_message {
        const char * role;
        const char * content;
    } llama_chat_message;

    // lora adapter
    struct llama_lora_adapter;

    // Helpers for getting default parameters
    LLAMA_API struct llama_model_params llama_model_default_params(void);
    LLAMA_API struct llama_context_params llama_context_default_params(void);
    LLAMA_API struct llama_model_quantize_params llama_model_quantize_default_params(void);

    // Initialize the llama + ggml backend
    // If numa is true, use NUMA optimizations
    // Call once at the start of the program
    LLAMA_API void llama_backend_init(void);

    //optional:
    LLAMA_API void llama_numa_init(enum ggml_numa_strategy numa);

    // Call once at the end of the program - currently only used for MPI
    LLAMA_API void llama_backend_free(void);

    LLAMA_API struct llama_model * llama_model_load_from_file(
                             const char * path_model,
            struct llama_model_params     params);

    LLAMA_API void llama_free_model(struct llama_model * model);

    LLAMA_API struct llama_context * llama_init_from_model(
                     struct llama_model * model,
            struct llama_context_params   params);

    // Tracked host capacity for this context and its model. Zero capacity
    // preserves unconstrained initialization. Reservations are copied and
    // remain immutable; mapped weight spans do not count as allocated weights.
    // Allocator/container bookkeeping, vendor memory and OS residency are not
    // included. Other contexts and application-owned buffers are separate.
    struct llama_context_host_limits {
        uint64_t capacity_bytes;
        uint64_t weights_reservation_bytes;
        uint64_t ple_cache_reservation_bytes;
        uint64_t other_reservation_bytes;
        uint64_t fixed_reservation_bytes;
    };
    LLAMA_API struct llama_context * llama_init_from_model_with_host_limits(
                     struct llama_model * model,
            struct llama_context_params params,
            const struct llama_context_host_limits * limits);

    // Called during startup before KV allocation, for measured graph layouts,
    // and at final reconciliation. Application caches must remain unallocated
    // until initialization returns. May resize their reservations; the original
    // capacity remains immutable. False rejects initialization. Native admission
    // checks still apply. No callback runs during subsequent inference.
    struct llama_context_host_requirements {
        uint64_t weights_bytes;
        uint64_t ple_cache_bytes;
        uint64_t fixed_bytes;
        uint64_t kv_bytes;
        uint64_t graph_bytes; // Host arena peak, separate from non-graph fixed storage.
    };
    typedef bool (*llama_context_host_planner)(
            const struct llama_context_host_requirements * requirements,
            struct llama_context_host_limits * limits, void * user_data);
    LLAMA_API struct llama_context * llama_init_from_model_with_host_planner(
            struct llama_model * model, struct llama_context_params params,
            const struct llama_context_host_limits * limits,
            llama_context_host_planner planner, void * user_data);

    LLAMA_API void llama_set_offload_policy(struct llama_context * lctx, int op, bool on_or_off);

    // Frees all allocated memory
    LLAMA_API void llama_free(struct llama_context * ctx);

    LLAMA_API int64_t llama_time_us(void);

    LLAMA_API size_t llama_max_devices(void);

    LLAMA_API bool llama_supports_mmap       (void);
    LLAMA_API bool llama_supports_mlock      (void);
    LLAMA_API bool llama_supports_gpu_offload(void);



    LLAMA_API const struct llama_model * llama_get_model(const struct llama_context * ctx);
    LLAMA_API enum llama_expert_hybrid_guard_status
        llama_get_expert_hybrid_guard_status(const struct llama_context * ctx);
    LLAMA_API uint32_t llama_n_ctx      (const struct llama_context * ctx);
    LLAMA_API uint32_t llama_n_batch    (const struct llama_context * ctx);
    LLAMA_API uint32_t llama_n_ubatch   (const struct llama_context * ctx);
    LLAMA_API uint32_t llama_n_seq_max  (const struct llama_context * ctx);

    LLAMA_API enum llama_pooling_type llama_pooling_type(const struct llama_context * ctx);

    struct llama_vocab;
    LLAMA_API enum llama_vocab_type   llama_vocab_type(const struct llama_vocab * vocab);
    LLAMA_API enum llama_rope_type    llama_rope_type   (const struct llama_model * model);

    LLAMA_API const struct llama_vocab* llama_model_get_vocab(const struct llama_model* model);
    LLAMA_API const char* llama_model_chat_template(const struct llama_model* model, const char* name);
    LLAMA_API int32_t llama_n_vocab    (const struct llama_model * model);
    LLAMA_API const struct llama_vocab* llama_get_model_vocab(const struct llama_model* model);
    LLAMA_API const char * llama_vocab_get_text(const struct llama_vocab * vocab, llama_token token);
    LLAMA_API int32_t llama_n_ctx_train(const struct llama_model * model);
    LLAMA_API int32_t llama_model_n_embd     (const struct llama_model * model);
    LLAMA_API int32_t llama_model_n_embd_inp(const struct llama_model* model);

    LLAMA_API int32_t llama_n_layer    (const struct llama_model * model);
    LLAMA_API int32_t llama_n_expert   (const struct llama_model * model);

    // Compat
    LLAMA_API bool        llama_vocab_get_add_bos(const struct llama_vocab * vocab);
    LLAMA_API bool        llama_vocab_get_add_eos(const struct llama_vocab * vocab);
    LLAMA_API int32_t     llama_vocab_n_tokens(const struct llama_vocab * vocab);
    LLAMA_API llama_token llama_vocab_bos(const struct llama_vocab * vocab);
    LLAMA_API llama_token llama_vocab_eos(const struct llama_vocab * vocab);

    // Get the model's RoPE frequency scaling factor
    LLAMA_API float llama_rope_freq_scale_train(const struct llama_model * model);

    // Functions to access the model's GGUF metadata scalar values
    // - The functions return the length of the string on success, or -1 on failure
    // - The output string is always null-terminated and cleared on failure
    // - GGUF array values are not supported by these functions

    LLAMA_API bool llama_model_fp8_w8a8(const struct llama_model * model);

    // Get metadata value as a string by key name
    LLAMA_API int32_t llama_model_meta_val_str(const struct llama_model * model, const char * key, char * buf, size_t buf_size);

    // Get the number of metadata key/value pairs
    LLAMA_API int32_t llama_model_meta_count(const struct llama_model * model);

    // Get metadata key name by index
    LLAMA_API int32_t llama_model_meta_key_by_index(const struct llama_model * model, int32_t i, char * buf, size_t buf_size);

    // Get metadata value as a string by index
    LLAMA_API int32_t llama_model_meta_val_str_by_index(const struct llama_model * model, int32_t i, char * buf, size_t buf_size);

    // Get a string describing the model type
    LLAMA_API int32_t llama_model_desc(const struct llama_model * model, char * buf, size_t buf_size);

    // Returns the total size of all the tensors in the model in bytes
    LLAMA_API uint64_t llama_model_size(const struct llama_model * model);

    struct llama_memory_buft {
        ggml_backend_buffer_type_t buft;
        size_t                     size;
    };

    struct llama_memory_row {
        char   name[96];
        bool   is_device;
        size_t model;
        size_t context;
        size_t compute;
        size_t mmproj;
        size_t total;
        size_t free;
    };

    // Fills one row per offload device, then the host, then one row per other buffer type in use.
    // Sums the memory of all contexts in ctxs, such as a target and its draft contexts.
    // A context listed twice, or weights that several contexts share, are counted once.
    // Returns the number of rows, which can be larger than n_rows.
    LLAMA_API int32_t llama_memory_breakdown(
            const struct llama_context * const * ctxs,
                                   int32_t   n_ctxs,
            const struct llama_memory_buft * mmproj,
                                   int32_t   n_mmproj,
                  struct llama_memory_row * rows,
                                   int32_t   n_rows);

    // Returns the total number of parameters in the model
    LLAMA_API uint64_t llama_model_n_params(const struct llama_model * model);

    // Metadata-only resource estimates used by the native global planner.
    // `llama_model_resource_bytes` separates routed expert source bytes from
    // resident dense weight payloads. Skipped Qwen4-Exp PLE source bytes are
    // excluded; its bounded cache and other context owners are budgeted
    // separately. `llama_model_kv_bytes` estimates cache tensor payloads
    // for the requested context and slot count without creating a context;
    // allocator overhead and other context owners are excluded.
    LLAMA_API void llama_model_resource_bytes(
            const struct llama_model * model,
            uint64_t * dense_bytes,
            uint64_t * expert_bytes);
    LLAMA_API uint64_t llama_model_largest_expert_component(const struct llama_model * model);
    LLAMA_API uint64_t llama_model_largest_expert_layer(const struct llama_model * model);

    // Conservative computation graph/tensor metadata arena bound for these
    // context settings, including iterative MLA nodes before placement is fitted.
    // Uses native node sizing without creating a context or allocating buffers.
    // Does not include tensor data, scheduler bookkeeping or other host owners.
    // Invalid inputs leave bytes unchanged.
    LLAMA_API bool llama_model_graph_metadata_bytes(
            const struct llama_model * model,
            struct llama_context_params params,
            uint64_t * bytes);

    LLAMA_API uint64_t llama_model_kv_bytes(
            const struct llama_model * model,
            enum ggml_type type_k,
            enum ggml_type type_v,
            enum ggml_type indexer_type_k,
            uint32_t context,
            int32_t mla_attention,
            uint32_t slots,
            bool flash_attention);

    // Copy immutable cache geometry without retaining weights, backend buffers
    // or the model. Queries remain valid after the model is freed. These return
    // tensor-payload estimates, excluding allocator and other context storage.
    LLAMA_API struct llama_kv_size_profile * llama_model_kv_size_profile_create(const struct llama_model * model);
    LLAMA_API void llama_kv_size_profile_free(struct llama_kv_size_profile * profile);
    LLAMA_API uint64_t llama_kv_size_profile_bytes(
            const struct llama_kv_size_profile * profile,
            enum ggml_type type_k, enum ggml_type type_v, enum ggml_type indexer_type_k,
            uint32_t context, int32_t mla_attention, uint32_t slots, bool flash_attention);

    LLAMA_API size_t llama_model_device_count(const struct llama_model * model);
    LLAMA_API bool llama_model_device_memory(
            const struct llama_model * model,
            size_t device_index,
            int32_t * device_id,
            uint64_t * free_bytes,
            uint64_t * total_bytes);

    // Get a llama model tensor
    LLAMA_API struct ggml_tensor * llama_get_model_tensor(struct llama_model * model, const char * name);

    // Returns true if the model contains an encoder that requires llama_encode() call
    LLAMA_API bool llama_model_has_encoder(const struct llama_model * model);

    // Returns true if the model contains a decoder that requires llama_decode() call
    LLAMA_API bool llama_model_has_decoder(const struct llama_model * model);

    // For encoder-decoder models, this function returns id of the token that must be provided
    // to the decoder to start generating output sequence. For other models, it returns -1.
    LLAMA_API llama_token llama_model_decoder_start_token(const struct llama_model * model);

    // Returns true if the model is recurrent (like Mamba, RWKV, etc.)
    LLAMA_API bool llama_model_is_recurrent(const struct llama_model * model);

    // Returns true if the model is hybrid (like Jamba, Granite, etc.)
    LLAMA_API bool llama_model_is_hybrid(const struct llama_model * model);

    LLAMA_API bool llama_model_has_recurrent(const struct llama_model * model);

    // Returns whether the model uses the DeepSeek-V4 architecture.
    LLAMA_API bool llama_model_is_deepseek4(const struct llama_model * model);

    // Returns true if the model is openPangu (conv-only recurrent state that rides the spec-rollback checkpoint)
    LLAMA_API bool llama_model_is_openpangu(const struct llama_model * model);

    LLAMA_API bool llama_kv_cache_is_compacted(const struct llama_context * ctx);

    LLAMA_API llama_pos llama_kv_cache_swa_rewind_floor(const struct llama_context * ctx);

    LLAMA_API llama_pos llama_kv_cache_n_swa(const struct llama_context * ctx);

    // Returns true if the model is a Gemma 4 MTP assistant (external frozen-KV speculative drafter)
    LLAMA_API bool llama_model_is_gemma4_mtp_assistant(const struct llama_model * model);

    LLAMA_API bool llama_model_is_step35(const struct llama_model * model);

    LLAMA_API bool llama_model_is_qwen35_family(const struct llama_model * model);

    LLAMA_API bool llama_model_is_nemotron_h_family(const struct llama_model * model);

    LLAMA_API bool llama_model_is_qwen4exp(const struct llama_model * model);

    LLAMA_API bool llama_is_gemma4_mtp_file(const char * path);

    LLAMA_API bool llama_model_is_split_mode_graph(const struct llama_model * model);

    // Returns false for models whose KV cache cannot be re-positioned after the fact
    // (K-shift / context shift / self-extend), e.g. openPangu's latent cache.
    LLAMA_API bool llama_model_supports_ctx_shift(const struct llama_model * model);

    // Currently true for every model; no architecture is excluded from partial KV reuse.
    LLAMA_API bool llama_model_supports_partial_kv_reuse(const struct llama_model * model);

    // The complete answer for a context: the model-level query above, plus the context options it
    // cannot see (--swa-compress). Matches the gate the engine applies before a K-shift.
    LLAMA_API bool llama_supports_ctx_shift(const struct llama_context * ctx);

    LLAMA_API const char * llama_model_arch_string(const struct llama_model * model);

    // Returns 0 on success
    LLAMA_API uint32_t llama_model_quantize(
            const char * fname_inp,
            const char * fname_out,
            const llama_model_quantize_params * params);

    // Load a LoRA adapter from file
    // The loaded adapter will be associated to the given model, and will be free when the model is deleted
    LLAMA_API struct llama_lora_adapter * llama_lora_adapter_init(
            struct llama_model * model,
            const char * path_lora);

    // Add a loaded LoRA adapter to given context
    // This will not modify model's weight
    LLAMA_API int32_t llama_lora_adapter_set(
            struct llama_context * ctx,
            struct llama_lora_adapter * adapter,
            float scale);

    // Remove a specific LoRA adapter from given context
    // Return -1 if the adapter is not present in the context
    LLAMA_API int32_t llama_lora_adapter_remove(
            struct llama_context * ctx,
            struct llama_lora_adapter * adapter);

    // Remove all LoRA adapters from given context
    LLAMA_API void llama_lora_adapter_clear(
            struct llama_context * ctx);

    // Manually free a LoRA adapter
    // Note: loaded adapters will be free when the associated model is deleted
    LLAMA_API void llama_lora_adapter_free(struct llama_lora_adapter * adapter);

    // Apply a loaded control vector to a llama_context, or if data is NULL, clear
    // the currently loaded vector.
    // n_embd should be the size of a single layer's control, and data should point
    // to an n_embd x n_layers buffer starting from layer 1.
    // il_start and il_end are the layer range the vector should apply to (both inclusive)
    // See llama_control_vector_load in common to load a control vector.
    LLAMA_API int32_t llama_control_vector_apply(
            struct llama_context * lctx,
                     const float * data,
                          size_t   len,
                         int32_t   n_embd,
                         int32_t   il_start,
                         int32_t   il_end);

    //
    // KV cache
    //

    // Information associated with an individual cell in the KV cache view.
    struct llama_kv_cache_view_cell {
        // The position for this cell. Takes KV cache shifts into account.
        // May be negative if the cell is not populated.
        llama_pos pos;
    };

    // An updateable view of the KV cache.
    struct llama_kv_cache_view {
        // Number of KV cache cells. This will be the same as the context size.
        int32_t n_cells;

        // Maximum number of sequences that can exist in a cell. It's not an error
        // if there are more sequences in a cell than this value, however they will
        // not be visible in the view cells_sequences.
        int32_t n_seq_max;

        // Number of tokens in the cache. For example, if there are two populated
        // cells, the first with 1 sequence id in it and the second with 2 sequence
        // ids then you'll have 3 tokens.
        int32_t token_count;

        // Number of populated cache cells.
        int32_t used_cells;

        // Maximum contiguous empty slots in the cache.
        int32_t max_contiguous;

        // Index to the start of the max_contiguous slot range. Can be negative
        // when cache is full.
        int32_t max_contiguous_idx;

        // Information for an individual cell.
        struct llama_kv_cache_view_cell * cells;

        // The sequences for each cell. There will be n_seq_max items per cell.
        llama_seq_id * cells_sequences;
    };

    // work only with partial states, such as recurrent cache (e.g. Mamba)
#define LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY 1

    typedef uint32_t llama_state_seq_flags;

    // Create an empty KV cache view. (use only for debugging purposes)
    LLAMA_API struct llama_kv_cache_view llama_kv_cache_view_init(const struct llama_context * ctx, int32_t n_seq_max);

    // Free a KV cache view. (use only for debugging purposes)
    LLAMA_API void llama_kv_cache_view_free(struct llama_kv_cache_view * view);

    // Update the KV cache view structure with the current state of the KV cache. (use only for debugging purposes)
    LLAMA_API void llama_kv_cache_view_update(const struct llama_context * ctx, struct llama_kv_cache_view * view);

    // Returns the number of tokens in the KV cache (slow, use only for debug)
    // If a KV cell has multiple sequences assigned to it, it will be counted multiple times
    LLAMA_API int32_t llama_get_kv_cache_token_count(const struct llama_context * ctx);

    // Returns the number of used KV cells (i.e. have at least one sequence assigned to them)
    LLAMA_API int32_t llama_get_kv_cache_used_cells(const struct llama_context * ctx);

    // Clear the KV cache - both cell info is erased and KV data is zeroed
    LLAMA_API void llama_kv_cache_clear(
            struct llama_context * ctx);

    // Unified checkpoint API for recurrent/hybrid speculative decoding.
    enum llama_spec_ckpt_mode {
        LLAMA_SPEC_CKPT_NONE        = -1,
        LLAMA_SPEC_CKPT_AUTO        =  0,
        LLAMA_SPEC_CKPT_PER_STEP    =  1,
        LLAMA_SPEC_CKPT_GPU_FALLBACK =  2,
        LLAMA_SPEC_CKPT_CPU         =  3,
    };

    enum llama_spec_ckpt_restore_result {
        LLAMA_SPEC_CKPT_RESTORE_FAILED = 0,
        LLAMA_SPEC_CKPT_RESTORE_DIRECT = 1,
        LLAMA_SPEC_CKPT_RESTORE_BASE_REPLAY_REQUIRED = 2,
    };

    // Initialise the checkpoint system for the upcoming speculation window.
    LLAMA_API int llama_spec_ckpt_init(struct llama_context * ctx, int mode, int max_tokens);

    // Save the current recurrent state as a speculative checkpoint.
    LLAMA_API bool llama_spec_ckpt_save(struct llama_context * ctx, llama_seq_id seq_id);

    // Save a speculative checkpoint; when save_base is false and direct per-step
    // journals are active, skip the pre-window base snapshot (only step >= 0 restores).
    LLAMA_API bool llama_spec_ckpt_save_ex(struct llama_context * ctx, llama_seq_id seq_id, bool save_base);

    // Save speculative checkpoints for multiple sequences in one batched GPU D2D pass.
    // Returns the number of sequences saved successfully; out_ok (if non-null) receives per-seq results.
    LLAMA_API int llama_spec_ckpt_save_batch(
            struct llama_context * ctx,
            const llama_seq_id * seq_ids,
            int n_seqs,
            bool save_base,
            bool * out_ok);

    // Restore the recurrent state after speculative decode.
    // V4.1 supports bounded per-step checkpoints (up to eight tokens): n_past
    // is the checkpoint position and accepted_step is the last retained index
    // within the verified batch (-1 retains none).
    LLAMA_API bool llama_spec_ckpt_restore(struct llama_context * ctx, llama_seq_id seq_id,
                                            llama_pos n_past, int accepted_step);

    LLAMA_API enum llama_spec_ckpt_restore_result llama_spec_ckpt_restore_ex(
            struct llama_context * ctx, llama_seq_id seq_id,
            llama_pos n_past, int accepted_step);

    // Restore speculative checkpoints for multiple sequences in one batched GPU D2D pass.
    // Returns the number of sequences restored (DIRECT or BASE_REPLAY_REQUIRED).
    LLAMA_API int llama_spec_ckpt_restore_batch(
            struct llama_context * ctx,
            const llama_seq_id * seq_ids,
            const llama_pos * n_pasts,
            const int * accepted_steps,
            int n_seqs,
            enum llama_spec_ckpt_restore_result * out_results);

    // Returns true if seq_id currently has an armed or pending zero-replay deferred
    // recurrent commit (so even full-accept must commit via restore_batch).
    LLAMA_API bool llama_spec_ckpt_is_deferred(const struct llama_context * ctx, llama_seq_id seq_id);

    // Generic GPU/CPU fallback holds one checkpoint per configured sequence slot.
    // Discard only this sequence's fallback checkpoint; other windows remain live.
    // Architecture-private/per-step journals retain single-window discard semantics.
    LLAMA_API void llama_spec_ckpt_discard_seq(struct llama_context * ctx, llama_seq_id seq_id);

    // Discard all saved checkpoints and reset internal mode state.
    LLAMA_API void llama_spec_ckpt_discard(struct llama_context * ctx);

    // Returns the remaining token room inside the active FlashKV GPU-sparse page
    // (1..page_tokens) when GPU-resident sparse KV decode is active, or 0 otherwise.
    // Speculative drafters use this to keep verification batches page-aligned without
    // triggering dense KV streaming or prefill VRAM layout restores.
    LLAMA_API int32_t llama_flash_kv_sparse_page_room(const struct llama_context * ctx);

    // Removes all tokens that belong to the specified sequence and have positions in [p0, p1)
    // Returns false if a partial sequence cannot be removed. Removing a whole sequence never fails
    // seq_id < 0 : match any sequence
    // p0 < 0     : [0,  p1]
    // p1 < 0     : [p0, inf)
    LLAMA_API bool llama_kv_cache_seq_rm(
            struct llama_context * ctx,
                    llama_seq_id   seq_id,
                       llama_pos   p0,
                       llama_pos   p1);

    // Copy all tokens that belong to the specified sequence to another sequence
    // Note that this does not allocate extra KV cache memory - it simply assigns the tokens to the new sequence
    // p0 < 0 : [0,  p1]
    // p1 < 0 : [p0, inf)
    LLAMA_API void llama_kv_cache_seq_cp(
            struct llama_context * ctx,
                    llama_seq_id   seq_id_src,
                    llama_seq_id   seq_id_dst,
                       llama_pos   p0,
                       llama_pos   p1);

    // Removes all tokens that do not belong to the specified sequence
    LLAMA_API void llama_kv_cache_seq_keep(
            struct llama_context * ctx,
                    llama_seq_id   seq_id);

    // Adds relative position "delta" to all tokens that belong to the specified sequence and have positions in [p0, p1)
    // If the KV cache is RoPEd, the KV data is updated accordingly:
    //   - lazily on next llama_decode()
    //   - explicitly with llama_kv_cache_update()
    // p0 < 0 : [0,  p1]
    // p1 < 0 : [p0, inf)
    LLAMA_API void llama_kv_cache_seq_add(
            struct llama_context * ctx,
                    llama_seq_id   seq_id,
                       llama_pos   p0,
                       llama_pos   p1,
                       llama_pos   delta);

    // Integer division of the positions by factor of `d > 1`
    // If the KV cache is RoPEd, the KV data is updated accordingly:
    //   - lazily on next llama_decode()
    //   - explicitly with llama_kv_cache_update()
    // p0 < 0 : [0,  p1]
    // p1 < 0 : [p0, inf)
    LLAMA_API void llama_kv_cache_seq_div(
            struct llama_context * ctx,
                    llama_seq_id   seq_id,
                       llama_pos   p0,
                       llama_pos   p1,
                             int   d);

    // Returns the largest position present in the KV cache for the specified sequence
    LLAMA_API llama_pos llama_kv_cache_seq_pos_max(
            struct llama_context * ctx,
                    llama_seq_id   seq_id);

    // Returns the smallest position present in the KV cache for the specified sequence
    LLAMA_API llama_pos llama_kv_cache_seq_pos_min(
        struct llama_context * ctx,
        llama_seq_id   seq_id);

    // Defragment the KV cache
    // This will be applied:
    //   - lazily on next llama_decode()
    //   - explicitly with llama_kv_cache_update()
    LLAMA_API void llama_kv_cache_defrag(struct llama_context * ctx);

    // Experimental mixed-tier KV observability and live retiering. Turbo/TCQ
    // names remain absent from the normal CLI cache parser until Phase 1 gates
    // pass. Retiering is failure-atomic: false leaves the original cache and
    // its sequence metadata unchanged.
    struct llama_kv_cache_layer_types {
        enum ggml_type type_k;
        enum ggml_type type_v;
    };

    LLAMA_API uint32_t llama_kv_cache_layer_count(const struct llama_context * ctx);

    LLAMA_API uint32_t llama_kv_cache_size(const struct llama_context * ctx);

    LLAMA_API bool llama_kv_cache_get_layer_types(
            const struct llama_context * ctx,
            struct llama_kv_cache_layer_types * types,
            uint32_t capacity);

    // Prepare replacement KV storage without changing the live cache. The
    // context must be quiescent and remain owned by the calling thread until
    // the transaction is resolved. At most one KV transaction may be open per
    // context. A transaction handle must not outlive its context unless it has
    // already been rolled back or finalized.
    //
    // publish() installs the prepared cache with allocation-free swaps.
    // rollback() reverses a published swap. finalize() commits a published
    // swap, retires the old cache/checkpoint, and leaves a small finalized
    // handle for free(). free() drops a prepared candidate and automatically
    // rolls back a published-but-unfinalized transaction. State-changing calls
    // return false outside their documented prepare -> publish ->
    // rollback/finalize order; free(NULL) is a no-op.
    LLAMA_API llama_kv_cache_transaction_t llama_kv_cache_prepare_resize(
            struct llama_context * ctx,
            uint32_t size);

    LLAMA_API llama_kv_cache_transaction_t llama_kv_cache_prepare_retier(
            struct llama_context * ctx,
            const enum ggml_type * type_k_layers,
            const enum ggml_type * type_v_layers,
            uint32_t n_layers);

    LLAMA_API bool llama_kv_cache_transaction_publish(
            llama_kv_cache_transaction_t transaction);

    LLAMA_API bool llama_kv_cache_transaction_rollback(
            llama_kv_cache_transaction_t transaction);

    LLAMA_API bool llama_kv_cache_transaction_finalize(
            llama_kv_cache_transaction_t transaction);

    LLAMA_API void llama_kv_cache_transaction_free(
            llama_kv_cache_transaction_t transaction);

    LLAMA_API bool llama_kv_cache_retier(
            struct llama_context * ctx,
            const enum ggml_type * type_k_layers,
            const enum ggml_type * type_v_layers,
            uint32_t n_layers);

    // Failure-atomically replace the active KV storage while preserving every
    // occupied cell. The requested size must respect backend padding and cannot
    // exceed the immutable load-time context limit. On success llama_n_ctx()
    // reports the new active graph/KV geometry.
    LLAMA_API bool llama_kv_cache_resize(struct llama_context * ctx, uint32_t size);

    // ESE Elastic KV ("Don't worry about KV"): query prescanned limits & grow live on demand.
    LLAMA_API uint32_t llama_kv_cache_elastic_max_size(const struct llama_context * ctx);
    LLAMA_API uint32_t llama_kv_cache_elastic_soft_limit(const struct llama_context * ctx);
    LLAMA_API uint64_t llama_kv_cache_bytes_per_token(const struct llama_context * ctx);
    LLAMA_API bool     llama_kv_cache_elastic_grow(struct llama_context * ctx, uint32_t min_size);

    // ESE FlashKV: 4 KiB-aligned 3-tier paged KV prefix store (VRAM <-> Pinned RAM <-> NVMe io_uring).
    struct llama_flash_kv_params {
        const char * dir;             // NVMe pool directory (NULL or "" for RAM-only paged cache)
        uint64_t     ram_mib;         // warm RAM page pool in MiB (default: 2048)
        uint64_t     disk_mib;        // cold NVMe pool in MiB (default: 16384)
        uint32_t     page_tokens;     // tokens per KV page (default: 16)
        uint32_t     queue_depth;     // NVMe io_uring target queue depth (default: 32)
        uint32_t     staging_mib;     // double-buffered pinned staging MiB (default: 64)
        bool         persist_index;   // persist flashkv.index across restarts (default: true)
        bool         use_direct_io;   // prefer O_DIRECT + btrfs NOCOW (default: true)
        bool         verify_crc;      // CRC32C verify NVMe page reads (default: true)
    };

    struct llama_flash_kv_stats {
        bool     enabled;
        bool     nvme_enabled;
        bool     direct_io_active;
        bool     nocow_enabled;
        bool     staging_cuda_pinned;
        uint32_t page_tokens;
        uint64_t page_stride_bytes;
        uint64_t ram_capacity_pages;
        uint64_t ram_resident_pages;
        uint64_t disk_capacity_pages;
        uint64_t disk_resident_pages;
        uint64_t ram_hits;
        uint64_t disk_hits;
        uint64_t pages_saved;
        uint64_t pages_dedup_skipped;
        uint64_t pages_restored;
        uint64_t tokens_restored;
        uint64_t restore_calls;
        uint64_t save_calls;
        uint64_t restore_total_ns;
        uint64_t save_d2h_total_ns;
        uint64_t nvme_read_bytes;
        uint64_t nvme_write_bytes;
        uint64_t nvme_read_ns;
        uint64_t nvme_write_ns;
        uint64_t crc_errors;
        uint64_t pending_writes;
    };

    LLAMA_API struct llama_flash_kv_params llama_flash_kv_default_params(void);
    LLAMA_API bool     llama_flash_kv_init(struct llama_context * ctx, struct llama_flash_kv_params params);
    LLAMA_API void     llama_flash_kv_free(struct llama_context * ctx);
    LLAMA_API bool     llama_flash_kv_is_enabled(const struct llama_context * ctx);
    LLAMA_API uint32_t llama_flash_kv_page_tokens(const struct llama_context * ctx);
    LLAMA_API size_t   llama_flash_kv_save_seq(
            struct llama_context * ctx,
            llama_seq_id           seq_id,
            const llama_token    * tokens,
            size_t                 n_tokens);
    LLAMA_API bool     llama_flash_kv_restore_prefix(
            struct llama_context * ctx,
            llama_seq_id           seq_id,
            const llama_token    * tokens,
            size_t                 n_tokens,
            size_t                 max_restore_tokens,
            size_t                 vram_matched_tokens,
            size_t               * out_restored_tokens);
    LLAMA_API void     llama_flash_kv_flush(struct llama_context * ctx);
    LLAMA_API bool     llama_flash_kv_get_stats(const struct llama_context * ctx, struct llama_flash_kv_stats * out);
    LLAMA_API uint32_t llama_flash_kv_stream_layer_count(const struct llama_context * ctx);
    LLAMA_API uint64_t llama_flash_kv_stream_vram_bytes(const struct llama_context * ctx);
    LLAMA_API uint32_t llama_flash_kv_nvme_layer_count(const struct llama_context * ctx);
    LLAMA_API uint64_t llama_flash_kv_nvme_swap_bytes(const struct llama_context * ctx);

    struct llama_expert_cache_transaction;
    typedef struct llama_expert_cache_transaction * llama_expert_cache_transaction_t;

    // Prepare a complete expert-cache replacement without changing context
    // parameters or graph policy. The opaque handle may be held beside other
    // prepared resource transactions by the context owner.
    //
    // publish() installs the prepared scheduler cache, publishes the target
    // context parameters, and resets graph reuse. rollback() restores both the
    // previous cache and context policy. finalize() irreversibly retires the
    // old cache but retains a finalized handle for free(). Freeing a prepared
    // transaction discards it; freeing a published transaction rolls it back.
    LLAMA_API llama_expert_cache_transaction_t llama_expert_cache_prepare_resize(
            struct llama_context * ctx,
            uint64_t bytes_per_device);
    LLAMA_API bool llama_expert_cache_transaction_publish(
            llama_expert_cache_transaction_t transaction);
    LLAMA_API bool llama_expert_cache_transaction_rollback(
            llama_expert_cache_transaction_t transaction);
    LLAMA_API bool llama_expert_cache_transaction_finalize(
            llama_expert_cache_transaction_t transaction);
    LLAMA_API void llama_expert_cache_transaction_free(
            llama_expert_cache_transaction_t transaction);

    // Failure-atomically replace the bounded per-device expert cache while the
    // context is quiescent. Resident experts are migrated into the prepared
    // replacement before it becomes visible; false retains the prior cache.
    // This convenience API composes prepare -> publish -> finalize.
    LLAMA_API bool llama_expert_cache_resize(
            struct llama_context * ctx,
            uint64_t bytes_per_device);

    // Live resource-pool accounting for control planes. This is a read-only
    // snapshot and does not synchronize a device. Call it from the context
    // owner thread (the server routes it through its task queue).
    struct llama_resource_snapshot {
        uint32_t kv_capacity_tokens;
        uint32_t kv_used_cells;
        uint64_t kv_allocated_bytes;
        uint64_t expert_ram_capacity_bytes;
        uint64_t expert_ram_resident_bytes;
        uint64_t expert_ram_active_leases;
        uint32_t device_count;
        uint32_t kv_max_capacity_tokens;
    };

    struct llama_resource_device_snapshot {
        int32_t device_id;
        uint64_t expert_cache_capacity_bytes;
        uint64_t expert_cache_allocated_bytes;
        uint64_t expert_cache_resident_bytes;
        uint64_t expert_prefill_capacity_bytes;
        uint64_t expert_prefill_allocated_bytes;
    };

    LLAMA_API uint32_t llama_resource_device_count(const struct llama_context * ctx);

    LLAMA_API bool llama_resource_get_snapshot(
            const struct llama_context * ctx,
            struct llama_resource_snapshot * snapshot,
            struct llama_resource_device_snapshot * devices,
            uint32_t device_capacity);

    enum llama_resource_memory_category {
        LLAMA_RESOURCE_MEMORY_WEIGHTS = 0,
        LLAMA_RESOURCE_MEMORY_MAPPED_WEIGHTS = 1,
        LLAMA_RESOURCE_MEMORY_KV = 2,
        LLAMA_RESOURCE_MEMORY_CHECKPOINT = 3,
        LLAMA_RESOURCE_MEMORY_GRAPH = 4,
        LLAMA_RESOURCE_MEMORY_OUTPUT = 5,
        LLAMA_RESOURCE_MEMORY_KV_TRANSACTION = 6,
        LLAMA_RESOURCE_MEMORY_HOST_METADATA = 7,
        LLAMA_RESOURCE_MEMORY_HOST_JOURNAL = 8,
        LLAMA_RESOURCE_MEMORY_EXPERT_CACHE = 9,
        LLAMA_RESOURCE_MEMORY_EXPERT_PREFILL = 10,
        LLAMA_RESOURCE_MEMORY_PLE_CACHE = 11,
        LLAMA_RESOURCE_MEMORY_PLE_STAGING = 12,
        LLAMA_RESOURCE_MEMORY_HANDOFF = 13,
        LLAMA_RESOURCE_MEMORY_CUDA_POOL = 14,
    };

    struct llama_resource_memory_pool {
        // Scheduler backend index for device storage; -1 host, -2 unknown.
        int32_t backend_id;
        enum llama_resource_memory_category category;
        uint64_t bytes;
    };

    // Owner-thread, read-only inventory of tracked native storage capacities.
    // MAPPED_WEIGHTS is virtual mapped span, not resident/allocated RAM.
    // Explicit buffers/metadata contexts are deduplicated. Excludes OS page
    // cache, vendor-library/driver workspaces and untracked
    // provider heaps/bookkeeping. PLE cache arenas/slots/index requests are tracked.
    // CUDA_POOL includes active and cached physical backing, excluding its
    // virtual reservation. Its bytes must not also be counted as graph buffers.
    // Query with pools=nullptr/capacity=0. Insufficient capacity returns false,
    // publishes the required count, and leaves every pool element untouched.
    LLAMA_API bool llama_resource_get_memory_pools(
            const struct llama_context * ctx,
            struct llama_resource_memory_pool * pools,
            uint32_t capacity,
            uint32_t * count);

    // Translate a memory-pool scheduler backend to a resource-plan device ID.
    // Host storage maps to -1; CUDA storage maps to its physical device ID.
    // Unknown locations and unsupported accelerator types return false and
    // leave device_id untouched. Call from the context owner thread.
    LLAMA_API bool llama_resource_backend_device_id(
            const struct llama_context * ctx, int32_t backend_id, int32_t * device_id);

    struct llama_kv_preparation_memory {
        uint64_t host_metadata_bytes;
        uint64_t host_staging_bytes;
        uint32_t device_count;
    };

    struct llama_kv_preparation_device {
        // Resource-plan device ID: -1 host, nonnegative physical CUDA ID.
        int32_t device_id;
        uint64_t kv_bytes;
    };

    // Owner-thread read-only replacement sizing for supported resize layouts.
    // Builds bounded tensor metadata, never KV buffers or migration payloads.
    // Reported metadata is tracked array/context capacity; excludes allocator
    // bookkeeping and untracked container nodes. Staging is a bounded request.
    // Query with devices=nullptr/capacity=0. Insufficient capacity publishes
    // device_count only and leaves caller rows untouched; invalid input leaves
    // both outputs untouched. Existing allocations/state remain unchanged.
    LLAMA_API bool llama_kv_cache_resize_memory(
            const struct llama_context * ctx, uint32_t target_size,
            struct llama_kv_preparation_memory * memory,
            struct llama_kv_preparation_device * devices, uint32_t capacity);
    LLAMA_API bool llama_kv_cache_retier_memory(
            const struct llama_context * ctx,
            const enum ggml_type * type_k_layers, const enum ggml_type * type_v_layers,
            uint32_t n_layers, struct llama_kv_preparation_memory * memory,
            struct llama_kv_preparation_device * devices, uint32_t capacity);
    // Alternate storage currently retained by a transaction and its measured
    // migration staging peak. Uses the same count/capacity output contract.
    LLAMA_API bool llama_kv_cache_transaction_memory(
            llama_kv_cache_transaction_t transaction,
            struct llama_kv_preparation_memory * memory,
            struct llama_kv_preparation_device * devices, uint32_t capacity);

    // Apply the KV cache updates (such as K-shifts, defragmentation, etc.)
    // Positive return values does not mean a fatal error, but rather a warning.
    //    0 - success
    //    1 - Context overflow in a model where k-shift is not supported
    LLAMA_API int32_t llama_kv_cache_update(struct llama_context * ctx);

    //
    // State / sessions
    //

    // Returns the *actual* size in bytes of the state
    // (rng, logits, embedding and kv_cache)
    // Only use when saving the state, not when restoring it, otherwise the size may be too small.
    LLAMA_API size_t llama_state_get_size(struct llama_context * ctx);
    LLAMA_API DEPRECATED(size_t llama_get_state_size(struct llama_context * ctx),
        "use llama_state_get_size instead");

    // Copies the state to the specified destination address.
    // Destination needs to have allocated enough memory.
    // Returns the number of bytes copied
    LLAMA_API size_t llama_state_get_data(
            struct llama_context * ctx,
                         uint8_t * dst,
                          size_t   size);
    LLAMA_API DEPRECATED(size_t llama_copy_state_data(
            struct llama_context * ctx,
                         uint8_t * dst),
        "use llama_state_get_data instead");

    // Set the state reading from the specified address
    // Returns the number of bytes read
    LLAMA_API size_t llama_state_set_data(
            struct llama_context * ctx,
                   const uint8_t * src,
                          size_t   size);
    LLAMA_API DEPRECATED(size_t llama_set_state_data(
            struct llama_context * ctx,
                   const uint8_t * src),
        "use llama_state_set_data instead");

    // Save/load session file
    LLAMA_API bool llama_state_load_file(
            struct llama_context * ctx,
                      const char * path_session,
                     llama_token * tokens_out,
                          size_t   n_token_capacity,
                          size_t * n_token_count_out);
    LLAMA_API DEPRECATED(bool llama_load_session_file(
            struct llama_context * ctx,
                      const char * path_session,
                     llama_token * tokens_out,
                          size_t   n_token_capacity,
                          size_t * n_token_count_out),
        "use llama_state_load_file instead");

    LLAMA_API bool llama_state_save_file(
            struct llama_context * ctx,
                      const char * path_session,
               const llama_token * tokens,
                          size_t   n_token_count);
    LLAMA_API DEPRECATED(bool llama_save_session_file(
            struct llama_context * ctx,
                      const char * path_session,
               const llama_token * tokens,
                          size_t   n_token_count),
        "use llama_state_save_file instead");

    // Get the exact size needed to copy the KV cache of a single sequence
    LLAMA_API size_t llama_state_seq_get_size(
            struct llama_context * ctx,
                    llama_seq_id   seq_id,
           llama_state_seq_flags   flags);

    // Copy the KV cache of a single sequence into the specified buffer
    LLAMA_API size_t llama_state_seq_get_data(
            struct llama_context * ctx,
                         uint8_t * dst,
                          size_t   size,
                    llama_seq_id   seq_id,
           llama_state_seq_flags   flags);

    // Copy the sequence data (originally copied with `llama_state_seq_get_data`) into the specified sequence
    // Returns:
    //  - Positive: Ok
    //  - Zero: Failed to load
    LLAMA_API size_t llama_state_seq_set_data(
            struct llama_context * ctx,
                   const uint8_t * src,
                          size_t   size,
                    llama_seq_id   dest_seq_id,
           llama_state_seq_flags   flags);

    LLAMA_API size_t llama_state_seq_save_file(
            struct llama_context * ctx,
                      const char * filepath,
                    llama_seq_id   seq_id,
               const llama_token * tokens,
                          size_t   n_token_count);

    LLAMA_API size_t llama_state_seq_load_file(
            struct llama_context * ctx,
                      const char * filepath,
                    llama_seq_id   dest_seq_id,
                     llama_token * tokens_out,
                          size_t   n_token_capacity,
                          size_t * n_token_count_out);

    // ESE Native GDN-Only Continual Learning Cartridge API (O(1) constant-size BF16 recurrent state, 0 KV bytes)
    // Saves only the recurrent SSM fast-weight matrices (excluding full-attention KV, rolling conv, and PLE)
    // into a compact portable BF16 .gdn cartridge file (~30 MiB on Qwen4-35B).
    // Returns bytes written, or 0 on failure.
    LLAMA_API size_t llama_state_seq_save_gdn_cartridge_file(
            struct llama_context * ctx,
                      const char * filepath,
                    llama_seq_id   seq_id,
                        uint64_t   n_tokens_ingested);

    // Loads a .gdn cartridge file directly into dest_seq_id's recurrent state, zeros rolling conv/PLE,
    // and arms the cartridge so the next pos == 0 decode preserves the loaded recurrent state
    // while leaving full-attention KV at n_past = 0.
    // Returns bytes read, or 0 on failure.
    LLAMA_API size_t llama_state_seq_load_gdn_cartridge_file(
            struct llama_context * ctx,
                      const char * filepath,
                    llama_seq_id   dest_seq_id,
                        uint64_t * n_tokens_ingested_out);

    // Loads a .gdn cartridge from an in-memory buffer into dest_seq_id and arms it for pos == 0.
    // Returns bytes read, or 0 on failure.
    LLAMA_API size_t llama_state_seq_set_gdn_cartridge_data(
            struct llama_context * ctx,
                   const uint8_t * src,
                          size_t   size,
                    llama_seq_id   dest_seq_id,
                        uint64_t * n_tokens_ingested_out);

    // Disarms any armed GDN cartridge on seq_id so the next pos == 0 decode resets recurrent state to zero.
    LLAMA_API void llama_state_seq_clear_gdn_cartridge(
            struct llama_context * ctx,
                    llama_seq_id   seq_id);

    //
    // Decoding
    //

    // Return batch for single sequence of tokens starting at pos_0
    //
    // NOTE: this is a helper function to facilitate transition to the new batch API - avoid using it
    //
    LLAMA_API struct llama_batch llama_batch_get_one(
                  llama_token * tokens,
                      int32_t   n_tokens,
                    llama_pos   pos_0,
                 llama_seq_id   seq_id);

    // Allocates a batch of tokens on the heap that can hold a maximum of n_tokens
    // Each token can be assigned up to n_seq_max sequence ids
    // The batch has to be freed with llama_batch_free()
    // If embd != 0, llama_batch.embd will be allocated with size of n_tokens * embd * sizeof(float)
    // Otherwise, llama_batch.token will be allocated to store n_tokens llama_token
    // The rest of the llama_batch members are allocated with size n_tokens
    // All members are left uninitialized
    LLAMA_API struct llama_batch llama_batch_init(
            int32_t n_tokens,
            int32_t embd,
            int32_t n_seq_max);

    // Frees a batch of tokens allocated with llama_batch_init()
    LLAMA_API void llama_batch_free(struct llama_batch batch);

    // Processes a batch of tokens with the encoder part of the encoder-decoder model.
    // Stores the encoder output internally for later use by the decoder cross-attention layers.
    //   0 - success
    // < 0 - error
    LLAMA_API int32_t llama_encode(
            struct llama_context * ctx,
              struct llama_batch   batch);

    // Positive return values does not mean a fatal error, but rather a warning.
    //   0 - success
    //   1 - could not find a KV slot for the batch (try reducing the size of the batch or increase the context)
    //  -4 - graph aborted (LLAMA_DECODE_ERROR_ABORTED)
    // < 0 - error
    LLAMA_API int32_t llama_decode(
            struct llama_context * ctx,
              struct llama_batch   batch);

    // An aborted graph may have written state. Restore a checkpoint or clear
    // before replay; shrinking the batch is not recovery from this error.
    enum llama_decode_error {
        LLAMA_DECODE_ERROR_ABORTED = -4,
    };

    // Set the number of threads used for decoding
    // n_threads is the number of threads used for generation (single token)
    // n_threads_batch is the number of threads used for prompt and batch processing (multiple tokens)
    LLAMA_API void llama_set_n_threads(struct llama_context * ctx, uint32_t n_threads, uint32_t n_threads_batch);

    // pin CPU worker threads to the given logical CPUs (Linux only); thread t ->
    // cpus[t % n_cpus]. Configure before compute, n_cpus == 0 disables pinning.
    LLAMA_API void llama_set_cpu_affinity(struct llama_context * ctx, const int32_t * cpus, int n_cpus);

    // Get the number of threads used for generation of a single token.
    LLAMA_API uint32_t llama_n_threads(struct llama_context * ctx);

    // Get the number of threads used for prompt and batch processing (multiple token).
    LLAMA_API uint32_t llama_n_threads_batch(struct llama_context * ctx);

    // Set whether the model is in embeddings mode or not
    // If true, embeddings will be returned but logits will not
    LLAMA_API void llama_set_embeddings(struct llama_context * ctx, bool embeddings);

    // Set whether to use causal attention or not
    // If set to true, the model will only attend to the past tokens
    LLAMA_API void llama_set_causal_attn(struct llama_context * ctx, bool causal_attn);

    // Set whether the model is in warmup mode or not
    LLAMA_API void llama_set_warmup(struct llama_context * ctx, bool warmup);

    // Set abort callback
    LLAMA_API void llama_set_abort_callback(struct llama_context * ctx, ggml_abort_callback abort_callback, void * abort_callback_data);

    // Wait until all computations are finished
    // This is automatically done when using one of the functions below to obtain the computation results
    // and is not necessary to call it explicitly in most cases
    LLAMA_API void llama_synchronize(struct llama_context * ctx);

    // Token logits obtained from the last call to llama_decode()
    // The logits for which llama_batch.logits[i] != 0 are stored contiguously
    // in the order they have appeared in the batch.
    // Rows: number of tokens for which llama_batch.logits[i] != 0
    // Cols: n_vocab
    LLAMA_API float * llama_get_logits(struct llama_context * ctx);

    // Logits for the ith token. For positive indices, Equivalent to:
    // llama_get_logits(ctx) + ctx->output_ids[i]*n_vocab
    // Negative indices can be used to access logits in reverse order, -1 is the last logit.
    // returns NULL for invalid ids.
    LLAMA_API float * llama_get_logits_ith(struct llama_context * ctx, int32_t i);

    // Get the argmax token ID for DFlash draft position i without materializing full logits.
    // Returns LLAMA_TOKEN_NULL if argmax is not available (falls back to logits path).
    LLAMA_API llama_token llama_get_dflash_draft_token_ith(struct llama_context * ctx, int32_t i);

    // Materialize the DFlash draft logits on the host for llama_get_logits_ith(); off by default.
    LLAMA_API void llama_set_dflash_want_logits(struct llama_context * ctx, bool want);

    // Copy DFlash2 selector lattice after a draft decode with top_k*top_k scores
    // and top_k candidate IDs per position.
    LLAMA_API int32_t llama_get_dflash_draft_lattice_top_k(struct llama_context * ctx);
    LLAMA_API int32_t llama_get_dflash_draft_lattice_n_positions(struct llama_context * ctx);
    LLAMA_API bool llama_copy_dflash_draft_lattice(
            struct llama_context * ctx,
            float * scores, size_t score_count,
            int32_t * ids, size_t id_count);

    // Get all output token embeddings.
    // when pooling_type == LLAMA_POOLING_TYPE_NONE or when using a generative model,
    // the embeddings for which llama_batch.logits[i] != 0 are stored contiguously
    // in the order they have appeared in the batch.
    // shape: [n_outputs*n_embd]
    // Otherwise, returns NULL.
    LLAMA_API float * llama_get_embeddings(struct llama_context * ctx);

    // Get the embeddings for the ith token. For positive indices, Equivalent to:
    // llama_get_embeddings(ctx) + ctx->output_ids[i]*n_embd
    // Negative indices can be used to access embeddings in reverse order, -1 is the last embedding.
    // shape: [n_embd] (1-dimensional)
    // returns NULL for invalid ids.
    LLAMA_API float * llama_get_embeddings_ith(struct llama_context * ctx, int32_t i);

    // Get the embeddings for a sequence id
    // Returns NULL if pooling_type is LLAMA_POOLING_TYPE_NONE
    // shape: [n_embd] (1-dimensional)
    LLAMA_API float * llama_get_embeddings_seq(struct llama_context * ctx, llama_seq_id seq_id);

    //
    // Vocab
    //

    LLAMA_API const char * llama_token_get_text(const struct llama_model * model, llama_token token);

    LLAMA_API float llama_token_get_score(const struct llama_model * model, llama_token token);

    LLAMA_API enum llama_token_attr llama_token_get_attr(const struct llama_model * model, llama_token token);

    // Check if the token is supposed to end generation (end-of-generation, eg. EOS, EOT, etc.)
    LLAMA_API bool llama_token_is_eog(const struct llama_model * model, llama_token token);
    LLAMA_API bool llama_vocab_is_eog(const struct llama_vocab * vocab, llama_token token);

    // Identify if Token Id is a control token or a render-able token
    LLAMA_API bool llama_token_is_control(const struct llama_model * model, llama_token token);

    // Special tokens
    LLAMA_API llama_token llama_token_bos(const struct llama_model * model); // beginning-of-sentence
    LLAMA_API llama_token llama_token_eos(const struct llama_model * model); // end-of-sentence
    LLAMA_API llama_token llama_token_cls(const struct llama_model * model); // classification
    LLAMA_API llama_token llama_token_sep(const struct llama_model * model); // sentence separator
    LLAMA_API llama_token llama_token_nl (const struct llama_model * model); // next-line
    LLAMA_API llama_token llama_token_pad(const struct llama_model * model); // padding

    // Returns -1 if unknown, 1 for true or 0 for false.
    LLAMA_API int32_t llama_add_bos_token(const struct llama_model * model);

    // Returns -1 if unknown, 1 for true or 0 for false.
    LLAMA_API int32_t llama_add_eos_token(const struct llama_model * model);

    // Codellama infill tokens
    LLAMA_API llama_token llama_token_prefix(const struct llama_model * model); // Beginning of infill prefix
    LLAMA_API llama_token llama_token_middle(const struct llama_model * model); // Beginning of infill middle
    LLAMA_API llama_token llama_token_suffix(const struct llama_model * model); // Beginning of infill suffix
    LLAMA_API llama_token llama_token_eot   (const struct llama_model * model); // End of infill middle

    //
    // Tokenization
    //

    /// @details Convert the provided text into tokens.
    /// @param tokens The tokens pointer must be large enough to hold the resulting tokens.
    /// @return Returns the number of tokens on success, no more than n_tokens_max
    /// @return Returns a negative number on failure - the number of tokens that would have been returned
    /// @param add_special Allow to add BOS and EOS tokens if model is configured to do so.
    /// @param parse_special Allow tokenizing special and/or control tokens which otherwise are not exposed and treated
    ///                      as plaintext. Does not insert a leading space.
    LLAMA_API int32_t llama_tokenize(
        const struct llama_model * model,
                      const char * text,
                         int32_t   text_len,
                     llama_token * tokens,
                         int32_t   n_tokens_max,
                            bool   add_special,
                            bool   parse_special);
    LLAMA_API int32_t llama_vocab_tokenize(
        const struct llama_vocab * vocab,
                      const char * text,
                         int32_t   text_len,
                     llama_token * tokens,
                         int32_t   n_tokens_max,
                            bool   add_special,
                            bool   parse_special);

    // Token Id -> Piece.
    // Uses the vocabulary in the provided context.
    // Does not write null terminator to the buffer.
    // User can skip up to 'lstrip' leading spaces before copying (useful when encoding/decoding multiple tokens with 'add_space_prefix')
    // @param special If true, special tokens are rendered in the output.
    LLAMA_API int32_t llama_token_to_piece(
              const struct llama_model * model,
                           llama_token   token,
                                  char * buf,
                               int32_t   length,
                               int32_t   lstrip,
                                  bool   special);
    LLAMA_API int32_t llama_token_to_piece_vocab(
              const struct llama_vocab * vocab,
                           llama_token   token,
                                  char * buf,
                               int32_t   length,
                               int32_t   lstrip,
                                  bool   special);

    /// @details Convert the provided tokens into text (inverse of common_tokenize()).
    /// @param text The char pointer must be large enough to hold the resulting text.
    /// @return Returns the number of chars/bytes on success, no more than text_len_max.
    /// @return Returns a negative number on failure - the number of chars/bytes that would have been returned.
    /// @param remove_special Allow to remove BOS and EOS tokens if model is configured to do so.
    /// @param unparse_special If true, special tokens are rendered in the output.
    //LLAMA_API int32_t llama_detokenize(
    //    const struct llama_model * model,
    //           const llama_token * tokens,
    //                     int32_t   n_tokens,
    //                        char * text,
    //                     int32_t   text_len_max,
    //                        bool   remove_special,
    //                        bool   unparse_special);

    LLAMA_API int32_t llama_detokenize(
        const struct llama_vocab * vocab,
        const llama_token * tokens,
        int32_t   n_tokens,
        char * text,
        int32_t   text_len_max,
        bool   remove_special,
        bool   unparse_special);

    //
    // Chat templates
    //

    /// Apply chat template. Inspired by hf apply_chat_template() on python.
    /// Both "model" and "custom_template" are optional, but at least one is required. "custom_template" has higher precedence than "model"
    /// NOTE: This function does not use a jinja parser. It only support a pre-defined list of template. See more: https://github.com/ggerganov/llama.cpp/wiki/Templates-supported-by-llama_chat_apply_template
    /// @param tmpl A Jinja template to use for this chat. If this is nullptr, the model’s default chat template will be used instead.
    /// @param chat Pointer to a list of multiple llama_chat_message
    /// @param n_msg Number of llama_chat_message in this chat
    /// @param add_ass Whether to end the prompt with the token(s) that indicate the start of an assistant message.
    /// @param buf A buffer to hold the output formatted prompt. The recommended alloc size is 2 * (total number of characters of all messages)
    /// @param length The size of the allocated buffer
    /// @return The total number of bytes of the formatted prompt. If is it larger than the size of buffer, you may need to re-alloc it and then re-apply the template.
    LLAMA_API int32_t llama_chat_apply_template(
                            const char * tmpl,
       const struct llama_chat_message * chat,
                                size_t   n_msg,
                                  bool   add_ass,
                                  char * buf,
                               int32_t   length);
    // Get list of built-in chat templates
    LLAMA_API int32_t llama_chat_builtin_templates(const char ** output, size_t len);

    typedef void* llama_sampler_context_t;

    struct llama_sampler;

    // user code can implement the interface below in order to create custom llama_sampler
    struct llama_sampler_i {
        const char* (*name)  (const struct llama_sampler*);                               // can be NULL
        void                   (*accept)(struct llama_sampler*, llama_token);             // can be NULL
        void                   (*apply) (struct llama_sampler*, llama_token_data_array*); // required
        void                   (*reset) (struct llama_sampler*);                          // can be NULL
        struct llama_sampler* (*clone) (const struct llama_sampler*);                     // can be NULL if ctx is NULL
        void                   (*free)  (struct llama_sampler* smpl);                     // can be NULL if ctx is NULL
    };

    struct llama_sampler {
        struct llama_sampler_i* iface;
        llama_sampler_context_t   ctx;
    };

    //
    // Grammar
    //

    /// Initialize a llama_grammar.
    ///
    /// @param rules The rule elements of the grammar to initialize.
    /// @param n_rules The number of rules.
    /// @param start_rule_index The index of the root rule (the starting point of the grammar).
    /// @return The initialized llama_grammar or nullptr if initialization failed.
    //LLAMA_API struct llama_grammar * llama_grammar_init(
    //        const llama_grammar_element ** rules,
    //                             size_t    n_rules,
    //                             size_t    start_rule_index);

    struct llama_sampler_grammar;
    LLAMA_API void llama_grammar_init_lazy(struct llama_sampler_grammar * grammar);

    LLAMA_API void llama_grammar_free(struct llama_grammar * grammar);

    LLAMA_API struct llama_grammar * llama_grammar_copy(const struct llama_grammar * grammar);

    /// @details Apply constraints from grammar
    LLAMA_API void llama_grammar_apply(
            const struct llama_grammar * grammar,
            const struct llama_context * ctx,
                llama_token_data_array * candidates);
    LLAMA_API DEPRECATED(void llama_sample_grammar(
            struct llama_context * ctx,
          llama_token_data_array * candidates,
      const struct llama_grammar * grammar),
        "use llama_grammar_apply instead");

    /// @details Accepts the sampled token into the grammar
    LLAMA_API void llama_grammar_accept_token(
            struct llama_grammar * grammar,
            struct llama_context * ctx,
                     llama_token   token);

    //
    // Sampling functions
    //

    // Sets the current rng seed.
    LLAMA_API void llama_set_rng_seed(struct llama_context * ctx, uint32_t seed);

    /// @details Repetition penalty described in CTRL academic paper https://arxiv.org/abs/1909.05858, with negative logit fix.
    /// @details Frequency and presence penalties described in OpenAI API https://platform.openai.com/docs/api-reference/parameter-details.
    LLAMA_API void llama_sample_repetition_penalties(
            struct llama_context * ctx,
          llama_token_data_array * candidates,
               const llama_token * last_tokens,
                          size_t   penalty_last_n,
                           float   penalty_repeat,
                           float   penalty_freq,
                           float   penalty_present);

    /// @details Apply classifier-free guidance to the logits as described in academic paper "Stay on topic with Classifier-Free Guidance" https://arxiv.org/abs/2306.17806
    /// @param logits Logits extracted from the original generation context.
    /// @param logits_guidance Logits extracted from a separate context from the same model. Other than a negative prompt at the beginning, it should have all generated and user input tokens copied from the main context.
    /// @param scale Guidance strength. 1.0f means no guidance. Higher values mean stronger guidance.
    LLAMA_API void llama_sample_apply_guidance(
              struct llama_context * ctx,
                             float * logits,
                             float * logits_guidance,
                             float   scale);

    /// @details Sorts candidate tokens by their logits in descending order and calculate probabilities based on logits.
    LLAMA_API void llama_sample_softmax(
            struct llama_context * ctx,
          llama_token_data_array * candidates);

    LLAMA_API void llama_sample_dist(
        struct llama_context * ctx,
        llama_token_data_array * candidates);

    /// @details Top-K sampling described in academic paper "The Curious Case of Neural Text Degeneration" https://arxiv.org/abs/1904.09751
    LLAMA_API void llama_sample_top_k(
            struct llama_context * ctx,
          llama_token_data_array * candidates,
                         int32_t   k,
                          size_t   min_keep);

    /// @details Nucleus sampling described in academic paper "The Curious Case of Neural Text Degeneration" https://arxiv.org/abs/1904.09751
    LLAMA_API void llama_sample_top_p(
            struct llama_context * ctx,
          llama_token_data_array * candidates,
                           float   p,
                          size_t   min_keep);

    /// @details Minimum P sampling as described in https://github.com/ggerganov/llama.cpp/pull/3841
    LLAMA_API void llama_sample_min_p(
            struct llama_context * ctx,
          llama_token_data_array * candidates,
                           float   p,
                          size_t   min_keep);

    /// @details Tail Free Sampling described in https://www.trentonbricken.com/Tail-Free-Sampling/.
    LLAMA_API void llama_sample_tail_free(
            struct llama_context * ctx,
          llama_token_data_array * candidates,
                           float   z,
                          size_t   min_keep);

    /// @details Locally Typical Sampling implementation described in the paper https://arxiv.org/abs/2202.00666.
    LLAMA_API void llama_sample_typical(
            struct llama_context * ctx,
          llama_token_data_array * candidates,
                           float   p,
                          size_t   min_keep);

    /// @details Dynamic temperature implementation described in the paper https://arxiv.org/abs/2309.02772.
    LLAMA_API void llama_sample_entropy(
            struct llama_context * ctx,
          llama_token_data_array * candidates_p,
                           float   min_temp,
                           float   max_temp,
                           float   exponent_val);

    LLAMA_API void llama_sample_temp(
            struct llama_context * ctx,
          llama_token_data_array * candidates,
                           float   temp);

    /// @details XTC sampler as described in https://github.com/oobabooga/text-generation-webui/pull/6335
    LLAMA_API void llama_sample_xtc(
            struct llama_context * ctx,
          llama_token_data_array * candidates_p,
                           float   probability,
                           float   threshold,
                           size_t  min_keep);

    /// @details Top n sigma sampling as described in academic paper "Top-nσ: Not All Logits Are You Need" https://arxiv.org/pdf/2411.07641
    LLAMA_API void llama_sample_top_n_sigma(
            struct llama_context * ctx,
          llama_token_data_array * candidates_p,
                           float   top_n_sigma);


LLAMA_API void                   llama_sampler_reset(struct llama_sampler* smpl);

/// @details Initializes a GBNF grammar, see grammars/README.md for details.
/// @param vocab The vocabulary that this grammar will be used with.
/// @param grammar_str The production rules for the grammar, encoded as a string. Returns an empty grammar if empty. Returns NULL if parsing of grammar_str fails.
/// @param grammar_root The name of the start symbol for the grammar.
LLAMA_API struct llama_grammar* llama_sampler_init_grammar(
    const struct llama_vocab* vocab,
    const char* grammar_str,
        const char* grammar_root);

/// @details Lazy grammar sampler, introduced in https://github.com/ggerganov/llama.cpp/pull/9639
/// @param trigger_words A list of words that will trigger the grammar sampler. This may be updated to a loose regex syntax (w/ ^) in a near future.
/// @param trigger_tokens A list of tokens that will trigger the grammar sampler.
DEPRECATED(LLAMA_API struct llama_grammar* llama_sampler_init_grammar_lazy(
    const struct llama_vocab* vocab,
        const char* grammar_str,
        const char* grammar_root,
        const char** trigger_words,
        size_t num_trigger_words,
        const llama_token* trigger_tokens,
        size_t num_trigger_tokens),
    "use llama_sampler_init_grammar_lazy_patterns instead");


/// @details Lazy grammar sampler, introduced in https://github.com/ggml-org/llama.cpp/pull/9639
/// @param trigger_patterns A list of patterns that will trigger the grammar sampler. Pattern will be matched from the start of the generation output, and grammar sampler will be fed content starting from its first match group.
/// @param trigger_tokens A list of tokens that will trigger the grammar sampler. Grammar sampler will be fed content starting from the trigger token included.
LLAMA_API struct llama_grammar* llama_sampler_init_grammar_lazy_patterns(
    const struct llama_vocab* vocab,
    const char* grammar_str,
    const char* grammar_root,
    const char** trigger_patterns,
    size_t num_trigger_patterns,
    const llama_token* trigger_tokens,
    size_t num_trigger_tokens);

    ///  @details DRY sampler, designed by p-e-w, as described in: https://github.com/oobabooga/text-generation-webui/pull/5677, porting Koboldcpp implementation authored by pi6am: https://github.com/LostRuins/koboldcpp/pull/982
    LLAMA_API struct llama_sampler_dry * llama_sampler_init_dry(
        const struct llama_vocab* model,
        float    dry_multiplier,
        float    dry_base,
        int32_t    dry_allowed_length,
        int32_t    dry_penalty_last_n,
        const char** seq_breakers,
        size_t    num_breakers);

    //LLAMA_API void llama_sample_dry(struct llama_context* ctx, llama_token_data_array* candidates_p, int32_t context_size, float dry_multiplier, float dry_base, int32_t dry_allowed_length, int32_t dry_penalty_last_n, const char** seq_breakers, size_t num_breakers);

    void llama_sample_dry(struct llama_context* ctx, struct llama_sampler_dry* smpl, llama_token_data_array* candidates_p);

    void llama_sampler_dry_reset(struct llama_sampler_dry* smpl);

    void llama_sampler_dry_free(struct llama_sampler_dry* smpl);

    struct llama_sampler_dry* llama_sampler_dry_clone(struct llama_sampler_dry* smpl);

    void llama_sampler_dry_accept(struct llama_sampler_dry* smpl, llama_token token);

    ///  @details DRY sampler, designed by p-e-w, as described in: https://github.com/oobabooga/text-generation-webui/pull/5677, porting Koboldcpp implementation authored by pi6am: https://github.com/LostRuins/koboldcpp/pull/982


    /// @details Adaptive p sampler initializer
    /// @param target Select tokens near this probability (valid range 0.0 to 1.0; <0 = disabled)
    /// @param decay Decay rate for target adaptation over time. lower values -> faster but less stable adaptation. (valid range 0.0 to 1.0; ≤0 = no adaptation)
    LLAMA_API struct llama_sampler_adaptive_p * llama_init_adaptive_p(
           const float target,
           const float decay,
            const bool updt_w_cur,
        const uint32_t seed);

    void llama_prep_adaptive_p(struct llama_context * ctx,
                 llama_token_data_array * candidates,
        struct llama_sampler_adaptive_p * adapt_p_ctx);

    /// @details Adaptive p sampler described in https://github.com/MrJackSpade/adaptive-p-docs/blob/main/README.md
    void llama_sample_adaptive_p(struct llama_context * ctx,
                               llama_token_data_array * candidates,
                      struct llama_sampler_adaptive_p * adapt_p_ctx);

    void llama_review_adaptive_p(struct llama_sampler_adaptive_p * adapt_p_ctx, const size_t n_unsent, const bool rewind_status);


    /// @details Mirostat 1.0 algorithm described in the paper https://arxiv.org/abs/2007.14966. Uses tokens instead of words.
    /// @param candidates A vector of `llama_token_data` containing the candidate tokens, their probabilities (p), and log-odds (logit) for the current position in the generated text.
    /// @param tau  The target cross-entropy (or surprise) value you want to achieve for the generated text. A higher value corresponds to more surprising or less predictable text, while a lower value corresponds to less surprising or more predictable text.
    /// @param eta The learning rate used to update `mu` based on the error between the target and observed surprisal of the sampled word. A larger learning rate will cause `mu` to be updated more quickly, while a smaller learning rate will result in slower updates.
    /// @param m The number of tokens considered in the estimation of `s_hat`. This is an arbitrary value that is used to calculate `s_hat`, which in turn helps to calculate the value of `k`. In the paper, they use `m = 100`, but you can experiment with different values to see how it affects the performance of the algorithm.
    /// @param mu Maximum cross-entropy. This value is initialized to be twice the target cross-entropy (`2 * tau`) and is updated in the algorithm based on the error between the target and observed surprisal.
    LLAMA_API llama_token llama_sample_token_mirostat(
            struct llama_context * ctx,
          llama_token_data_array * candidates,
                           float   tau,
                           float   eta,
                         int32_t   m,
                           float * mu);

    /// @details Mirostat 2.0 algorithm described in the paper https://arxiv.org/abs/2007.14966. Uses tokens instead of words.
    /// @param candidates A vector of `llama_token_data` containing the candidate tokens, their probabilities (p), and log-odds (logit) for the current position in the generated text.
    /// @param tau  The target cross-entropy (or surprise) value you want to achieve for the generated text. A higher value corresponds to more surprising or less predictable text, while a lower value corresponds to less surprising or more predictable text.
    /// @param eta The learning rate used to update `mu` based on the error between the target and observed surprisal of the sampled word. A larger learning rate will cause `mu` to be updated more quickly, while a smaller learning rate will result in slower updates.
    /// @param mu Maximum cross-entropy. This value is initialized to be twice the target cross-entropy (`2 * tau`) and is updated in the algorithm based on the error between the target and observed surprisal.
    LLAMA_API llama_token llama_sample_token_mirostat_v2(
            struct llama_context * ctx,
          llama_token_data_array * candidates,
                           float   tau,
                           float   eta,
                           float * mu);

    /// @details Selects the token with the highest probability.
    ///          Does not compute the token probabilities. Use llama_sample_softmax() instead.
    LLAMA_API llama_token llama_sample_token_greedy(
            struct llama_context * ctx,
          llama_token_data_array * candidates);

    /// @details Randomly selects a token from the candidates based on their probabilities using the RNG of ctx.
    LLAMA_API llama_token llama_sample_token(
            struct llama_context * ctx,
          llama_token_data_array * candidates);

    //
    // Model split
    //

    /// @details Build a split GGUF final path for this chunk.
    ///          llama_split_path(split_path, sizeof(split_path), "/models/ggml-model-q4_0", 2, 4) => split_path = "/models/ggml-model-q4_0-00002-of-00004.gguf"
    //  Returns the split_path length.
    LLAMA_API int llama_split_path(char * split_path, size_t maxlen, const char * path_prefix, int split_no, int split_count);

    /// @details Extract the path prefix from the split_path if and only if the split_no and split_count match.
    ///          llama_split_prefix(split_prefix, 64, "/models/ggml-model-q4_0-00002-of-00004.gguf", 2, 4) => split_prefix = "/models/ggml-model-q4_0"
    //  Returns the split_prefix length.
    LLAMA_API int llama_split_prefix(char * split_prefix, size_t maxlen, const char * split_path, int split_no, int split_count);

    // Performance information
    LLAMA_API struct llama_timings llama_get_timings(struct llama_context * ctx);

    LLAMA_API void llama_print_timings(struct llama_context * ctx);
    LLAMA_API void llama_reset_timings(struct llama_context * ctx);

    // Print system information
    LLAMA_API const char * llama_print_system_info(void);

    // Set callback for all future logging events.
    // If this is not called, or NULL is supplied, everything is output on stderr.
    LLAMA_API void llama_log_set(ggml_log_callback log_callback, void * user_data);

    LLAMA_API void llama_dump_timing_info_yaml(FILE * stream, const struct llama_context * ctx);

    //
    // MTP
    //

    enum llama_mtp_package {
        LLAMA_MTP_PACKAGE_NONE = 0,
        LLAMA_MTP_PACKAGE_EMBEDDED,
        LLAMA_MTP_PACKAGE_TARGET_ONLY,
        LLAMA_MTP_PACKAGE_COMPANION,
        LLAMA_MTP_PACKAGE_INVALID,
    };

    LLAMA_API int32_t llama_model_n_nextn_layer(const struct llama_model * model);

    LLAMA_API enum llama_mtp_package llama_model_mtp_package(const struct llama_model * model);

    LLAMA_API uint32_t llama_model_mtp_feature_width(const struct llama_model * model);

    LLAMA_API bool llama_model_step35_has_nextn_weights(const struct llama_model * model);

    // Set which, if any, MTP operation the context will use
    LLAMA_API void llama_set_mtp_op_type(struct llama_context * ctx, enum llama_mtp_op_type mtp_op_type);
    LLAMA_API void llama_set_mtp_argmax_only(struct llama_context * ctx, bool enabled);
    LLAMA_API bool llama_get_mtp_argmax_token(struct llama_context * ctx, llama_token * out_token);
    LLAMA_API bool llama_get_mtp_argmax_token_prob(struct llama_context * ctx, llama_token * out_token, float * out_prob);
    LLAMA_API bool llama_get_mtp_argmax_token_prob_ith(struct llama_context * ctx, int32_t i, llama_token * out_token, float * out_prob);
    LLAMA_API void llama_set_target_argmax_only(struct llama_context * ctx, bool enabled);
    LLAMA_API bool llama_get_target_argmax_token(struct llama_context * ctx, int32_t i, llama_token * out_token);

    LLAMA_API void llama_set_draft_input_hidden_state(struct llama_context * ctx, const float * hidden_state);

    // FuseSpec (arXiv:2612.37709): fused single-pass exact verification + selective
    // parallel next-round drafting via row-gated LoRA, structured attention masks,
    // hybrid GDN/PLE state branching, micro-verifier, and bigram correction head.
#define LLAMA_FUSESPEC_MAX_BRANCHES 16

    struct llama_fusespec_pass {
        bool active;
        int32_t n_verify;                                 // causal verification prefix rows [0..n_verify-1] (h_t = 0)
        int32_t block_size;                               // B: drafting query rows per branch
        int32_t n_branches;                               // M: parallel next-round draft branches (0..LLAMA_FUSESPEC_MAX_BRANCHES)
        int32_t branch_k[LLAMA_FUSESPEC_MAX_BRANCHES];    // provisional accepted prefix lengths k_hat_b in [0..n_verify]
        struct llama_lora_adapter * draft_adapter;        // row-gated LoRA adapter (bypassed on verify rows, enabled on draft rows)
        const float * draft_embd;                         // optional [n_branches * block_size * n_embd] F32 soft/mask embeddings
        bool capture_taps;                                // capture layer tap0 h^(0) and final hidden h^(L) via graph outputs
        int32_t tap_layer;                                // first feature tap layer index (default 0)
    };

    LLAMA_API void llama_set_fusespec_pass(
            struct llama_context * ctx,
            const struct llama_fusespec_pass * pass);

    // CacheSpec-MoE (--spec-type vram-draft): toggle zero-copy read-only L1-VRAM
    // speculative draft mode on the active GPU expert cache (CUDA Graph safe).
    LLAMA_API void llama_set_vram_draft_mode(
            struct llama_context * ctx,
            bool enabled);

    // Returns true when this context has an active partial-VRAM GPU expert cache
    // suitable for CacheSpec-MoE self-speculative drafting.
    LLAMA_API bool llama_has_gpu_expert_cache(
            const struct llama_context * ctx);

    // Remove all ephemeral drafting KV cells and rejected verification cells [k_star..n_verify-1]
    // from the most recent FuseSpec decode pass without position-overlap hazards.
    LLAMA_API bool llama_fusespec_kv_cleanup(
            struct llama_context * ctx,
            llama_seq_id seq_id,
            int32_t k_star);

    LLAMA_API const float * llama_fusespec_get_tap0(
            const struct llama_context * ctx,
            int32_t * out_n_rows,
            int32_t * out_n_embd);

    LLAMA_API const float * llama_fusespec_get_final_hidden(
            const struct llama_context * ctx,
            int32_t * out_n_rows,
            int32_t * out_n_embd);

    LLAMA_API bool llama_fusespec_get_token_embd(
            const struct llama_model * model,
            llama_token token,
            float * out_embd);

    LLAMA_API bool llama_fusespec_get_output_embd(
            const struct llama_model * model,
            llama_token token,
            float * out_embd);

    struct llama_fusespec_adapter;

    LLAMA_API struct llama_fusespec_adapter * llama_fusespec_adapter_init(
            struct llama_model * model,
            const char * path_fusespec);

    LLAMA_API void llama_fusespec_adapter_free(
            struct llama_fusespec_adapter * adapter);

    LLAMA_API struct llama_lora_adapter * llama_fusespec_adapter_get_lora(
            struct llama_fusespec_adapter * adapter);

    // Sparse PLE / Engram Domain Cartridges + O(1) Auto-Router (Qwen4Exp)
    enum llama_ple_cartridge_router_mode {
        LLAMA_PLE_CARTRIDGE_ROUTER_AUTO   = 0,
        LLAMA_PLE_CARTRIDGE_ROUTER_ALWAYS = 1,
        LLAMA_PLE_CARTRIDGE_ROUTER_OFF    = 2,
    };

    LLAMA_API int32_t llama_ple_cartridge_add(
            struct llama_context * ctx,
            const char * path,
            float scale_override);

    LLAMA_API void llama_ple_cartridge_clear(struct llama_context * ctx);

    LLAMA_API void llama_ple_cartridge_set_router(
            struct llama_context * ctx,
            enum llama_ple_cartridge_router_mode mode,
            int32_t top_k,
            float temperature);

    struct llama_ple_cartridge_entry_telemetry {
        char     name[128];
        char     domain[64];
        uint64_t num_rows;
        uint64_t memory_bytes;
        uint64_t total_hits;
        uint64_t active_tokens;
        float    scale;
        float    last_gate;
        float    last_ema;
        bool     is_primary;
    };

    struct llama_ple_cartridge_telemetry {
        bool     active;
        int32_t  router_mode;
        int32_t  top_k;
        float    temperature;
        int32_t  primary_index;
        uint32_t num_cartridges;
        uint64_t total_tokens;
        uint64_t total_hits;
        uint64_t route_switches;
        uint64_t memory_bytes;
    };

    LLAMA_API void llama_get_ple_cartridge_telemetry(
            const struct llama_context * ctx,
            struct llama_ple_cartridge_telemetry * out,
            struct llama_ple_cartridge_entry_telemetry * entries,
            uint32_t max_entries);

    // ESE mHC-LoopMoE: Zero-KV-Growth Looped Latent Refinement (Qwen4Exp)
    enum llama_mhc_loop_gate_mode_c {
        LLAMA_MHC_LOOP_GATE_OFF     = 0,
        LLAMA_MHC_LOOP_GATE_ALWAYS  = 1,
        LLAMA_MHC_LOOP_GATE_ENTROPY = 2,
        LLAMA_MHC_LOOP_GATE_AUTO    = 3,
    };

    struct llama_mhc_loop_telemetry {
        bool     enabled;
        bool     has_adapter;
        int32_t  start_layer;
        int32_t  end_layer;
        int32_t  max_loops;
        int32_t  gate_mode;
        float    damped_beta;
        float    entropy_threshold;
        float    gate_threshold;
        uint64_t total_tokens;
        uint64_t looped_tokens;
        uint64_t total_extra_loops;
        uint64_t entropy_triggers;
        uint64_t gate_triggers;
        float    last_p_max;
        float    last_gate_prob;
        uint64_t memory_bytes;
        // mHC-LoopMoE v2 telemetry extensions
        uint32_t adapter_version;
        float    halt_threshold;
        float    last_halt_prob;
        uint64_t loop_tokens_total;
        uint64_t loop_passes_total;
        uint64_t loop_hist[8];
        double   mean_loops;
        uint64_t split_graph_dispatches;
        uint64_t split_early_exits;
    };

    LLAMA_API int32_t llama_mhc_loop_configure(
            struct llama_context * ctx,
            int32_t start_layer,
            int32_t end_layer,
            int32_t max_loops,
            enum llama_mhc_loop_gate_mode_c gate_mode,
            float damped_beta,
            float entropy_threshold,
            float gate_threshold,
            bool loop_prefill);

    // Override v2 adaptive halting threshold (<0 keeps adapter/current default) and total max passes (1..8; <1 keeps current).
    LLAMA_API int32_t llama_mhc_loop_set_v2_params(
            struct llama_context * ctx,
            float halt_threshold,
            int32_t max_passes);

    LLAMA_API int32_t llama_mhc_loop_load_adapter(
            struct llama_context * ctx,
            const char * path);

    // Auto-detect and load an embedded mHC-LoopMoE adapter from the loaded model GGUF (`mhc_loop.version` KV).
    // Returns 1 if loaded, 0 if the model has no embedded loop adapter, or -1 on error.
    LLAMA_API int32_t llama_mhc_loop_load_embedded(struct llama_context * ctx);

    LLAMA_API void llama_mhc_loop_clear(struct llama_context * ctx);

    LLAMA_API void llama_get_mhc_loop_telemetry(
            const struct llama_context * ctx,
            struct llama_mhc_loop_telemetry * out);

    LLAMA_API bool llama_reload_changed_tensors(struct llama_context * ctx);

    LLAMA_API uint32_t llama_compute_analytical_imatrix(
            const char * fname_inp,
            const char * fname_out,
            const llama_model_quantize_params * params);

    // ESE v2.0.0 unified live telemetry (3-tier experts, FlashKV, Radix CoW, Memory Diet)
    struct llama_ese_telemetry {
        uint64_t rss_bytes;
        uint64_t peak_rss_bytes;
        uint64_t vram_used_bytes;
        uint64_t vram_total_bytes;
        uint64_t pinned_host_bytes;

        bool     expert_cache_active;
        uint32_t expert_layers;
        uint32_t expert_l1_slots;
        uint64_t expert_l1_vram_bytes;
        uint64_t expert_l1_hits;
        uint64_t expert_l1_misses;
        uint64_t expert_l2_capacity_bytes;
        uint32_t expert_l2_slots;
        uint64_t expert_l2_hits;
        uint64_t expert_l2_misses;
        uint64_t expert_l3_dio_bytes;
        uint64_t expert_l3_dio_reads;
        uint64_t expert_p2p_hits;
        uint64_t expert_p2p_bytes;
        uint64_t expert_l2_victim_writes;
        uint64_t expert_l2_victim_bytes;
        uint64_t expert_l2_cross_prefetches;
        uint64_t expert_l2_cross_prefetch_hits;
        uint64_t expert_hybrid_cpu_experts;
        uint64_t expert_hybrid_cpu_routes;
        uint64_t expert_hybrid_cpu_bytes_saved;

        bool     flash_kv_stream_active;
        bool     flash_kv_sparse_active;
        uint64_t flash_kv_host_bytes;
        uint64_t flash_kv_vram_bytes;
        uint64_t flash_kv_sparse_hits;
        uint64_t flash_kv_sparse_misses;
        uint64_t flash_kv_pages_selected;
        uint64_t flash_kv_pages_possible;
        uint64_t flash_kv_nvme_read_bytes;
        uint64_t flash_kv_nvme_write_bytes;
        uint64_t flash_kv_p2p_hits;
        uint64_t flash_kv_p2p_bytes;
        uint64_t flash_kv_p2p_vram_bytes;

        bool     auto_vram_active;
        uint64_t vmm_grow_count;
        uint64_t vmm_shrink_count;
        uint64_t vmm_reclaimed_bytes;

        uint64_t kv_occupied_cells;
        uint64_t kv_logical_refs;
        uint64_t kv_shared_cells;
        uint64_t kv_radix_saved_cells;
        uint64_t kv_radix_saved_bytes;

        bool     kvbits_active;
        bool     kvbits_cuda_active;
        uint32_t kvbits_r;
        uint32_t kvbits_g_slice;
        uint32_t kvbits_s_slice;
        uint32_t kvbits_bytes_per_token;
        uint32_t kvbits_n_tokens;
        uint32_t kvbits_capacity_tokens;
        uint64_t kvbits_vram_bytes;
        uint64_t kvbits_fp16_equiv_bytes;
        uint64_t kvbits_codec_bytes;
        uint64_t kvbits_encode_calls;
        uint64_t kvbits_attn_calls;

        bool     elastic_kv_active;
        uint32_t elastic_kv_size;
        uint32_t elastic_kv_soft_limit;
        uint32_t elastic_kv_max_size;
        uint64_t elastic_kv_mapped_bytes;
        uint64_t elastic_kv_reserved_bytes;
        uint64_t elastic_kv_bytes_per_token;
        uint64_t elastic_kv_grow_count;
        double   elastic_kv_grow_total_ms;
    };

    LLAMA_API void llama_get_ese_telemetry(const struct llama_context * ctx, struct llama_ese_telemetry * out);

    // ESE v2.12.1: KVBits shared INT4 cyclic-ring runtime C API (zero overhead when disabled).
    LLAMA_API bool     llama_kvbits_is_active(const struct llama_context * ctx);
    LLAMA_API uint32_t llama_kvbits_bytes_per_token(const struct llama_context * ctx);
    LLAMA_API uint64_t llama_kvbits_vram_bytes(const struct llama_context * ctx);
    LLAMA_API uint32_t llama_kvbits_n_tokens(const struct llama_context * ctx);
    LLAMA_API void     llama_kvbits_clear(struct llama_context * ctx);
    LLAMA_API int32_t  llama_kvbits_encode_centered_kv(
            struct llama_context * ctx,
            int32_t                pos_start,
            int32_t                n_tok,
            const float          * kv_layers_f32);
    LLAMA_API int32_t  llama_kvbits_decode_layer_attn(
            struct llama_context * ctx,
            int32_t                layer_idx,
            const float          * q_rope,
            int32_t                B,
            int32_t                Hq,
            float                  attn_scale,
            float                * out);

#ifdef __cplusplus
}
#endif

// Internal API to be implemented by llama.cpp and used by tests/benchmarks only
#ifdef LLAMA_API_INTERNAL

#include <random>
#include <string>
#include <vector>

struct ggml_tensor;

const std::vector<std::pair<std::string, struct ggml_tensor *>> & llama_internal_get_tensor_map(
    struct llama_context * ctx
);


// Randomly selects a token from the candidates based on their probabilities using given std::mt19937.
// This is a temporary workaround in order to fix race conditions when sampling with multiple sequences.
llama_token llama_sample_token_with_rng(struct llama_context * ctx, llama_token_data_array * candidates, std::mt19937 & rng);

// Randomly selects a token from the candidates following adaptive p sampler.
llama_token llama_sample_token_adaptive_p(struct llama_context * ctx, llama_token_data_array * candidates, struct llama_sampler_adaptive_p * adapt_p_ctx, std::mt19937 & rng);

#endif // LLAMA_API_INTERNAL

size_t llama_fill_from_utf8(void* utf8, void* cpts, void* scripts);

#endif // LLAMA_H
