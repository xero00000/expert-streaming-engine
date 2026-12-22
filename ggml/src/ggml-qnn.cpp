// Native Qualcomm Hexagon HTP (NPU) backend for Expert Streaming Engine (ESE).
// Targets Snapdragon 8 Elite (SM8750, Hexagon v79 HTP) and compatible QAIRT 2.x SoCs.
// Uses runtime dlopen("libQnnHtp.so") so binaries have zero hard link dependency on QNN libs.

#include "ggml-qnn.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#include <QnnBackend.h>
#include <QnnCommon.h>
#include <QnnContext.h>
#include <QnnDevice.h>
#include <QnnGraph.h>
#include <QnnInterface.h>
#include <QnnLog.h>
#include <QnnMem.h>
#include <QnnOpDef.h>
#include <QnnProperty.h>
#include <QnnTensor.h>
#include <QnnTypes.h>
#include <HTP/QnnHtpDevice.h>
#include <HTP/QnnHtpGraph.h>
#include <HTP/QnnHtpPerfInfrastructure.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#if defined(__ARM_NEON) && defined(__ARM_FP16_FORMAT_IEEE)
#include <arm_neon.h>
#endif
#include <dlfcn.h>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

struct qnn_graph_key {
    int M;
    int N;
    int K;
    bool operator==(const qnn_graph_key & o) const {
        return M == o.M && N == o.N && K == o.K;
    }
};

struct qnn_graph_key_hash {
    size_t operator()(const qnn_graph_key & k) const {
        size_t h = std::hash<int>{}(k.M);
        h ^= std::hash<int>{}(k.N) + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= std::hash<int>{}(k.K) + 0x9e3779b9u + (h << 6) + (h >> 2);
        return h;
    }
};

struct qnn_cached_matmul {
    Qnn_GraphHandle_t graph = nullptr;
    Qnn_Tensor_t t_in0 = QNN_TENSOR_INIT; // B [N, K] FP16
    Qnn_Tensor_t t_in1 = QNN_TENSOR_INIT; // A [M, K] FP16
    Qnn_Tensor_t t_out = QNN_TENSOR_INIT; // C [N, M] FP16
    uint32_t dims_in0[2] = {0, 0};
    uint32_t dims_in1[2] = {0, 0};
    uint32_t dims_out[2] = {0, 0};
    std::string name_in0;
    std::string name_in1;
    std::string name_out;
};

struct ggml_backend_qnn_context {
    void * lib_handle = nullptr;
    const QnnInterface_t * iface = nullptr;
    Qnn_LogHandle_t log_handle = nullptr;
    Qnn_BackendHandle_t backend_handle = nullptr;
    Qnn_DeviceHandle_t device_handle = nullptr;
    Qnn_ContextHandle_t context_handle = nullptr;

    QnnHtpDevice_PerfInfrastructure_t perf_infra = QNN_HTP_DEVICE_PERF_INFRASTRUCTURE_INIT;
    uint32_t power_config_id = 0;
    bool has_power_config = false;

    std::string provider_name;
    std::string device_desc;

    std::mutex mutex;
    std::unordered_map<qnn_graph_key, qnn_cached_matmul, qnn_graph_key_hash> matmul_cache;
    uint64_t graph_seq = 0;

    // Reusable FP16 scratch buffers for quantized / FP32 inputs
    std::vector<ggml_fp16_t> scratch_a;
    std::vector<ggml_fp16_t> scratch_b;
    std::vector<ggml_fp16_t> scratch_c;

    // Persistent FP16 weight cache for QNN_HTP-resident / repeated quantized weights
    // (eliminates per-token CPU dequant overhead during decode & prefill).
    std::unordered_map<const void *, std::vector<ggml_fp16_t>> weight_f16_cache;
    size_t weight_f16_cache_bytes = 0;
    static constexpr size_t WEIGHT_F16_CACHE_MAX_BYTES = 384ULL << 20;
};

static void qnn_log_callback(const char * /*fmt*/, QnnLog_Level_t /*level*/, uint64_t /*timestamp*/, va_list /*args*/) {
    // Quiet by default; enable verbose logging via ESE_QNN_LOG=1 if needed.
}

static void qnn_set_burst_power(ggml_backend_qnn_context * ctx) {
    if (!ctx || !ctx->iface || !ctx->iface->QNN_INTERFACE_VER_NAME.deviceGetInfrastructure) {
        return;
    }
    QnnDevice_Infrastructure_t dev_infra = nullptr;
    if (ctx->iface->QNN_INTERFACE_VER_NAME.deviceGetInfrastructure(&dev_infra) != QNN_SUCCESS || !dev_infra) {
        return;
    }
    auto * htp_infra = reinterpret_cast<QnnHtpDevice_Infrastructure_t *>(dev_infra);
    if (htp_infra->infraType != QNN_HTP_DEVICE_INFRASTRUCTURE_TYPE_PERF) {
        return;
    }
    ctx->perf_infra = htp_infra->perfInfra;
    if (!ctx->perf_infra.createPowerConfigId || !ctx->perf_infra.setPowerConfig) {
        return;
    }
    if (ctx->perf_infra.createPowerConfigId(0, 0, &ctx->power_config_id) != QNN_SUCCESS) {
        return;
    }
    ctx->has_power_config = true;

    QnnHtpPerfInfrastructure_PowerConfig_t dcvs_cfg = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_INIT;
    dcvs_cfg.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3;
    dcvs_cfg.dcvsV3Config.contextId              = ctx->power_config_id;
    dcvs_cfg.dcvsV3Config.setDcvsEnable          = 1;
    dcvs_cfg.dcvsV3Config.dcvsEnable             = 0;
    dcvs_cfg.dcvsV3Config.powerMode              = QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE;
    dcvs_cfg.dcvsV3Config.setSleepLatency        = 1;
    dcvs_cfg.dcvsV3Config.sleepLatency           = 40;
    dcvs_cfg.dcvsV3Config.setSleepDisable        = 1;
    dcvs_cfg.dcvsV3Config.sleepDisable           = 1;
    dcvs_cfg.dcvsV3Config.setBusParams           = 1;
    dcvs_cfg.dcvsV3Config.busVoltageCornerMin    = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
    dcvs_cfg.dcvsV3Config.busVoltageCornerTarget = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
    dcvs_cfg.dcvsV3Config.busVoltageCornerMax    = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
    dcvs_cfg.dcvsV3Config.setCoreParams          = 1;
    dcvs_cfg.dcvsV3Config.coreVoltageCornerMin   = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
    dcvs_cfg.dcvsV3Config.coreVoltageCornerTarget= DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
    dcvs_cfg.dcvsV3Config.coreVoltageCornerMax   = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;

    QnnHtpPerfInfrastructure_PowerConfig_t rpc_poll = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_INIT;
    rpc_poll.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_POLLING_TIME;
    rpc_poll.rpcPollingTimeConfig = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_MAX_RPC_POLLING_TIME;

    QnnHtpPerfInfrastructure_PowerConfig_t hmx_timeout = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_INIT;
    hmx_timeout.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_HMX_TIMEOUT_INTERVAL_US;
    hmx_timeout.hmxTimeoutIntervalUsConfig = 300000;

    const QnnHtpPerfInfrastructure_PowerConfig_t * cfgs[] = { &dcvs_cfg, &rpc_poll, &hmx_timeout, nullptr };
    ctx->perf_infra.setPowerConfig(ctx->power_config_id, cfgs);
}

static bool qnn_ensure_matmul_graph(ggml_backend_qnn_context * ctx, int M, int N, int K, qnn_cached_matmul *& out_entry) {
    const qnn_graph_key key{M, N, K};
    auto it = ctx->matmul_cache.find(key);
    if (it != ctx->matmul_cache.end()) {
        out_entry = &it->second;
        return true;
    }

    const auto & api = ctx->iface->QNN_INTERFACE_VER_NAME;
    const uint64_t seq = ++ctx->graph_seq;
    char gname[64];
    snprintf(gname, sizeof(gname), "ese_mm_%llu_%dx%dx%d", (unsigned long long) seq, M, N, K);

    QnnHtpGraph_CustomConfig_t prec_cfg = QNN_HTP_GRAPH_CUSTOM_CONFIG_INIT;
    prec_cfg.option = QNN_HTP_GRAPH_CONFIG_OPTION_PRECISION;
    prec_cfg.precision = QNN_PRECISION_FLOAT16;

    QnnHtpGraph_CustomConfig_t opt_cfg = QNN_HTP_GRAPH_CUSTOM_CONFIG_INIT;
    opt_cfg.option = QNN_HTP_GRAPH_CONFIG_OPTION_OPTIMIZATION;
    opt_cfg.optimizationOption.type = QNN_HTP_GRAPH_OPTIMIZATION_TYPE_FINALIZE_OPTIMIZATION_FLAG;
    opt_cfg.optimizationOption.floatValue = 3.0f;

    QnnGraph_Config_t gcfg_prec = QNN_GRAPH_CONFIG_INIT;
    gcfg_prec.option = QNN_GRAPH_CONFIG_OPTION_CUSTOM;
    gcfg_prec.customConfig = &prec_cfg;

    QnnGraph_Config_t gcfg_opt = QNN_GRAPH_CONFIG_INIT;
    gcfg_opt.option = QNN_GRAPH_CONFIG_OPTION_CUSTOM;
    gcfg_opt.customConfig = &opt_cfg;

    const QnnGraph_Config_t * gcfgs[] = { &gcfg_prec, &gcfg_opt, nullptr };

    Qnn_GraphHandle_t graph = nullptr;
    if (api.graphCreate(ctx->context_handle, gname, gcfgs, &graph) != QNN_SUCCESS || !graph) {
        return false;
    }

    auto [ins_it, _] = ctx->matmul_cache.emplace(key, qnn_cached_matmul{});
    qnn_cached_matmul & entry = ins_it->second;
    entry.graph = graph;
    entry.dims_in0[0] = (uint32_t) N;
    entry.dims_in0[1] = (uint32_t) K;
    entry.dims_in1[0] = (uint32_t) M;
    entry.dims_in1[1] = (uint32_t) K;
    entry.dims_out[0] = (uint32_t) N;
    entry.dims_out[1] = (uint32_t) M;
    entry.name_in0 = std::string(gname) + "_B";
    entry.name_in1 = std::string(gname) + "_A";
    entry.name_out = std::string(gname) + "_C";

    auto fill_tensor = [](Qnn_Tensor_t & t, const char * name, Qnn_TensorType_t ttype, uint32_t * dims) {
        t.version = QNN_TENSOR_VERSION_1;
        t.v1 = QNN_TENSOR_V1_INIT;
        t.v1.name = name;
        t.v1.type = ttype;
        t.v1.dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER;
        t.v1.dataType = QNN_DATATYPE_FLOAT_16;
        t.v1.quantizeParams.encodingDefinition = QNN_DEFINITION_UNDEFINED;
        t.v1.rank = 2;
        t.v1.dimensions = dims;
        t.v1.memType = QNN_TENSORMEMTYPE_RAW;
    };

    fill_tensor(entry.t_in0, entry.name_in0.c_str(), QNN_TENSOR_TYPE_APP_WRITE, entry.dims_in0);
    fill_tensor(entry.t_in1, entry.name_in1.c_str(), QNN_TENSOR_TYPE_APP_WRITE, entry.dims_in1);
    fill_tensor(entry.t_out, entry.name_out.c_str(), QNN_TENSOR_TYPE_APP_READ,  entry.dims_out);

    if (api.tensorCreateGraphTensor(graph, &entry.t_in0) != QNN_SUCCESS ||
        api.tensorCreateGraphTensor(graph, &entry.t_in1) != QNN_SUCCESS ||
        api.tensorCreateGraphTensor(graph, &entry.t_out) != QNN_SUCCESS) {
        ctx->matmul_cache.erase(ins_it);
        return false;
    }

    Qnn_Param_t params[2];
    params[0].paramType = QNN_PARAMTYPE_SCALAR;
    params[0].name = QNN_OP_MAT_MUL_PARAM_TRANSPOSE_IN0;
    params[0].scalarParam.dataType = QNN_DATATYPE_BOOL_8;
    params[0].scalarParam.bool8Value = 0;

    params[1].paramType = QNN_PARAMTYPE_SCALAR;
    params[1].name = QNN_OP_MAT_MUL_PARAM_TRANSPOSE_IN1;
    params[1].scalarParam.dataType = QNN_DATATYPE_BOOL_8;
    params[1].scalarParam.bool8Value = 1;

    Qnn_Tensor_t inputs[2] = { entry.t_in0, entry.t_in1 };
    Qnn_Tensor_t outputs[1] = { entry.t_out };

    std::string op_name = std::string(gname) + "_op";
    Qnn_OpConfig_t op_cfg = QNN_OPCONFIG_INIT;
    op_cfg.version = QNN_OPCONFIG_VERSION_1;
    op_cfg.v1.name = op_name.c_str();
    op_cfg.v1.packageName = QNN_OP_PACKAGE_NAME_QTI_AISW;
    op_cfg.v1.typeName = QNN_OP_MAT_MUL;
    op_cfg.v1.numOfParams = 2;
    op_cfg.v1.params = params;
    op_cfg.v1.numOfInputs = 2;
    op_cfg.v1.inputTensors = inputs;
    op_cfg.v1.numOfOutputs = 1;
    op_cfg.v1.outputTensors = outputs;

    if (api.graphAddNode(graph, op_cfg) != QNN_SUCCESS ||
        api.graphFinalize(graph, nullptr, nullptr) != QNN_SUCCESS) {
        ctx->matmul_cache.erase(ins_it);
        return false;
    }

    out_entry = &entry;
    return true;
}

static bool qnn_exec_matmul_f16_locked(
        ggml_backend_qnn_context * ctx,
        const ggml_fp16_t * A_mk,
        const ggml_fp16_t * B_nk,
        float * C_nm,
        int M, int N, int K) {
    qnn_cached_matmul * entry = nullptr;
    if (!qnn_ensure_matmul_graph(ctx, M, N, K, entry)) {
        return false;
    }

    const size_t n_out = (size_t) N * (size_t) M;
    if (ctx->scratch_c.size() < n_out) {
        ctx->scratch_c.resize(n_out);
    }

    Qnn_Tensor_t in_t[2] = { entry->t_in0, entry->t_in1 };
    in_t[0].v1.clientBuf.data     = const_cast<ggml_fp16_t *>(B_nk);
    in_t[0].v1.clientBuf.dataSize = (uint32_t)((size_t) N * K * sizeof(ggml_fp16_t));
    in_t[1].v1.clientBuf.data     = const_cast<ggml_fp16_t *>(A_mk);
    in_t[1].v1.clientBuf.dataSize = (uint32_t)((size_t) M * K * sizeof(ggml_fp16_t));

    Qnn_Tensor_t out_t[1] = { entry->t_out };
    out_t[0].v1.clientBuf.data     = ctx->scratch_c.data();
    out_t[0].v1.clientBuf.dataSize = (uint32_t)(n_out * sizeof(ggml_fp16_t));

    const auto err = ctx->iface->QNN_INTERFACE_VER_NAME.graphExecute(
        entry->graph, in_t, 2, out_t, 1, nullptr, nullptr);
    if (err != QNN_SUCCESS) {
        return false;
    }

    const ggml_fp16_t * src_f16 = ctx->scratch_c.data();
#if defined(__ARM_NEON) && defined(__ARM_FP16_FORMAT_IEEE)
    const size_t n_vec = n_out & ~(size_t) 7u;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (n_out >= 16384)
#endif
    for (size_t i = 0; i < n_vec; i += 8) {
        const float16x8_t h8 = vld1q_f16(reinterpret_cast<const __fp16 *>(src_f16 + i));
        vst1q_f32(C_nm + i,     vcvt_f32_f16(vget_low_f16(h8)));
        vst1q_f32(C_nm + i + 4, vcvt_f32_f16(vget_high_f16(h8)));
    }
    for (size_t i = n_vec; i < n_out; ++i) {
        C_nm[i] = ggml_fp16_to_fp32(src_f16[i]);
    }
#else
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (n_out >= 16384)
#endif
    for (size_t i = 0; i < n_out; ++i) {
        C_nm[i] = ggml_fp16_to_fp32(src_f16[i]);
    }
#endif
    return true;
}

// --- Zero-copy 4 KiB-aligned shared LPDDR5X buffer type for Hexagon HTP ---

struct ggml_backend_qnn_buffer_context {
    void * data = nullptr;
    size_t size = 0;
};

static const char * GGML_CALL ggml_backend_qnn_buffer_get_name(ggml_backend_buffer_t /*buffer*/) {
    return "QNN_HTP";
}

static void GGML_CALL ggml_backend_qnn_buffer_free(ggml_backend_buffer_t buffer) {
    auto * bctx = static_cast<ggml_backend_qnn_buffer_context *>(buffer->context);
    if (bctx) {
        std::free(bctx->data);
        delete bctx;
    }
}

static void * GGML_CALL ggml_backend_qnn_buffer_get_base(ggml_backend_buffer_t buffer) {
    auto * bctx = static_cast<ggml_backend_qnn_buffer_context *>(buffer->context);
    return bctx ? bctx->data : nullptr;
}

static void GGML_CALL ggml_backend_qnn_buffer_memset_tensor(ggml_backend_buffer_t /*buffer*/, struct ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    std::memset(static_cast<char *>(tensor->data) + offset, value, size);
}

static void GGML_CALL ggml_backend_qnn_buffer_set_tensor(ggml_backend_buffer_t /*buffer*/, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    std::memcpy(static_cast<char *>(tensor->data) + offset, data, size);
}

static void GGML_CALL ggml_backend_qnn_buffer_get_tensor(ggml_backend_buffer_t /*buffer*/, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    std::memcpy(data, static_cast<const char *>(tensor->data) + offset, size);
}

static bool GGML_CALL ggml_backend_qnn_buffer_cpy_tensor(ggml_backend_buffer_t /*buffer*/, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    if (ggml_backend_buffer_is_host(src->buffer)) {
        std::memcpy(dst->data, src->data, ggml_nbytes(src));
        return true;
    }
    return false;
}

static void GGML_CALL ggml_backend_qnn_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    auto * bctx = static_cast<ggml_backend_qnn_buffer_context *>(buffer->context);
    if (bctx && bctx->data) {
        std::memset(bctx->data, value, bctx->size);
    }
}

static struct ggml_backend_buffer_i ggml_backend_qnn_buffer_iface = {
    /* .get_name      = */ ggml_backend_qnn_buffer_get_name,
    /* .free_buffer   = */ ggml_backend_qnn_buffer_free,
    /* .get_base      = */ ggml_backend_qnn_buffer_get_base,
    /* .init_tensor   = */ NULL,
    /* .memset_tensor = */ ggml_backend_qnn_buffer_memset_tensor,
    /* .set_tensor    = */ ggml_backend_qnn_buffer_set_tensor,
    /* .get_tensor    = */ ggml_backend_qnn_buffer_get_tensor,
    /* .cpy_tensor    = */ ggml_backend_qnn_buffer_cpy_tensor,
    /* .clear         = */ ggml_backend_qnn_buffer_clear,
    /* .reset         = */ NULL,
};

static const char * GGML_CALL ggml_backend_qnn_buft_get_name(ggml_backend_buffer_type_t /*buft*/) {
    return "QNN_HTP";
}

static ggml_backend_buffer_t GGML_CALL ggml_backend_qnn_buft_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    void * ptr = nullptr;
    const size_t aligned = std::max<size_t>(4096, (size + 4095) & ~size_t(4095));
    if (posix_memalign(&ptr, 4096, aligned) != 0 || !ptr) {
        return nullptr;
    }
    auto * bctx = new ggml_backend_qnn_buffer_context{ ptr, size };
    return ggml_backend_buffer_init(buft, ggml_backend_qnn_buffer_iface, bctx, size);
}

static size_t GGML_CALL ggml_backend_qnn_buft_get_alignment(ggml_backend_buffer_type_t /*buft*/) {
    return 64;
}

static size_t GGML_CALL ggml_backend_qnn_buft_get_max_size(ggml_backend_buffer_type_t /*buft*/) {
    return size_t(4ULL << 30);
}

static size_t GGML_CALL ggml_backend_qnn_buft_get_alloc_size(ggml_backend_buffer_type_t /*buft*/, const struct ggml_tensor * tensor) {
    return ggml_nbytes(tensor);
}

static bool GGML_CALL ggml_backend_qnn_buft_is_host(ggml_backend_buffer_type_t /*buft*/) {
    return true; // UMA zero-copy shared LPDDR5X
}

static struct ggml_backend_buffer_type ggml_backend_qnn_buft = {
    /* .iface = */ {
        /* .get_name       = */ ggml_backend_qnn_buft_get_name,
        /* .alloc_buffer   = */ ggml_backend_qnn_buft_alloc,
        /* .get_alignment  = */ ggml_backend_qnn_buft_get_alignment,
        /* .get_max_size   = */ ggml_backend_qnn_buft_get_max_size,
        /* .get_alloc_size = */ ggml_backend_qnn_buft_get_alloc_size,
        /* .is_host        = */ ggml_backend_qnn_buft_is_host,
    },
    /* .context = */ nullptr,
};

// --- Backend interface ---

static ggml_guid_t ggml_backend_qnn_guid(void) {
    static ggml_guid guid = { 0x51, 0x4e, 0x4e, 0x48, 0x54, 0x50, 0x79, 0x37, 0x39, 0x45, 0x53, 0x45, 0x00, 0x00, 0x00, 0x01 };
    return &guid;
}

static const char * GGML_CALL ggml_backend_qnn_name(ggml_backend_t /*backend*/) {
    return "QNN_HTP";
}

static void GGML_CALL ggml_backend_qnn_free(ggml_backend_t backend) {
    auto * ctx = static_cast<ggml_backend_qnn_context *>(backend->context);
    if (ctx) {
        if (ctx->has_power_config && ctx->perf_infra.destroyPowerConfigId) {
            ctx->perf_infra.destroyPowerConfigId(ctx->power_config_id);
        }
        if (ctx->iface) {
            const auto & api = ctx->iface->QNN_INTERFACE_VER_NAME;
            if (ctx->context_handle) api.contextFree(ctx->context_handle, nullptr);
            if (ctx->device_handle && api.deviceFree) api.deviceFree(ctx->device_handle);
            if (ctx->backend_handle) api.backendFree(ctx->backend_handle);
            if (ctx->log_handle && api.logFree) api.logFree(ctx->log_handle);
        }
        if (ctx->lib_handle) {
            dlclose(ctx->lib_handle);
        }
        delete ctx;
    }
    delete backend;
}

static ggml_backend_buffer_type_t GGML_CALL ggml_backend_qnn_get_default_buffer_type(ggml_backend_t /*backend*/) {
    return &ggml_backend_qnn_buft;
}

static bool GGML_CALL ggml_backend_qnn_supports_op(ggml_backend_t /*backend*/, const struct ggml_tensor * op) {
    if (op->op == GGML_OP_MUL_MAT) {
        if (op->ne[2] != 1 || op->ne[3] != 1) return false;
        if (op->type != GGML_TYPE_F32) return false;
        const auto t0 = op->src[0]->type;
        const auto t1 = op->src[1]->type;
        if (t1 != GGML_TYPE_F32 && t1 != GGML_TYPE_F16) return false;
        return (t0 == GGML_TYPE_F16 || t0 == GGML_TYPE_F32 ||
                t0 == GGML_TYPE_Q8_0 || t0 == GGML_TYPE_Q4_0 ||
                t0 == GGML_TYPE_Q2_K || t0 == GGML_TYPE_Q3_K ||
                t0 == GGML_TYPE_Q4_K || t0 == GGML_TYPE_Q5_K ||
                t0 == GGML_TYPE_Q6_K || t0 == GGML_TYPE_IQ3_XXS ||
                t0 == GGML_TYPE_IQ4_NL || t0 == GGML_TYPE_IQ4_XS);
    }
    return false;
}

static bool GGML_CALL ggml_backend_qnn_supports_buft(ggml_backend_t /*backend*/, ggml_backend_buffer_type_t buft) {
    return buft == &ggml_backend_qnn_buft || ggml_backend_buft_is_host(buft);
}

static bool GGML_CALL ggml_backend_qnn_offload_op(ggml_backend_t backend, const struct ggml_tensor * op) {
    if (!ggml_backend_qnn_supports_op(backend, op)) return false;
    // Hexagon v79 HTP hits 1.41+ TFLOPS on batched prefill GEMMs (N >= 32), while
    // N = 1 decode incurs FastRPC round-trip overhead. Allow override via ESE_QNN_MIN_N.
    static const int min_n = []() {
        const char * env = std::getenv("ESE_QNN_MIN_N");
        int v = env ? std::atoi(env) : 32;
        return v > 0 ? v : 32;
    }();
    return op->ne[1] >= min_n && op->src[0]->ne[0] >= 512 && op->src[0]->ne[1] >= 512;
}

static enum ggml_status GGML_CALL ggml_backend_qnn_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    auto * ctx = static_cast<ggml_backend_qnn_context *>(backend->context);
    std::lock_guard<std::mutex> lk(ctx->mutex);

    for (int i = 0; i < cgraph->n_nodes; ++i) {
        struct ggml_tensor * node = cgraph->nodes[i];
        if (node->op == GGML_OP_NONE || node->op == GGML_OP_RESHAPE ||
            node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE ||
            node->op == GGML_OP_TRANSPOSE) {
            continue;
        }
        if (node->op != GGML_OP_MUL_MAT) {
            return GGML_STATUS_FAILED;
        }
        const struct ggml_tensor * src0 = node->src[0]; // [K, M]
        const struct ggml_tensor * src1 = node->src[1]; // [K, N]
        const int K = (int) src0->ne[0];
        const int M = (int) src0->ne[1];
        const int N = (int) src1->ne[1];

        const ggml_fp16_t * ptr_a = nullptr;
        if (src0->type == GGML_TYPE_F16 && ggml_is_contiguous(src0)) {
            ptr_a = static_cast<const ggml_fp16_t *>(src0->data);
        } else {
            const size_t n_elems = (size_t) M * K;
            const size_t n_bytes = n_elems * sizeof(ggml_fp16_t);
            const bool can_cache = src0->data != nullptr &&
                                   ggml_is_contiguous(src0) &&
                                   (ctx->weight_f16_cache.find(src0->data) != ctx->weight_f16_cache.end() ||
                                    ctx->weight_f16_cache_bytes + n_bytes <= ggml_backend_qnn_context::WEIGHT_F16_CACHE_MAX_BYTES);
            if (can_cache) {
                auto it = ctx->weight_f16_cache.find(src0->data);
                if (it != ctx->weight_f16_cache.end() && it->second.size() == n_elems) {
                    ptr_a = it->second.data();
                } else {
                    std::vector<ggml_fp16_t> buf(n_elems);
                    const auto to_float = ggml_internal_get_type_traits(src0->type).to_float;
                    if (src0->type != GGML_TYPE_F32 && !to_float) {
                        return GGML_STATUS_FAILED;
                    }
#ifdef _OPENMP
                    #pragma omp parallel if (M >= 64)
#endif
                    {
                        std::vector<float> tmp_row(src0->type == GGML_TYPE_F32 ? 0 : K);
#ifdef _OPENMP
                        #pragma omp for schedule(static)
#endif
                        for (int r = 0; r < M; ++r) {
                            const char * row_p = static_cast<const char *>(src0->data) + (size_t) r * src0->nb[1];
                            if (src0->type == GGML_TYPE_F32) {
                                ggml_fp32_to_fp16_row(reinterpret_cast<const float *>(row_p), buf.data() + (size_t) r * K, K);
                            } else {
                                to_float(row_p, tmp_row.data(), K);
                                ggml_fp32_to_fp16_row(tmp_row.data(), buf.data() + (size_t) r * K, K);
                            }
                        }
                    }
                    if (it != ctx->weight_f16_cache.end()) {
                        ctx->weight_f16_cache_bytes -= it->second.size() * sizeof(ggml_fp16_t);
                    }
                    ctx->weight_f16_cache_bytes += n_bytes;
                    auto & slot = ctx->weight_f16_cache[src0->data];
                    slot = std::move(buf);
                    ptr_a = slot.data();
                }
            } else {
                ctx->scratch_a.resize(n_elems);
                const auto to_float = ggml_internal_get_type_traits(src0->type).to_float;
                if (src0->type != GGML_TYPE_F32 && !to_float) {
                    return GGML_STATUS_FAILED;
                }
#ifdef _OPENMP
                #pragma omp parallel if (M >= 64)
#endif
                {
                    std::vector<float> tmp_row(src0->type == GGML_TYPE_F32 ? 0 : K);
#ifdef _OPENMP
                    #pragma omp for schedule(static)
#endif
                    for (int r = 0; r < M; ++r) {
                        const char * row_p = static_cast<const char *>(src0->data) + (size_t) r * src0->nb[1];
                        if (src0->type == GGML_TYPE_F32) {
                            ggml_fp32_to_fp16_row(reinterpret_cast<const float *>(row_p), ctx->scratch_a.data() + (size_t) r * K, K);
                        } else {
                            to_float(row_p, tmp_row.data(), K);
                            ggml_fp32_to_fp16_row(tmp_row.data(), ctx->scratch_a.data() + (size_t) r * K, K);
                        }
                    }
                }
                ptr_a = ctx->scratch_a.data();
            }
        }

        const ggml_fp16_t * ptr_b = nullptr;
        if (src1->type == GGML_TYPE_F16 && ggml_is_contiguous(src1)) {
            ptr_b = static_cast<const ggml_fp16_t *>(src1->data);
        } else {
            ctx->scratch_b.resize((size_t) N * K);
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) if ((size_t) N * K >= 16384)
#endif
            for (int r = 0; r < N; ++r) {
                const float * row_p = reinterpret_cast<const float *>(static_cast<const char *>(src1->data) + (size_t) r * src1->nb[1]);
                ggml_fp32_to_fp16_row(row_p, ctx->scratch_b.data() + (size_t) r * K, K);
            }
            ptr_b = ctx->scratch_b.data();
        }

        if (!qnn_exec_matmul_f16_locked(ctx, ptr_a, ptr_b, static_cast<float *>(node->data), M, N, K)) {
            return GGML_STATUS_FAILED;
        }
    }
    return GGML_STATUS_SUCCESS;
}

static struct ggml_backend_i ggml_backend_qnn_interface = {
    /* .get_name                = */ ggml_backend_qnn_name,
    /* .free                    = */ ggml_backend_qnn_free,
    /* .get_default_buffer_type = */ ggml_backend_qnn_get_default_buffer_type,
    /* .set_tensor_async        = */ NULL,
    /* .get_tensor_async        = */ NULL,
    /* .cpy_tensor_async        = */ NULL,
    /* .synchronize             = */ NULL,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_qnn_graph_compute,
    /* .supports_op             = */ ggml_backend_qnn_supports_op,
    /* .supports_buft           = */ ggml_backend_qnn_supports_buft,
    /* .offload_op              = */ ggml_backend_qnn_offload_op,
    /* .event_new               = */ NULL,
    /* .event_free              = */ NULL,
    /* .event_record            = */ NULL,
    /* .event_wait              = */ NULL,
    /* .event_synchronize       = */ NULL,
    /* .cpy_all_inputs          = */ NULL,
};

static void * qnn_try_dlopen_htp() {
    const char * env_path = std::getenv("ESE_QNN_HTP_LIB");
    if (env_path && env_path[0]) {
        if (void * h = dlopen(env_path, RTLD_NOW | RTLD_LOCAL)) return h;
    }
    const char * candidates[] = {
        "libQnnHtp.so",
        "/data/local/tmp/ese/qnn/libQnnHtp.so",
        "/vendor/lib64/libQnnHtp.so",
    };
    for (const char * p : candidates) {
        if (void * h = dlopen(p, RTLD_NOW | RTLD_LOCAL)) return h;
    }
    return nullptr;
}

} // namespace

extern "C" {

int ggml_backend_qnn_get_device_count(void) {
    void * h = qnn_try_dlopen_htp();
    if (!h) return 0;
    bool ok = (dlsym(h, "QnnInterface_getProviders") != nullptr);
    dlclose(h);
    return ok ? 1 : 0;
}

void ggml_backend_qnn_get_device_description(int /*device*/, char * description, size_t description_size) {
    snprintf(description, description_size, "Qualcomm Hexagon HTP NPU (QNN)");
}

void ggml_backend_qnn_get_device_memory(int /*device*/, size_t * free, size_t * total) {
    if (free)  *free  = size_t(4ULL << 30);
    if (total) *total = size_t(8ULL << 30);
}

ggml_backend_buffer_type_t ggml_backend_qnn_buffer_type(int /*device*/) {
    return &ggml_backend_qnn_buft;
}

bool ggml_backend_is_qnn(ggml_backend_t backend) {
    return backend != nullptr && ggml_guid_matches(backend->guid, ggml_backend_qnn_guid());
}

ggml_backend_t ggml_backend_qnn_init(int device) {
    if (device != 0) return nullptr;
    void * lib = qnn_try_dlopen_htp();
    if (!lib) {
        fprintf(stderr, "ggml_qnn: libQnnHtp.so not found (set LD_LIBRARY_PATH / ADSP_LIBRARY_PATH)\n");
        return nullptr;
    }

    using get_providers_fn = Qnn_ErrorHandle_t (*)(const QnnInterface_t ***, uint32_t *);
    auto p_get_providers = reinterpret_cast<get_providers_fn>(dlsym(lib, "QnnInterface_getProviders"));
    if (!p_get_providers) {
        dlclose(lib);
        return nullptr;
    }

    const QnnInterface_t ** providers = nullptr;
    uint32_t n_providers = 0;
    if (p_get_providers(&providers, &n_providers) != QNN_SUCCESS || n_providers == 0) {
        dlclose(lib);
        return nullptr;
    }

    const QnnInterface_t * iface = providers[0];
    const auto & api = iface->QNN_INTERFACE_VER_NAME;

    auto * ctx = new ggml_backend_qnn_context();
    ctx->lib_handle = lib;
    ctx->iface = iface;
    ctx->provider_name = iface->providerName ? iface->providerName : "HTP";

    if (api.logCreate) {
        api.logCreate(qnn_log_callback, QNN_LOG_LEVEL_ERROR, &ctx->log_handle);
    }
    if (api.backendCreate(ctx->log_handle, nullptr, &ctx->backend_handle) != QNN_SUCCESS) {
        delete ctx;
        dlclose(lib);
        return nullptr;
    }
    if (api.deviceCreate) {
        const auto dev_err = api.deviceCreate(ctx->log_handle, nullptr, &ctx->device_handle);
        if (dev_err != QNN_SUCCESS && dev_err != QNN_DEVICE_ERROR_UNSUPPORTED_FEATURE) {
            api.backendFree(ctx->backend_handle);
            delete ctx;
            dlclose(lib);
            return nullptr;
        }
    }
    if (api.contextCreate(ctx->backend_handle, ctx->device_handle, nullptr, &ctx->context_handle) != QNN_SUCCESS) {
        if (ctx->device_handle && api.deviceFree) api.deviceFree(ctx->device_handle);
        api.backendFree(ctx->backend_handle);
        delete ctx;
        dlclose(lib);
        return nullptr;
    }

    qnn_set_burst_power(ctx);

    fprintf(stderr, "ggml_qnn: initialized %s (API %u.%u.%u, backend %u.%u.%u, BURST=%d)\n",
                  ctx->provider_name.c_str(),
                  iface->apiVersion.coreApiVersion.major,
                  iface->apiVersion.coreApiVersion.minor,
                  iface->apiVersion.coreApiVersion.patch,
                  iface->apiVersion.backendApiVersion.major,
                  iface->apiVersion.backendApiVersion.minor,
                  iface->apiVersion.backendApiVersion.patch,
                  ctx->has_power_config ? 1 : 0);

    ggml_backend_t backend = new ggml_backend{
        /* .guid      = */ ggml_backend_qnn_guid(),
        /* .interface = */ ggml_backend_qnn_interface,
        /* .context   = */ ctx,
    };
    return backend;
}

bool ggml_qnn_htp_matmul_f16(
        ggml_backend_t backend,
        const ggml_fp16_t * A_mk,
        const ggml_fp16_t * B_nk,
        float * C_nm,
        int M, int N, int K) {
    if (!ggml_backend_is_qnn(backend)) return false;
    auto * ctx = static_cast<ggml_backend_qnn_context *>(backend->context);
    std::lock_guard<std::mutex> lk(ctx->mutex);
    return qnn_exec_matmul_f16_locked(ctx, A_mk, B_nk, C_nm, M, N, K);
}

static ggml_backend_t GGML_CALL ggml_backend_reg_qnn_init(const char * /*params*/, void * user_data) {
    return ggml_backend_qnn_init((int)(intptr_t) user_data);
}

int ggml_backend_qnn_reg_devices(void) {
    if (ggml_backend_qnn_get_device_count() <= 0) {
        return 0;
    }
    ggml_backend_register("QNN_HTP", ggml_backend_reg_qnn_init, ggml_backend_qnn_buffer_type(0), (void *)(intptr_t) 0);
    return 1;
}

} // extern "C"
