#include "rtp_llm/cpp/normal_engine/NormalExecutor.h"
#include "rtp_llm/cpp/cache/KVCacheManager.h"
#include "rtp_llm/models_py/bindings/core/ExecOps.h"
#include <cstdlib>
#if USING_CUDA
#include <string_view>
#include <ATen/cuda/CUDAContext.h>
#include "rtp_llm/cpp/normal_engine/BeamTailPlan.h"
#include "rtp_llm/models_py/bindings/common/kernels/batch_copy.h"
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDACachingAllocator.h>
#endif
#include <memory>
#include "rtp_llm/cpp/utils/StatusUtil.h"
#include "rtp_llm/cpp/utils/ProfilingScope.h"
#include "rtp_llm/cpp/models/ModelTypes.h"
#include "rtp_llm/cpp/models/PyWrappedModel.h"
#include "rtp_llm/cpp/models/Sampler.h"
#include "rtp_llm/cpp/config/ModelConfig.h"
#include "rtp_llm/cpp/models/logits_processor/LogitsProcessorFactory.h"

using namespace std;

namespace rtp_llm {

#if USING_CUDA
namespace {
bool enabled(const char* name) {
    const char* value = std::getenv(name);
    return value && std::string_view(value) == "1";
}

// Reuse the existing uniform D2D kernel for the valid part of each HND row.
// Every destination remains private, including recycled sibling pages.
bool tryBeamTailCopy(const KVCacheManager& manager, const torch::Tensor& mapping, const torch::Tensor& lengths,
                     GenerateStream& stream) {
    static const bool enabled_here = enabled("RQ_SM120_KV_TAIL_COPY") && enabled("RQ_SM120_FLASHINFER_DECODE_KV");
    if (!enabled_here || !stream.hasNumBeams() || stream.isContextStream() || stream.isFakeStream()) {
        return false;
    }
    using Plan    = BeamTailPlan;
    const auto& c = manager.cacheConfig();
    if (c.cache_specs.size() != 1 || !c.cache_specs[0] || c.use_mla || c.is_sparse || c.linear_group_num ||
        c.dtype != TYPE_BF16 || c.layer_num == 0 || c.layer_num != c.layer_all_num || !c.mtp_sub_configs.empty() ||
        c.seq_size_per_block != Plan::tokens || c.kernel_seq_size_per_block != Plan::tokens ||
        c.kv_block_stride_bytes != Plan::page || c.kv_scale_stride_bytes != 0) {
        return false;
    }
    const auto& spec = *c.cache_specs[0];
    if (spec.type != KVCacheSpecType::MultiHeadAttention || spec.dtype != TYPE_BF16 ||
        spec.local_head_num_kv != Plan::heads || spec.seq_size_per_block != Plan::tokens ||
        spec.block_size_bytes() != Plan::page || !mapping.device().is_cpu() || mapping.dim() != 2 ||
        mapping.size(1) != 2 || !mapping.is_contiguous() || mapping.scalar_type() != torch::kInt32 ||
        !mapping.size(0) || !lengths.defined() || !lengths.device().is_cpu() ||
        !lengths.is_contiguous() || lengths.scalar_type() != torch::kInt32) {
        return false;
    }
    const auto* device = at::cuda::getCurrentDeviceProperties();
    if (device->major != 12 || device->minor != 0) {
        return false;
    }

    static const bool delta     = enabled("RQ_SM120_KV_DELTA");
    static const bool long_tail = enabled("RQ_SM120_KV_LONG_TAIL");
    static const bool audit     = enabled("RQ_SM120_KV_AUDIT");
    const auto* lens = lengths.data_ptr<int32_t>();
    auto& cache = stream.streamCacheResource();
    if (delta && stream.outputTokenLen() == 1 && !cache.reuseCache() && stream.reuseLength() == 0 &&
        lengths.numel() == mapping.size(0) + 1 && Plan::copyBytes(lens, lengths.numel(), true) &&
        lens[0] == stream.inputLength()) {
        cache.armSiblingFork(lens[0]);
    }
    const size_t offset = delta ? Plan::deltaOffset(lens, lengths.numel(), cache.inheritedTailPrefix()) : 0;
    const size_t bytes  = offset ? Plan::row / Plan::tokens : Plan::copyBytes(lens, lengths.numel(), long_tail);
    if (!bytes) {
        return false;
    }
    const auto* ids   = mapping.data_ptr<int32_t>();
    const auto  count = mapping.size(0) * c.layer_num;
    auto host = torch::empty({2, count, 1}, torch::TensorOptions().dtype(torch::kInt64).pinned_memory(true));
    auto ptrs = host.data_ptr<int64_t>();
    static const bool direct = enabled("RQ_SM120_KV_LAYER_BASES");
    static const bool verify = enabled("RQ_SM120_KV_CHECK_BASES");
    // The single MHA pool uses a 2-D tensor per layer. Resolve each base
    // once per invocation, never across page recycling or pool changes.
    const auto fill_by_layer = [&]() {
        const auto layout = manager.allLayerCacheBase();
        const auto& layers = layout.layers_to_kv_buffer_ptrs;
        if (layers.size() != c.layer_num || !c.block_num) {
            return false;
        }
        for (int64_t i = 0; i < mapping.numel(); ++i) {
            if (ids[i] < 0 || uint32_t(ids[i]) >= c.block_num) {
                return false;
            }
        }
        for (uint32_t layer = 0; layer < c.layer_num; ++layer) {
            const auto& t = layers[layer];
            if (!t.defined() || !t.is_cuda() || t.dim() != 2 || !t.is_contiguous() ||
                t.size(0) != c.block_num || t.stride(0) * t.element_size() != Plan::page ||
                t.scalar_type() != torch::kBFloat16) {
                return false;
            }
            const auto first = manager.convertIndexToAddr(0, layer);
            if (first.kv_addr != t.data_ptr() || first.kv_scale_addr) {
                return false;
            }
            const auto base = reinterpret_cast<int64_t>(first.kv_addr) + int64_t(offset);
            for (int64_t i = 0; i < mapping.size(0); ++i) {
                const auto j = i * c.layer_num + layer;
                ptrs[j] = base + int64_t(ids[2 * i]) * int64_t(Plan::page);
                ptrs[count + j] = base + int64_t(ids[2 * i + 1]) * int64_t(Plan::page);
            }
        }
        return true;
    };
    const bool fast = (direct || verify) && fill_by_layer();
    if (!fast || verify) {
        for (int64_t i = 0; i < mapping.size(0); ++i) {
            for (uint32_t layer = 0; layer < c.layer_num; ++layer) {
                auto src = manager.convertIndexToAddr(ids[2 * i], layer);
                auto dst = manager.convertIndexToAddr(ids[2 * i + 1], layer);
                if (!src.kv_addr || !dst.kv_addr || src.kv_scale_addr || dst.kv_scale_addr) {
                    return false;
                }
                const auto j = i * c.layer_num + layer;
                const auto from = reinterpret_cast<int64_t>(src.kv_addr) + int64_t(offset);
                const auto to = reinterpret_cast<int64_t>(dst.kv_addr) + int64_t(offset);
                if (fast) {
                    RTP_LLM_CHECK(ptrs[j] == from && ptrs[count + j] == to);
                }
                ptrs[j] = from;
                ptrs[count + j] = to;
            }
        }
        if (verify) {
            RTP_LLM_LOG_INFO("RQ_LAYER_CHECK fast=%d pairs=%ld", int(fast), long(count));
        }
    }
    // Expand the head offsets on device. Transfer just two addresses per
    // page/layer. Pinned storage and temporaries follow PyTorch stream lifetimes.
    auto bases   = host.to(torch::Device(torch::kCUDA), torch::kInt64, true);
    auto offsets = torch::arange(0, Plan::page, Plan::row, bases.options());
    auto rows    = bases + offsets;
    auto src     = reinterpret_cast<const void* const*>(rows.data_ptr<int64_t>());
    auto dst     = reinterpret_cast<void* const*>(rows.data_ptr<int64_t>() + rows.numel() / 2);
    if (audit) {
        RTP_LLM_LOG_INFO("RQ_KV_PLAN step=%lu pages=%ld offset=%zu bytes=%zu",
                         stream.outputTokenLen(), long(mapping.size(0)), offset, bytes);
    }
    const auto config = kernels::getBatchCopyConfig(&bytes, 1);
    kernels::invokeBatchCopy(dst, src, nullptr, rows.numel() / 2, config, at::cuda::getCurrentCUDAStream().stream());
    static thread_local bool logged = false;
    if (!logged && enabled("RQ_SM120_LOG_BACKEND")) {
        RTP_LLM_LOG_INFO("RQ SM120 KV tail copy active: head_bytes=%zu, pages=%ld", bytes, long(mapping.size(0)));
        logged = true;
    }
    return true;
}
}  // namespace
#endif


NormalExecutor::ModelFactory NormalExecutor::test_model_factory = nullptr;

NormalExecutor::~NormalExecutor() {
    cudaProfilerEnd();
}

NormalExecutor::NormalExecutor(std::shared_ptr<autil::LockFreeThreadPool> thread_pool,
                               const EngineInitParams&                params,
                               const std::shared_ptr<KVCacheManager>& cache_manager,
                               bool                                   warm_up,
                               bool                                   is_propose,
                               int                                    propose_model_index,
                               MlaOpsType                             mla_ops_type,
                               int32_t                                kv_cache_group_num,
                               const std::vector<int32_t>&            kv_cache_layer_to_group):
    Executor(),
    cache_manager_(cache_manager),
    thread_pool_(std::move(thread_pool)),
    warm_up_(warm_up),
    use_all_gather_(params.moe_config.use_all_gather && !params.moe_config.use_deepep_low_latency),
    metrics_reporter_(params.metrics_reporter),
    tps_reporter_(MetricsLoopReporter<RtpLLMTokenPSMetrics, RtpLLMTokenPSMetricsCollector>(metrics_reporter_)),
    is_propose_(is_propose),
    propose_model_index_(propose_model_index) {
    enable_detail_log_  = params.profiling_debug_logging_config.enable_detail_log;
    tp_rank_            = params.parallelism_config.tp_rank;
    parallelism_config_ = params.parallelism_config;
    RTP_LLM_LOG_INFO("enable_detail_log_ = %d, tp_rank_ = %d", enable_detail_log_, tp_rank_);

    if (params.eplb_config.enable_eplb() && params.model_config_.moe_style != 0) {
        // use first moe layer weight as moe weight type
        int         first_moe_layer = params.model_config_.moe_layer_index.front();
        const auto& moe_kernel      = params.gpt_weights.layers[first_moe_layer].ffn_weights.moe_gate_weight->kernel;
        auto        moe_weight_type = torchDTypeToDataType(moe_kernel.dtype());
        bool        is_gated_activation = params.model_config_.isGatedActivation();
        auto        moe_inter_size      = is_gated_activation ? moe_kernel.size(1) / 2 : moe_kernel.size(1);

        expert_balancer_ = make_shared<ExpertBalancer>(params.model_config_.expert_num,
                                                       params.eplb_config.phy_exp_num(params.model_config_.expert_num),
                                                       params.model_config_.num_layers,
                                                       moe_inter_size,
                                                       params.model_config_.hidden_size,
                                                       params.parallelism_config.ep_rank,
                                                       params.parallelism_config.ep_size,
                                                       params.py_eplb,
                                                       moe_weight_type,
                                                       params.model_config_.quant_algo,
                                                       metrics_reporter_,
                                                       params.eplb_config);
    }

    sampler_.reset(new Sampler(SamplerInitParams{}));

    GptModelInitParams model_init_params(
        {params.gpt_weights,
         genModelDescription(params.model_config_, params.parallelism_config, params.eplb_config, params.moe_config),
         cache_manager ?
             std::make_optional(is_propose_ ? cache_manager->getMTPModuleCacheLayerLayout(propose_model_index_) :
                                              cache_manager->getMainModelCacheLayerLayout()) :
             std::nullopt,
         params.model_id,
         params.parallelism_config,
         params.hw_kernel_config,
         params.profiling_debug_logging_config,
         params.runtime_config,
         params.concurrency_config,
         params.sp_config,
         params.device_resource_config,
         mla_ops_type,
         params.model_config_.max_seq_len,
         params.model_config_.hidden_size,
         params.model_config_.attn_config.tokens_per_block,
         params.model_config_.attn_config.kernel_tokens_per_block,
         kv_cache_group_num,
         kv_cache_layer_to_group,
         cache_manager});

    if (params.ffn_disaggregate_config.enable_ffn_disaggregate) {
        RTP_LLM_LOG_INFO("using ffn as service");
        enable_ffn_disaggregate_ = true;
    }
    if (!params.py_model.is_none()) {
        RTP_LLM_LOG_INFO("init executor with python model");
        model_.reset(new PyWrappedModel(model_init_params, params.py_model));
    } else if (test_model_factory) {
        RTP_LLM_LOG_INFO("init executor with test model factory");
        model_ = test_model_factory(model_init_params);
    } else {
        RTP_LLM_LOG_WARNING("py_model is None — model will not be initialized (test mode)");
    }

    // when warmup, cache manager maybe nullptr
    const auto& cache_config = cache_manager ?
                                   (is_propose_ ? cache_manager->getMTPModuleCacheConfig(propose_model_index_) :
                                                  cache_manager->cacheConfig()) :
                                   CacheConfig();

    batch_stream_processor_.reset(new NormalBatchStreamProcessor(thread_pool_,
                                                                 params.model_config_,
                                                                 params.pd_sep_config,
                                                                 params.profiling_debug_logging_config,
                                                                 cache_config,
                                                                 warm_up_));
    LogitsProcessorFactory::init(params.model_config_.ckpt_path, params.sp_config.tree_decode_config);
    cudaProfilerBegin();
}

absl::Status NormalExecutor::process(const std::list<GenerateStreamPtr>& streams) {
    StreamGroups stream_groups(streams);
#if USING_CUDA
    if (rq_dual_stream_ && stream_groups.totalContextBatchSize() && stream_groups.totalDecodeBatchSize()) {
        return processRqPair(stream_groups);
    }
#endif
    RtpLLMExecutorMetricsCollector executor_collector;
    RtpLLMTokenPSMetricsCollector  tps_collector;
    GptModelInputs                 model_input;
    GptModelOutputs                model_output;
    SamplerOutput                  sampler_output;
    RTP_LLM_PROFILE_FUNCTION();
    {
        RTP_LLM_PROFILE_SCOPE("executor.gather_model_input");
        int64_t start_time_us      = autil::TimeUtility::currentTimeInMicroSeconds();
        auto    model_input_status = batch_stream_processor_->gatherModelInput(stream_groups);
        RETURN_IF_STATUS_OR_ERROR(model_input_status);
        model_input                              = std::move(model_input_status.value());
        executor_collector.gather_model_input_us = autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
    }
    {
        RTP_LLM_PROFILE_SCOPE("executor.tp_sync_input");
        int64_t start_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
        model_input.skip_run  = streams.empty() && !enable_ffn_disaggregate_;
        tpSyncModelInputs(model_input, parallelism_config_);
        if (model_input.skip_run) {
            return absl::OkStatus();
        }
        executor_collector.tp_sync_input_us = autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
    }

    // make sure last model input is released before forward
    model_->releaseBuffers();

    {
        // update kv cache
        if (model_input.kv_cache_update_mapping.defined()) {
            RTP_LLM_PROFILE_SCOPE("executor.kv_cache_update");
            bool copied = false;
#if USING_CUDA
            if (rq_dual_stream_ && streams.size() == 1 && !stream_groups.totalContextBatchSize()) {
                copied = tryBeamTailCopy(*cache_manager_, model_input.kv_cache_update_mapping,
                                         model_input.sequence_lengths, *streams.front());
            }
#endif
            if (!copied) {
                cache_manager_->blockBatchCopy(model_input.kv_cache_update_mapping);
            }
        }
    }
    {
        bool force = tp_rank_ == 0 && enable_detail_log_;
        if (force) {
            RTP_LLM_LOG_INFO("model_input: %s", model_input.debugString(force).c_str());
        } else {
            RTP_LLM_LOG_TRACE("model_input: %s", model_input.debugString(force).c_str());
        }
        RTP_LLM_PROFILE_SCOPE_DYNAMIC("executor.model_forward(ctx_batch=%zu,gen_batch=%zu,tokens=%zu,max_seq=%zu)",
                                      stream_groups.totalContextBatchSize(),
                                      stream_groups.totalDecodeBatchSize(),
                                      stream_groups.modelExecuteTokenSize(),
                                      stream_groups.maxSeqLen());
        int64_t start_time_us               = autil::TimeUtility::currentTimeInMicroSeconds();
        model_output                        = std::move(model_->forward(model_input));
        executor_collector.model_forward_us = autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;

        if (stream_groups.totalContextBatchSize() > 0) {
            RTP_LLM_LOG_INFO("csr_timing[stage=prefill] start_abs_us=%ld, forward_us=%ld, ctx_batch=%zu, gen_batch=%zu",
                             start_time_us,
                             executor_collector.model_forward_us,
                             stream_groups.totalContextBatchSize(),
                             stream_groups.totalDecodeBatchSize());
        }
    }
    if (expert_balancer_) {
        int64_t start_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
        expert_balancer_->stepForward(*model_, executor_collector);
        executor_collector.eplb_step_latency_us = autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
    }

    if (tp_rank_ > 0 || warm_up_ || streams.size() == 0) {
        cudaSyncAndCheck();
        model_->releaseBuffers();
        return absl::OkStatus();
    }
    {
        RTP_LLM_PROFILE_SCOPE("executor.sampler_forward");
        int64_t start_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
        CHECK_AND_RETURN_REF(sampler_input,
                             batch_stream_processor_->gatherSamplerInput(stream_groups, model_input, model_output));
        sampler_output = std::move(sampler_->forward(sampler_input));
        RTP_LLM_LOG_DEBUG("sampler forward done");
        executor_collector.sample_input_us = autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
    }
    {
        RTP_LLM_PROFILE_SCOPE("executor.dispatch_output");
        int64_t start_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
        auto    result =
            batch_stream_processor_->dispatch(stream_groups, {std::move(model_output), std::move(sampler_output)});
        executor_collector.dispatch_output_us = autil::TimeUtility::currentTimeInMicroSeconds() - start_time_us;
        reportMetrics(stream_groups, executor_collector, tps_collector);

        model_->releaseBuffers();

        return result;
    }
}

#if USING_CUDA
absl::Status NormalExecutor::processRqPair(const StreamGroups& groups) {
    // Keep the native batch format, logits, CSR and Beam state independent.
    // Only GPU work overlaps. The host calls the model on one thread.
    StreamGroups decode(groups.decodeStreams()), prefill(groups.contextStreams());
    model_->releaseBuffers();
    CHECK_AND_RETURN_REF(di, batch_stream_processor_->gatherModelInput(decode));
    CHECK_AND_RETURN_REF(pi, batch_stream_processor_->gatherModelInput(prefill));
    for (const auto* in : {&di, &pi}) {
        // Keep tail writes on main, before the ready event. The side stream
        // must not read a recycled page until the delta is visible.
        if (in == &di && di.kv_cache_update_mapping.defined() && groups.decodeStreams().size() == 1 &&
            tryBeamTailCopy(*cache_manager_, di.kv_cache_update_mapping, di.sequence_lengths,
                            *groups.decodeStreams().front())) {
            continue;
        }
        if (in->kv_cache_update_mapping.defined()) {
            cache_manager_->blockBatchCopy(in->kv_cache_update_mapping);
        }
    }
    const auto main = c10::cuda::getCurrentCUDAStream();
    // Use one stable high-priority stream per engine worker.
    static thread_local const auto side = c10::cuda::getStreamFromPool(true, main.device_index());
    at::cuda::CUDAEvent ready, done;
    static const bool trace = std::getenv("RQ_SM120_DUAL_TRACE") && std::string(std::getenv("RQ_SM120_DUAL_TRACE")) == "1";
    at::cuda::CUDAEvent p0(cudaEventDefault), p1(cudaEventDefault), d0(cudaEventDefault), d1(cudaEventDefault);
    if (trace) p0.record(main);
    ready.record(main);
    const auto start = autil::TimeUtility::currentTimeInMicroSeconds();
    auto po = model_->forward(pi);
    if (trace) p1.record(main);
    const auto middle = autil::TimeUtility::currentTimeInMicroSeconds();
    auto finish = [&](const StreamGroups& batch, const GptModelInputs& input,
                      GptModelOutputs& output, int64_t forward_us) -> absl::Status {
        RtpLLMExecutorMetricsCollector c;
        RtpLLMTokenPSMetricsCollector tps;
        c.model_forward_us = forward_us;
        CHECK_AND_RETURN_REF(rq_sample_input, batch_stream_processor_->gatherSamplerInput(batch, input, output));
        auto sample = sampler_->forward(rq_sample_input);
        auto status = batch_stream_processor_->dispatch(batch, {std::move(output), std::move(sample)});
        reportMetrics(batch, c, tps);
        return status;
    };
    // Only final-step Beam outputs with no optional device payload may be
    // dispatched on the producing stream. Keep Prefill on its graph owner.
    static const bool early_requested = [] {
        const auto* flag = std::getenv("RQ_SM120_DUAL_EARLY_FINISH");
        return flag && std::string(flag) == "1";
    }();
    const auto active = groups.decodeStreams().front();
    const bool early = early_requested && !active->returnLogits() && !active->calculateSoftmaxProbs() &&
                       !active->calculateLoss() && !active->needReturnHiddenStates() &&
                       !active->generateConfig()->return_hidden_states && !decode.needReturnAllProbs();
    absl::Status status;
    GptModelOutputs dout;
    try {
        c10::cuda::CUDAStreamGuard guard(side);
        ready.block(side);
        if (trace) d0.record(side);
        dout = model_->forward(di);
        if (trace) d1.record(side);
        if (early) {
            // Sampling and host copies consume Decode on its own stream.
            // Join before the next sampler call and before reusing any buffers.
            status = finish(decode, di, dout, autil::TimeUtility::currentTimeInMicroSeconds() - middle);
        }
        done.record(side);
    } catch (...) {
        side.synchronize();
        throw;
    }
    done.block(main);
    if (!early) {
        // The sampler consumes decode tensors on main after the event. Prevent
        // the allocator from recycling them early on their allocation stream.
        auto retain = [&](const torch::Tensor& x) {
            if (x.defined() && x.is_cuda()) {
                c10::cuda::CUDACachingAllocator::recordStream(x.storage().data_ptr(), main);
            }
        };
        retain(dout.logits);
        retain(dout.hidden_states);
        retain(dout.all_hidden_states);
        retain(dout.all_logits);
        retain(dout.softmax_result);
        for (const auto& t : dout.moe_gating) retain(t);
    }
    const auto end = autil::TimeUtility::currentTimeInMicroSeconds();
    RTP_LLM_LOG_INFO("csr_timing[stage=prefill] start_abs_us=%ld, forward_us=%ld, ctx_batch=%zu, gen_batch=%zu",
                     start, middle - start, prefill.totalContextBatchSize(), decode.totalDecodeBatchSize());
    if (!early) status = finish(decode, di, dout, end - middle);
    if (status.ok()) status = finish(prefill, pi, po, middle - start);
    if (trace) {
        p1.synchronize();
        d1.synchronize();
        RTP_LLM_LOG_INFO("RQ_DUAL_TIMING early=%d p_end=%.4f d_begin=%.4f d_end=%.4f",
                         int(early), p0.elapsed_time(p1), p0.elapsed_time(d0), p0.elapsed_time(d1));
    }
    model_->releaseBuffers();
    return status;
}
#endif

void NormalExecutor::reportMetrics(const StreamGroups&             stream_groups,
                                   RtpLLMExecutorMetricsCollector& executor_collector,
                                   RtpLLMTokenPSMetricsCollector&  tps_collector) {
    if (tp_rank_ > 0) {
        return;
    }
    if (metrics_reporter_) {
        executor_collector.context_batch_size  = stream_groups.totalContextBatchSize();
        executor_collector.generate_batch_size = stream_groups.totalDecodeBatchSize();
        executor_collector.execute_token_size  = stream_groups.modelExecuteTokenSize();
        executor_collector.max_seq_len         = stream_groups.maxSeqLen();
        if (executor_collector.context_batch_size != 0) {
            executor_collector.context_batch_size_when_has_context  = executor_collector.context_batch_size;
            executor_collector.generate_batch_size_when_has_context = executor_collector.generate_batch_size;
            executor_collector.execute_token_size_when_has_context  = executor_collector.execute_token_size;
            executor_collector.max_seq_len_when_has_context         = executor_collector.max_seq_len;
        }
        metrics_reporter_->report<RtpLLMExecutorMetrics, RtpLLMExecutorMetricsCollector>(nullptr, &executor_collector);

        tps_collector.context_tps  = stream_groups.modelExecuteTokenSize() - stream_groups.totalDecodeBatchSize();
        tps_collector.generate_tps = stream_groups.totalDecodeBatchSize();
        tps_collector.total_tps    = stream_groups.modelExecuteTokenSize();
        tps_reporter_.report(&tps_collector);
    }
}

bool NormalExecutor::updateEplbConfig(const EPLBConfig& config) {
    if (expert_balancer_) {
        return expert_balancer_->updateEplbConfig(config);
    }
    return true;
}

}  // namespace rtp_llm
