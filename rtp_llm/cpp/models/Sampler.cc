#include "rtp_llm/cpp/models/Sampler.h"
#include <cstring>
#include <cmath>
#include "rtp_llm/cpp/utils/DebugUtils.h"
#include "rtp_llm/cpp/models/logits_processor/BaseLogitsProcessor.h"
#include "rtp_llm/cpp/models/logits_processor/LogitsProcessorStates.h"
#include "rtp_llm/models_py/bindings/core/ExecOps.h"
#include <unordered_set>
#include "rtp_llm/cpp/utils/ProfilingScope.h"
#include <cfloat>
#include <cstdlib>
#if USING_CUDA
#include <ATen/cuda/CUDAContext.h>
#endif

using namespace std;

namespace rtp_llm {

Sampler::Sampler(const SamplerInitParams& params) {}

SamplerOutput Sampler::forward(const SamplerInputs& inputs) {
    RTP_LLM_LOG_DEBUG(__PRETTY_FUNCTION__);
    RTP_LLM_PROFILE_SCOPE("sampler.forward");
    // Helper: narrow a tensor if defined, else return undefined tensor
    auto mayNarrow = [](const torch::Tensor& t, int64_t offset, int64_t size) -> torch::Tensor {
        return t.defined() ? t.narrow(0, offset, size) : torch::Tensor();
    };

    // Helper: convert optional tensor slice to std::optional<torch::Tensor>
    auto mayOptNarrow = [](const torch::Tensor& t, int64_t offset, int64_t size) -> std::optional<torch::Tensor> {
        return t.defined() ? std::optional<torch::Tensor>(t.narrow(0, offset, size)) : std::nullopt;
    };

    // =========================================================================
    // Score correction for constraint decoding (Solution 1 v2 - PRE-Stage-C):
    // Hard-mask logits processors (e.g. CSR, no_repeat_ngram) set blocked tokens
    // to -inf, which makes downstream log_softmax normalize over a per-beam
    // allowed set S_i (LSE_S_i) rather than the full vocabulary (LSE_full_i).
    // Cross-beam comparison in TRT beam search Stage C then uses biased scores
    // (z - LSE_S) and may pick the wrong beam.
    //
    // Fix: snapshot LSE_full BEFORE masking, then on the GPU logits tensor passed
    // into the beam-search kernel subtract LSE_full so each entry equals the true
    // full-vocab log p(token | context). The kernel is told to skip its internal
    // log_softmax via `logits_already_log_softmaxed`. This makes Stage C compare
    // beams on a shared denominator (LSE_full) and produces unbiased cum_log_probs
    // directly — no post-hoc delta gathering needed.
    // =========================================================================
    uint64_t max_seq_len   = inputs.token_ids.size(1);
    auto     num_beams_in  = inputs.num_beams_in.data_ptr<int64_t>();
    auto     num_beams_out = inputs.num_beams_out.data_ptr<int64_t>();

    bool has_num_beams = std::any_of(num_beams_in, num_beams_in + inputs.batch_size, [](auto n) { return n > 1; })
                         || std::any_of(num_beams_out, num_beams_out + inputs.batch_size, [](auto n) { return n > 1; });

    // Snapshot LSE over the full vocabulary BEFORE any hard-mask processor runs.
    // Shape: [batch_size, 1] on CUDA. Only computed when constraint processors
    // are active and at least one stream uses beam search.
    torch::Tensor lse_full;
    if (has_num_beams && inputs.logits_processor_states_ptr != nullptr) {
        lse_full = at::logsumexp(inputs.logits.to(torch::kCUDA), -1, /*keepdim=*/true);
    }

    preprocessLogits(inputs);

    bool variable_num_beams = inputs.batch_size != inputs.batch_size_out;

    // The normal Beam dispatcher reads all three outputs on the host.
    // For a single homogeneous request, enqueue them on the producing
    // stream and wait once before CPU compaction, including variable widths.
    bool async_beam = false;
#if USING_CUDA
    static const bool requested = [] {
        const auto* value = std::getenv("RQ_SM120_BEAM_ASYNC_IO");
        return value && std::strcmp(value, "1") == 0;
    }();
    async_beam = requested && has_num_beams && inputs.batch_size && inputs.batch_size_out &&
                 inputs.logits_processor_states_ptr && inputs.token_ids.device().is_cpu() &&
                 inputs.token_ids.is_pinned() && inputs.input_lengths.is_pinned() &&
                 inputs.sequence_lengths.is_pinned() && inputs.cum_log_probs.defined() &&
                 inputs.cum_log_probs.is_pinned() && inputs.logits.is_cuda() &&
                 std::all_of(num_beams_in, num_beams_in + inputs.batch_size,
                             [&](int64_t n) { return n == int64_t(inputs.batch_size); }) &&
                 std::all_of(num_beams_out, num_beams_out + inputs.batch_size,
                             [&](int64_t n) { return n == int64_t(inputs.batch_size_out); });
#endif
    const auto host_int = torch::TensorOptions().dtype(torch::kInt32).pinned_memory(async_beam);
    const auto host_float = torch::TensorOptions().dtype(torch::kFloat32).pinned_memory(async_beam);
    // allocate output tensors
    // The homogeneous Beam branch fills success on the host after GPU selection.
    // Greedy and mixed batches still require a device destination.
    static const bool host_success = [] {
        const auto* v = std::getenv("RQ_SM120_BEAM_HOST_SUCCESS");
        return v && std::strcmp(v, "1") == 0;
    }();
    const auto success_device = (async_beam && host_success) ? torch::kCPU : torch::kCUDA;
    auto all_success =
        torch::empty({(int64_t)inputs.batch_size}, torch::TensorOptions().dtype(torch::kBool).device(success_device));
    auto all_beam_indices =
        has_num_beams ? torch::empty({(int64_t)inputs.batch_size_out}, host_int) : torch::Tensor();
    // Move token_ids to CUDA once so sampleGreedy writes GPU→GPU (no blocking D2H sync).
    // Callers that need CPU access should call .cpu() explicitly.
    // Use blocking transfer: on ROCm, hipMemcpyAsync from pageable memory is truly async
    // and can cause memory access faults if a kernel reads the buffer before transfer completes.
    auto inputs_token_ids_cuda = inputs.token_ids.to(torch::kCUDA, async_beam);
    auto all_token_ids_out     = async_beam ?
                                     torch::empty({(int64_t)inputs.batch_size_out, (int64_t)max_seq_len}, host_int) :
                                 variable_num_beams ?
                                     torch::empty({(int64_t)inputs.batch_size_out, (int64_t)max_seq_len},
                                              torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA)) :
                                     inputs_token_ids_cuda;
    auto all_cum_log_probs_out = variable_num_beams && inputs.cum_log_probs.defined() ?
                                     torch::empty({(int64_t)inputs.batch_size_out}, host_float) :
                                     inputs.cum_log_probs;

    // Track effective beam sizes per stream for constrained decoding
    std::unordered_map<size_t, int> effective_beam_sizes;

    size_t from_batch_idx_in = 0, to_batch_idx_in = 0;
    size_t from_batch_idx_out = 0;

    while (from_batch_idx_in < inputs.batch_size) {
        auto cur_num_beams_in  = num_beams_in[from_batch_idx_in];
        auto cur_num_beams_out = num_beams_out[from_batch_idx_in];
        ++to_batch_idx_in;
        while (to_batch_idx_in < inputs.batch_size && num_beams_in[to_batch_idx_in] == cur_num_beams_in
               && num_beams_out[to_batch_idx_in] == cur_num_beams_out) {
            ++to_batch_idx_in;
        }

        // now from_batch_idx to to_batch_idx have the same beam size, sample once.
        const auto batch_size_in    = to_batch_idx_in - from_batch_idx_in;
        const auto beam_batch_size  = batch_size_in / cur_num_beams_in;
        const auto batch_size_out   = beam_batch_size * cur_num_beams_out;
        const auto to_batch_idx_out = from_batch_idx_out + batch_size_out;

        auto success           = all_success.narrow(0, from_batch_idx_in, batch_size_in);
        auto logits            = inputs.logits.narrow(0, from_batch_idx_in, batch_size_in);
        auto token_ids_in      = inputs_token_ids_cuda.narrow(0, from_batch_idx_in, batch_size_in);
        auto token_ids_out     = all_token_ids_out.narrow(0, from_batch_idx_out, batch_size_out);
        auto input_lengths     = inputs.input_lengths.narrow(0, from_batch_idx_in, batch_size_in);
        auto sequence_lengths  = inputs.sequence_lengths.narrow(0, from_batch_idx_in, batch_size_in);
        auto cum_log_probs_in  = mayNarrow(inputs.cum_log_probs, from_batch_idx_in, batch_size_in);
        auto cum_log_probs_out = mayNarrow(all_cum_log_probs_out, from_batch_idx_out, batch_size_out);

        if (cur_num_beams_in == 1 && cur_num_beams_out == 1) {
            const auto decoder_batch_size = (int64_t)inputs.sequence_lengths.size(0);
            auto       sequence_lengths_in =
                (int64_t)from_batch_idx_in < decoder_batch_size ?
                          inputs.sequence_lengths.narrow(
                        0,
                        from_batch_idx_in,
                        min((int64_t)batch_size_in, decoder_batch_size - (int64_t)from_batch_idx_in)) :
                          torch::empty({0}, torch::kInt32);

            // TODO(zhangjianning.zjn): would be better to eliminate the copy
            if (cum_log_probs_out.defined() && cum_log_probs_in.defined()) {
                cum_log_probs_out.copy_(cum_log_probs_in);
            }

            auto top_k                = inputs.top_k.narrow(0, from_batch_idx_in, batch_size_in);
            auto top_p                = inputs.top_p.narrow(0, from_batch_idx_in, batch_size_in);
            auto temperature          = inputs.temperature.narrow(0, from_batch_idx_in, batch_size_in);
            auto repetition_penalty   = mayOptNarrow(inputs.repetition_penalty, from_batch_idx_in, batch_size_in);
            auto presence_penalty     = mayOptNarrow(inputs.presence_penalty, from_batch_idx_in, batch_size_in);
            auto frequency_penalty    = mayOptNarrow(inputs.frequency_penalty, from_batch_idx_in, batch_size_in);
            auto no_repeat_ngram_size = mayOptNarrow(inputs.no_repeat_ngram_size, from_batch_idx_in, batch_size_in);
            auto all_probs            = mayOptNarrow(inputs.all_probs, from_batch_idx_in, batch_size_in);
            auto do_sample            = mayOptNarrow(inputs.do_sample, from_batch_idx_in, batch_size_in);
            auto generator            = std::vector<at::Generator>{inputs.generator.begin() + from_batch_idx_in,
                                                                   inputs.generator.begin() + from_batch_idx_in + batch_size_in};

            RTP_LLM_PROFILE_SCOPE("sampler.forward.execSampleGreedy");
            auto greedy_output = execSampleGreedy(
                {logits,
                 input_lengths,
                 sequence_lengths_in,
                 token_ids_in,
                 inputs.step,
                 top_k,
                 top_p,
                 temperature,
                 repetition_penalty,
                 no_repeat_ngram_size,
                 cum_log_probs_out.defined() ? std::optional<torch::Tensor>(cum_log_probs_out) : std::nullopt,
                 std::nullopt,  // output_log_probs
                 all_probs,
                 presence_penalty,
                 frequency_penalty,
                 do_sample,
                 generator});
            if (greedy_output.success.defined()) {
                success.copy_(greedy_output.success);
                // TODO(zhangjianning.zjn): would be better to eliminate the copy
                if (variable_num_beams) {
                    token_ids_out.copy_(token_ids_in);
                }
            } else {
                success.fill_(true);
            }
        } else {
            RTP_LLM_CHECK_WITH_INFO((batch_size_in % cur_num_beams_in == 0),
                                    "sample_batch_size[%d] must devide by current_num_beams_in[%d]");

            const size_t vocab_size      = inputs.logits.size(1);
            const size_t max_seq_len_val = inputs.token_ids.size(1);

            auto beam_indices = all_beam_indices.narrow(0, from_batch_idx_out, batch_size_out);

            // Reshape for beam search: [batch, beams, ...]
            auto logits_reshaped =
                logits.reshape({(int64_t)beam_batch_size, (int64_t)cur_num_beams_in, (int64_t)vocab_size});
            auto token_ids_in_reshaped =
                token_ids_in.reshape({(int64_t)beam_batch_size, (int64_t)cur_num_beams_in, (int64_t)max_seq_len_val});
            auto input_lengths_reshaped = input_lengths.reshape({(int64_t)beam_batch_size, (int64_t)cur_num_beams_in});
            auto sequence_lengths_reshaped =
                sequence_lengths.reshape({(int64_t)beam_batch_size, (int64_t)cur_num_beams_in});
            auto cum_log_probs_in_reshaped =
                cum_log_probs_in.defined() ?
                    cum_log_probs_in.reshape({(int64_t)beam_batch_size, (int64_t)cur_num_beams_in}) :
                    torch::zeros({(int64_t)beam_batch_size, (int64_t)cur_num_beams_in});

            auto logits_t           = logits_reshaped.to(torch::kCUDA);
            auto token_ids_in_t     = token_ids_in_reshaped.to(torch::kCUDA);
            auto input_lengths_t    = input_lengths_reshaped.to(torch::kCUDA, async_beam);
            auto sequence_lengths_t = sequence_lengths_reshaped.to(torch::kCUDA, async_beam);
            auto cum_log_probs_in_t = cum_log_probs_in_reshaped.to(torch::kCUDA, async_beam);

            // PRE-Stage-C correction: rewrite logits_t to full-vocab log_softmax.
            //   allowed positions: z - LSE_full      (true log p(token | context))
            //   blocked positions: -inf - LSE_full = -inf  (preserved)
            // Then ask the kernel to skip its internal log_softmax so Stage C
            // ranks beams on a shared denominator (LSE_full).
            bool kernel_skip_log_softmax = false;
            if (lse_full.defined()) {
                auto lse_slice = lse_full.narrow(0, from_batch_idx_in, batch_size_in);
                auto lse_reshaped =
                    lse_slice.reshape({(int64_t)beam_batch_size, (int64_t)cur_num_beams_in, 1});
                logits_t = logits_t - lse_reshaped;  // out-of-place to avoid mutating shared storage
                kernel_skip_log_softmax = true;
            }

            auto output = execSampleBeamSearch({logits_t,
                                                token_ids_in_t,
                                                input_lengths_t,
                                                sequence_lengths_t,
                                                cum_log_probs_in_t,
                                                (size_t)cur_num_beams_out,
                                                kernel_skip_log_softmax});

            auto token_ids_out_reshaped =
                token_ids_out.reshape({(int64_t)beam_batch_size, (int64_t)cur_num_beams_out, (int64_t)max_seq_len_val});
            auto cum_log_probs_out_reshaped =
                cum_log_probs_out.defined() ?
                    cum_log_probs_out.reshape({(int64_t)beam_batch_size, (int64_t)cur_num_beams_out}) :
                    torch::Tensor();
            
            // populateTokenIds copies the selected parent row and appends one token.
            // In a single equal-length Beam group we already have every parent on CPU.
            static const bool compact = [] {
                const auto* v = std::getenv("RQ_SM120_BEAM_LAST_TOKEN");
                return v && std::strcmp(v, "1") == 0;
            }();
            static const bool verify = [] {
                const auto* v = std::getenv("RQ_SM120_BEAM_VERIFY_TOKEN");
                return v && std::strcmp(v, "1") == 0;
            }();
            bool append = async_beam && (compact || verify) && beam_batch_size == 1 && max_seq_len_val > 1 &&
                          inputs.token_ids.is_contiguous() && inputs.token_ids.scalar_type() == torch::kInt32 &&
                          sequence_lengths.device().is_cpu() && sequence_lengths.is_contiguous() &&
                          sequence_lengths.scalar_type() == torch::kInt32;
            if (append) {
                const auto* lengths = sequence_lengths.data_ptr<int32_t>();
                append = std::all_of(lengths, lengths + batch_size_in,
                                     [&](int32_t n) { return n == int64_t(max_seq_len_val - 1); });
            }
            torch::Tensor last;
            if (append) {
                last = torch::empty({int64_t(batch_size_out)}, host_int);
                last.copy_(output.token_ids.select(2, max_seq_len_val - 1).reshape({-1}).contiguous(), true);
            } else {
                token_ids_out_reshaped.copy_(output.token_ids, async_beam);
            }
            if (cum_log_probs_out_reshaped.defined()) {
                cum_log_probs_out_reshaped.copy_(output.cum_log_probs, async_beam);
            }
            beam_indices.reshape({(int64_t)beam_batch_size, (int64_t)cur_num_beams_out}).copy_(output.beam_indices, async_beam);
#if USING_CUDA
            if (async_beam) {
                at::cuda::getCurrentCUDAStream().synchronize();
            }
#endif

            if (append) {
                const auto* parents = beam_indices.data_ptr<int32_t>();
                const auto* src     = inputs.token_ids.data_ptr<int32_t>();
                const auto* tail    = last.data_ptr<int32_t>();
                auto* dst           = token_ids_out.data_ptr<int32_t>();
                for (size_t i = 0; i < batch_size_out; ++i) {
                    RTP_LLM_CHECK(parents[i] >= 0 && size_t(parents[i]) < batch_size_in);
                    auto* row = dst + i * max_seq_len_val;
                    std::memcpy(row, src + parents[i] * max_seq_len_val, (max_seq_len_val - 1) * sizeof(int32_t));
                    row[max_seq_len_val - 1] = tail[i];
                }
                if (verify) {
                    RTP_LLM_CHECK_WITH_INFO(torch::equal(token_ids_out_reshaped, output.token_ids.cpu()),
                                            "Beam token reconstruction mismatch");
                    RTP_LLM_LOG_INFO("RQ_TOKEN_CHECK rows=%zu width=%zu", size_t(batch_size_out), max_seq_len_val);
                }
            }

            // No post-hoc delta correction: cum_log_probs returned from the kernel
            // is already unbiased thanks to the PRE-Stage-C logits rewrite above.

            // Filter out beams with -inf cum_log_probs (produced by constrained decoding masks).
            // For each batch item, compact valid beams to the front and update beam count.
            auto* cum_log_probs_data = cum_log_probs_out.data_ptr<float>();
            auto* token_ids_data     = token_ids_out.data_ptr<int32_t>();
            auto* beam_indices_data  = beam_indices.data_ptr<int32_t>();
            for (size_t batch_idx = 0; batch_idx < beam_batch_size; ++batch_idx) {
                size_t valid_beam_count = 0;
                for (size_t beam_idx = 0; beam_idx < cur_num_beams_out; ++beam_idx) {
                    const size_t src_offset = batch_idx * cur_num_beams_out + beam_idx;
                    if (cum_log_probs_data[src_offset] <=-FLT_MAX) {
                        continue;
                    }
                    if (valid_beam_count != beam_idx) {
                        const size_t dst_offset = batch_idx * cur_num_beams_out + valid_beam_count;
                        cum_log_probs_data[dst_offset] = cum_log_probs_data[src_offset];
                        beam_indices_data[dst_offset]  = beam_indices_data[src_offset];
                        std::memcpy(token_ids_data + dst_offset * max_seq_len,
                                    token_ids_data + src_offset * max_seq_len,
                                    max_seq_len * sizeof(int32_t));
                    }
                    ++valid_beam_count;
                }
                // Keep at least the first beam to avoid empty output.
                if (valid_beam_count == 0) {
                    valid_beam_count = 1;
                }
                for (size_t out_idx = 0; out_idx < cur_num_beams_out; ++out_idx) {
                    size_t global_out_idx = from_batch_idx_out + batch_idx * cur_num_beams_out + out_idx;
                    effective_beam_sizes[global_out_idx] = valid_beam_count;
                }
            }

            success.fill_(true);
        }

        // prepare for next sampling
        from_batch_idx_in  = to_batch_idx_in;
        from_batch_idx_out = to_batch_idx_out;
    }
    // TODO(xinfei.sxf) 优化copy token_ids
    SamplerOutput sampler_output;
    sampler_output.token_ids      = std::move(all_token_ids_out);
    sampler_output.cum_log_probs  = std::move(all_cum_log_probs_out);
    sampler_output.all_probs      = std::move(inputs.all_probs);
    sampler_output.beam_index     = std::move(all_beam_indices);
    sampler_output.success        = std::move(all_success);
    sampler_output.effective_beam_sizes = std::move(effective_beam_sizes);
    return sampler_output;
}

void Sampler::preprocessLogits(const SamplerInputs& inputs) {
    if (inputs.logits_processor_states_ptr != nullptr) {
        inputs.logits_processor_states_ptr->batchProcess(inputs);
    }
}

}  // namespace rtp_llm
