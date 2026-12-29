#include "rtp_llm/cpp/engine_base/schedulers/FIFOScheduler.h"
#include "rtp_llm/cpp/utils/Logger.h"
#include "rtp_llm/cpp/utils/ProfilingScope.h"

#include <chrono>
#include <cstdlib>
#include <string>
#include <memory>
#include <mutex>

using namespace std;
namespace rtp_llm {

FIFOScheduler::FIFOScheduler(const RuntimeConfig&                   runtime_config,
                             const ModelConfig&                     model_config,
                             const PDSepConfig&                     pd_sep_config,
                             const ParallelismConfig&               parallelism_config,
                             const ModelSpecificConfig&             model_specific_config,
                             const std::shared_ptr<KVCacheManager>& cache_manager,
                             const kmonitor::MetricsReporterPtr     metrics_reporter,
                             const int                              max_score_len):
    FIFOSchedulerBase(runtime_config,
                      model_config,
                      pd_sep_config,
                      parallelism_config,
                      model_specific_config,
                      cache_manager,
                      metrics_reporter),
    cp_force_single_prefill_(parallelism_config.prefill_cp_config.is_enabled()
                             && runtime_config.fifo_scheduler_config.cp_force_single_prefill) {
    RTP_LLM_LOG_INFO("max_generate_batch_size is [%zu], max_batch_tokens_size is [%zu], "
                     "cp_force_single_prefill is [%d], max_inited_kv_cache_streams is [%zu]",
                     max_generate_batch_size_,
                     max_batch_tokens_size_,
                     cp_force_single_prefill_,
                     max_inited_kv_cache_streams_);
}

FIFOScheduler::~FIFOScheduler() {
    (void)stop();
    RTP_LLM_LOG_INFO("destory FIFOScheduler");
}

bool FIFOScheduler::evaluateRunningMemory(const list<GenerateStreamPtr>& streams,
                                          const GenerateStreamPtr&       new_stream) {
    RTP_LLM_PROFILE_FUNCTION();
    if (pd_sep_config_.role_type == RoleType::DECODE) {
        if (running_streams_.size() + streams.size() + 1 <= max_generate_batch_size_) {
            return true;
        }
    }
    if (!rq_dual_stream_ && !running_streams_.empty()) {
        return false;
    }
    // Keep the shape of ordinary, non-streaming Beam requests independent
    // of queue depth when exact single-request replay is required. A forced
    // batch retains its own admission contract. No timers or lookahead.
    static const bool single_prefill_requested = [] {
        const auto* flag = std::getenv("RQ_SM120_DUAL_SINGLE_PREFILL");
        return flag && std::string(flag) == "1";
    }();
    const bool single = rq_dual_stream_ && single_prefill_requested;
    auto eligible = [](const GenerateStreamPtr& s) {
        return !s->forceBatch() && !s->isFakeStream() && s->hasNumBeams() &&
               !s->isStreaming() && s->generateConfig()->max_new_tokens > 1;
    };
    if (single && !streams.empty() && (eligible(streams.front()) || eligible(new_stream))) {
        return false;
    }
    // Conservative CP prefill mode: cap at one stream per round unless
    // runtime config explicitly allows CP prefill batching.
    if (cp_force_single_prefill_ && !streams.empty()) {
        return false;
    }
    // Never hold a decode waiting for a partner. Admit only the FIFO head,
    // and only on the last step, so that different Beam depths never share
    // a sampler call or become a mixed-depth decode batch on the next tick.
    if (rq_dual_stream_ && !running_streams_.empty()) {
        // Normally keep multi-request backlog draining. In single-Prefill
        // mode allow the head to overlap even when more requests follow.
        if (running_streams_.size() != 1 || !streams.empty() ||
            !loading_cache_streams_.empty() || waiting_streams_.empty() || (!single && waiting_streams_.size() > 1) ||
            waiting_streams_.front() != new_stream || !new_stream->isContextStream()) {
            return false;
        }
        const auto& active = running_streams_.front();
        if (!eligible(active) || !eligible(new_stream) || active->isContextStream() ||
            active->outputTokenLen() + 1 != static_cast<size_t>(active->generateConfig()->max_new_tokens)) {
            return false;
        }
        return active->currentBatchSize() > 0 && new_stream->contextLength() > 0 &&
               running_streams_.size() + 1 <= max_generate_batch_size_ &&
               size_t(active->currentBatchSize()) + size_t(new_stream->contextLength()) < max_batch_tokens_size_;
    }
    if (running_streams_.size() + streams.size() + 1 > max_generate_batch_size_) {
        return false;
    }

    int max_token_size = new_stream->contextLength();
    if (streams.empty() && max_token_size + running_streams_.size() < int(max_seq_len_)) {
        return true;
    }
    for (auto& stream : streams) {
        max_token_size = std::max(max_token_size, stream->contextLength());
    }
    // 这里的判断是要求当前调度轮所有请求参与计算的 token 数之和小于 max_batch_tokens_size_，loading_cache_streams
    // 这一轮实际不参与计算，不需要计入。
    return max_token_size * (streams.size() + 1) + running_streams_.size() < int(max_batch_tokens_size_);
}

void FIFOScheduler::accountBatchMetrics(const GenerateStreamPtr& new_stream) {
    for (auto& stream : running_streams_) {
        stream->incBatchWithPrefillTimes(1);
        stream->incBatchWithPrefillLen(new_stream->currentExecuteTokenSize());
    }
}

void FIFOScheduler::onRunningStream(const GenerateStreamPtr& stream) {
    accountBatchMetrics(stream);
}

bool FIFOScheduler::waitPredicate() {
    // Check streams directly without calling empty() which acquires lock_ (already held by schedule())
    return stop_ || schedule_trigger_ || !waiting_streams_.empty() || !loading_cache_streams_.empty()
           || !running_streams_.empty();
}

absl::StatusOr<list<GenerateStreamPtr>> FIFOScheduler::schedule() {
    unique_lock<mutex> lock(lock_);
    if (need_fill_fake_stream_) {
        cond_.wait_for(lock, std::chrono::milliseconds(10), [this] { return waitPredicate(); });
    } else {
        cond_.wait(lock, [this] { return waitPredicate(); });
    }

    schedule_trigger_ = false;
    RTP_LLM_PROFILE_SCOPE_DYNAMIC("scheduler.active(waiting=%zu,running=%zu)",
                                  waiting_streams_.size(), running_streams_.size());

    // LOADING_CACHE -> DONE/WAITING: error / load cache done
    {
        RTP_LLM_PROFILE_SCOPE("scheduler.advance_loading");
        evaluateAndUpdateStreams(loading_cache_streams_);
    }
    // RUNNING -> DONE: error / finished
    {
        RTP_LLM_PROFILE_SCOPE("scheduler.advance_running");
        evaluateAndUpdateStreams(running_streams_);
    }

    // WAITING -> RUNNING: can run
    // WAITING -> LOADING_CACHE: load cache ok
    //
    // evaluateWaitingStreams advances only streams admitted in this round.
    // A pre-existing CanRun event from PD setup must not bypass admission.
    size_t prev_waiting_size = waiting_streams_.size();
    {
        RTP_LLM_PROFILE_SCOPE("scheduler.admit_waiting");
        evaluateWaitingStreams(waiting_streams_);
    }
    running_streams_.insert(running_streams_.end(), new_streams_.begin(), new_streams_.end());
    new_streams_.clear();

    // If streams were scheduled, trigger next scheduling round
    if (waiting_streams_.size() < prev_waiting_size) {
        schedule_trigger_ = true;
    }

    reportMetrics();
    last_schedule_time_ = autil::TimeUtility::currentTimeInMilliSeconds();
    return running_streams_;
}

}  // namespace rtp_llm
