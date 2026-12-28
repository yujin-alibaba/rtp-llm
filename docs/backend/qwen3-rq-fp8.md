# Qwen3 dense W8A8 experiments on SM120

Use a single NVIDIA SM120 GPU with BF16 activations, PyTorch 2.8 and Triton 3.4. Only the selected dense projections change. Embeddings, residuals, attention, KV cache and logits retain their existing precision. Recreate the process when changing options.

| Environment variable | Default | Effect |
|---|---|---|
| RQ_FP8_ENABLE | 0 | Build a Qwen3 projection plan. No plan is created when disabled. |
| RQ_FP8_SHARED_SCALES | 0 | Independent loader fix for dynamic-activation E4M3 per-tensor checkpoints whose fused Q/K/V or Gate/Up shards have identical positive finite weight scales. |
| RQ_FP8_MODE | dynamic | Activation scaling by global amax, calibrated `static`, per-token `row`, or `group` per token and 128 input columns. |
| RQ_FP8_SCALES | unset | JSON file of positive activation scales for static mode. |
| RQ_FP8_FUSE_SILU | 0 | Fuse SwiGLU and quantization before `down` for static, row or group. |
| RQ_FP8_FUSE_RMS | 0 | Fuse input and/or post-attention RMSNorm with quantization before selected `qkv` and/or `up` for static or row. |
| RQ_FP8_PHASE | all | Select `prefill`, `decode` or `all` per forward call via is_prefill. |
| RQ_FP8_TARGETS | qkv,o,up,down | Comma-separated projection names. `up` includes both Gate and Up. |

All boolean controls require the value 1 to activate. Global dynamic scaling needs a separate reduction. Incompatible fusion combinations fail at initialization. The group implementation uses Triton FP8 partial products with real per-group activation scales and one offline weight scale. It does not require DeepGEMM. Quantized weights and scales are frozen. The fused projection supports first-order input and norm gradients via a straight-through estimator with static clipping and detached dynamic scales.

For selective execution start with the original BF16 checkpoint. This creates FP8 copies of selected projections once at load. Phase selection retains the original BF16 weights and increases memory usage. An all-FP8 checkpoint has no exact BF16 fallback. Its loader flag remains independent so that dynamic W8A8 can serve as a control. To recover the original BF16 path, restore the original BF16 checkpoint and unset both enable and loader flags.

## Example runs

From a clean environment, use the following settings with an offline E4M3 checkpoint and compatible calibration file.

```sh
export RQ_FP8_SHARED_SCALES=1 RQ_FP8_ENABLE=1 RQ_FP8_MODE=static
export RQ_FP8_SCALES=/path/to/scales.json
export RQ_FP8_FUSE_SILU=1 RQ_FP8_FUSE_RMS=1
```

For an independent prefill-only evaluation from BF16, start a fresh process with these settings.

```sh
export RQ_FP8_ENABLE=1 RQ_FP8_MODE=row RQ_FP8_PHASE=prefill
export RQ_FP8_TARGETS=up,down RQ_FP8_FUSE_SILU=1
```

## Calibration

In an isolated eager BF16 model, observe the input to each projection on representative prefill and decode calls. Use a separate evaluation set. Save each max absolute value divided by 448, floored at 1e-9. Keys are zero-based, e.g. `0.qkv`, `0.o`, `0.up`, `0.down`. Regenerate when weights, input distribution or model structure change.

```python
import json
import torch

def calibrate(model, replay, path):
    maxima, handles = {}, []
    try:
        for i, layer in enumerate(model.layers):
            for name, module in (
                ("qkv", layer.self_attn.qkv_proj), ("o", layer.self_attn.o_proj),
                ("up", layer.mlp.up_proj), ("down", layer.mlp.down_proj),
            ):
                def observe(mod, args, key=f"{i}.{name}"):
                    x = args[0].detach()
                    if x.numel():
                        peak = x.abs().amax().float()
                        maxima[key] = torch.maximum(maxima.get(key, peak), peak)
                handles.append(module.register_forward_pre_hook(observe))
        replay(model)
    finally:
        for h in handles:
            h.remove()
    assert len(maxima) == 4 * len(model.layers)
    scales = {k: max(float(v) / 448, 1e-9) for k, v in maxima.items()}
    with open(path, "x", encoding="utf-8") as f:
        json.dump(scales, f, allow_nan=False)
```

Run `python rtp_llm/models_py/modules/hybrid/test/rq_fp8_test.py -v` against a matching installed CUDA build. Check that the tests execute on SM120. Compare ranking, output validity, memory and tail latency before enabling a mode.

## SM120 phase plans and shared KV pages · 2026-12-24 · 杨浩

These experimental options are off by default. Use a fresh single-GPU Qwen3 process with the original BF16 checkpoint. Keep a BF16 control. The two paths below are independent.

### Decode with shared pages

```sh
export RQ_SM120_FLASHINFER_DECODE_KV=1 ENABLE_CUDA_GRAPH=1
export RQ_SM120_XQA=0 ENABLE_XQA=0
export RQ_ENABLE_CASCADE_GRAPH=1 RQ_CASCADE_SM120_JIT=1
export RQ_CASCADE_ASYNC_METADATA=1
# Example for the isolated 100/100/600 test
export DECODE_CAPTURE_CONFIG=100,200,300,400 CONCURRENCY_LIMIT=400
```

Check the actual engine max_generate_batch_size against the largest graph bucket before capture. The 400-row test failed a CSR mask length check with capacity 128. Size KV memory, the token budget and ingress limits separately for the intended workload. A 400-row bucket does not imply a safe client concurrency of 400.

Use this on FlashInfer HND, BF16 KV, page size 64, head dimension 128, the standard decode wrapper and 20–512 graph rows. Verify a real RQ_CASCADE_GRAPH_ACTIVE log for each exercised bucket. In groups of 20 adjacent rows the planner compares physical page IDs and keeps the final page private. Four or more identical full pages enable a paged FA2 prefix and a per-row decode tail, merged through log-sum-exp. Short matches use the full tail with the prefix masked. No reuse across unrelated requests is assumed. RQ_CASCADE_SM120_JIT builds the FlashInfer merge if the local package lacks an SM120 image. Async metadata updates require identical offsets and pinned CPU buffers. Disable RQ_ENABLE_CASCADE_GRAPH to restore ordinary decode.

### Projection precision

```sh
export RQ_FP8_ENABLE=0 RQ_SM120_PHASE_ENABLE=1
export RQ_SM120_PREFILL_PLAN=nvfp4 RQ_SM120_DECODE_PLAN=fp8
export RQ_SM120_ACT_SCALE="${MY_CALIBRATED_SCALE:?supply a validated scale}"
export RQ_SM120_FUSE_DOWN=0
```

Each plan accepts bf16, fp8, nvfp4, or a comma-separated list in QKV, output, GateUp, Down order. For example, bf16,bf16,fp8,fp8 limits quantization to the MLP. The selector follows is_prefill once per forward. Do not assume it splits a mixed batch into sub-batches. Only aligned bias-free CUDA BF16 projections are eligible. FUSE_DOWN=1 enables the existing SwiGLU + static FP8 producer for FP8 Down projections. Use the activation scale explicitly. In FP8 the E4M3 representable limit is 448 times that scale. NVFP4 uses reciprocal global factors for inputs and weights plus block scales. Neither experimental scale is a production calibration.

The frozen BF16 weights remain in memory. Identical layer, projection and precision triples share their packed copy. This costs extra memory, especially with two precision formats. Rebuild after a weight change. The explicit gradient path uses a BF16 straight-through surrogate for inputs and weights. It does not differentiate rounding. Run the SM120 numerical checks in rtp_llm/models_py/modules/hybrid/test/rq_precision_test.py and the TestRqCascadeLayout cases. Validate ranking against a separate BF16 reference before adoption. A full set of returned candidates alone cannot validate equivalence.

Unset RQ_SM120_PHASE_ENABLE and RQ_ENABLE_CASCADE_GRAPH, restore the previous graph and capacity configuration, then restart on the BF16 checkpoint for rollback.

### SM120 pipeline experiments · 2026-12-24 · 杨浩

These switches default to off. Set each before engine startup. Clear all four and restart to restore the previous path.

* RQ_SM120_PREFILL_DIRECT_QKV=1 passes the BF16 NHD views from RoPE directly to ragged FlashInfer. KV writes and cache-store callbacks keep their original order. Incompatible layouts still repack. This is independent of Decode.
* RQ_SM120_PREFILL_NO_SPLIT=1 disables split KV planning in SM120 BF16 ragged prefill (head dimension 128). This can eliminate a large merge for a short prefill batch and change rounding. Benchmark before using it for longer inputs.
* RQ_SM120_SPLIT_PREFIX=1 lets FlashInfer split the shared prefix over KV pages in the opt-in Cascade graph. The private tail keeps its previous plan. RQ_SM120_PREFIX_GROUP sets the adjacent row count only when splitting is enabled (default 20, valid range 1 to 128). Group 50 was evaluated on the 100/100/600 workload. This setting changes reduction order and may affect candidate selection.
* Run the SM120 view and replay tests in rtp_llm/models_py/modules/factory/attention/cuda_impl/test/test_flashinfer_prefill/test_sm120_prefill_views.py. Check result agreement and graph fallbacks at each QPS. The experimental split prefix reached the in-flight guard in one 85 QPS window. Keep it disabled pending a long-window check.

### Single-stream Prefill and Beam response experiments (2026-12-24)

The following three flags are independent and off by default. They were tested on
the non-PG Qwen3 RQ SM120 phase plan, with FP8 for QKV, O and GateUp and BF16
for Down in both phases. Set the flags on the corresponding server processes
before launch. Restore the previous environment and restart the isolated service
to discard graph state.

* `RQ_SM120_PREFILL_GRAPH=1` requires `RQ_SM120_PHASE_ENABLE=1`. It captures
  the repeated decoder layers and final norm of a pure ragged Prefill. Normal
  Decode still uses the engine's configured CUDA graphs. Only inference mode,
  one executor thread and CUDA stream, immutable weights, one stable KV pool
  and no prefix reuse or cache export are supported. During the first 32
  eligible Prefill calls, the third occurrence of a layout can capture a graph.
  Warm up representative batch shapes before measuring. At most two ordered
  length tuples of at most 2048 tokens are retained. An unmatched layout falls
  back to eager. Capture requires extra workspace and can delay that request.
  Check RQ_PREFILL_CAPTURE and RQ_PREFILL_REPLAY in the engine log. Neither
  padding nor copying KV data from a prior request is allowed.
* `RQ_SM120_FUSE_RMS=1` requires an FP8 QKV or GateUp in a phase plan.
  Use the existing Triton norm producer once per complete row for aligned
  widths up to 8192. Other projections retain their original norms. The STE
  follows the BF16 reference for input, weight and gamma. Frozen packed
  weights must be rebuilt after any update.
* `RQ_FAST_BEAM_RESPONSE=1` on the frontend unbinds a non-streaming Beam
  tensor once. A complete response without pending truncation can take a
  single batch decode path. The same tokenizer, EOS, prefix and special-token
  semantics apply. Streaming or custom stop conditions keep existing handling.

Run rq_pipeline_test.py and rq_precision_test.py in models_py/modules/hybrid/test
on an isolated SM120 worker. Compare complete ordered results on matching batch
layouts and check every stage against a freshly launched control. A shorter
host forward call can move a GPU wait into the sampler's CSR initialization.
Use GPU timestamps and HTTP completion times to evaluate the change.

### SM120 single-CTA Decode tail (2026-12-24 · 杨浩)

The [isolated baseline](rq-sm120-7702f1c7.env) pins the mixed FP8 control.
In a fresh test process, source the file and set
`RQ_SM120_TAIL_SINGLE_CTA=1` before engine startup. It defaults to off.
Keep the prefix policy fixed when comparing the two plans. To roll back,
unset this flag and restart to rebuild the captured graphs.

This experiment reuses the existing FlashInfer CUDA-core decode implementation.
The outer engine graph still captures the tail. In FlashInfer 0.6.6, the
CUDA-core graph planner may introduce a split and a reduction even for a
single private page. The alternative prepares an unsplit grid once per
bucket, one CTA per row and KV head. Its schedule depends on row count,
while the live page offsets, page IDs and last-page lengths determine the
actual reads. It never aliases private pages between beams. A long unshared
tail may lose useful parallelism.

This choice is limited to SM120, BF16 HND Cascade, head dimension 128,
64-token pages and FlashInfer 0.6.6. The native plan and the addresses
of all three buffers are checked before use. Other versions use the normal
planner. Verify `RQ_SINGLE_CTA_TAIL bucket=...` for each captured size.
Retest the native planner contract on any library change. Check page
changes, mixed lengths, rank stability and sustained queueing before rollout.

### SM120 FP8 O projection (2026-12-24 · 杨浩)

With the [same control](rq-sm120-7702f1c7.env), set
`RQ_SM120_FP8_O_PRODUCER=1` before engine startup to test a different
activation conversion for FP8 attention output projections. This flag is
independent of the tail schedule and defaults to off. It reuses the plain
Triton producer with 1024 elements per block and four warps. It keeps
the existing packed weights, scaled GEMM and BF16 gradient surrogate.
Only static power-of-two activation scales qualify. BF16, NVFP4 and
other scales keep their current paths. Unset and restart to roll back.

Compare each flag alone and both together against the control at the
same offered rate. Check quantized values, complete output and order,
pending time before Prefill, batch mix and client P99. Hot-weight GEMM
timings alone cannot establish a capacity gain.

### SM120 Cascade merge into FP8 O input (2026-12-24 · 杨浩)

Start with the [mixed FP8 control](rq-sm120-7702f1c7.env) and set
`RQ_SM120_TAIL_SINGLE_CTA=1` and `RQ_SM120_FP8_O_PRODUCER=1` in both arms.
Set `RQ_SM120_MERGE_FP8_O=1` only in the experimental arm. Its default
is off. To revert, unset this last flag and restart the process to recapture
graphs. This is a Python/Triton change. Rebuild the wheel before delivery.

In the single-rank, ungated SM120 FlashInfer Cascade Decode path, a CTA
combines eight heads of one row using their own base-2 LSEs and the live
row mask. The output rounds through BF16 in registers and goes directly
to E4M3. This removes one intermediate BF16 store and load and avoids
writing the unused combined LSE. QK, PV, the scaled GEMM, Beam selection
and CSR constraints stay unchanged. Requires an FP8 O projection with a
power-of-two static scale, head dimension 128 and a multiple of eight heads.
The separate O producer still controls non-Cascade execution where applicable.

Check for `_merge_cast` between the prefix reduction and the O GEMM.
Revalidate bitwise agreement after changing the upstream fast-math flags.
The operator includes a BF16 straight-through backward like PackedLinear.
It treats packed weight copies and scales as constants. This does not add
training support to the underlying FlashInfer serving wrappers.

Run `python -m unittest discover -s rtp_llm/models_py/modules/hybrid/test -p rq_cascade_projection_test.py`
in the isolated SM120 environment with `RQ_CASCADE_SM120_JIT=1`.

### SM120 small-page Cascade experiment (2026-12-24 · 杨浩)

The engine already supports changing physical KV page size. Cascade used
to select only 64-token kernel pages. In an isolated SM120 process with
the [mixed control](rq-sm120-7702f1c7.env), set both
`RQ_SM120_SMALL_PAGE_CASCADE=1` and `SEQ_SIZE_PER_BLOCK=32` (or 16).
Keep the kernel page size aligned with the physical page size, XQA off,
and use a fresh KV cache and fresh CUDA graphs. For the measured arms
set `RQ_SM120_TAIL_SINGLE_CTA=1`, `RQ_SM120_FP8_O_PRODUCER=1` and
`RQ_SM120_MERGE_FP8_O=0`. The new switch defaults off. It never rewrites
the engine page size and never aliases private pages.

Only complete runs of identical physical page IDs qualify, with the
original 256-token minimum and a private final page. The gain depends on
the history remainder. Smaller pages increase page-table overhead.
Changing the prefix boundary changes attention reduction order, and
even complete 600-item responses may differ in both content and order.
Do not promote this path without a paired ranking and recall review.
For rollback restore the 64-token engine settings, unset the small-page
switch and restart. Compare 64, 32 and 16 on aligned and ragged requests.

### Bounded RQ Prefill graph capacity (2026-12-24 · 杨浩)

With `RQ_SM120_PREFILL_GRAPH=1`, optionally set
`RQ_SM120_PREFILL_GRAPH_CAPACITY` before startup. The default remains
2. The range is 1 to 10 since each exact ordered layout needs three
observations in the original 32-call window. Increasing the cap may
retain more graph memory and add startup work. It does not pad sequences,
broaden the capture window, or change attention page boundaries.
Keep the original KV page size to isolate this change. Check capture
and replay logs as well as memory headroom. Unique or rarely repeated
layouts may not benefit. Unset the variable and restart to revert.

## Opportunistic Prefill and Decode on SM120

Start the normal engine with `RQ_SM120_DUAL_STREAM=1` for the experimental
two-stream path. It defaults off. Restart with the variable unset to revert.
Use the single-device dense Qwen3 Python model, FIFO scheduler, CUDA Graph,
fused prefill/decode role and local KV with reuse disabled. Speculative
decoding and distributed execution are excluded. Verify
`RQ_DUAL requested=1 enabled=1` at startup. Test the specific model
and graph layouts before enabling this in a new workload.

On the last generation step of a single Beam request the scheduler may
admit a single already queued request if both requests qualify and fit
the token and batch limits. Two or more waiting requests keep the
original scheduler so that a backlog can drain in larger batches. It adds no batching timer. With no partner it
immediately runs the existing decode. Prefill uses the original stream.
The old request runs on a high-priority CUDA stream after input preparation.
Both use separate model inputs and sampler calls. CUDA events join the
streams before dispatching Decode and then Prefill. The join can delay
the old response. Keep graph, attention, and KV workspaces independent.
Projection precision is configured separately from scheduling.

Count `csr_timing[stage=prefill]` records with a positive `gen_batch` to
measure pairing. For a separate diagnostic run, set
`RQ_SM120_DUAL_TRACE=1` to record GPU event times in milliseconds relative
to the Prefill start. Event windows include gaps between kernels. This
option adds synchronization and should stay off in capacity tests.
Measure tail latency, admission delay, and output agreement at fixed
arrival rates. A higher pairing fraction alone does not imply higher
sustainable throughput.

### BF16 last-step sampling on the Decode stream

`RQ_SM120_DUAL_EARLY_FINISH=1` is an independent experiment inside
`RQ_SM120_DUAL_STREAM=1`. Both default to off. For an eligible final Decode
the executor keeps the sampler and dispatch on the stream that produced
its logits. Prefill retains its original CUDA Graph stream. Decode does
not wait for the new Prefill to finish before copying results to the host.
The main stream waits on the completion event before using the sampler
again or releasing shared resources. Requests for logits, loss, hidden
states, softmax probabilities or all probabilities keep the original join.
This changes scheduling only. It does not change precision or the CSR
normalization. The trace field `early=1` identifies the path in a separate
diagnostic run. Compare all ordered candidates against a frozen reference.
The default backlog policy can still change the Prefill batch shape.

### Opt-in single-request Prefill for Beam replay

With the same SM120 dual-stream prerequisites, set
`RQ_SM120_DUAL_SINGLE_PREFILL=1` to keep eligible non-streaming Beam
requests out of multi-request Prefill batches. This flag is independent
of early finish and defaults to off. With a backlog, only the FIFO head
may overlap the last Decode step. Without a partner there is no extra
wait. Forced batches do not opt in. Test this mode with the FIFO scheduler
test process launched once with the flag unset and once with it set to 1.

This fixes one source of shape variation. It cannot guarantee equality
across all workloads or kernels. Losing larger Prefill batches can slow
backlog recovery. Use bounded traffic, check ordered outputs against
the same single-request reference, and monitor queue growth and P99.
Unset both experimental flags and restart to restore the original pairing
and backlog policy.

### BF16 beam tail copies on SM120

These startup flags default to off. Enable only on the guarded dual-stream
RQ path with `RQ_SM120_FLASHINFER_DECODE_KV=1`. They leave model precision
and beam policy unchanged.

* `RQ_SM120_KV_TAIL_COPY=1` copies valid tokens within each K and V head
  of a partial HND page (64 tokens, 8 KV heads, dimension 128). The default
  cutoff is 32 tokens. Full pages, unequal lengths, unsupported layouts
  and multiple decode requests use the ordinary page copy.
* `RQ_SM120_KV_LONG_TAIL=1` extends the partial copy to 33–63 valid tokens.
* `RQ_SM120_KV_DELTA=1` allows the second decode to take an unselected
  sibling's private tail and copy only the new token when the first fork
  proves a common prefix. Page changes or an unverified fork retain normal
  copying. Neither extension is armed without the tail-copy flag.
* `RQ_SM120_KV_AUDIT=1` logs the page count and bytes per head for diagnostics.
  Disable this for latency measurements.

Rebuild dependents of StreamCacheResource together. Test both CPU plan tests
and compare ordered HTTP results across page boundaries under load. Unset
the flags and restart for original page allocation and copying.

### Live page indices in attention metadata

`RQ_SM120_KV_TRIM_H2D=1` is an independent, process-wide experiment for
FlashInfer packed attention parameters. It is off by default. When at
least 64 KiB of the page-index capacity is unused, two asynchronous
transfers on the original stream skip that unused region. Other metadata
and device view offsets are preserved. During CUDA stream capture, or
if the layout check fails, the full transfer remains active. The setting
is cached on first use. Unset it and restart to roll back. Exercise
test_page_index_transfer in separate processes with the setting off/on.

### BF16 Beam and CSR handoffs on SM120

These process switches are independent and default to off. Set before
startup. Unset and restart to roll back. The normal GPU Beam selection,
floating point scores and search widths stay unchanged.

* `RQ_SM120_CSR_HOST_STEP=1` uses the sampled CPU token column and the
  reordered integer CSR state to resolve one transition per Beam. Only the
  new states return to CUDA. This requires single-step CPU int32 rows,
  all in Beam tree mode with the same CSR index and valid bounds. Other
  layouts use the existing GPU update.
* `RQ_SM120_CSR_CHECK_STEP=1` runs eligible host proposals against the GPU
  path, checks exact state equality and logs the checked row count. This
  overrides host step and is for verification only. Check actual coverage
  in the log before interpreting a pass.
* `RQ_SM120_CSR_ASYNC_UPLOAD=1` stages CSR initialization and reordered
  states through PyTorch-owned pinned tensors on the current stream. Budget
  for pinned memory and check stream ordering when integrating another
  executor.
* `RQ_SM120_BEAM_ASYNC_IO=1` pins single-request Beam inputs in normal
  sampling. The homogeneous constrained CUDA path enqueues transfers on
  the producer stream and waits once for IDs, parents and scores before
  CPU consumption. Multi-request sampling retains its regular path.
* `RQ_SM120_CASCADE_FAST_LAYOUT=1` compares physical page slices for
  uniform rows within each Cascade group at every step. Last pages stay
  private. Irregular or divergent layouts use the general planner.
  Exercise test_py_flashinfer_mha_decode for equivalence.

Validate against a frozen BF16 ordered reference, with verification logging
disabled for performance windows. Keep separate load tests for different
batching policies. A shorter host upload interval alone does not establish
a reduction in end-to-end latency.

### BF16 Beam and cache preparation experiments

All switches below default to off. Set them before starting the process.
Unset them and restart to roll back. These experiments keep the model,
Beam sizes, logits, CUDA selection and page ownership unchanged.

* `RQ_SM120_KV_LAYER_BASES=1` builds the source and destination pointer
  table from one checked tensor base per layer. Requires the existing
  SM120 BF16 MHA tail-copy path and its layout checks. Invalid IDs, a
  stride mismatch, a scaled layout or an unexpected pool use the old
  resolver. No pointer survives the call. `RQ_SM120_KV_CHECK_BASES=1`
  exercises the candidate, checks every pointer against the original,
  then submits the original table.
* `RQ_SM120_BEAM_HOST_SUCCESS=1` keeps the constant Beam success mask
  on the host for the single homogeneous constrained async path.
  `RQ_SM120_BEAM_LAST_TOKEN=1` additionally allows reconstruction from
  CPU parents plus the selected last token for equal, full-width rows.
  Each option depends on `RQ_SM120_BEAM_ASYNC_IO=1`, independently of
  the other. `RQ_SM120_BEAM_VERIFY_TOKEN=1` forces reconstruction on
  eligible inputs and checks the entire matrix before compaction.
* `RQ_SM120_BEAM_OUTPUT_VIEWS=1` builds non-streaming Beam output rows
  as disjoint views of a fresh allocation. `RQ_SM120_BEAM_PACK_OUTPUT=1`
  changes RPC packing for equal nonempty contiguous CPU int32 rows,
  including other RPC callers matching those conditions. Uneven lengths
  retain the normal padding path. `RQ_SM120_BEAM_VERIFY_OUTPUT=1`
  compares the packed rows and emits the original padded result.

Turn off every CHECK and VERIFY switch for timing. Verify ordered outputs
against a fixed reference and compare at equal offered load. Only the KV
address path is a candidate for raising the current steady throughput.

### BF16 exact-width Decode on SM120

Author 杨浩 · 2026-12-25

For non-speculative RQ Decode, `RQ_SM120_FLASHINFER_DECODE_KV=1` now
requires an exact captured row count. A miss uses eager execution immediately.
Padded rows can otherwise append KV via stale host page IDs before the result
is sliced. Rebuild the C++ graph runner and ship the matching Python module.

For single-request Beam widths up to 100, overlay the following on the BF16
dual-stream setup. Keep the existing CSR, model and sampler settings.

```bash
export RQ_SM120_FLASHINFER_DECODE_KV=1 ENABLE_CUDA_GRAPH=1
export RQ_ENABLE_CASCADE_GRAPH=0 RQ_SM120_REFRESH_DECODE_PLAN=1
export RQ_SM120_DUAL_STREAM=1 RQ_SM120_DUAL_SINGLE_PREFILL=1
export RQ_SM120_DUAL_EARLY_FINISH=1
export DECODE_CAPTURE_CONFIG="$(seq -s, 1 100),200,300,400"
```

Use FlashInfer 0.6.6 with BF16 KV, 64-token blocks, standard non-Tensor-Core
decode, XQA off. The graph planner uses placeholder sequence lengths during
capture. Small batches may partition KV, so refresh the live partition plan
before replay. The refresh flag defaults to off. Keep it on when adding
small exact-width graphs. Cascade changes the floating point reduction
order independently of padding. Disable it for comparisons to eager BF16.

Check free memory before increasing graph count. Each extra captured width
retains a workspace and metadata. If constrained, use fewer exact widths
and measure the fallback cost. Compare the entire ordered SID list with
an eager reference across short and full widths, alternating order, and
uniform open-loop arrivals. Recheck both admission and HTTP latency on
the target checkpoint. For a conservative rollback set ENABLE_CUDA_GRAPH=0,
disable Cascade, and restart the process.

#### Size the workspace per captured Decode graph

Author 杨浩 · 2026-12-26

For the exact-width configuration above, set
`RQ_SM120_COMPACT_DECODE_WORKSPACE=1` before starting the process. It
defaults to off. Use the matching SM120 BF16 graph runner and enable the
live plan refresh. Keep Cascade off for the ordered-output comparison.
The switch changes only the Python attention module.

The standard float and index buffers occupy 128 MiB and 8 MiB per graph.
Before capture, use FlashInfer 0.6.6's graph plan offsets and padded row
capacity to size the split-KV partials and indices. Each graph keeps its
own fixed addresses. A non-split graph keeps a small non-null float buffer.
The original allocation returns to the normal pool only after synchronization
and replacement. Re-planning must yield the same layout before capture.
There is no buffer resize during replay.

This optimization requires the verified 10-field plan layout, 128-wide
heads, standard BF16 graph Decode and the existing plan-refresh guard.
Unrecognized versions or layouts keep the original buffers. Check
`RQ_COMPACT_DECODE` in the log for each captured width. The runner also
initializes the largest width once to determine output dtype. Measure
GPU memory both after capture and at load, then compare ordered SID lists
under uniform traffic. For rollback unset the compact switch and restart
with enough free memory for the original buffers, or retain fewer exact
widths with eager fallback. Keep the exact-row guard enabled.

### Single-switch BF16 server preset

Author 杨浩 · 2026-12-28

For a dedicated single-GPU SM120 Qwen3 RQ BF16 server with FlashInfer
0.6.6 and 64-token pages, set this in a fresh process before start_server:

```bash
export RQ_SM120_BF16_PRESET=1
```

The server argument setup expands the defaults before workers start.
This combines BF16 phase plans, direct QKV and Prefill graphs (capacity
10), exact-width Decode graphs with live plan refresh and compact
workspaces, zero-wait dual stream scheduling, KV tail and delta copies,
trimmed transfers, CSR host step and asynchronous upload, Beam async I/O
and batched response decoding. The activation scale is required by the
phase parser and unused for BF16. No weight conversion is requested.

Keep model and memory settings, 64-token pages, batch limits and request
Beam settings in the deployment. Use a clean environment for the preset.
Explicit options win, including an existing DECODE_CAPTURE_CONFIG or
ENABLE_CUDA_GRAPH=0. Remove stale settings to use all 103 widths.
For an ablation, set RQ_SM120_DUAL_STREAM=0 or
RQ_SM120_COMPACT_DECODE_WORKSPACE=0 independently. Disabling compaction
can require substantial extra GPU memory. Conflicting plans, Cascade,
XQA, TRT Prefill and disabling the exact-width KV or live refresh
guards are rejected. See server/server_args/rq_sm120_preset.py for
the complete defaults. Direct library users still set individual flags.

Verify the enabled preset, overrides and RQ_COMPACT_DECODE capture
messages in the startup logs. To roll back, restart with the original
environment and the preset unset. No defaults change without opt-in.
