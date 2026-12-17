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
