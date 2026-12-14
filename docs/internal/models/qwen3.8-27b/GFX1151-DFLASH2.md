# Qwen3.8-27B DFlash2 on gfx1151

This experiment trades memory and numerical agreement for faster concurrent generation. Three exact model checks fail with the accelerated path enabled. Keep it experimental.

I measured the [prototype](https://github.com/hxhbluestar/gufo/commit/2f4b8dd76101e01c321ec680e0495e67f9fbde3a) and [Gufo v0.42.0](https://github.com/gufo-org/gufo/commit/4c07096a292d2ae55860fab8996bac94c3f8f513) on December 13, 2026. The code commit pins the measured tree. Later commits format three files and add this report and diagnostic tools.

## Serving results

One Ryzen AI Max+ 395, Radeon 8060S iGPU, 128 GB unified memory, Ubuntu 24.04.5 x86-64, ROCm 7.2.0. Both builds used the release preset and the `qwen27-q4` files in the [model lock](../../../../src/models/qwen/models.lock.json). Both used DFlash2. The video engine was active during the tests. Mean VCN utilization by seeded run ranged from 36% to 42%. Runs were sequential and the host was shared.

EvalScope 1.15.1 sent 40 distinct, streamed requests per point after one probe and 40 warmups. Seed 7 gave the same ordered request hash at both concurrency levels and across all three runs. All requests succeeded with zero cache hits. The prototype columns show the median of two runs per concurrency. Upstream has one run per concurrency.

| Metric | Upstream C4 | Prototype C4 | Upstream C8 | Prototype C8 |
| --- | ---: | ---: | ---: | ---: |
| Wall output, tok/s | 46.31 | 91.31 | 51.60 | 117.31 |
| Prompt processing, tok/s | 382.15 | 524.78 | 380.63 | 527.25 |
| Mean time to first chunk, ms | 3437.06 | 2411.74 | 3820.11 | 2570.97 |
| Mean time per output token, ms | 90.29 | 46.62 | 153.44 | 71.14 |
| Mean client decode, tok/s | 12.91 | 30.65 | 8.00 | 22.65 |
| Mean server decode, tok/s | 14.71 | 37.60 | 9.52 | 30.30 |
| Mean end to end, s | 61.75 | 31.15 | 102.11 | 45.43 |
| Output tokens per speculative round | 3.80 | 5.20 | 3.08 | 5.03 |
| Accepted draft tokens, % | 74.90 | 57.80 | 84.71 | 69.31 |
| Generated tokens | 30,122 | 31,151 | 30,122 | 31,151 |
| Replies with visible content | 19/40 | 18/40 | 19/40 | 18/40 |

Each run consumed 40,973 prompt tokens. Only 7/40 requests per concurrency produced identical content, reasoning and token counts across builds. Changes in trajectories and early stops affect both batch occupancy and work per request. These measurements describe the whole serving configuration. They cannot isolate a kernel speedup or establish equivalent outputs.

In a separate set of five prototype runs per concurrency with no explicit seed, median wall output was 98.46 tok/s at C4 (84.48–108.61) and 125.03 at C8 (108.61–132.57). Only 75/200 and 76/200 responses, respectively, contained visible content. The other responses used their budgets on reasoning. There is no unseeded upstream control here.

### Recompute the table

Run `python3 tools/qwen27b/check_dflash2_experiment.py` from this branch. It uses only the standard library and these numeric extracts.

- [Runs](artifacts/gfx1151-dflash2/runs.csv) gives each measurement, ordered request SHA-256, mean power in W, GPU clock in MHz and VCN utilization in percent. Hash the original request strings in start order, each followed by a newline.
- [Requests](artifacts/gfx1151-dflash2/requests.csv) gives relative start and finish times. `body` and `reasoning` flag nonempty streams. `same_completion` compares the prototype to the seeded upstream run, including the reasoning stream and length. A blank means unpaired.
- [Numerical checks](artifacts/gfx1151-dflash2/logits.csv) gives per-position comparisons. The extracts omit benchmark prompts, completions and model files.

Wall output divides all generated tokens, including reasoning, by the interval from the first scored request starting to the last finishing. Prompt processing divides total input tokens by summed server prompt time. TTFT ends at the first streamed chunk. For each request, TPOT is (latency − TTFT) / (output tokens − 1). Client decode averages individual reciprocal TPOTs. Server decode averages individual output counts divided by server decode time.

## What changed

- Repack eligible quantized matrices into 16-channel panels once during model load. Projection kernels use FP16 operands and FP32 accumulation. Some eligible paths use Q8_1 activations. The original weights remain available. The 400 additional panels occupy 16,926,842,880 bytes (15.76 GiB). A panel allocation fallback changes the execution path.
- Spend row capacity on prefixes selected from each request's own lookup history or neural proposals. Use confidence, recent acceptance and the cost of another 16-row tile. Reserve anchors for peers. The total verification budget is 64 rows below five peers and 80 for five to eight. The neural draft cap remains seven. Each request retains its own KV state.
- Allow greedy verification to stay batched when the low-acceptance heuristic would split it. Keep sampled verification's chunk policy. For this configuration set the prompt scheduling unit to 1,536 tokens and bound each session's prompt workspace at 1,536 while retaining the 4,096-token context. The extension interfaces change as described in the [API record](../../../../include/gufo/ext/changes/0.3/text-prefill-quantum-and-greedy-verification.md).

## Reproduce the workload

Use the [build prerequisites](../../../install.md#build-from-source) with Ninja, Rust 1.100.1 and ROCm 7.2.0. Run the following from a clone of this fork with the experiment branch checked out. Use separate build trees for the two commits. The actual binaries reported `0.42.0` and `0.42.0+wmma3` with the same base revision.

```bash
base=4c07096a292d2ae55860fab8996bac94c3f8f513
prototype=2f4b8dd76101e01c321ec680e0495e67f9fbde3a
for revision in "$base" "$prototype"; do
  git worktree add --detach "../$revision" "$revision"
  version=0.42.0
  if [ "$revision" = "$prototype" ]; then version=0.42.0+wmma3; fi
  (
    cd "../$revision" || exit 1
    cmake --preset release -DGUFO_EXTENSIONS=qwen -DGUFO_BUILD_TOOLS=ON \
      -DCMAKE_HIP_ARCHITECTURES=gfx1151 -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
      -DGUFO_RELEASE_VERSION="$version" -DGUFO_REVISION="$base" &&
    cmake --build --preset release --target gufo --parallel 4
  ) || exit 1
done
```

Set `MODEL_DIR` to the directory with the three locked GGUF files, including `mmproj-BF16.gguf`. For a control run set `revision=$base`. Start a fresh server per C4/C8 pair. Run C4 first, then C8 on that same process.

```bash
revision=$prototype
unset GUFO_VERIFY_WMMA GUFO_VERIFY_WMMA_MIN GUFO_DRAFT_CAP
if [ "$revision" = "$prototype" ]; then
  export GUFO_VERIFY_WMMA=1 GUFO_VERIFY_WMMA_MIN=9 GUFO_DRAFT_CAP=7
fi
"../$revision/build/release/gufo" serve llm \
  --model "$MODEL_DIR/Qwen3.8-27B-UD-Q4_K_XL.gguf" \
  --speculative dflash2 --dflash-model "$MODEL_DIR/Qwen3.8-27B-DFlash2-Q4_K_M.gguf" \
  --sessions 8 --context 4096 --cache-ram-bytes off \
  --served-model-name Qwen3.8-27B -i 127.0.0.1 -p 8000
```

For the prototype, check the startup log for `event=qwen_verify_panels mode=fp16 bytes=16926842880 tensors=400`. In another shell with the same `MODEL_DIR`, use Python 3.12, EvalScope 1.15.1, Transformers 5.27.0 and Tokenizers 0.23.3. Make the [Qwen tokenizer](https://modelscope.cn/models/Qwen/Qwen3.8-27B/files) available locally under `Qwen/Qwen3.8-27B`. The setup hints to Linux once that it may reclaim clean target file pages after load.

```bash
curl -fsS http://127.0.0.1:8000/health
sha256sum -c <<'SUM'
0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3  Qwen/Qwen3.8-27B/tokenizer.json
SUM
python3 - "$MODEL_DIR/Qwen3.8-27B-UD-Q4_K_XL.gguf" <<'PY'
import os, sys
with open(sys.argv[1], "rb") as f:
    os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
PY
for c in 4 8; do
  evalscope perf --api openai --model Qwen3.8-27B \
    --url http://127.0.0.1:8000/v1/chat/completions \
    --dataset random --parallel "$c" --number 40 --warmup-num 40 \
    --min-prompt-length 1024 --max-prompt-length 1024 --prefix-length 0 \
    --min-tokens 1024 --max-tokens 1024 --tokenizer-path Qwen/Qwen3.8-27B --seed 7
done
```

Remove `--seed 7` for the separate unseeded series. The client sent temperature zero, streaming with usage, and no chat-template override. Thinking remained enabled. Despite the requested minimum, early stops occurred.

## Numerical checks

These checks compare two modes of the **same prototype binary**. The strict reference runs with `GUFO_VERIFY_WMMA=0` in groups of up to eight positions. The matched reference uses the accelerated prefill path and the same small groups. Each row covers the entire 248,320-token vocabulary.

| Comparison | Equal top token | Byte-identical logits |
| --- | ---: | ---: |
| Strict batched vs strict reference | 626/626 | 626/626 |
| Accelerated vs strict reference | 624/626 | 4/626 |
| Accelerated vs matched reference | 626/626 | 8/626 |
| Accelerated 8 lanes vs two groups of 4 | 256/256 | 256/256 |

The two flips are one history at position 1029, with widths 48 and 32, token 16236 to 50056. They are correlated observations. The first three checks include 8 prompt, 546 verification and 72 rollback rows each. The last check uses 65, 79 and 80 total rows and also matched all 224 draft feature rows byte for byte.

With acceleration on, `qwen27b_target_test`, `qwen_dflash_gpu_test` and `qwen27b_wide_verification_test` failed their exact checks. The strict test selection passed 7/7. With thinking disabled, both modes scored 21/24 on a small short-answer set at C4 and C8. A separate SDK sampling check failed after a batch with a 4 GiB cache, then passed on an empty cache and with 8 GiB. The benchmark had the RAM cache disabled.

### Single-history reproduction

On December 14, 2026 I reproduced both flips with **one executor**, a fresh build of the measured revision and one public input. It is the release's `dflash_policy.hpp` with newlines replaced by spaces, the same history as lane 5 in the original check. This removes cross-request interactions from the example.

The probe prefills 1,019 tokens, saves a snapshot, then restores that snapshot for widths 48 and 32. The 83 rows comprise one prompt, 80 verification and two rollback positions. [Per-row results](artifacts/gfx1151-dflash2/single-history.csv) include the two top-token IDs. The table uses the strict small-group reference unless indicated.

| Test | Equal top token | Byte-identical logits | Top at position 1029, both widths |
| --- | ---: | ---: | ---: |
| Strict batched | 83/83 | 83/83 | 16236 |
| Accelerated, minimum 9 rows | 81/83 | 0/83 | 50056 |
| Accelerated vs matched prefill reference | 83/83 | 1/83 | 50056 |
| Restore only the 1,024-token FP16 prefill threshold | 83/83 | 1/83 | 16236 |
| Disable only the final projection padding | 81/83 | 0/83 | 50056 |
| Raise the WMMA minimum to 64 rows | 81/83 | 0/83 | 50056 |

At 1,019 tokens the prototype's 768-token threshold selects the large low-bit FP16 prefill path. The original threshold excludes it. Restoring the threshold removes these two top-token changes, while raising the verification minimum above both widths leaves them in place. This narrows the search to prefill for this input. Other logits still differ. This experiment gives no throughput result for the altered thresholds.

Stop the serving process before running the probe. From this branch, use the two build worktrees above. The probe links against the prototype's release objects.

```bash
build="../$prototype/build/release"
python3 tools/qwen27b/build_dflash2_logits.py "$build"
tmp=$(mktemp -d)
(git show "$base:src/models/qwen/dflash_policy.hpp" | tr '\n' ' '; printf '\n') > "$tmp/history"
model="$MODEL_DIR/Qwen3.8-27B-UD-Q4_K_XL.gguf"
export GUFO_VERIFY_WMMA_MIN=9 GUFO_DRAFT_CAP=7
probe="$build/dflash2_logits"
GUFO_VERIFY_WMMA=0 "$probe" "$model" "$tmp/ref" ref "$tmp/history" --single
GUFO_VERIFY_WMMA=0 "$probe" "$model" "$tmp/ref" compare "$tmp/history" --single > "$tmp/strict.csv"
GUFO_VERIFY_WMMA=1 "$probe" "$model" "$tmp/ref" compare "$tmp/history" --single > "$tmp/fast.csv"
GUFO_VERIFY_WMMA=1 "$probe" "$model" "$tmp/matched" ref "$tmp/history" --single
GUFO_VERIFY_WMMA=1 "$probe" "$model" "$tmp/matched" compare "$tmp/history" --single > "$tmp/matched.csv"
GUFO_VERIFY_WMMA=1 GUFO_VERIFY_WMMA_MIN=64 "$probe" "$model" "$tmp/ref" compare "$tmp/history" --single > "$tmp/min64.csv"
awk -F, 'NR==1 || ($4==1029 && $7!=$8)' "$tmp/fast.csv"
```

For the two source controls, change one expression at a time in a clean copy of [prefill_chunk.cpp](../../../../src/models/qwen/hip/prefill_chunk.cpp). Rebuild the Qwen library with the same release settings, relink the probe and rerun the `fast.csv` command against the original strict reference. I recompiled this translation unit separately for each control and linked its object ahead of the archives.

- For `threshold1024`, replace `VerifyWmma27Active(64) ? 768 : 1024` with `1024` in `UseQwen27bFp16Prefill`.
- For `no-padding`, keep the 768-token threshold and replace `aligned - batch_size <= 32` with `aligned == batch_size` in the padding condition.

Omit `--single` and supply eight input lines to run the original mixed-width protocol on your own inputs. Only the single-history input is reproduced above.
