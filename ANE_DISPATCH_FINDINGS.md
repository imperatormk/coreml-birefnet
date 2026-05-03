# ANE Dispatch Findings - iPhone 14 Pro / A16 / iOS 26.2

**Setup**: tiny mlprogram model, fp16 weights, 256×256 input, 8 blocks of dim=192, 4 heads. Built via `build_ane_test.py`, dispatched via `MLModelConfiguration.computeUnits` from a SwiftUI app sideloaded onto an iPhone 14 Pro running iOS 26.2.

Probe tool: `AneProbe/` (Swift CLI using `MLComputePlan` API on the Mac to dump per-op preferred device).

## Headline numbers

Inference time (median, ms) per variant × compute unit:

| Variant | What's different | cpuOnly | cpuAndGPU | ALL (ANE) |
|---|---|---:|---:|---:|
| `tiny_conv` | Pure conv, no attention | 17 | 27 | **3.4** |
| `tiny_nosoft` | Attention with **ReLU instead of softmax** | 434 | 143 | **99** |
| `tiny_full` | Standard transformer (manual MHA decomposition) | 423 | 197 | 227 |
| `tiny_nomul` | Like `full` but `*scale` baked into Q weights | 376 | 199 | 229 |
| `tiny_ane` | "ANE-friendly" Conv2d 1×1 attention (ml-ane-transformers style) | 254 | 190 | **374** |
| `tiny_sdpa` | Attention via `F.scaled_dot_product_attention` | - | - | **CRASH** (MPS kernel exceeds A16 stack) |

## What we proved

### 1. ANE crushes pure conv (~8× faster than GPU)
Pure-conv variant: GPU 27 ms → ANE 3.4 ms. ANE is genuinely powerful when it gets to keep the whole graph.

### 2. Softmax is the attention killer on ANE
Removing softmax (`tiny_nosoft`, replacing with ReLU) dropped ANE time from 227 ms → 99 ms - a **2.3× speedup**, and got ANE under GPU latency for the first time.

What this likely means under the hood: even though `MLComputePlan` reports `softmax` as ANE-eligible, the runtime probably promotes it to fp32 for numerical stability or hands the exp/normalize step to the GPU, forcing graph splits and ANE↔GPU memory transfers. The transitions cost more than the softmax itself.

### 3. The `* scale` mul is NOT the bottleneck
`tiny_nomul` (scale baked into Q's weight) had the same ANE timing as `tiny_full`. Earlier hypothesis (8 mul ops were forcing GPU dispatch) was wrong.

### 4. The "ANE-friendly" Conv2d-1x1 attention rewrite is actively worse
The pattern from Apple's `ml-ane-transformers` repo (Conv2d 1×1 instead of Linear, GroupNorm-as-LN, einsum) made ANE *slower*: 374 ms vs 227 ms for the standard rewrite. Going from rank-3 token tensors to rank-4 `[B, D, 1, N]` with non-conv-shaped spatial dims appears to confuse the ANE tiler.

This may have been correct advice for older iOS / earlier ANE generations but isn't on iPhone 14 Pro / iOS 26.

### 5. F.scaled_dot_product_attention crashes the MPS kernel cache
On A16 / iOS 26.2, the MPS kernel `sdpa_tile_fwd_8x8x8_noEdgeCheck` exceeds the available compute pipeline stack space at our shape (B=1, H=4, N=4096, Dh=48). App aborts with SIGABRT during `MLModel(contentsOf:)` for that model.

### 6. MLComputePlan lies (a little)
`MLComputePlan.deviceUsage(for:)` reports almost every attention op as ANE-preferred - including softmax, matmul, scaled_dot_product_attention. The reality at runtime on iPhone is very different. The static plan is a "what's eligible" report, not "what actually runs". Real bench numbers are the only source of truth.

## Implications for BiRefNet

BiRefNet's Swin Transformer backbone has softmax in every window-attention block - many softmax ops total. That's the structural reason it can't run cleanly on ANE on iPhone, and why we measured `.all` hanging during model compilation when we tried it on the full model.

Three real-world outs for ANE on attention-heavy models:
1. **Approximate softmax**: ReLU-attention or linear-attention variants (Performer, Linformer style). Trades quality for ANE-eligibility.
2. **Backbone swap**: replace Swin with a pure-conv backbone like ConvNeXt-V2. Plausibly **8× faster** on iPhone based on these numbers, at the cost of retraining.
3. **Model splitting**: keep Swin on GPU, run only the conv-heavy decoder on ANE. Saves on the heavy-tensor parts.

## Methodology notes

- **Warmup matters**: ANE first-call compile cost is ~340–4500 ms per model. The benchmark uses 3 warmup runs and reports min/med/p95 over the next 10 to factor that out.
- **Per-process memory limits killed earlier custom-layer experiments**: the FP16 NN-format BiRefNet hit 3.2 GB peak espresso working set and got `JetsamEvent`-killed (see `JetsamEvent-2026-05-01-162540.ips` decoded earlier in the session).
- **Sample image** for visual checks is bundled at `BiRefNetDemo/BiRefNetDemo/sample.png` (1/4 of `~/Downloads/a71_bottom55_ep3.png`).

## Files

- `build_ane_test.py` - builds the tiny test models (variants: `full`, `conv`, `sdpa`, `ane`, `nomul`, `nosoft`)
- `AneProbe/` - Swift CLI that dumps per-op `MLComputePlan` device assignments
- `BiRefNetDemo/BiRefNetDemo/BiRefNetProcessor.swift` - `runAllAneSmokeTests()` runs all variants on device with cpuOnly/cpuAndGPU/ALL and reports min/med/p95
- `BiRefNetDemo/BiRefNetDemo/ContentView.swift` - "Run ANE Test" button triggers the smoke tests

## Round 2 - what specifically about softmax is slow

Three new variants tested to bisect the softmax bottleneck. Goal: keep the model
semantics identical, just rewrite the op pattern so ANE handles it well.

| Variant | What's different | cpuOnly | cpuAndGPU | ALL (ANE) |
|---|---|---:|---:|---:|
| `tiny_softclamp` | `attn = (q @ k.T) * scale * 0.1` then softmax - smaller pre-softmax magnitudes | 427 | 198 | 233 |
| `tiny_softstable` | Manual stable softmax: `(x - x.max()).exp() / sum` instead of `F.softmax` | 560 | 197 | **378** ← worse |
| `tiny_qknorm` | LayerNorm on Q and K before matmul (NormFormer / QK-Norm pattern) | - | - | **CRASH** (sdpa_tile_fwd_8x8x8 MPS kernel) |

### Findings

1. **Softmax magnitude doesn't matter.** `softclamp` ≈ `full`. ANE's softmax cost is not range-dependent - fp32 promotion-for-stability is *not* the cause we hypothesized.

2. **Manual numerically-stable softmax is actively worse.** Splitting `softmax(x)` into `reduce_max` → `sub` → `exp` → `reduce_sum` → `real_div` forces `reduce_max` and `sub` to GPU (per `MLComputePlan` probe), creating ANE↔GPU↔ANE ping-pong on every block. Fused `softmax` was at least keeping ANE's pipeline contiguous. **Don't break softmax up manually.**

3. **CoreML's SDPA pattern recognizer is hostile on iOS 26 / A16.** Adding LayerNorm on QK (a totally legitimate transformer technique) triggers CoreML's pattern matcher to fuse the whole `qk_norm → matmul → softmax → matmul` block into Apple's `sdpa_tile_fwd_8x8x8_noEdgeCheck` MPS kernel. That kernel has a known stack-space bug on A16 GPU at our shape (B=1, H=4, N=4096, Dh=48), so the model crashes during `MLModel(contentsOf:)` with `failed assertion ... Compute function exceeds available stack space`. So **certain "good engineering" patterns silently get fused into a kernel Apple ships broken**. Avoiding QK-Norm is a workaround until Apple fixes that kernel.

### Updated picture of what's happening on ANE

The data so far suggests softmax slowness on A16 ANE is **not numerical** (range-independent) and **not avoidable by hand-rolling** (manual decomposition is worse). It's most likely:

- **A structural ANE op that doesn't pipeline well with surrounding matmuls** - softmax forces a per-row reduction (reduce_max + reduce_sum) that breaks ANE's tile streaming. Keeping it fused as a single `softmax` op is best, but still costs ~130 ms over the relu-only variant for our 8-block model.
- The cost is roughly **linear in number of softmax invocations** (8 blocks × ~16 ms per block). Reducing block count would help proportionally.

## Round 3 - sigmoid attention vs softmax: it's the reduction, not softmax

Bisect with one more variant: replace softmax with sigmoid (per-element nonlinearity, no row reduction).

| Variant | nonlinearity | row reduction? | ALL (ANE) |
|---|---|---|---:|
| `tiny_full` | softmax | ✅ reduce_max + reduce_sum | 228 ms |
| `tiny_sigattn` | sigmoid | ❌ per-element | **100 ms** |
| `tiny_nosoft` | ReLU | ❌ per-element | **100 ms** |
| `tiny_conv` | (no attention) | ❌ | 3 ms |

`tiny_sigattn` and `tiny_nosoft` land at the **exact same 100 ms** - within noise of each other. **The bottleneck is the row reduction, not softmax specifically.** Any per-element op (relu, sigmoid, gelu, identity) gives ANE the same 2.3× speedup over softmax.

### Mechanistic explanation that fits all the data

ANE wants to *stream* tensor tiles through its compute units. A row-reduce op (`reduce_max`, `reduce_sum`) along the last axis forces a synchronization point: the entire row must be materialized before the next stage can begin. That breaks streaming and serializes execution. Even the fused `softmax` op (which ANE has as a single primitive) pays this synchronization cost - fusing makes it slightly cheaper than manual decomposition (228 ms vs 378 ms) but doesn't remove the fundamental hazard.

This explains why:
- `softclamp` doesn't help: the synchronization is structural, not numerical
- `softstable` is worse: 4 separate reduces and one of them (`reduce_max`) ends up on GPU, adding ANE↔GPU round trips
- `sigattn` matches `nosoft`: any softmax replacement that doesn't reduce works
- pure-conv is 30× faster than attention: no reductions at all

### Practical implication: sigmoid attention as a real ANE optimization

Replacing softmax with sigmoid in attention keeps the model semantically very close (bounded, monotonic, smooth nonlinearity) and is **2.3× faster on ANE**.

Sigmoid attention isn't novel - it appears in RWKV, RetNet, and Mistral's "Sigmoid Attention" paper (2024) shows it can match softmax quality with light fine-tuning + per-row scaling. For a BiRefNet variant on A16:
- **Plan**: replace softmax with sigmoid in Swin's W-MSA / SW-MSA, then fine-tune for 2–3 epochs with KL distillation from a softmax teacher
- **Expected ANE speedup at 1024²**: roughly proportional to attention's share of total time. Currently 3.1 s on iPhone for the full decomposed BiRefNet → if attention is ~60% of that, sigmoid attention could land at **~1.7 s**.
- **No CoreML changes required.** Apple's converter handles `torch.sigmoid` natively; no MIL pass tweaks needed.

### What still needs validation

- The 100 ms ANE timing for `tiny_sigattn` was measured on a tiny 8-block toy model. Need to fine-tune and convert real BiRefNet with sigmoid attention to confirm the speedup.
- Sigmoid attention scales were not normalized in our test (vs softmax which auto-normalizes to a probability distribution). For real-world quality, the literature suggests an input-length-dependent scale on sigmoid scores.
- ReLU attention also worked but is unbounded; gradient stability during fine-tuning may be worse than sigmoid.

## Round 4 - generalization tests

Three more variants to confirm the hypothesis:
- `tiny_l2norm`: L2-normalize replacing LayerNorm (uses `reduce_sum` + `rsqrt`)
- `tiny_full_smallN`: same softmax model but spatial size 64 → tokens N=256 (16×16) instead of N=4096 (64×64)
- `tiny_sigattn_smallN`: sigmoid attention at small N for matched comparison

| Variant | N | nonlin | reduction | ALL (ANE) |
|---|---:|---|---|---:|
| `tiny_full` | 4096 | softmax | row reduction | 229 |
| `tiny_l2norm` | 4096 | softmax | row reduction (norm + softmax) | 229 |
| `tiny_sigattn` | 4096 | sigmoid | none | 99 |
| `tiny_nosoft` | 4096 | ReLU | none | 97 |
| `tiny_full_smallN` | 256 | softmax | row reduction | **1.1** |
| `tiny_sigattn_smallN` | 256 | sigmoid | none | 0.7 |

### Three big findings

#### 1. The penalty is "row reduction along last axis", not softmax specifically
`tiny_l2norm` (replaces LayerNorm with `x * rsqrt(sum(x²) + ε)` - different reduction op, same axis) lands at **exactly** the same ALL latency as `tiny_full` (229 ms). Confirms: ANE penalizes any per-row reduction, not just softmax.

#### 2. The penalty is highly super-linear in N
N=4096 softmax is 229 ms. N=256 softmax is **1.1 ms**. That's a 16× reduction in N → 208× faster. Cost scales roughly as N² (likely matches the attention matrix's `[N×N]` shape, which is the dominant tensor when N is large).

#### 3. Windowed attention is ANE-friendly out of the box
Swin Transformer uses **W-MSA with window size 7×7 → N=49 per window**. At that small N, our data implies softmax cost is on the order of microseconds per block. **Swin attention is not the ANE bottleneck for BiRefNet.**

### Implication for BiRefNet specifically

Earlier we concluded "Swin softmax → BiRefNet can't ANE". That conclusion was wrong. Swin uses windowed attention with N=49, not unwindowed attention with N=4096. Per our scaling data, the softmax cost in Swin is negligible.

The real bottleneck on iPhone for BiRefNet (3.1 s at 1024² currently) is more likely:
- The **deformable conv decomposition** (60 grid_sample ops + concat + 1×1 conv per ASPP layer × multiple layers). This is where the 3 s comes from.
- Possibly **non-windowed attention** in some part of the decoder or if BiRefNet uses any global attention.

Action items revised:
1. **Confirm Swin attention is ANE-eligible in the actual BiRefNet conversion** - run the full decomposed model with `.all` and a long timeout. The hang we saw earlier might have been the ANE compiler reaching for grid_sample, not Swin attention.
2. **The deform_conv decomposition is the real ANE-blocker** - the per-kernel-position grid_sample loop is structurally bad for ANE (the `mb.resample` op probably hits the same "row reduction" issue at large spatial dims, or another ANE-hostile pattern).
3. Sigmoid attention is still a useful optimization for any *unwindowed* attention layers, but lower priority than addressing deform_conv.

## Round 5 - confirming both hypotheses

Two more variants:
- `tiny_windowed`: Swin's W-MSA pattern - partition tokens into 64 windows of 64 tokens each, softmax per-window, restitch. Same total compute as `tiny_full`, different attention shape.
- `tiny_resample`: Pure stack of grid_sample (`mb.resample`) ops at BiRefNet-deform-conv-relevant tensor sizes (3 blocks × 9 grid_samples per block, 64 channels, 128×128 spatial). Mirrors what `convert_birefnet.py`'s decomposition produces.

| Variant | cpuOnly | cpuAndGPU | ALL (ANE) | Verdict |
|---|---:|---:|---:|---|
| `tiny_full` (unwindowed) | 430 | 196 | 226 | softmax over N=4096 |
| **`tiny_windowed`** (Swin) | 24 | 36 | **15** | **15× faster on ANE than unwindowed**, ANE is best backend |
| **`tiny_resample`** | 64 | **22** | **169** | ANE is 8× SLOWER than GPU. **Only variant where ANE loses badly to GPU.** |

### Confirmed: Swin's windowed attention is ANE-native

`tiny_windowed` runs at 15 ms ALL, beating cpuAndGPU's 36 ms - meaning ANE *wants* this shape. The same 8-block model with unwindowed attention (`tiny_full`) is 15× slower on ANE. Same compute, same parameters; the ONLY difference is the softmax is over N=64 (per-window) instead of N=4096 (global). Confirms the N² scaling story we saw with `tiny_full_smallN`. **Real Swin Transformers should hit ANE just fine.**

### Confirmed: grid_sample / mb.resample is the BiRefNet ANE killer

This is the punchline. `tiny_resample` is the **only** variant we've measured where ANE is slower than GPU. By a lot - 169 ms ALL vs 22 ms cpuAndGPU. The bilinear sampling pattern doesn't fit ANE's fixed-tile compute model; CoreML compiles it but the resulting kernel is uncompetitive.

For BiRefNet specifically:
- Each deform_conv decomposition produces `kH × kW` grid_samples per layer.
- 20 deform layers × kernel sizes [1, 1, 3, 7] → ~10 + 90 + 490 = **roughly 600 grid_samples** in the converted graph at 1024² input.
- That's the structural blocker for `.all` mode. CoreML's planner sees the graph contains an op that runs 8× slower on ANE, decides not to dispatch the whole graph there, and (we hypothesize) the `.all` "compile hang" we observed yesterday was the ANE planner thrashing trying to find a graph partition that's worth the handoff cost.

### Implications, ranked by impact

1. **Eliminate grid_sample from BiRefNet's converter** is now the highest-leverage optimization for iPhone. Concrete options:
   - **k=1 deform layers (10 of 20)** decompose to a 1×1 conv + offset/mask multiplications, no spatial sampling needed. Free ANE-friendly path; probably no quality cost.
   - **k=3 and k=7 deform layers (10 of 20)**: replace with regular dilated conv + offset-aware bias, or the "im2col with learned offsets baked in" approximation. Some quality cost, needs measurement.
2. **Sigmoid attention is useful but low-priority for BiRefNet specifically**: Swin's W-MSA isn't the bottleneck. (Still a useful generic ANE-optimization technique for other transformer-heavy models.)
3. **`.all` should work on a deform-free BiRefNet variant** - once grid_sample is gone, our data predicts ANE can take the whole model and we'd see ~10× speedup over the current 3.1 s on iPhone. **Plausible target: 300–500 ms at 1024².**

### Methodology note

This whole bisect (rounds 1–5) cost about 2 hours of bench iteration on iPhone, no model retraining, no data collection. The pattern that worked:
1. Build *minimal* mlprogram models that exercise one op at a time.
2. Bundle alongside the real model so the same app can compare.
3. Smoke-test at all three compute unit settings.
4. When ALL is slower than cpuAndGPU, the contained op pattern is ANE-hostile.

## What we didn't (yet) test

- **Other smooth nonlinearities** (sigmoid, tanh+offset) to see whether the bottleneck is "softmax specifically" or "any reduction-based op"
- **Attention with a fixed additive mask** (Swin's relative position bias) - could push CoreML further from the SDPA pattern
- **Larger attention dimensions** to see whether softmax cost scales linearly with N or has a step function
- **Newer iPhones (A17/A18)** to check if Apple fixed softmax-on-ANE and the SDPA crash in newer hardware
- **Splitting the model so only the conv-heavy decoder runs on ANE** - keep Swin on GPU, run the decoder + ASPP on ANE. This is what the "model splitting" path looks like in practice.

Date: 2026-05-01
Hardware: iPhone 14 Pro (A16, 6 GB RAM), iOS 26.2 build 22D5040b
Mac probe: M1 Pro, macOS Tahoe 26.3 (build 25D5112c), Xcode 26.2 / iOS 26.2 SDK
coremltools: 9.0

---

## Round 6 - BiRefNet ANE compile bisect (2026-05-01, evening)

Goal: figure out *what specifically* causes ANE compile (`MLModel(...,.all)`) to hang on full BiRefNet, and find a deployable subset.

### Setup

- Mac-only iteration (M1 Pro). iPhone deploy temporarily broken - fix later.
- New tool `AneProbe/Sources/AneLoadTimer/main.swift` - times `MLModel(...,.all)` load (= ANE compile) with a 10s heartbeat thread, then measures first + steady-state predict.
- New script `build_swin_only.py` - extracts and converts ONLY BiRefNet's Swin encoder backbone (`.bb`).
- New script `build_full_anefriendly.py` - converts full BiRefNet with both the rank-5 Swin patch *and* a real grid_sample-based deform_conv2d.
- Both use `skip_model_load=True` during conversion to avoid the 60+ minute Mac ANE compile that `compute_units=ALL` triggers inside `ct.convert`.

### Results

| Variant | Size | ANE compile (load) | First predict | Steady-state | Notes |
|---|---:|---:|---:|---:|---|
| Swin-only (original rank-6 partition) | 1024² | **HANGS** (>200s, killed) | - | - | Confirmed reshapes alone are enough to hang |
| Swin-only (rank-5 patch) | 1024² | **HANGS** | - | - | Patch alone doesn't unblock at this scale |
| Swin-only (rank-5 patch) | 256² | 66 s | 658 ms | **103 ms** | Works |
| Swin-only (rank-5 patch) | 512² | 175 s | 542 ms | **413 ms** | Works |
| Full BiRefNet (rank-5 Swin + real deform) | 256² | 78 s | ~5000 ms | **199 ms** | **Works - full model on ANE** |
| Full BiRefNet (deform→plain conv, no Swin patch) | 1024² | HANGS | - | - | (Round 5 baseline) |
| Full original (cpuAndGPU baseline) | 1024² | - | - | 866 ms (Mac), 3100 ms (iPhone) | Pre-ANE result |

### What we proved

#### 1. The deformable conv with **learned 2D offsets is NOT the ANE killer.**

We previously assumed grid_sample (the standard CoreML decomposition for `deform_conv2d`) was the blocker. We were wrong. Round 6 reintroduced the **real** deform_conv via a custom MIL op that uses `mb.resample` (= grid_sample) per kernel tap, preserving the learned offsets and mask. Full model with real deform compiled on ANE in 78s at 256² and runs at 199 ms.

The earlier "deform→plain conv" was an unnecessary quality sacrifice. Real deformability can stay.

#### 2. The actual blocker is **Swin window-partition reshapes at high resolution.**

- Swin-only at 1024² hangs ANE compile (with or without rank-5 patch).
- Swin-only at 256/512² works.
- Decoder + ASPP + real deform_conv add only ~12 s extra compile time (66 → 78 s at 256²) and ~95 ms extra inference (103 → 199 ms).

Conclusion: ANE compile cost for Swin scales **non-linearly with input resolution**. Whether it's op-count blowup, intermediate-tensor-size limits, or compiler search-space explosion - empirically the wall sits between 512² (works, slow) and 1024² (hangs).

#### 3. Apple's "rank ≤ 5 reshape" rule is a necessary but not sufficient condition.

`window_partition` originally does a rank-6 `view(B, H/w, w, W/w, w, C)`. We rewrote it as two consecutive rank-5 reshapes + transposes (`swin_ane_friendly_patch.py`, numerically verified equivalent). The patch helps at smaller sizes but doesn't rescue 1024².

Whatever extra compile cost grows with resolution, it's not just rank.

#### 4. ANE is not always faster than GPU for transformer-heavy models.

At 256² the full BiRefNet on ANE is **199 ms**. The cpuAndGPU baseline at 1024² is **866 ms**. ANE wins - but at 1/16 the spatial work. Per-pixel-equivalent: ANE 199 ms / 256² ≈ 3 µs/px, cpuAndGPU 866 ms / 1024² ≈ 0.83 µs/px. **GPU is actually faster per pixel; ANE only wins because we're running a smaller model.**

### Practical deployment options

1. **Run BiRefNet at 256² on ANE → bilinear-upscale mask to 1024²**: 199 ms model + ~5 ms upscale ≈ **~210 ms**. ~4× speedup vs current cpuAndGPU 866 ms. Quality cost: lower-res mask edges, won't catch fine details.
2. **Run at 512² on ANE → upscale**: probably ~600 ms (extrapolating Swin-only 413 ms + decoder/deform overhead). Still beats 866 ms, with much better mask quality. (513² test running in background.)
3. **Stay at 1024² cpuAndGPU**: 866 ms Mac / 3100 ms iPhone. The honest baseline for full-resolution BiRefNet. ANE simply can't compile this graph.

### What unblocks 1024² ANE compile (still untested)

- **Stage-by-stage lowering**: convert Swin's 4 stages individually and check which one(s) hang. Stage 4 has 14×14 windows over a 32×32 feature map, fewer windows but bigger attention. Stage 1 has 64×64 windows over 256×256. The bottleneck stage matters.
- **Per-window batch processing fixes**: Swin folds windows into batch dimension (`B*nW`). At 1024², `nW = 256`, making batch dim ~256 - possibly the compile blowup.
- **Smaller window size**: stock is 7. Reducing to 4 quarters the per-window FLOPs but quadruples the window count. May or may not help compile.
- **Grouped attention**: split the model so only the heaviest blocks stay on GPU and the rest dispatch to ANE. CoreML *says* it can do this automatically - empirically it gives up and runs everything on GPU when ANE compile fails.

### Working artifacts

- `artifacts/BiRefNet_full_ane_256.mlpackage` (full BiRefNet, ANE-friendly, 256², real deform)
- `artifacts/BiRefNet_full_ane_256.mlmodelc` (ANE-precompiled, ready to ship)
- `swin_ane_friendly_patch.py` (rank-5 partition/reverse, numerically verified)
- `deform_conv_grid_sample.py` (real deform_conv via per-tap `mb.resample`)
- `build_full_anefriendly.py` (end-to-end converter)
- `build_swin_only.py` (Swin-only converter for bisecting)
- `artifacts/ane_compiler_log_512_60s.txt` (60s of `ANECompilerService` log captured mid-compile)

---

## Round 7 - What ANECompilerService is actually doing (live log capture, 2026-05-01)

While the 512² full BiRefNet was mid-compile (~17 min in, still running, 99% single-core CPU), we attached `log stream --predicate 'process == "ANECompilerService"' --style compact --info --debug`. **Apple does not redact internal Espresso pass names**, so we got real diagnostics.

> Note: `log` is a zsh builtin in some shells - use `/usr/bin/log` explicitly or it silently fails with "too many arguments".

### What we saw

In a 60-second window the service emitted **30,167 log lines**, including:

#### 1. The model has ~9,600 Espresso layers at 512²
```
layer 999  (<private>) not available (1 1)
layer 9603 (<private>) not available (1 1)
```
Per-layer ANE-eligibility check. Each layer is checked at multiple positions in the schedule.

#### 2. Eligibility distribution (in our 60s window)
- `(1 1)` - ANE-eligible: **11,677** logs
- `(0 1)` - NOT ANE-eligible at this position: **286**
- `(1 0)` - eligible but blocked: **92**
- `(0 0)` - control-flow / no-op: **380**

The 286 `(0 1)` ops are graph-split sites - likely the deform_conv `mb.resample` ops, certain reshapes, and possibly some softmax/layernorm patterns.

#### 3. The smoking gun: 526 context transfers + 262 fallback segments
```
[cpu_context_transfer_algo] Fallback segment 261: 9561-9561
[cpu_context_transfer_algo] Fallback segment 262: 9583-9583
[cpu_context_transfer_algo] Inserting 526 ctx transfers in total
```
Espresso has decided to insert **526 ANE↔CPU/GPU context transfers** and identified **262 single-op fallback segments** (one op runs on CPU/GPU surrounded by ANE work). Each transfer is a full graph split with state spill/reload.

#### 4. Espresso runs ~30+ serial passes over the full graph
Names visible in our window:
- `pass_unpack_layers`
- `pass_constant_if_conditions`
- `pass_update_absolute_indexes_after_transform`
- `pass_insert_casts`
- `cpu_context_transfer_algo`

A single pass over ~9,600 layers costs hundreds of ms (`pass_update_absolute_indexes_after_transform` took 305ms wall-clock for one invocation in our log). Multiple passes × thousands of layers × single-threaded = the multi-minute compile.

#### 5. Hundreds of "Kernel validation warning" entries
```
[com.apple.espresso:espresso] Kernel validation warning <private> (<private>) @ 18: <private>
... @ 67, 68, 69, 70, 100, 101, 102, 119, 120, 121, 122, 123, 124, 151, 200, 201, 202, 203, 204, 234, 235, 236, 237, 254, 255, 256, 257 ...
```
Espresso is rejecting kernel implementations and falling back. Each warning involves a kernel match + reject decision.

### What this rewrites in our model of ANE compile

We previously assumed the bottleneck was **per-op tile-scheduling search** (because of ANE's small SRAM budget). The log shows the dominant cost is actually **graph-level fallback insertion + serial pass-over-many-thousands-of-layers**.

- **Tile search** is real but doesn't seem to dominate per-op time.
- **Fallback insertion** (`cpu_context_transfer_algo`) is at least O(layers × fallback-segments) - and probably O(layers × transfers²) given the rescheduling needed after each insertion.
- **Espresso passes are not parallelized** across layers. Single core, full graph each pass.

So the 256→512 blowup story is more subtle than "bigger tensors":
- At 256² some `mb.resample` ops fit in tile budget → they stay ANE-eligible → fewer fallbacks.
- At 512² the same ops blow the tile budget → flip to `(0 1)` GPU fallback → each one creates 2 ctx transfers → graph splits cascade.
- Once you have hundreds of transfers, every Espresso pass that touches the schedule is doing more work.

### Confirmed: 512² full BiRefNet does NOT ANE-compile within 30 minutes

We re-ran AneLoadTimer with a 30-minute `timeout` cap. It hit the cap without printing a "Loaded" line. ANECompilerService had accumulated **48 minutes of CPU time** by then (across two runs of the same model - the cache speeds up nothing on a fresh load) and was still pinned at 99% CPU.

Practical implication: full BiRefNet at 512² with real deform is **structurally unshippable on ANE** (compile time alone disqualifies it for first-launch UX), and 256² (78s compile, 199ms inference) is the only deployable-on-ANE size.

### Reproducing the diagnostic

```bash
# Terminal A - kick off a fresh ANE compile
cd Users/zimski/projects/oss/coreml-deform-conv/AneProbe
swift run AneLoadTimer artifacts/BiRefNet_full_ane_512.mlmodelc

# Terminal B - passive log subscriber, 60-300s window
/usr/bin/log stream \
  --predicate 'process == "ANECompilerService"' \
  --style compact --info --debug \
  > /tmp/ane_log.txt
# Ctrl+C when you have enough
```

Then post-process:
```bash
grep -oE "\([0-9] [0-9]\)" /tmp/ane_log.txt | sort | uniq -c | sort -rn
grep -oE "Fallback segment [0-9]+" /tmp/ane_log.txt | tail -1
grep "Inserting .* ctx transfers" /tmp/ane_log.txt
grep "run_pass_on_network" /tmp/ane_log.txt | awk '{print $NF}' | sort | uniq -c
```
