# Community benchmark on RTX 3080 Ti 12 GB: Inkling 2 Mini RWHT128-V2D — 500-task SWE-bench Verified (63.4%) and 96K compaction (+5.1 pp)

Measured between 2026-12-07 and 2026-12-23 on a single Windows 11 desktop GPU (`NVIDIA GeForce RTX 3080 Ti 12 GB`) running `strata-poly` built from source with the 12 GiB optimization series (mirror & WDDM stability fixes, Ampere `i8_mma` NVFP4 prefill + `--mirror-mib`, and `RWHT128` weight rotation).

This report packages six measurements across four sections on the same machine and model stack:

1. **Idle speed (Protocol G)**, **teacher-forced KL/NLL vs `IQ4_NL`**, and **3× InkEval** across pre-patch, patched `nvfp4_q2xl`, `RWHT128-V2D`, and the `--pin-loop-core` negative ablation.
2. **Full 500-task SWE-bench Verified (`pass@1`, official `swebench 5.0.2` Docker grader):** **317 / 500 resolved (`63.40%`, 95% Wilson CI `[59.09%, 67.51%]`)** at **50.2 eff tok/s**.
3. **Coupled 14-task `Compaction@96K` vs `256K WHT4` pilot:** **`0 / 4` rescues** from uncompacted 256K 4-bit KV (`+0.0 pp`) vs `+2W / 0L` for `Compaction@96K`.
4. **Powered `--network none` 2-stage group-sequential forked `Compaction@96K` study (`M = 26` forks × `K = 2` paired rollouts/arm):** **`32.7%` vs `5.8%` resolved (`+26.9 pp`, `12W / 0L / 14T`, exact two-sided `p = 0.00049`)**, **`+10.8%` throughput**, and **`-15.3%` prompt tokens**, projecting to **`68.47%` (`+5.07 pp`, 95% FPC CI `[66.48%, 70.46%]`)** across SWE-bench Verified 500.

---

## 1. Hardware, software, and model

- **GPU:** NVIDIA GeForce RTX 3080 Ti, `12,288 MiB` VRAM (`sm_86`, PCIe Gen3 x16)
- **CPU:** Intel Core i9-10850K (`10` cores / `20` threads @ `3.60 GHz`, `14` engine CPU threads)
- **RAM:** `63.85 GiB` system RAM
- **OS & toolchain:** Windows 11 Pro (`10.0.26300`), NVIDIA driver `621.14`, built from source with MSVC `14.44` + CUDA `13.2` (WSL2 used for Docker SWE-bench grading and benchmark driver; `.wslconfig memory=20GB` from task 243 onward)
- **PolyStrata base & measured engine commits:**
  - Upstream `main` base: `df2c3ff3002cd8af4c914c7fe4ee21379a5210d3`
  - Pre-patch speed/KL baseline: `1ebd863ad` (engine `0.1.66`, `16/48` Ampere `i8_mma`)
  - V2 speed, KL/NLL, 3× InkEval, and SWE-bench tasks 1–123: `b98bbb9ed` (`48/48` Ampere `i8_mma` on `RWHT128-V2D`)
  - SWE-bench tasks 124–134: `bfd1ee03a` (`vram_ahead()` race fix, `--no-mirror`)
  - SWE-bench task 135: `1367954ba` (`moe()` staging-buffer reuse fix, `STRATA_POLY_MIRROR=1`)
  - SWE-bench tasks 136–500 (`365` tasks) and both compaction studies: `4f985f6b1` (WDDM `take_prompt()` cache-cut retry fix, `0` engine crashes)
- **Target model:** `Inkling-2-Mini-RWHT128-V2D.gguf` (local eval filename `inkling2_rwht128_v2_d_12p0g.gguf`)
  - **Size:** `12,887,517,984` bytes (`12.002 GiB`, `12.89 GB`; routed expert arena `11,657,281,536` bytes / `10.857 GiB`)
  - **SHA-256:** `6de6fee90cd01e042adf05672dbb97710e99259340eb42cd849ccfe1f4e98bb1`
  - **Architecture & recipe:** `inkling2_loop`; Unsloth `Inkling-2-Mini-UD-Q8_K_XL` dequantized to BF16, rotated offline with exact symmetric involutory 128-wide Rademacher Walsh-Hadamard transform (`Q = D @ H_128 @ D / sqrt(128)`, `kSignLo = 0xD53A14921020E1CD`, `kSignHi = 0x9327923F37B82F9B`) on `attn_output`, `ffn_gate/up/down` inputs, `ffn_gate_inp`, and `output.weight`, calibrated with rotated `imatrix_rwht128.gguf`, and quantized with Prelude/Core `L00–L17` routed experts in `Q4_0` and Coda `L18–L23` `gate/up` in `IQ2_S` + `down` in `IQ4_NL`. Achieves **`48/48` Ampere `i8_mma` prefill coverage** (`gu: 24/24, down: 24/24`) in high-accuracy mode (no `--tail-skip`, no `--attn-requant`, no drafter).
- **Startup telemetry:** `engine-log-excerpt.txt` (from the `--mirror-mib 1024` compaction run) shows `2,110 / 3,072` routed experts loaded into VRAM (`7.7 GiB`) in `4.8 s` (trimmed by the VRAM pressure guard to `1,844` experts / `6.87 GiB` on active allocation), bounded pinned host mirror active, and `RWHT128` + `48/48` `i8_mma` verified at startup.

---

## 2. Idle speed (Protocol G), KL/NLL vs `IQ4_NL`, and 3× InkEval

Protocol G runs 3 fresh repeats per probe (`short_code` ~100 tok / 256 gen, `prose` ~105 tok / 256 gen, `ctx16k` ~16,135 tok / 128 gen, `ctx32k` ~32,355 tok / 128 gen) on an idle desktop with `--max-context 131072` and no drafter. Teacher-forced KL/NLL evaluates 12 diverse code/math/prose prompts (`1,200` positions) against `Inkling-2-Mini-IQ4_NL.gguf` (`mean_nll = 1.56522`, `PPL = 4.7837` on `b98bbb9ed`; `1.56182` / `4.7675` on `1ebd863ad`). 3× InkEval runs `199` items × `3` repeats (`597` observations; `HumanEval/15` excluded as timing-flaky per Protocol E) at `effort=low`, `T=1.0`, `top_p=0.95`.

| Arm / Build | Flags & `i8_mma` | 16K Prefill (tok/s) | 32K Prefill (tok/s) | 16K Decode (tok/s) | 32K Decode (tok/s) | Short / Prose Decode | KL vs `IQ4_NL` | `ΔNLL` vs `IQ4_NL` | 3× InkEval (runaways) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Pre-patch `nvfp4_q2xl`** (`1ebd863ad`, `10.98 GiB`) | `--kv q8_0` (`16/48`) | 922.1 | 1,004.4 | 76.9 | 66.0 | 62.2 / 64.6 | 0.03480 | +0.00023 | 85.26% (0) |
| **Pre-patch `nvfp4_q2xl`** (`1ebd863ad`, `10.98 GiB`) | `--kv wht4` (`16/48`) | 907.0 | 984.8 | 54.9 | 56.7 | 66.8 / 68.4 | 0.03424 | -0.00977 | 85.26% (2) |
| **Pre-patch `gsq_rco_iq3s`** (`1ebd863ad`) | `--kv q8_0` | 1,573.5 | 1,542.2 | 64.2 | 55.0 | 56.7 / 55.4 | 0.03512 | +0.00980 | 88.11% (2) |
| **Pre-patch `ud_q3k_xl`** (`1ebd863ad`, >14 GB) | `--kv q8_0` | 951.5 | 1,074.5 | 69.4 | 59.2 | 55.9 / 59.5 | 0.01803 | +0.00153 | — |
| **Patched `nvfp4_q2xl`** (`b98bbb9ed`, `10.98 GiB`) | `--kv wht4` (`43/48`) | 1,663.5 | 1,732.3 | 65.8 | 59.1 | 67.0 / 70.0 | 0.03697 | -0.00260 | — |
| **Patched `nvfp4_q2xl`** (`b98bbb9ed`, `10.98 GiB`) | `--kv wht4 --mirror-mib 2048` (`43/48`) | 1,699.1 | 1,728.4 | 71.2 | 62.8 | 69.1 / 69.3 | 0.03697 | -0.00260 | — |
| **Patched `RWHT128-V2D`** (`b98bbb9ed`, `12.00 GiB`) | `--kv wht4` (`48/48`) | 1,703.7 | 1,794.5 | 63.0 | 52.2 | 61.7 / 67.4 | 0.03209 | +0.01048 | — |
| **Patched `RWHT128-V2D`** (`b98bbb9ed`, `12.00 GiB`) | `--kv wht4 --mirror-mib 2048` (`48/48`) | 1,729.0 | 1,819.0 | 65.3 | 59.2 | 63.5 / 67.2 | 0.03209 | +0.01048 | — |
| **Winning `RWHT128-V2D`** (`b98bbb9ed`, `12.00 GiB`) | `--kv q8_0 --mirror-mib 2048` (`48/48`) | **1,794.6** | **1,858.3** | **76.0** | **66.6** | 64.3 / 66.5 | **0.02821** | **-0.00905** | **86.77% (0)** |
| *Negative ablation: `RWHT128-V2D` + `--pin-loop-core`* | `--kv wht4 --pin-loop-core --mirror-mib 2048` | *crash†* | 2,023.8 | *crash†* | 59.9 | **58.8 / 64.1** | — | — | — |
| *Negative ablation: `RWHT128-V2B` + `--pin-loop-core`* | `--kv wht4 --pin-loop-core --mirror-mib 2048` | *crash†* | 2,053.4 | *crash†* | 58.3 | **61.9 / 64.6** | — | — | — |

Key takeaways from `speed-kl-inkeval.json`:

- **Ampere `i8_mma` prefill + `RWHT128-V2D` (`48/48`):** 16K/32K prefill jumps from `907–922 / 985–1,004 tok/s` pre-patch to **`1,794.6 / 1,858.3 tok/s`** (**`1.95× / 1.85×`** vs pre-patch `q8_0`, **`1.98× / 1.89×`** vs pre-patch `wht4`), while `RWHT128-V2D --kv q8_0` achieves **`KL = 0.02821`** (`93.83%` top-1 parity vs `IQ4_NL`, `PPL = 4.7406`, `ΔNLL = -0.00905`), beating every 11–12 GiB alternative (`-18.9%` to `-23.7%` KL vs `nvfp4_q2xl`).
- **`--mirror-mib 2048` decode lift:** On `RWHT128-V2D --kv wht4`, adding `--mirror-mib 2048` lifts 32K decode from `52.2` to `59.2 tok/s` (`+7.0 tok/s`) and 16K decode from `63.0` to `65.3 tok/s`; on `nvfp4_q2xl --kv wht4`, it lifts 16K/32K decode from `65.8 / 59.1` to `71.2 / 62.8 tok/s` (`+5.4 / +3.7 tok/s`).
- **`--kv q8_0` vs `--kv wht4`:** At 128K context on 12 GiB, `--kv q8_0` beats `--kv wht4` on both fidelity (`KL 0.02821` vs `0.03209`, `ΔNLL -0.00905` vs `+0.01048`) and speed (`76.0 / 66.6` vs `65.3 / 59.2 tok/s` decode at 16K/32K; `1,794.6 / 1,858.3` vs `1,729.0 / 1,819.0 tok/s` prefill).
- **†Negative ablation (`--pin-loop-core`, excluded from upstream):** Pinning all 12 loop-core layers (`1,536` experts, `6.41 GiB`) starved prelude/coda residency on a 12 GiB card, degrading short/prose decode by **`-3.1` to `-4.7 tok/s`** (`63.5 → 58.8` short_code and `67.2 → 64.1` prose on `V2D`; `65.4 → 61.9` and `69.1 → 64.6` on `V2B`, plus `62.2 → 58.3` at 32K) and triggering a **16K partial-mirror cache-shrink crash** across both `V2D` and `V2B` (`prompt_tokens` stalled at `111` with `19.6 s` TTFT on recovery).

---

## 3. Full 500-task SWE-bench Verified (`pass@1`)

- **Protocol:** `SWE-bench/SWE-bench_Verified` (`test`, `n = 500`), `mini-swe-agent-v2-bash-only`, `reasoning_effort = high`, `T = 1.0`, `top_p = 0.95`, `max_tokens = 16384`, `max_turns = 250`, `bash_timeout = 120 s`, official `swebench 5.0.2` Docker grader.
- **Engine configuration:** `Inkling-2-Mini-RWHT128-V2D.gguf`, `--max-context 131072 --kv q8_0 --conversation-cache-mib 32768 --conversation-cache-slots 8`, no drafter, high-accuracy mode.
- **Headline result:** **`317 / 500` resolved (`63.40%`, 95% Wilson CI `[59.09%, 67.51%]`)**, `361 / 500` patches applied cleanly, `50.2 eff tok/s` aggregate (`21,308,177` completion tokens / `117.96 h` LLM time), `3,120,782,171` cumulative prompt tokens, `113.9` mean turns, `131.06 h` total wall time (`129.72 h` agent + `1.34 h` grading; `15.73 min/task`), `0` watchdog restarts and `0` infra errors in the final scored 500-task ledger (`0` engine crashes across tasks `136–500` on `4f985f6b1`; earlier task `120` mirror fallback and set-aside tasks `136–137` are disclosed in the transition table below), `3` HTTP retries.

### Ending-mode breakdown

| Ending mode | Tasks | Share | Resolved | Resolve rate |
|---|---:|---:|---:|---:|
| Explicitly submitted (`submitted=true`) | 335 | 67.0% | 297 | **88.7%** |
| Hit 128K context ceiling (`context_limit_128k`) | 91 | 18.2% | 12 | 13.2% *(unsubmitted diff)* |
| Hit 250-turn ceiling (`turns=250`, not submitted) | 74 | 14.8% | 8 | 10.8% *(unsubmitted diff)* |
| **Total** | **500** | **100.0%** | **317** | **63.40%** |

When the model reached an explicit submission, it resolved **`88.7%`** of tasks (`297 / 335`). Nearly all remaining misses (`145 / 183` unresolved tasks) ran out of the 128K context window (`79`) or the 250-turn budget (`66`) — directly motivating the compaction studies in §§4–5.

### Per-repository results

| Repository | Total | Resolved | Patch applied | Resolve rate | 95% Wilson CI | Eff tok/s |
|---|---:|---:|---:|---:|---|---:|
| `scikit-learn/scikit-learn` | 32 | 28 | 31 | 87.50% | [71.93%, 95.03%] | 49.9 |
| `pytest-dev/pytest` | 19 | 15 | 16 | 78.95% | [56.67%, 91.49%] | 49.0 |
| `pydata/xarray` | 22 | 15 | 16 | 68.18% | [47.32%, 83.64%] | 48.5 |
| `django/django` | 231 | 151 | 173 | 65.37% | [59.03%, 71.21%] | 55.3 |
| `astropy/astropy` | 22 | 14 | 15 | 63.64% | [42.95%, 80.27%] | 44.4 |
| `matplotlib/matplotlib` | 34 | 20 | 22 | 58.82% | [42.22%, 73.63%] | 44.0 |
| `sphinx-doc/sphinx` | 44 | 25 | 27 | 56.82% | [42.22%, 70.32%] | 43.0 |
| `sympy/sympy` | 75 | 41 | 47 | 54.67% | [43.45%, 65.43%] | 49.8 |
| `mwaskom/seaborn` | 2 | 1 | 1 | 50.00% | [9.45%, 90.55%] | 34.0 |
| `psf/requests` | 8 | 3 | 7 | 37.50% | [13.68%, 69.43%] | 49.8 |
| `pylint-dev/pylint` | 10 | 3 | 5 | 30.00% | [10.78%, 60.32%] | 46.4 |
| `pallets/flask` | 1 | 1 | 1 | 100.00% | [20.65%, 100.00%] | 39.2 |
| **All 12 repositories** | **500** | **317** | **361** | **63.40%** | **[59.09%, 67.51%]** | **50.2** |

### Engine and protocol transition disclosure

The 500-task run spanned 131 hours of live hardware execution and uncovered three host-mirror / WDDM bugs that were fixed upstream in PR 1 of this series. All transitions are recorded verbatim in `swebench-500-summary.json` and per-task in `swebench-500-tasks.csv`:

| Task range | Engine commit | Host mirror | Notes & protocol transitions |
|---|---|---|---|
| `1–46` | `b98bbb9ed` | off | Runner had an emergency >100K/112K tool-output truncation fallback (`3` triggers on tasks 1–46, `0` resolved); disabled permanently from task `47`. |
| `47–123` | `b98bbb9ed` | off *(119–120 tried on)* | Exact 128K stop, `32 GiB` / 8-slot conversation cache. `STRATA_POLY_MIRROR=1` was tried on tasks 119–120, crashed on task 120 (`0xC0000005` `vram_ahead()` stream race), and watchdog fell back to no mirror. |
| `124–156` *(discarded)* | `bfd1ee03a` | on | First pass hit `moe()` staging-buffer reuse (`$`×256 replies on `10/33` tasks). Entire 33-task block was discarded unscored (`14/33` resolved) and re-run cleanly so no task received selective retries. |
| `124–134` (`11` tasks) | `bfd1ee03a` | off | Re-run with `--no-mirror` while isolating the `$`×256 staging bug. |
| `135` (`1` task) | `1367954ba` | on | Staging-buffer reuse fix verified (`0` `$`×256 failures). |
| `136–137` *(set aside)* | `1367954ba` | on | Both terminated at turn 3–4 with HTTP 400 `no VRAM for a prompt's buffers` (WDDM allocation short of `cudaMemGetInfo`); treated as infra failures, fixed in `4f985f6b1`, and re-run. |
| `136–500` (`365` tasks) | `4f985f6b1` | on | `take_prompt()` cache-cut retry fix active. Task 138 restarted once after host commit pressure (`WSL` page cache drop loop added). At task `243`, resumed on a detached `4f985f6b1` server checkout (`WSL memory=20GB`) to hold server code constant across tasks `136–500`. **`0` engine crashes across all 365 tasks.** |

---

## 4. Coupled 14-task `Compaction@96K` vs `256K WHT4` study

To test whether the 91 context-limited failures are better recovered by **extending raw context to 256K (`--kv wht4`)** or by **client-side model-driven compaction at 96K (`--kv q8_0` 128K)**, we ran a coupled 96K-prefix branching ablation (`compaction-vs-256k-14tasks.json`) on 14 high-context tasks (`12` previously failed high-context tasks `Core-12` + `2` previously resolved high-context regression checks).

All three arms shared the exact same trajectory up to `96K` tokens:
- `6 / 14` tasks finished `< 96K` identically across all 3 arms (`4/6` resolved — pure `T=1.0` pass@2 resampling variance that would have caused a false `+50 pp` illusion in an unpaired rerun).
- `8 / 14` tasks crossed `>= 96K` (`all_forked`) and branched into `ctrl_128k` (zero-cost snapshot at 128K), `compact_96k` (same `q8_0` 128K server, model summarizes history in-context at 96K preserving the last 4 turns), and `ctx_256k_wht4` (`--max-context 262144 --kv wht4`).

| Arm (`all_forked`, `n = 8`) | Resolved | Resolve rate (95% Wilson CI) | Explicitly submitted | Paired vs Ctrl (McNemar `p`) | Mean turns | Mean peak ctx | Eff tok/s | Cumul. forked prompt tok |
|---|---:|---|---:|---|---:|---:|---:|---:|
| `ctrl_128k` (exact paired) | 2 / 8 | 25.0% [7.2%, 59.1%] | 0 / 8 (0.0%) | baseline | 204.6 | 127.6K | 33.7 | 115.4M |
| **`compact_96k` (`128K q8_0`)** | **4 / 8** | **50.0% [21.5%, 78.5%]** | **3 / 8 (37.5%)** | **+2W / 0L** (`p = 0.5000`) | 220.9 | **96.7K** | **36.0** | **85.9M** (`-25.6%`) |
| `ctx_256k_wht4` (`256K wht4`) | 2 / 8 | 25.0% [7.2%, 59.1%] | 1 / 8 (12.5%) | **0W / 0L** (`p = 1.0000`) | 238.4 | 156.3K | 33.6 | 160.4M (`+39.0%`) |

- **Negative result for uncompacted `256K WHT4`:** Across all `6` trajectories that crossed `> 128K`, `ctx_256k_wht4` achieved **`0 / 4` rescues** on failed-128K trajectories (`+0.0 pp`, exact McNemar `p = 1.0000`; `0/3` on `Core-12` + `0/1` on `R1`), even when trajectories expanded up to **`255.1K` tokens** (`django__django-11734`). The `2` passing 256K runs already had valid diffs at the 128K cutoff.
- **Compaction telemetry (pilot):** `9` compaction events (`0` fallbacks/errors), **`98.98%`** warm-KV cache hit on summary calls (`871,344 / 880,300` tokens), **`12.48×`** compression (`96.6K → 7.7K`), faster post-fork throughput than `ctrl_128k` on `7/8` tasks (`+6.8%` aggregate).

---

## 5. Powered `--network none` 2-stage group-sequential `Compaction@96K` study (`M = 26` forks)

Because an 8-fork pilot cannot reach `p < 0.05` under an exact two-sided test (which requires `>= 6W / 0L`), we ran a pre-specified 2-stage group-sequential coupled fork study (`M1 = 16, α1 = 0.024`; `M2 = 26, α2 = 0.047`; `K = 2` paired rollouts per arm from identical 96K snapshots; seed `20261222`; `4f985f6b1`, `--max-context 131072 --kv q8_0 --mirror-mib 1024`) with strict Docker **`--network none`** isolation verified on `28/28` completed tasks and `112/112` rollouts (`6` blocked network command attempts, `0` violations). Full per-task data are in `powered-compaction-26forks.json`.

- **Completed sample:** `28` candidates (`26` forked at `96K` = `92.9%` fork rate; `2` finished `< 96K`, both `2/2` resolved identically in both arms). `0` server restarts, `0` infra errors.

### Primary forked-task inference (`M = 26` forked tasks, `52` paired rollouts)

| Metric | `ctrl_128k` | `compact_96k` | Paired lift (Mean Δ) | 95% Cluster Boot CI | Cluster W / L / T | Exact Sign-Flip `p` (2s / 1s) | Exact Wilcoxon `p` (2s) |
|---|---:|---:|---:|---|---|---:|---:|
| **Resolved** | `3/52` (5.8%) | **`17/52` (32.7%)** | **+26.9 pp** | `[15.4%, 38.5%]` | **`12W / 0L / 14T`** | **`0.00049`** / `0.00024` | `0.00049` |
| **Explicitly submitted** | `1/52` (1.9%) | **`11/52` (21.2%)** | **+19.2 pp** | `[5.8%, 34.6%]` | `7W / 1L / 18T` | **`0.03906`** / `0.01953` | `0.03906` |

- **Additional robustness checks:**
  - Rollout-1-only exact McNemar (`n = 26`): **`+6W / 0L`** (`p_2s = 0.03125`, `p_1s = 0.01562`).
  - Pooled cluster-adjusted McNemar (`52` pairs): **`+14W / 0L`**, design effect `DEFF = 1.286`, Rao-Scott `χ² = 10.89` (`p = 0.00097`), Obuchowski `χ² = 18.01` (`p = 0.00002`).
  - **Disjoint clean-fork meta-analysis** (`M_run2 = 26` + `M_run1_clean = 6` zero-network forks from §4 = **`32` disjoint tasks**, excluding 2 Run-1 tasks with observed network activity; the §4 pilot predated Docker `--network none` isolation): Ctrl `4.7%` vs Compact `32.8%`, Mean Δ **`+28.1 pp`**, **`14W / 0L / 18T`**, exact two-sided sign-flip **`p = 0.00012`** (`p_1s = 0.00006`).
- **Compaction telemetry & speed (`M = 26` forks):**
  - `65` compaction events (`0` fallbacks/errors), **`99.51%` warm-KV cache hit** (`6,297,781 / 6,329,005` tokens), **`13.29×` compression** (`96.4K → 7.3K` mean), mean summary LLM time `129.8 s`.
  - **Throughput:** **`54.0 tok/s`** (`compact_96k`) vs `48.8 tok/s` (`ctrl_128k`) — **`+10.8%` faster**, beating control on **`26 / 26` tasks**.
  - **Prompt tokens:** `620.27M` vs `732.67M` (**`-15.3%` fewer prompt tokens**).

### 500-task SWE-bench Verified projections (baseline `317 / 500 = 63.40%`)

| Estimator | Population `N` | Sample `n` | Net lift (tasks) | 95% FPC CI (tasks) | Projected 500 score | 95% FPC CI (%) |
|---|---:|---:|---:|---|---:|---|
| **Stratified HT (`S1 + S2a + R1`)** | 102 | 28 | **`+25.34 ± 5.1`** | `[15.4, 35.3]` | **`68.47%` (`342.3/500`)** | **`[66.48%, 70.46%]`** |
| Pooled (`S1 + S2a + R1`) | 102 | 28 | `+25.50 ± 5.2` | `[15.2, 35.8]` | `68.50%` (`342.5/500`) | `[66.45%, 70.55%]` |
| Pooled broader high-context (`S1+S2+S4+R1`) | 143 | 28 | `+35.75 ± 7.7` | `[20.6, 50.9]` | `70.55%` (`352.8/500`) | `[67.52%, 73.58%]` |

---

## 6. Known limitations, artifacts, and reproduction

### Limitations

- **Community report, not draft-standard protocol:** This is a community source-build report using custom evaluation protocols (Protocol G, teacher-forced KL/NLL, 3× InkEval, SWE-bench Verified, and coupled compaction studies), not a `strata bench run` submission under the draft [`BENCHMARK_PROTOCOL.md`](../../BENCHMARK_PROTOCOL.md) standard; per `CONTRIBUTING.md`, its draft status remains separate and community reports are not automatically standard or approved.
- **Single host & OS:** All runs used one Windows 11 WDDM desktop (`RTX 3080 Ti 12 GB`, PCIe Gen3 x16); HIP (ROCm), SYCL, Metal, and Linux native timings were not measured here.
- **Engine evolution during the 500-task run:** Tasks `1–135` spanned earlier pre-fix commits as disclosed in §3; tasks `136–500` (`365` tasks) and both compaction studies ran on `4f985f6b1` with `0` crashes.
- **500-task compaction projection:** The `68.47%` figure is a finite-population-corrected Horvitz-Thompson projection from `28 / 102` stratified high-context tasks (`26` forks × `K = 2` paired rollouts) rather than a second full 500-task end-to-end pass.
- **Sampling variance:** SWE-bench Verified 500 is a single `pass@1` pass at `T = 1.0, top_p = 0.95`.

### Included artifacts

| File | Contents |
|---|---|
| `speed-kl-inkeval.json` | Sanitized Protocol G idle speed (pre-patch, patched, `RWHT128-V2D`, `--pin-loop-core`), KL/NLL vs `IQ4_NL`, and 3× InkEval results |
| `swebench-500-summary.json` | Sanitized SWE-bench Verified 500 summary, per-repo breakdown, ending modes, and engine/protocol transition log |
| `swebench-500-tasks.csv` | All 500 SWE-bench Verified task rows (`idx,instance_id,repo,resolved,patch_applied,submitted,turns,peak_prompt_tokens,prompt_tokens_cum,completion_tokens,llm_s,eval_s,wall_s,eff_tok_s,error,engine_commit,mirror`) |
| `compaction-vs-256k-14tasks.json` | Coupled 14-task `Compaction@96K` vs `256K WHT4` summary, paired transitions, and per-task outcomes |
| `powered-compaction-26forks.json` | Powered `--network none` 2-stage sequential study (`M = 26` forks, `K = 2`) statistics, network audit, telemetry, and per-task outcomes |
| `engine-log-excerpt.txt` | Sanitized first 25 startup lines from `strata-poly.exe` confirming `RWHT128`, `48/48` `i8_mma`, bounded pinned host mirror, and VRAM residency |

### Reproduction commands

Start the `RWHT128-V2D` server on a 12 GiB CUDA GPU (high-accuracy mode, 128K `q8_0` KV cache, bounded pinned host mirror):

```sh
strata-poly --serve \
  --model Inkling-2-Mini-RWHT128-V2D.gguf \
  --max-context 131072 \
  --kv q8_0 \
  --mirror-mib 2048 \
  --conversation-cache-mib 32768 \
  --conversation-cache-slots 8
```

For the powered `--network none` compaction study, `--conversation-cache-mib 0 --prompt-cache 3 --mirror-mib 1024` was used so the client could branch cleanly at 96K while retaining 99.5% warm-KV cache hits across compaction calls. Standard PolyStrata speed benchmark:

```sh
python terminal/tools/strata_bench.py --long --url http://127.0.0.1:8080
```
