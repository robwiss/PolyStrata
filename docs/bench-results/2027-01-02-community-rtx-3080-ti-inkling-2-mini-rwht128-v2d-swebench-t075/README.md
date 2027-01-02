# Community benchmark on RTX 3080 Ti 12 GB: Inkling 2 Mini RWHT128-V2D — Full 500-Task SWE-bench Verified (`72.40%`, `+9.00 pp`, `2.89×` faster)

Measured between `2026-12-31` and `2027-01-02` (`45.45 h` elapsed) on the same single Windows 11 desktop GPU (`NVIDIA GeForce RTX 3080 Ti 12 GB`, `PolyStrata 0.1.66`, `Inkling-2-Mini-RWHT128-V2D.gguf`) as the [2026-12-23 baseline](../2026-12-23-community-rtx-3080-ti-inkling-2-mini-rwht128-v2d/README.md), using the uniform zero-harness-hack **Arm B2** configuration (`temperature=0.75, top_p=0.9, top_k=0, min_p=0.02`, `max_tokens=16384`, `thinking_budget_tokens=8192`, `reasoning_effort="medium"` [`0.4` in PolyStrata server], warm-KV `@96K` compaction with `keepRecentTokens=12288`, zero repetition/frequency penalties).

## Headline Result (`pass@1`, official `swebench 5.0.2` Docker grader)

| Metric | 2026-12-23 Baseline | **2027-01-02 Arm B2** | Delta |
|---|---:|---:|---:|
| **Resolved** | `317 / 500` (`63.40%`) | **`362 / 500` (`72.40%`)** | **`+45` tasks (`+9.00 pp`)** |
| **95% Wilson CI** | `[59.09%, 67.51%]` | **`[68.32%, 76.14%]`** | Exact two-sided McNemar **`p = 1.19 × 10⁻⁴`** (`χ²_cc = 14.56`) |
| **Paired Outcomes (`n = 500`)** | — | **`89` wins / `44` losses** | `273` both-pass / `94` both-fail |
| **Clean Submissions** | `335 / 500` (`67.00%`) | **`485 / 500` (`97.00%`)** | **`+30.00 pp`** (`486` patches applied cleanly) |
| **Total Wall Time** | `131.06 h` (`15.73 m/task`) | **`45.41 h` (`5.45 m/task`)** | **`2.89×` faster (`-85.65 h`)** |
| **Cumulative Prompt Tokens** | `3,120.8M` | **`467.0M`** (`97.74%` KV hit) | **`-85.0%`** |
| **Completion Tokens / Turns** | `21.31M` / `113.9` turns | **`8.26M` / `34.6` turns** | `-61.2%` completion tokens, `-69.6%` turns |
| **Effective Decode Speed** | `50.2 tok/s` | **`59.26 tok/s`** | **`+18.0%`** |
| **Stability & Errors** | `3` HTTP retries | **`0` retries, `0` grade/infra errors** | `500 / 500` `--network none` verified |

This full 500-task pass also beat the 2026-12-23 `@96K` compaction-only Horvitz-Thompson projection (`68.47%`, 95% FPC CI `[66.48%, 70.46%]`) by **`+3.93 pp`**, demonstrating that combining controlled sampling (`T=0.75, top_p=0.9, min_p=0.02`) and a per-turn thinking budget (`8,192` tokens inside `max_tokens=16,384`) with `@96K` compaction (`keepRecentTokens=12288`) delivers both higher accuracy and nearly `3×` faster wall-clock throughput.

---

## 1. Hardware, Software, and Model

- **GPU:** NVIDIA GeForce RTX 3080 Ti, `12,288 MiB` VRAM (`sm_86`, PCIe Gen3 x16)
- **CPU & RAM:** Intel Core i9-10850K (`10C / 20T`), `63.85 GiB` system RAM
- **Server:** Windows 11 Pro, CUDA 13.2 source build of `PolyStrata 0.1.66` (`strata-poly`, `--max-context 131072 --kv q8_0 --mirror-mib 2048`, `total_slots=1`, high-accuracy mode without `--tail-skip`, `--attn-requant`, or drafter)
- **Model weights:** `Inkling-2-Mini-RWHT128-V2D.gguf` (`12,887,517,984` bytes / `12.002 GiB`, SHA-256 `6de6fee90cd01e042adf05672dbb97710e99259340eb42cd849ccfe1f4e98bb1`, `48/48` Ampere `i8_mma`)
- **Evaluation driver:** Linux rootless Podman host running `mini-swe-agent 3.1.0` official `swebench.yaml` bash-only templates (`max_turns=250`, `bash_timeout=120 s`), `--network none` enforced and verified per container (`500 / 500`), official `swebench 5.0.2` Docker grading, zero selective retries, zero harness loop hacks, zero hints.

### Uniform Arm B2 Settings (Applied to All 500 Tasks)

- `temperature`: `0.75`
- `top_p`: `0.9`
- `top_k`: `0`
- `min_p`: `0.02`
- `repeat_penalty` / `frequency_penalty` / `presence_penalty`: omitted (`0` / off)
- `max_tokens`: `16384`
- `thinking_budget_tokens`: `8192`
- `reasoning_effort`: `"medium"` (`0.4` in PolyStrata's `inkling_template_kwargs`)
- Client compaction: `@96,000` prompt tokens, `keep_recent_tokens=12288`, `max_compactions=3`

---

## 2. Per-Repository Paired Results (`n = 500`)

| Repository | Total | Arm B2 Resolved | Baseline Resolved | Delta | Wins / Losses | 95% Wilson CI | Eff tok/s |
|---|---:|---:|---:|---:|---:|---|---:|
| `django/django` | 231 | **171 (`74.03%`)** | 151 (`65.37%`) | **`+20` (`+8.66 pp`)** | `39W / 19L` | `[68.01%, 79.25%]` | 58.89 |
| `sympy/sympy` | 75 | **52 (`69.33%`)** | 41 (`54.67%`) | **`+11` (`+14.67 pp`)** | `18W / 7L` | `[58.17%, 78.61%]` | 60.08 |
| `sphinx-doc/sphinx` | 44 | **29 (`65.91%`)** | 25 (`56.82%`) | **`+4` (`+9.09 pp`)** | `9W / 5L` | `[51.14%, 78.12%]` | 56.51 |
| `matplotlib/matplotlib` | 34 | **25 (`73.53%`)** | 20 (`58.82%`) | **`+5` (`+14.71 pp`)** | `8W / 3L` | `[56.88%, 85.40%]` | 60.61 |
| `scikit-learn/scikit-learn` | 32 | 26 (`81.25%`) | 28 (`87.50%`) | `-2` (`-6.25 pp`) | `1W / 3L` | `[64.69%, 91.11%]` | 63.43 |
| `astropy/astropy` | 22 | **16 (`72.73%`)** | 14 (`63.64%`) | **`+2` (`+9.09 pp`)** | `6W / 4L` | `[51.85%, 86.85%]` | 59.32 |
| `pydata/xarray` | 22 | **19 (`86.36%`)** | 15 (`68.18%`) | **`+4` (`+18.18 pp`)** | `4W / 0L` | `[66.67%, 95.25%]` | 60.67 |
| `pytest-dev/pytest` | 19 | 15 (`78.95%`) | 15 (`78.95%`) | `0` (`0.00 pp`) | `2W / 2L` | `[56.67%, 91.49%]` | 62.02 |
| `pylint-dev/pylint` | 10 | **4 (`40.00%`)** | 3 (`30.00%`) | **`+1` (`+10.00 pp`)** | `1W / 0L` | `[16.82%, 68.73%]` | 59.09 |
| `psf/requests` | 8 | 3 (`37.50%`) | 3 (`37.50%`) | `0` (`0.00 pp`) | `0W / 0L` | `[13.68%, 69.43%]` | 60.15 |
| `mwaskom/seaborn` | 2 | 1 (`50.00%`) | 1 (`50.00%`) | `0` (`0.00 pp`) | `1W / 1L` | `[9.45%, 90.55%]` | 60.29 |
| `pallets/flask` | 1 | 1 (`100.00%`) | 1 (`100.00%`) | `0` (`0.00 pp`) | `0W / 0L` | `[20.65%, 100.00%]` | 55.82 |
| **All 12 repositories** | **500** | **362 (`72.40%`)** | **317 (`63.40%`)** | **`+45` (`+9.00 pp`)** | **`89W / 44L`** | **`[68.32%, 76.14%]`** | **59.26** |

Arm B2 improved on **7 of 12** repositories, tied on **4**, and dipped slightly on only **1** (`scikit-learn`, `-2`, `1W / 3L`).

---

## 3. Ending Modes and Runtime Telemetry

| Ending mode | Tasks | Share | Resolved | Resolve rate |
|---|---:|---:|---:|---:|
| Explicitly submitted (`submitted`) | 485 | 97.0% | 361 | **74.4%** |
| Hit 128K context ceiling (`context_limit_128k`) | 8 | 1.6% | 0 | 0.0% |
| Hit 250-turn ceiling (`turn_limit_250`) | 6 | 1.2% | 0 | 0.0% |
| Repeated format error (`repeated_format_error`) | 1 | 0.2% | 1 | 100.0% *(valid `/testbed` diff)* |
| **Total** | **500** | **100.0%** | **362** | **72.40%** |

- **Compactions:** `45` total `@96K` compaction events across all 500 tasks (`0` errors/fallbacks).
- **Tool-call & truncation hygiene:** `13` total `stop=length` / `empty_tool` turns across ~`17,300` total turns (`0.075%`), `0` malformed tool turns, `0` HTTP retries, `0` grade errors, `0` infra errors.
- **Submission integrity audit:** `500 / 500` unique IDs matching `SWE-bench/SWE-bench_Verified` (`test`), uniform `model_name_or_path` (`inkling-2-mini-rwht128-v2d-polystrata-0.1.66-t075-c96k`), `486` non-empty patches, `14` empty patches, `0` mismatches against independent recount of all `500` official `swebench 5.0.2` Docker `report.json` logs (`no_logs = 0`).

---

## 4. Pre-Run Tuning Ablations (Why Arm B2)

Before committing to the 500-task run, we ran controlled paired ablations documented in [`docs/INKLING2_PI_SWEBENCH_TUNING.md`](../../INKLING2_PI_SWEBENCH_TUNING.md):

1. **Plan 1 (Arm B: `T=0.6, min_p=0.05, keepRecent=24576`, `n = 18` hard high-context tasks):** Raised resolve rate to `10/18` (`55.6%`) vs `8.3%` `ctrl_128k` (`p_2s = 0.0039`) and `30.6%` `compact_96k` (`p_2s = 0.0469`), with `0` `stop=length` turns — but `5/5` non-submitting tasks entered deterministic multi-turn loops that survived compaction because `keepRecent=24576` replayed stale loop turns verbatim.
2. **Follow-up Part 1 (Arm B2: `T=0.75, min_p=0.02, keepRecent=12288` on those exact `5` loop tasks):** Eliminated **`5 / 5` loops** with zero harness changes (`5/5` submitted, **`2/5` resolved**, **`4.0×` faster** than Arm B).
3. **Follow-up Part 2 (Arm B2 `P_fast` non-regression guard on `n = 8` baseline-passing `<96K` tasks):** `7/8` (`87.5%`) resolved, `8/8` submitted, **`3.35×` faster** (`2.93 m/task` vs `9.80 m/task`), `-64.6%` prompt tokens.

---

## 5. Limitations, Included Artifacts, and Reproduction

### Limitations

- **Community report, not draft-standard protocol:** This is a community source-build SWE-bench Verified report rather than a `strata bench run` submission under [`BENCHMARK_PROTOCOL.md`](../../BENCHMARK_PROTOCOL.md).
- **Single host & GPU:** Measured on one Windows 11 desktop (`RTX 3080 Ti 12 GB`, PCIe Gen3 x16) serving a Linux Podman evaluation driver; HIP, SYCL, Metal, and native Linux GPU server timings were not measured here.
- **Full trajectories & eval logs size:** Full per-task `trajs/*.traj.json` and `eval_logs/` (~`94 MB` uncompressed) are omitted from git to keep the repository lightweight; all `500` final predictions (`all_preds.jsonl`), official grader summary (`results.json`), and per-task telemetry (`swebench-500-tasks.csv`) are included below.

### Included Artifacts

| File | Contents |
|---|---|
| `swebench-500-summary.json` | Aggregate metrics, exact McNemar statistics vs `2026-12-23`, ending modes, and paired per-repository breakdown |
| `swebench-500-tasks.csv` | All 500 task rows with per-task resolution, submission, turns, tokens, latency, compaction count, and network-isolation audit |
| `all_preds.jsonl` | All 500 uniform SWE-bench Verified predictions (`model_name_or_path`: `inkling-2-mini-rwht128-v2d-polystrata-0.1.66-t075-c96k`) |
| `results.json` | Official `SWE-bench/experiments` grader summary (`resolved: 362`, `no_generation: 14`, `no_logs: 0`) |
| `metadata.yaml` | `SWE-bench/experiments` submission metadata |
| `run_manifest.json` | Sanitized run configuration, protocol flags, server snapshot, and GGUF SHA-256 |

### Reproduction

Install Inkling 2 Mini on a 12–16 GB NVIDIA Ampere+ card (now sets `RWHT128-V2D`, `--kv q8_0 --mirror-mib 2048`, `sampling: {temperature: 0.75, top_p: 0.9, top_k: 0, min_p: 0.02}`, `reasoning_budget_tokens: 8192`, and `reasoning_effort: 0.4` by default):

```sh
./setup.sh --family inkling --context 131072
```

For Pi coding-agent configuration matching this run (`strata connect pi`):

```sh
strata connect pi --model inkling-2-mini-rwht128-v2d --context 128k
```
