# Inkling 2 Mini + Pi 1.11.0 Configuration Tweaks for SWE-bench Verified

This note documents verified `pi-coding-agent 1.11.0` + `PolyStrata 0.1.66` (`inkling2_rwht128_v2_d_12p0g.gguf`) configuration findings discovered during long multi-turn agentic coding experiments, along with the exact clean config and A/B benchmark plan for **SWE-bench Verified**.

---

## 1. Executive Summary

While benchmarking `strata/inkling-2-mini-prod` across multi-hour agentic coding sessions, we uncovered **one silent Pi configuration bug** and **two runaway failure modes** (intra-turn `stop=length` thinking starvation and inter-turn compaction amnesia driven by 24K–32K thinking turns):

1. **Silent Bug (`compat.extraBody` is ignored in Pi 1.11.0):** In `@earendil-works/pi-ai`'s `openai-completions.js`, `compat.extraBody` is **never read**. Only top-level `samplingParams` (and `samplingParamsByThinkingLevel`) is merged into the outgoing request body. Any `models.json` that put `temperature: 0.6, top_p: 0.9, top_k: 0, min_p: 0.05` under `compat.extraBody` was actually falling back to PolyStrata's server defaults (`/props`: `temperature: 1.0, top_p: 0.95`, no `min_p`).
2. **Unbounded thinking starves tool calls and triggers repeated compactions:** Without a separate reasoning cap, thinking and tool calls share `maxTokens: 32768`. Because `openai-completions.js` replays historical `reasoning_content` verbatim (and PolyStrata's `chat_template` injects it back inside `<|content_thinking|>...<|end_message|>`), 24K–32K thinking turns rapidly fill the 96K compaction threshold, wipe out inspected files/tracebacks, and cause `stop=length` turns with truncated `bash({})` calls.
3. **PolyStrata 0.1.66 natively enforces `thinking_budget_tokens`:** Verified behaviorally — when `compat.thinkingTokenBudgetField: "thinking_budget_tokens"` is enabled in Pi alongside `thinkingBudgets` in `settings.json`, PolyStrata cleanly closes `<|content_thinking|>` at the budget (injecting `"\n\nI have thought about this long enough; time to give my answer."`) and leaves the remaining `maxTokens` headroom guaranteed for the tool call or final answer.
4. **Avoid `repeat_penalty` / `frequency_penalty` on agentic tool-calling:** Although active on PolyStrata 0.1.66, testing `repeat_penalty: 1.05` + `frequency_penalty: 0.1` coincided with a dropped `<|end_message|>` delimiter (leaking `<|message_model|>bash<|content_invoke_tool_json|>` as plain text) and risks corrupting verbatim `edit` patches. Keep penalties off (`0` / omitted).

In our multi-turn A/B check, enabling the clean config eliminated 25K–32K thinking bombs, eliminated tool-call starvation and malformed tool framing (`100%` clean `toolUse` turns before ceiling), and cut runaway failure latency by **6×–13×** (`215m → 16m` and `119m → 19m`).

---

## 2. Behavioral Verification Matrix (`PolyStrata 0.1.66`)

Because PolyStrata's OpenAI-compatible server silently ignores unknown JSON fields (`HTTP 200`), every parameter below was verified **behaviorally** under greedy decoding (`temperature: 0.0, seed: 42`) rather than relying on status codes alone:

| Parameter / Feature | Verified Status on `PolyStrata 0.1.66` | Notes & Evidence |
|---|---|---|
| `thinking_budget_tokens` / `thinking_token_budget` / `thinking_budget` | **Active (all 3 aliases work)** | On `"Factor 10403 into two primes"` (`max_tokens: 120`, `medium`): `budget=8/24/64` capped `reasoning_content` at `91/147/212` chars and returned `10403 = 101 × 103`; `budget=None` hit `finish_reason=length` with empty content (`rc_len=293, ct=''`). |
| `reasoning_effort` (string or float `0.0..0.99`) | **Active** | Raw `chat_template` maps `none=0.0, minimal=0.1, low=0.2, medium=0.7, high=0.9, xhigh/max=0.99`, while PolyStrata's server (`inkling_template_kwargs`) maps `"medium"` → `0.4` and defaults Q3/Q4/`RWHT128-V2D` to `0.4` (`"low"` for Q2). Any numeric float in `[0.0, 0.99]` is also accepted (verified `0.0` → `rc_len=0`, `0.4` → `rc_len=106`). |
| `repeat_penalty` / `repetition_penalty` | **Active (strong)** | Broke forced greedy repetition at `1.8`, **but** `1.05` + `frequency_penalty: 0.1` broke `<\|end_message\|>` tool framing on long turns. **Recommend omitting.** |
| `frequency_penalty` / `presence_penalty` | **Active** | Measurably altered greedy output at `2.0`. **Recommend omitting** (or testing only very mild `presence_penalty: 0.05` in a separate ablation). |
| `dry_multiplier` | **Ignored** | No observable effect at `1.5`. |
| Omitting historical `reasoning_content` | **Accepted by template** | Multi-turn history without `reasoning_content` returns `HTTP 200` and accurate answers. *Note:* Pi 1.11.0's `compat.supportsReasoningReplay` is Bedrock-only — `openai-completions.js` always replays reasoning unless stripped by a Pi `context` extension. |

---

## 3. Recommended Clean Zero-Extension Configuration

### `~/.pi/agent/models.json` (under `providers.strata.models[0]`)
```json
{
  "id": "inkling-2-mini-prod",
  "name": "Inkling 2 mini (RWHT128-V2D Prod)",
  "reasoning": true,
  "input": ["text", "image"],
  "contextWindow": 131072,
  "maxTokens": 16384,
  "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 },
  "samplingParams": {
    "temperature": 0.75,
    "top_p": 0.9,
    "top_k": 0,
    "min_p": 0.02
  },
  "compat": {
    "supportsReasoningEffort": true,
    "thinkingTokenBudgetField": "thinking_budget_tokens"
  }
}
```

### `~/.pi/agent/settings.json`
```json
{
  "thinkingBudgets": {
    "minimal": 1024,
    "low": 4096,
    "medium": 8192,
    "high": 12288
  },
  "compaction": {
    "enabled": true,
    "modelOverrides": {
      "strata/inkling-2-mini-prod": {
        "reserveTokens": 32768,
        "keepRecentTokens": 12288
      }
    }
  }
}
```

### Optional Generic Harness Hygiene (`AGENTS.md` / system rules)
- **Targeted file reads:** Use line ranges or `grep`/short slices rather than repeatedly dumping 1,000-line files into context.
- **Reproduce before refactoring:** Run a minimal failing test before editing production code.
- **Externalize scratch notes outside the repo:** On SWE-bench Verified, write multi-step debugging notes to `/tmp/notes.md` (not inside the git worktree) so scratch files survive compaction without polluting `git diff`.

---

## 4. Why This Should Improve SWE-bench Verified Over `@96K` Defaults

Unlike raw weight-space synthesis (which hits Inkling 2 mini's domain synthesis ceiling), SWE-bench Verified consists of Python repository debugging and patch generation — squarely inside a 12B coding/reasoning model's capability band, where **execution reliability, context retention, and tool-call hygiene** dominate pass rate:

1. **Controlled sampling entropy actually takes effect (`temp=0.75, top_p=0.9, min_p=0.02` vs. `1.0 / 0.95`):** Fixing the dead `compat.extraBody` key reduces hallucinated identifiers, broken JSON tool arguments, and subtle off-by-one edits, while staying warm enough to prevent deterministic multi-turn loops observed at `temp=0.6, min_p=0.05` (see Section 6).
2. **Guaranteed tool-call headroom & ~3× slower context burn (`thinking_budget_tokens: 8192` inside `maxTokens: 16384`):**
   - Prevents thinking from starving `edit`/`write`/`bash` calls (`stop=length` with empty arguments).
   - Caps worst-case per-turn thinking bloat at `8K` instead of `25K–32K`, fitting ~2–3× more *read → test → patch* iterations before triggering compaction at ~96K–98K tokens (`131K - 32K`).
   - Cuts tail per-turn wall-clock latency by ~3×, helping instances finish comfortably inside SWE-bench step/time limits.
3. **Balanced post-compaction recall (`keepRecentTokens: 12288`):** Paired with the `8K` thinking cap, keeping `12K` recent tokens preserves the latest failing traceback and edits verbatim across compaction without replaying dozens of stale loop turns verbatim (which happened at `keepRecentTokens: 24576` during Plan 1 testing).
4. **Clean literal code edits (zero repetition penalties):** Omitting `repeat_penalty` and `frequency_penalty` preserves exact `<|end_message|>` tool framing and exact `oldText` matching in `edit` calls where repeated variable names, indentation, and boilerplate are mandatory.

---

## 5. Suggested SWE-bench Verified Benchmark Matrix

Run a paired slice (e.g., 30–50 deterministic SWE-bench Verified instances, then full 500 if the slice wins cleanly) comparing:

| Arm | `samplingParams` | `maxTokens` | `thinking_budget_tokens` | `reasoning_effort` | `keepRecentTokens` | Purpose |
|---|---|---:|---:|---|---:|---|
| **A (Old Default)** | *(dead `extraBody` → server `1.0 / 0.95`)* | `32768` | none | `medium` (`0.4` in server) | `16384` | Historical `@96K` baseline |
| **B (Clean Config, initial)** | `temp=0.6, top_p=0.9, top_k=0, min_p=0.05` | `16384` | `8192` | `medium` (`0.4` in server) | `24576` | Initial candidate (Plan 1) |
| **B2 (Production Default)** | `temp=0.75, top_p=0.9, top_k=0, min_p=0.02` | `16384` | `8192` | `medium` (`0.4` in server) | `12288` | **Validated full-500 winner (now default in PolyStrata)** |
| **C (Higher Budget)** | same as B | `20480` | `12288` | `medium` (`0.4` in server) | `24576` | Check if hard SWE-bench issues benefit from 12K thinking headroom |
| **D (Mid Effort)** | same as B + `"reasoning_effort": 0.45` (`supportsReasoningEffort: false`) | `16384` | `8192` | `0.45` (numeric) | `24576` | Test whether lowering effort from `0.7` → `0.45` reduces CoT spillover into `<\|content_text\|>` |

### Diagnostics to Log Alongside Resolved Rate
- **Resolved rate (%)** and paired win/loss breakdown (A-only vs. B-only solves)
- **`stopReason === "length"` turn count** and **empty/malformed tool-call rate**
- **`edit` tool mismatch / retry rate**
- **Compactions per instance** and **turns before first compaction**
- **Median & p95 output tokens per turn** (confirm thinking caps at `~8.2K` without spilling into `text`)
- **Wall-clock time per instance** (and per resolved instance)

### Optional Next Step (If CoT Spillover Still Shows Up on Hard Instances)
If Arm B still exhibits turns where thinking hits `8,192` and spills circular reasoning into `<|content_text|>` (hitting `16,384` `stop=length`), Pi 1.11.0 supports a lightweight extension (`~/.pi/agent/extensions/loop-guard.ts`) using:
- `message_update` + `ctx.abort()` for mid-stream 12-gram repetition abort,
- `turn_end` + `context_edit` to drop aborted/truncated dumps from context, and
- `context` to strip `reasoning_content` from older oversized (>4K) assistant turns while keeping short turns intact for PolyStrata's RAM KV-cache prefix reuse.

---

## 6. Empirical SWE-bench Verified Validation (2026-12-30 – 2026-12-31)

All runs below used `PolyStrata 0.1.66` serving `inkling2_rwht128_v2_d_12p0g.gguf` (`131,072` context, `total_slots=1`, single RTX 3080 Ti 12 GB), `mini-swe-agent` bash-only prompts (`swebench.yaml`, `max_turns=250`, `bash_timeout=120s`), strict Docker `--network none` isolation, warm-KV `@96K` compaction (`max_compactions=3`), and official `swebench 5.0.2` Docker grading.

| Experiment | Sample | Config | Resolved | Submitted | Wall Time | Diagnostics |
|---|---|---|---:|---:|---:|---|
| **Plan 1 (Arm B)** | `n=18` hard high-context (`Blocks 1–2` of `powered-compaction-26forks.json`, `seed=20261222`) | `T=0.6, min_p=0.05, keepRecent=24576` | **`10/18` (`55.6%`)** raw; **`9/18` (`50.0%`)** conservative vs `ctrl_128k` `8.3%` (`p_2s=0.0039` / `0.0078`) and `compact_96k` `30.6%` (`p_2s=0.0469` / `0.148`) | `13/18` (`72.2%`) | `5.06 h` (`16.9 m/task`) | `0` `stop=length`, `0` malformed/empty tools; all `5/5` non-submitting tasks entered deterministic multi-turn loops that survived compaction because `keepRecent=24576` replayed `5–53` loop turns verbatim. |
| **Follow-up Part 1 (Arm B2)** | The exact `5/5` deterministic-loop tasks from Plan 1 (`0/10` `ctrl`, `0/10` `cmp96`, `0/5` Arm B) | `T=0.75, min_p=0.02, keepRecent=12288` | **`2/5` (`40.0%`)** (`django__django-12663`, `django__django-14351`) | **`5/5` (`100%`)** | **`0.92 h`** (`11.1 m/task`, **`4.0×` faster** than `3.67 h` under Arm B) | **`5/5` loops eliminated** with zero harness edits; `2` compactions (`99.5%` warm-KV hit), `0` `stop=length`, `0` malformed tools. |
| **Follow-up Part 2 (Arm B2 `P_fast` guard)** | `n=8` systematic baseline-passing `<96K` tasks across 4 repos | `T=0.75, min_p=0.02, keepRecent=12288` | **`7/8` (`87.5%`)** (passed non-regression guard) | **`8/8` (`100%`)** | **`0.39 h`** (`2.93 m/task` vs `9.80 m/task` baseline, **`3.35×` faster**) | `0` loops, `0` compactions, `0` `stop=length`, `-64.6%` cumulative prompt tokens, `67.4 eff tok/s`. |

**Decision:** Promoted **Arm B2** (`temperature=0.75, top_p=0.9, top_k=0, min_p=0.02`, `maxTokens=16384`, `thinking_budget_tokens=8192`, `reasoning_effort="medium"` [`0.4` in PolyStrata server], `reserveTokens=32768`, `keepRecentTokens=12288`) as the clean zero-extension production config for the full 500-task SWE-bench Verified pass — and wired it as the default Inkling 2 Mini configuration in `terminal/setup.py`, `engine/metal/setup_mac.py`, `terminal/serve/`, and `strata connect pi`.

---

## 7. Full 500-Task SWE-bench Verified Validation (2026-12-31 – 2027-01-02)

Full artifacts and predictions are packaged in [`docs/bench-results/2027-01-02-community-rtx-3080-ti-inkling-2-mini-rwht128-v2d-swebench-t075/`](bench-results/2027-01-02-community-rtx-3080-ti-inkling-2-mini-rwht128-v2d-swebench-t075/README.md).

- **Protocol:** `SWE-bench/SWE-bench_Verified` (`test`, all `500` instances), `pass@1`, uniform Arm B2 config across all 500 tasks, official `mini-swe-agent 3.1.0` `swebench.yaml` bash-only scaffold (`max_turns=250`, `bash_timeout=120 s`), zero harness loop hacks, zero selective retries, zero hints, `--network none` verified on `500 / 500` containers, official `swebench 5.0.2` Docker grading.
- **Model & hardware:** Identical single `RTX 3080 Ti 12 GB` + `PolyStrata 0.1.66` + `Inkling-2-Mini-RWHT128-V2D.gguf` (`12.00 GiB`, `--max-context 131072 --kv q8_0 --mirror-mib 2048`, no drafter) as the `2026-12-23` baseline.

### Headline Comparison vs. `2026-12-23` Baseline (`n = 500` Paired)

| Metric | `2026-12-23` Baseline | **Arm B2 (`2027-01-02`)** | Delta |
|---|---:|---:|---:|
| **Resolved** | `317 / 500` (`63.40%`) | **`362 / 500` (`72.40%`)** | **`+45` tasks (`+9.00 pp`)** |
| **95% Wilson CI** | `[59.09%, 67.51%]` | **`[68.32%, 76.14%]`** | Exact McNemar **`p = 1.19 × 10⁻⁴`** (`χ²_cc = 14.56`) |
| **Paired Outcomes** | — | **`89W / 44L`** | `273` both-pass / `94` both-fail |
| **Clean Submissions** | `335 / 500` (`67.00%`) | **`485 / 500` (`97.00%`)** | **`+30.00 pp`** (`486` applied cleanly) |
| **Total Wall Time** | `131.06 h` (`15.73 m/task`) | **`45.41 h` (`5.45 m/task`)** | **`2.89×` faster (`-85.65 h`)** |
| **Cumulative Prompt Tokens** | `3,120.8M` | **`467.0M`** (`97.74%` KV hit) | **`-85.0%`** |
| **Effective Decode Speed** | `50.2 tok/s` | **`59.26 tok/s`** | **`+18.0%`** (`34.6` mean turns vs `113.9`) |
| **Runtime Health** | `3` HTTP retries | **`0` retries, `0` grade/infra errors** | `45` compactions, `13` `stop=length` turns (`0.075%`), `0` malformed tools |

### Per-Repository Paired Breakdown

| Repository | `n` | Arm B2 | Baseline | Delta | Wins / Losses |
|---|---:|---:|---:|---:|---:|
| `django/django` | 231 | **171 (`74.03%`)** | 151 (`65.37%`) | **`+20` (`+8.66 pp`)** | `39W / 19L` |
| `sympy/sympy` | 75 | **52 (`69.33%`)** | 41 (`54.67%`) | **`+11` (`+14.67 pp`)** | `18W / 7L` |
| `sphinx-doc/sphinx` | 44 | **29 (`65.91%`)** | 25 (`56.82%`) | **`+4` (`+9.09 pp`)** | `9W / 5L` |
| `matplotlib/matplotlib` | 34 | **25 (`73.53%`)** | 20 (`58.82%`) | **`+5` (`+14.71 pp`)** | `8W / 3L` |
| `scikit-learn/scikit-learn` | 32 | 26 (`81.25%`) | 28 (`87.50%`) | `-2` (`-6.25 pp`) | `1W / 3L` |
| `astropy/astropy` | 22 | **16 (`72.73%`)** | 14 (`63.64%`) | **`+2` (`+9.09 pp`)** | `6W / 4L` |
| `pydata/xarray` | 22 | **19 (`86.36%`)** | 15 (`68.18%`) | **`+4` (`+18.18 pp`)** | `4W / 0L` |
| `pytest-dev/pytest` | 19 | 15 (`78.95%`) | 15 (`78.95%`) | `0` (`0.00 pp`) | `2W / 2L` |
| `pylint-dev/pylint` | 10 | **4 (`40.00%`)** | 3 (`30.00%`) | **`+1` (`+10.00 pp`)** | `1W / 0L` |
| `psf/requests` | 8 | 3 (`37.50%`) | 3 (`37.50%`) | `0` (`0.00 pp`) | `0W / 0L` |
| `mwaskom/seaborn` | 2 | 1 (`50.00%`) | 1 (`50.00%`) | `0` (`0.00 pp`) | `1W / 1L` |
| `pallets/flask` | 1 | 1 (`100.00%`) | 1 (`100.00%`) | `0` (`0.00 pp`) | `0W / 0L` |
| **Total** | **500** | **362 (`72.40%`)** | **317 (`63.40%`)** | **`+45` (`+9.00 pp`)** | **`89W / 44L`** |

### Ending Modes (`n = 500`)

- `submitted`: `485` (`97.0%`) — `361` resolved (`74.4%`)
- `context_limit_128k`: `8` (`1.6%`) — `0` resolved
- `turn_limit_250`: `6` (`1.2%`) — `0` resolved
- `repeated_format_error`: `1` (`0.2%`) — `1` resolved (valid `/testbed` diff)
