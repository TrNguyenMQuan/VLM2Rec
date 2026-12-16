# CLAUDE.md — VLM2Rec reproduction

## Mission
Re-implement arXiv:2603.17450v3 "VLM2Rec: Resolving Modality Collapse in Vision-Language Models for Sequential Recommendation" (Kim et al., 2026; venue unconfirmed: v4 drops the WWW '27 line) and reproduce its reported numbers as closely as possible. Master plan: `PLAN.md` (Vietnamese).

## Language
- Talk to the user in **Vietnamese**. Code, identifiers, comments, docstrings, commit messages: English.
- User-facing docs (`PLAN.md`, `docs/STATUS.md`, `docs/SESSION_LOG.md`, `docs/DECISIONS.md`, `docs/RESULTS.md`): Vietnamese. Technical references (`docs/PAPER_NOTES.md`, `docs/REFERENCE_CODE_NOTES.md`): English.
- Definition and explain clearly the English Abbreviation

## Session protocol
**Start:** the current state is imported at the bottom of this file (`docs/STATUS.md`). Continue from its "Việc tiếp theo" unless the user says otherwise. Before touching a method detail, look it up in `docs/PAPER_NOTES.md` / `docs/REFERENCE_CODE_NOTES.md` instead of recalling it; before making a choice, check `docs/DECISIONS.md` and don't reopen CLOSED items.
**End (or after any milestone):** run `/session-end` — update `docs/STATUS.md` (keep it ≤ 60 lines), append to `docs/SESSION_LOG.md`, put new numbers in `docs/RESULTS.md`, update `docs/DECISIONS.md`, tick boxes in `PLAN.md`.

## Source-of-truth hierarchy
1. Paper: `paper/arxiv_2603.17450v3/` (TeX v3) — what the method *is*.
2. Official anonymous release: `third_party/vlm2rec_anon/` — how it was *actually run* (data prep, prompts, image size, losses, Stage 2).
3. `docs/DECISIONS.md` — how conflicts between 1 and 2 are resolved. Default rule P-1: follow the code, keep the paper version behind a `variant: code|paper` flag.

## Hard rules
- `paper/` and `third_party/` are read-only references. Never modify `third_party/`, and never import it from `src/vlm2rec/`; re-implement there (tests may transcribe reference formulas).
- Exception (branch `explore/official-code`, user-approved 2026-11-25): the official code may be *run* to audit it, but only from a working copy outside the repo (Colab `/content/work/official`, or the equivalent under `/kaggle/working` since 2026-12-11) via `tools/official/*` and `notebooks/official/*`. Do not run it on the Mac without asking.
- No number goes into `docs/RESULTS.md` without a run dir `runs/<run_id>/` holding `config.yaml` + `metrics.json` + `env.json`. Paper numbers are labelled "paper".
- Every knob where paper ≠ code is a config flag; record which value each run used.
- Deterministic preprocessing (stable sorts, fixed seeds); log content hashes of processed data.
- Mac is for light work only (see "Compute"). Never launch a > 30 min job on the Mac without asking. Final numbers come from CUDA.
- Docker on macOS has no GPU/MPS → the container (`docker/Dockerfile.cuda`) is for CUDA hosts only.
- Never commit `data/`, `artifacts/`, checkpoints, embeddings, `.env`, or API keys.
- Ask before: spending money (cloud GPU), using the user's API keys/tokens (TMDB, HF, W&B), deleting data/artifacts/runs, `git push`, creating remote repos.
- Code: No comment when coding

## Environment
- Mac: Apple M4 Pro, 24 GB unified memory, macOS 26, `uv` 0.10, Docker 29, ~255 GB free disk. No conda.
- Python 3.11 via `uv`. Pins (match authors): `torch==2.7.0`, `transformers==4.55.0`, `peft==0.17.0`, `qwen-vl-utils` (must support `process_vision_info(..., image_patch_size=14)`).
- Device order cuda > mps > cpu; on Mac export `PYTORCH_ENABLE_MPS_FALLBACK=1`. bf16 everywhere (no T4).
- Commands (fill in as they are built):
  - tests: `uv run pytest -q`
  - lint: `uv run ruff check src tests`
  - item-table probe (Mac, no GPU, a few minutes; no project venv yet): `uv run --no-project --with torch==2.7.0 --with numpy python -I tools/official/table_probe.py --data <DS>.txt --table NAME=<item_emb dir> [--ref NAME] [--compare A:B] --out <json>`
  - P0 gate (Mac, seconds): `python3 -I tools/official/gate_p0.py --audit_dir <dir> [--audit_dir <dir> ...] [--seeds 42 43 44] --out <json>`
  - LoRA / WPCL-state probe (Mac, ~1 min): `uv run --no-project --with torch==2.7.0 --with safetensors --with numpy python -I tools/official/lora_probe.py <ckpt_dir> [...]`
  - P1-MSC verdict (Mac, seconds): `python3 -I tools/official/p1_verdict.py --audit_dir <d1> [--audit_dir <d2> ...] --out <json>`
  - popularity floor (Mac, seconds): `python3 -I tools/official/pop_floor.py --data <DS>.txt [--max_users 2000] --out <json>`

## Compute: Mac (light work) + Kaggle (GPU)
Since 2026-12-11 GPU runs go to Kaggle notebooks (T4 x2).

- **Workflow:** Claude writes notebooks/scripts in the repo; the user runs them on Kaggle (the repo is public, so `git clone` needs no token). Using `kaggle.json` or `kaggle kernels push` falls under the ask-before-tokens rule.
- **Fine on the Mac:** code, unit tests, data prep, loss debugging, Stage-1 smoke test on a tiny subset (K_u=64, a few steps), Stage 2 SASRec, aggregating runs (mean, std, paired differences).
- **Too heavy for the Mac (use Kaggle; ask before running locally):** few-shot Stage 1 (est. 1.5–3 h/run), Amazon Vanilla item-table extraction (overnight), anything else likely to exceed 30 min.
- **Warn the user** whenever a plan exceeds what Kaggle can do: two separate T4s (~15 GB each, memory is not pooled), no native bf16, 12 h per session, ~30 GPU-hours per week, 20 GB in `/kaggle/working`.
- **D-18 (decided 2026-12-11):** Stage-1 training on T4 uses emulated bf16 for the Beauty K_u=1024 gate; the first run measures the time. Full-data Stage-1 runs do not fit Kaggle's 12 h limit without step-level resume.
- **Checkpoints:** every epoch (every N steps when an epoch is long): LoRA adapter only (not the base model), optimizer state, RNG state, data order, seed, config, logs. Keep the base-model cache out of `/kaggle/working`.
- **Always report commands:** list each command you ran or the user needs to run, with what it does (in Vietnamese).

## Repo map
- `PLAN.md` — phases, gates, experiment matrix, debug ladder.
- `docs/` — STATUS, SESSION_LOG, DECISIONS, RESULTS, PAPER_NOTES, REFERENCE_CODE_NOTES.
- `src/vlm2rec/{utils,data,stage1,stage2,eval,analysis}` — implementation (to be built).
- `tools/official/`, `notebooks/official/` (02 = frozen 2026-11-25 code, 03 = `paper-v1` baseline on Kaggle, 04 = pv1 diagnostics B1–B3 without VLM training, `PART` D1/D2 on two accounts, 05 = research P1-MSC, one arm × one encoder seed per Kaggle session, `ARM`/`SEED`), `docs/official_code/{GUIDE_KAGGLE,AUDIT}.md` — runs of the official release (branch `explore/official-code`); results land in `docs/official_code/results/kaggle_runs/`.
- `configs/`, `scripts/`, `tests/`, `notebooks/`, `docker/`.
- `data/`, `artifacts/`, `runs/` — local outputs (mostly gitignored).

## Key facts (details and citations in docs/)
- Reference code = the authors' updated release `paper-v1` in `third_party/vlm2rec_anon_v2/` (D-26 CLOSED 2026-12-15). The 2026-11-25 snapshot `third_party/vlm2rec_anon/` and notebook 02 are frozen history; never mix their numbers with pv1 numbers. pv1 runs: `notebooks/official/03_paperv1_beauty_gpu.ipynb`, run ids `{arm}_pv1_K{K}_s{seed}`, outputs under `VLM2Rec_pv1/`. Choices and tradeoffs: DECISIONS "Bộ lựa chọn pv1".
- Embedding = L2-normalized last-token hidden state of the final layer of Qwen2.5-VL-3B-Instruct; title and image sequences are encoded with separate prompts; fused = e^T + e^V (no re-normalization).
- Prompts (pv1): text `Describe this item text sequence in one word, 0) {title}, 1) …` (no chat template); image prompt `Describe this item image sequence in one word,` + `0)` image `1)` image … through the chat template (default system prompt, `add_generation_prompt=False`, so the pooled token is the trailing `\n`); item tables use the same `0)` form as training targets and carry `prompt_version: "paper-v1"`. Images 112×112 (16 visual tokens); right padding.
- Official preprocessing keeps only the last 10 items per user (then image check + re-5-core); the paper's stats table is pre-truncation. D-01 still open.
- Stage 1 training: one sample per user (history `seq[:-2]` → target `seq[-2]`), LoRA r16/α32/p0.2 on LM linears plus the vision-block MLPs (suffix matching; vision attention and merger frozen), AdamW 1e-5, 3 epochs, batch 8 (paper 32, D-03).
- Losses (pv1 = paper): WPCL one-directional over in-batch targets on cosine/τ, per-user margin pos − mean(neg), penalty 1 + β·softplus(α·Δ) with learnable α, β (init 0.5, 0.8; at lr 1e-5 they barely move: 0.498 / 0.798 after 384 steps); CRTR = symmetric KL of softmax(cos/τ). VLM_SFT = CE(cos/τ) (Eq. 2) = WPCL with penalty 1, no CRTR (`train_arm.py --arm sft`).
- Paper's Stage-1 numbers are full ranking; the code's Stage-1 eval uses 100 sampled negatives → we use `fullrank_eval.py` (main key `FUSION|masked|cosine` for pv1).
- Stage 2 (pv1): SASRec 2L/2H, d=128, max_len 10, dropout 0.5, CE over all items, Adam 1e-3, bs 256, patience 10 on valid N@20, `modality_only` (frozen table + linear adapter, no ID table), history masked with −inf.
- Hyperparameters: τ_WPCL 0.05, τ_CRTR 0.1, λ 0.1 (code defaults).
- P0 gate: DECISIONS D-25 (pv1), applied with `tools/official/gate_p0.py` on merged audit folders.
- Research phase (user-approved 2026-12-16; reproduction stops here): P1-MSC (D-31) = SFT + 0.5·(CE_text + CE_image) vs SFT, both with image read-out `visual_mean` (`train_arm.py --arm msc|sft --image_pool visual_mean`), Beauty K_u 1024, 3 encoder seeds each; report draft `docs/REPORT_P1.md`, deadline Friday 2026-12-18. The user has 3 Kaggle accounts.
- Stage 2 is deterministic but chaotic: a table differing at cos ≥ 0.999998 moved plug N@20 by up to 0.0046 per seed (AUDIT §3.11). Compare configurations with unpaired (Welch) statistics, not paired by SASRec seed; differences < ~0.003 over 3 seeds are noise. Popularity floor on Beauty: N@20 0.0100, H@20 0.0253.

## Current state
@docs/STATUS.md
