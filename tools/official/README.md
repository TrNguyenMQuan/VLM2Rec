# tools/official — run & audit the official VLM2Rec release

Helpers for branch `explore/official-code`. They **call** the official code from a working copy
(Kaggle: `<scratch>/work/official`, copied from `third_party/vlm2rec_anon/` by the notebooks); the repo copy is
never modified, and nothing in `src/vlm2rec/` imports it. Code carries no comments by project rule: usage and
design notes live here.

| Script | Purpose | Needs GPU |
|---|---|---|
| `prep_amazon.py` | Official Amazon preprocessing (parallel network I/O) + "Checkpoint A" stats → `prep_report_<DS>.json` | no |
| `audit_probes.py` | Runtime probes P1–P8 confirming the static review → `probes_<DS>.json` | no (P4 is device-dependent) |
| `fullrank_eval.py` | Full-ranking Stage-1 eval (direct setting), trained or vanilla → `fullrank_<DS>_<tag>.json`; `--selftest` checks the ranking maths | yes (except `--selftest`) |
| `run_stage2.py` | Official `cf_baselines/main.py` with official defaults (plug setting) → `stage2_<DS>.json` | recommended |
| `train_arm.py` | Runs the official `main.py` as one arm: `vlm2rec` (official WPCL + CRTR) or `sft` (same NT-Xent, penalty w = 1, no CRTR; D-12); logs the hash of the sampled K_u users | yes |
| `summarize.py` | All JSONs → Markdown table vs paper (`paper_targets.py`) | no |
| `paper_targets.py` | Paper numbers (arXiv:2603.17450v3, from `docs/PAPER_NOTES.md`); keys `sasrec`, `vanilla`, `sft`, `vlm2rec`, `*_plug`, `vlm2rec_plug_k1024` (few-shot figure, N@20 only, read off the chart) | no |

Notebooks: `notebooks/official/01_official_data_prep_cpu.ipynb` and `02_official_stage1_stage2_gpu.ipynb` (Kaggle,
Beauty only); guide: `docs/official_code/GUIDE_KAGGLE.md`.
Local check (no GPU): `uv run --no-project --with torch python tools/official/fullrank_eval.py --selftest`.

## prep_amazon.py

Imports the official `datasets/{preprocess_data,build_item_meta,download_img_pool}.py` from the working copy and
keeps their semantics, except:

- per-category metadata `meta_<Category>.json.gz` instead of the 3.36 GB global file;
- image-URL validation and image download run in a thread pool (`--workers 1` = official sequential);
- **URL retries** (`--url_retries`, default 3; `0` = official): the official `is_image_valid` does one GET with a
  5 s timeout and no retry, so transient errors drop items. Beauty gave 9,311 items on 2026-11-26 and 9,301 on
  2026-12-04 (13 first-pass failures). Failed URLs are re-checked with the same rule (2xx and `image/*`
  content type) after `backoff × round` seconds; the report keeps `first_pass_invalid`, `retry_rounds` and the
  final `invalid_items`;
- `--expect USERS,ITEMS,INTERACTIONS` records whether the official output matches a pinned data version;
  `official_output.sha256` and `item_meta_sha256` hash the outputs;
- "Checkpoint A" statistics (5-core + metadata join, before truncation) for the paper's dataset table;
- `--max_seq_len 0 --out_subdir processed_full` = untruncated data in its own folder (sids are renumbered).

Pinned Beauty `tail10` version: 19,757 users · 9,311 items · 137,300 interactions; reference SHA-256 of
`Beauty.txt` recorded by `VLM2Rec-Enhanced`: `54160191f4a293a9267f2657e1aaad17bd2bffeeb39d51c69eabd20c6f332273`.

## fullrank_eval.py

The official `evaluate.py` ranks the target against 100 sampled negatives; the paper reports full ranking. This
script reuses the official code (`models.VLEmbedder`, `dataset.SRDataset` prompt builders,
`utils._build_messages / process_inputs_eval / generate_item_embeddings`) and ranks all items.

- Variants (paper-comparable = `FUSION|masked|dot`): modality TEXT / VISION / FUSION (sequence embedding
  e_u^T, e_u^V or e_u^T+e_u^V against the fused item table = the paper's dropout test, Fig. 1); history mask on/off;
  dot vs cosine. Also the official-style sampled-100 metric and optional geometry (uniformity, separability).
- Trained: `--adapter_path <.../hf_model> --item_emb_dir <results/vlm_item_emb/...>`.
  Vanilla: no `--adapter_path`; the item table is generated with the official `generate_item_embeddings` and the
  base model (`--tag`), which skips generation when the table is already complete.
- `--max_users N` evaluates a fixed random subset (`--seed`, default 42) so different arms share the same users.
- Memory (T4 OOM, 2026-12-04): the official forward computes logits over the 151,936-token vocabulary at every
  position (16 histories × ~900 tokens = 4.1 GiB) although only `hidden_states[-1]` is used. Histories are encoded
  with `light_forward` (`logits_to_keep=1`); the first batch is encoded both ways and compared
  (`equivalence_check` in the JSON must be `ok`). `--official_forward` restores the original call.
- Users are encoded shortest-history first; metrics are order-independent. Progress is saved every
  `--save_every` batches to `<out_json>.partial.pt` and resumed.
- The official `VLEmbedder` loads with `device_map="auto"`: on a 2-GPU host, set `CUDA_VISIBLE_DEVICES` to one GPU.

## run_stage2.py

Reads the official defaults from `cf_baselines/run_backbone.py` (`Params` + first value of `search_space`) and
overrides per mode: `id_only` (pure ID SASRec, paper row "SASRec"), `concat` (official default `[ID ‖ W e_i]`),
`modality_only` (paper text: adapter `W e_i` only), `add`. Item embeddings are copied to
`<official>/datasets/item_emb/<DS>/<emb_name>/`. Test metrics are parsed from the official log into `--out_json`
(one record per `--label`), saved after every seed; a re-run with the same label and configuration only runs the
missing seeds (`--rerun` forces all). `--data_dir` points the loader to another processed folder
(e.g. `../datasets/processed_full/`); `--data_mode` is a tag. `--gpu_id` is passed to the official code, which sets
`CUDA_VISIBLE_DEVICES` itself.

## train_arm.py

`python train_arm.py --arm {vlm2rec,sft} --official_dir <work> --sample_log <json> <official main.py args>`.
It imports the working copy's `dataset`, `loss` and `main`, then calls `main.run_pipeline` (train, then the
`--phase` part of `evaluate.main`, e.g. `embed` = item table). Patches live in memory only:

- `dataset.SRDataset.__init__` is wrapped to write the sampled training users (mode `train`) to `--sample_log`:
  `sha256_sorted_uids` must be equal for both arms at the same `--seed` (paired K_u subset).
- `--arm sft` replaces `loss.WPCL.forward` with the same symmetric NT-Xent over 2B samples without the penalty
  (`neg + log(w)` with w = 1); checked against a transcription of the official forward with σ(β) = 0. Requires
  `--aux_loss none`; `--arm vlm2rec` requires `--aux_loss crtr`.
- Item tables are written to `results/vlm_item_emb/<DS>/wpcl_<DS>_._<id_time>/epoch_<E>/`, a path without the seed:
  use an `--id_time` that contains arm, K_u and seed (the notebook uses `<arm>_K<K>_s<seed>`).
- `--stage {all,train,embed}` (default `all` = official `run_pipeline`): `train` runs only `Trainer.train()`;
  `embed` runs only `evaluate.main` with `--phase embed` from the saved epoch-`E` adapter, in a fresh process. The
  official pipeline loads a second copy of the 3B model for the item table while the training process still holds
  the first one; on a 15 GB T4 the notebook therefore runs `train` and `embed` as two processes, and skips `train`
  when the adapter already exists.
- `--light_forward` replaces `models.VLEmbedder.forward` with the same pooling but `logits_to_keep=1` and without
  `labels` (the official forward computes full-vocabulary logits and an LM loss that never enters WPCL/CRTR). Hidden
  states, loss and gradients are unchanged; only memory drops. Recorded as `light_forward` in `--sample_log`.
- Set `CUDA_VISIBLE_DEVICES` in the shell for every GPU stage. The official code sets it from `--gpu_id` too late
  to take effect, so on a 2-GPU host `device_map="auto"` splits the model across both T4s. Training works split
  (accelerate hooks move activations), but `evaluate.main` then calls `embedder.to(device)` on the split model and
  the first forward fails in `rotary_emb` with `Expected all tensors to be on the same device ... cuda:1 ...
  cuda:0` (Kaggle 2026-12-11, vlm2rec and sft seed 42, after 265.6 / 260.3 min). The notebook trains with
  `CUDA_VISIBLE_DEVICES=<TRAIN_GPUS>` (default `0,1`: with this layout both arms finished 3 epochs, about 87 min per epoch, and saved `epoch_3` before the crash) and runs `embed` on one GPU.
  The sample log records `gpu_id` and the device count the training process saw.

## audit_probes.py

Prints `[PROBE <id>] <status> <message>` (OK / DIFF / WARN / INFO) and stores them in JSON: P1 versions and
requirements, P2 prompts (train vs item table), P3 image tokens / last token / padding, P4 WPCL β/τ registration,
P5 CRTR temperature semantics, P6 WPCL code vs paper formula, P7 Stage-1 eval protocol, P8 Stage-2 defaults.
P4 behaves differently on CPU and CUDA: run it on the training device.

## summarize.py

Reads `prep_report_<DS>[_full].json`, `probes_<DS>.json`, `fullrank_<DS>_*.json`, `stage2_<DS>.json` from
`--audit_dir` and writes a Markdown report with ours / paper / Δ, the dropout test, and N@20 relative to SASRec ID-only.

## table_probe.py
Model-free checks of downloaded item tables (`item_emb_*.pt`), run on the Mac (CPU, a few minutes for 4 Beauty tables):
- `--compare A:B`: bitwise equality and max abs difference of text / image / fused embeddings (e.g. the same Vanilla table produced on two machines).
- per-modality geometry over random item pairs: mean cosine, uniformity, effective rank of the centred table, mean norm.
- next-item kNN per modality (query = last history item or mean of history, full ranking over all items, history masked), plus the image probe after subtracting the mean image vector.
- `--ref NAME`: mean row-wise cosine of every other table to `NAME` (how far training moved each modality).
First use: Kaggle run 5 tables, `docs/official_code/results/kaggle_runs/2026-12-14_run5_commitA_s42/table_probe.json`.

## paper-v1 track (notebook 03, since 2026-12-15)
The authors updated the anonymous release to match the paper (`prompt_version: "paper-v1"`); the copy is
`third_party/vlm2rec_anon_v2/`. Notebook `notebooks/official/03_paperv1_beauty_gpu.ipynb` runs only that copy, with
its own paths (`VLM2Rec_pv1/`, run ids `{arm}_pv1_K{K}_s{seed}`) and no restore from notebook-02 outputs.
- `codever.py`: `code_version(dir)` → `paper-v1` | `anon-2611`; `official_image_prompt(dir)` reads `args.image_prompt`
  from the working copy's `main.py`; `check_table_versions` refuses item tables made by the other code version.
- `train_arm.py`: detects the version. For `paper-v1`, `--arm sft` = CE(cos(fused_seq, fused_target)/temp_cf) over the
  in-batch targets (paper Eq. 2 = official WPCL with penalty 1), no CRTR. `--selftest --official_dir <copy>` checks
  the patch against the copy's `loss.py` (both versions).
- `fullrank_eval.py`: image prompt from the copy; main key `FUSION|masked|cosine` for `paper-v1` (`--main_sim`);
  records `code_version`, `prompt_version`, `table_sha256`, `data_sha256`, `dropout_N@20_main`,
  `vision_H@20_over_random`.
- `run_stage2.py`: Stage-2 defaults come from the copy's `run_backbone.py` (`paper-v1`: max_len 10, `modality_only`;
  the trainer masks history with −inf); refuses tables of the other version unless `--allow_other_tables`;
  `--dropout_test` runs `plug_dropout_eval.py` after each seed.
- `plug_dropout_eval.py`: the paper's plug dropout test. Reloads the SASRec checkpoint and evaluates the test split
  with history items embedded from the text-only / vision-only / fused table (candidates always fused). FUSION must
  equal the run's own test metrics (`fusion_matches_test`).
- `make_smoke_data.py`: tiny `BeautySmoke` (first 48 users with ≥ 5 items, 308 items) for the notebook's smoke run.
- `gate_p0.py`: merges audit folders of several accounts and applies D-25 (pv1): BLOCKED / INCOMPLETE / STOP /
  PASS / PASS-PERFORMANCE / UNDECIDED.
- `lora_probe.py`: Mac, no GPU. For each checkpoint dir (the folder holding `hf_model/` and `wpcl_state.pt`) prints
  the LoRA update norm ‖(α/r)·B·A‖ per module type, split LM vs vision, and the raw WPCL α/β (decode with softplus).
  `uv run --no-project --with torch==2.7.0 --with safetensors --with numpy python -I tools/official/lora_probe.py <ckpt_dir> [...]`
- Checked on the Mac (2026-12-15): both selftests; Stage 2 + dropout test on `BeautySmoke` with the pv1 copy
  (CPU, FUSION = test); notebook-03 restore cell against a fake `/kaggle/input` (old `VLM2Rec_work` ignored);
  sanity script on the real Beauty data; restore with Kaggle-extracted data (no tar.gz). Not checked on the Mac: anything that loads Qwen (covered by the smoke run).
- The notebook file itself is the source of truth (it was generated once; edit the `.ipynb`).

## Diagnostic track (notebook 04, since 2026-12-16)
`notebooks/official/04_diag_pv1_kaggle.ipynb` trains no VLM. It reuses the pv1 seed-42 tables and adapters (inputs:
`V0/T1/T2_results.tar` + `handoff_pv1_*.zip`) and runs the pre-registered diagnostics of DECISIONS D-27, D-28 and
D-29 on two Kaggle accounts: `PART = "D1"` (B3 + B1 on Vanilla + Stage-2 determinism check) and `PART = "D2"`
(B1 on the VLM2Rec adapter + B2). Outputs go to `/kaggle/working/VLM2Rec_pv1_diag/`, archive
`audit_logs_pv1_diag_<PART>.zip`.
- `readout_probe.py` (B3): one forward pass per batch over the chat sequence **with** the generation prompt yields six
  image read-outs (a) `code_last` (official: `\n` after the last `<|im_end|>`), (b) `gen_prompt`, (c) `vision_end`,
  (d) `visual_mean`, (e) `official_mean` (= the image side of the official `--pooling_type mean`; the official flag
  also mean-pools text, which stays `last` here), (f) `last_visual`. Causal attention leaves
  earlier positions unchanged; the first batch checks that the prefix token ids match the code sequence and that (a)
  equals the official forward (min cosine ≥ 0.999). `--phase items` writes one official-format table per variant
  (`<tag>_img_<pool>/epoch_0/<model>/item_emb_*.pt`, 8 rows per file, `prompt_version` paper-v1, extra key
  `image_pooling`; text side copied from `--text_table_dir`, checked with `--expect_text_table_sha`; (a) is compared
  with that table's image rows, `--min_ref_cos`). `--phase users` encodes the same 2000 users as `fullrank_eval.py`
  (`select_users`, shortest first) once and ranks every variant (TEXT / VISION / FUSION against the fused table,
  VISION against the image table); `--save_user_emb` keeps text and all six image vectors (B1). `--adapter_path`
  works for trained arms. `--selftest` checks the pooling positions on synthetic sequences.
- `b3_select.py`: applies the D-28 rule (largest image kNN N@20 gain over (a), gain ≥ 0.002 and lower mean item
  cosine) to `table_probe.py` + `readout_probe.py` outputs and judges F3 (D-29: VISION direct H@20 ≥ 5 × random on
  the winner) → `b3_selection.json`.
- `penalty_probe.py` (B1): WPCL penalty of the pv1 code on saved user vectors (`readout_probe.py` or
  `fullrank_eval.py --save_user_emb`): in-batch groups of 8, cosine margins per modality, gap, penalty with α, β from
  `wpcl_state.pt` (softplus) or the init 0.5 / 0.8; reports the spread of log-penalty and the ratio of the
  penalty-path gradient to the fused-logit gradient. Uses the test split (approximation of the training pairs).
- `plug_hist_train.py` + `run_stage2.py --hist_modality {FUSION,TEXT,VISION}` (B2, D-27): trains SASRec with history
  items taken from the text / image / fused table of `--emb_dir` while candidates and targets stay fused, shared linear
  adapter (only `Emb.forward` is replaced; CE loss only). A guard checks that the fused table the official code loads
  equals `--emb_dir`. FUSION through the wrapper equals the official `main.py` bit for bit (checked on BeautySmoke,
  CPU, 2026-12-16); `--dropout_test` is allowed for FUSION only.
- `fullrank_eval.py`: user selection factored into `select_users` / `sort_users_by_length` (same order as before).
- Checked on the Mac (2026-12-16, CPU, no Qwen weights): all selftests; a tiny random Qwen2.5-VL (real tokenizer and
  processor) through `readout_probe.py` on BeautySmoke (prefix ids equal, (a) = official forward, 16 tokens per image);
  the whole notebook in a fake `/kaggle` tree with a 2048-dim tiny model, 1-epoch SASRec and one seed: restore of the 5
  input files both as archives and as Kaggle-unpacked folders, table SHAs, adapter lookup, both smokes, B3 pipeline with a
  forced winner (`--min_gain -1`: winner plug, same-session (a) control plug, `b3_tables.tar`), B2 loop and summary.

## pop_floor.py
Popularity floor for the test split (history `seq[:-1]` masked, target `seq[-1]`, full ranking over all items), with
counts taken from `seq[:-2]` (training part) and from `seq[:-1]`. Pure Python, seconds on the Mac:
`python3 -I tools/official/pop_floor.py --data <DS>.txt [--max_users 2000 --seed 42] --out <json>` (`--max_users` also
scores the same random users as `fullrank_eval.select_users`). Beauty (SHA `54160191…`): H@20 0.0253 (11.8 ×
random), N@20 0.0100; on the 2000 direct users H@20 0.027, N@20 0.0093–0.0097; `docs/official_code/results/kaggle_runs/2026-12-16_pv1_diag_merged/pop_floor_Beauty.json`.

## Research P1-MSC (notebook 05, D-31, since 2026-12-16)
- `image_pool.py`: image-side read-out for the official `VLEmbedder`. `code_last` = official last token; `visual_mean`
  = mean of the `<|image_pad|>` hidden states (padding ignored); inputs without `pixel_values` (text) always keep the
  last token. `install(models, mode, light)` replaces `VLEmbedder.forward`, so training, `generate_item_embeddings` and
  the official forward in `equivalence_check` all use it. `--selftest`.
- `train_arm.py`: `--arm msc` = SFT + `--msc_weight` × (CE_text + CE_image), each CE = CE(cos/τ) over in-batch targets
  (no extra forward pass); `--image_pool {code_last,visual_mean}`. `--stage embed|all` writes `readout.json` next to
  the item table; the sample log records `image_pool` and `msc_weight`. Selftest: weight 0 = SFT, formula, and a
  larger image-branch gradient than SFT.
- `fullrank_eval.py --image_pool`: users encoded with the same read-out; refuses a table whose `readout.json` differs.
- `p1_verdict.py`: merges notebook 05 audit folders (`stage2_<DS>_p1.json`, `sample_*.json`, `table_probe_*.json`) and
  applies D-31: (a) msc − sft ≥ 0.003 and Welch t ≥ 2 on per-encoder-seed plug means, (b) mean(FUSION − TEXT history)
  of msc > 0 and > sft → PASS / PARTIAL / FAIL / UNDECIDED; BLOCKED if paired seeds used different K_u users or a run's
  image_pool / msc_weight / code_version differs from D-31. Notebook 05 writes `stage2_<DS>_<run>_p1.json` (unique per run).
  `python3 -I tools/official/p1_verdict.py --audit_dir <d1> --audit_dir <d2> ... --out <json>`; `--selftest`.
- Checked on the Mac (2026-12-16, CPU, tiny random Qwen2.5-VL with the real processor): 2-step training for msc / sft
  (visual_mean) and sft (code_last, official forward untouched), same K_u users across arms; item table image rows equal
  an independent mean of the 16 `<|image_pad|>` states (cos 1.00000; last token 0.31), text rows equal the last token;
  direct `equivalence_check` ok; read-out mismatch refused; Stage 2 FUSION (dropout, FUSION = test) and TEXT history;
  the whole notebook 05 in a fake `/kaggle` tree.
