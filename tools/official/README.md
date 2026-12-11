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

## audit_probes.py

Prints `[PROBE <id>] <status> <message>` (OK / DIFF / WARN / INFO) and stores them in JSON: P1 versions and
requirements, P2 prompts (train vs item table), P3 image tokens / last token / padding, P4 WPCL β/τ registration,
P5 CRTR temperature semantics, P6 WPCL code vs paper formula, P7 Stage-1 eval protocol, P8 Stage-2 defaults.
P4 behaves differently on CPU and CUDA: run it on the training device.

## summarize.py

Reads `prep_report_<DS>[_full].json`, `probes_<DS>.json`, `fullrank_<DS>_*.json`, `stage2_<DS>.json` from
`--audit_dir` and writes a Markdown report with ours / paper / Δ, the dropout test, and N@20 relative to SASRec ID-only.
