# Snapshot `paper-v1` of the anonymous VLM2Rec release

- Source: `https://anonymous.4open.science/api/repo/VLM2Rec/file/<path>`, fetched 2026-12-15 (file-by-file; the API exposes no commit id or timestamp).
- 13 files differ from `third_party/vlm2rec_anon/` (snapshot 2026-11-25): `README.md`, `dataset.py`, `evaluate.py`, `loss.py`, `main.py`, `train.py`, `utils.py`, `cf_baselines/run_backbone.py`, `cf_baselines/trainer.py`, `cf_baselines/model/abstract_model.py` (plus unchanged-content refetches of `metrics.py`, `models.py`, `requirements.txt`). The other 12 files were fetched by path and are byte-identical to the 2026-11-25 snapshot.
- The API listing of `cf_baselines/` and `datasets/` failed (`not_connected`); the README file tree and all imports reference only these 25 files.
- `SHA256SUMS` hashes the 25 files. Diff and notes: `docs/official_code/upstream_2026-12-15/` (local docs).
- Read-only reference. Never edit; never import from `src/vlm2rec/`. Run it only from a working copy outside the repo (notebook 03 on Kaggle).
