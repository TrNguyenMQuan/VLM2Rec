# results/

Kết quả do notebook Colab sinh ra, lấy từ Drive `MyDrive/VLM2Rec_work/audit_results/`:

- `prep_report_<DS>.json` — notebook 01 (thống kê dữ liệu, ảnh)
- `probes_<DS>.json` — notebook 02 Phần A
- `stage2_<DS>.json` — Phần B, C, D, E (SASRec, nhiều seed)
- `fullrank_<DS>_<tag>.json` — Phần C (`vanilla`), D (`smoke`), E (`full`)
- `summary_<DS>.md` — bảng tổng hợp so với paper

Không đưa checkpoint, embedding (`*.pt`) hay ảnh vào đây.

`colab_runs/` — bản notebook **có output** của từng lần chạy (để đối chiếu, không chạy lại từ đây) và bảng tổng hợp trích từ Phần F:
- `2026-11-26_nb01_Beauty_cpu_executed.ipynb` — notebook 01, Beauty, `tail10`
- `2026-12-04_nb02_Beauty_T4_executed.ipynb` — notebook 02 trên T4: Phần 0, A, B, C (Stage 1 full ranking bị OOM; Stage 2 1 seed)
- `2026-12-04_summary_Beauty_T4.md` — bảng tổng hợp của lần chạy đó
