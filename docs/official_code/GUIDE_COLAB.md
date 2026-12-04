# Hướng dẫn chạy thử code chính thức trên Google Colab

> Nhánh: `explore/official-code` (tách từ `main`). Mục đích: **chạy code của tác giả** (`third_party/vlm2rec_anon/`) để biết nó làm được gì, chạy ra số bao nhiêu so với paper, và còn thiếu gì. Đây **chưa phải** bản tái hiện của chúng ta (bản đó nằm ở `src/vlm2rec/` theo `PLAN.md`).
> Sau khi chạy xong, dùng `docs/official_code/AUDIT.md` để đánh giá.

## 0. Tổng quan

```
Notebook 01 (CPU, miễn phí)            Notebook 02 (GPU A100/L4; T4: 0–C)
┌─────────────────────────┐            ┌────────────────────────────────────────────┐
│ tải raw Amazon + meta   │            │ 0  setup + đúng phiên bản thư viện           │
│ tiền xử lý CHÍNH THỨC   │ ── Drive ─▶│ A  probe hành vi thực tế của code           │
│ tải ảnh                 │  (tar.gz)  │ B  SASRec chỉ ID (Stage 2 chính thức)        │
│ thống kê vs paper       │            │ B2 SASRec chỉ ID trên dữ liệu không cắt      │
│ DATA_MODE tail10 | full │            │ C  VLM_Vanilla: full ranking + plug          │
└─────────────────────────┘            │ D  smoke VLM2Rec (256 user, 1 epoch)         │
                                       │ E  (tuỳ chọn) train đầy đủ 3 epoch          │
                                       │ F  bảng so sánh với paper                    │
                                       └────────────────────────────────────────────┘
```

Code gốc được **chép sang `/content/work/official`** trên Colab rồi mới chạy. Bản trong repo không bị sửa. Các script trong `tools/official/` chỉ *gọi* hàm của tác giả, và bổ sung 2 thứ code gốc không có: **đánh giá full ranking** (paper báo full ranking, còn code gốc chỉ so với 100 negative ngẫu nhiên) và **probe** kiểm tra hành vi.

| Script | Vai trò |
|---|---|
| `tools/official/prep_amazon.py` | Gọi tiền xử lý chính thức (song song phần tải mạng) + thống kê "Checkpoint A" |
| `tools/official/audit_probes.py` | Probe P1–P8: phiên bản, prompt, số token ảnh, WPCL β/τ, CRTR τ, giao thức eval, mặc định Stage 2 |
| `tools/official/fullrank_eval.py` | Đánh giá Stage 1 bằng full ranking + dropout test TEXT/VISION/FUSION + geometry; chạy được cả VLM_Vanilla |
| `tools/official/run_stage2.py` | Chạy `cf_baselines/main.py` (SASRec) với tham số mặc định của tác giả; mode `id_only / modality_only / concat` |
| `tools/official/summarize.py` | Gom JSON → bảng Markdown so với paper |

## 1. Chuẩn bị (làm một lần)

1. **Đưa nhánh lên GitHub:** `git push -u origin explore/official-code`
2. **Nếu repo private**, Colab cần token để clone:
   - GitHub → Settings → Developer settings → *Fine-grained tokens* → tạo token, chỉ cấp quyền repo `VLM2Rec`, *Contents: Read-only*.
   - Colab → biểu tượng 🔑 (*Secrets*) ở thanh trái → *Add new secret*: tên `GITHUB_TOKEN`, giá trị là token → bật *Notebook access*.
   - Repo public thì bỏ qua bước này.
3. **Google Drive** còn trống ≥ 3 GB. Mọi thứ lưu ở `MyDrive/VLM2Rec_work/`: `data/`, `audit_results/`, `checkpoints/`, `results/`, `logs/`.
4. **Colab:** notebook 01 chạy CPU (miễn phí). Notebook 02: khuyến nghị **A100** hoặc **L4**. **T4** (miễn phí, 15 GB, không có bf16 gốc → giả lập, chậm hơn, số có thể lệch nhẹ) chạy được Phần 0, A, B, B2, C với `EVAL_MAX_USERS = 2000`. Lỗi hết VRAM ở Phần C trên T4 (04/12/2026) đã được sửa (xem mục 7). Phần D/E (train) cần L4/A100.
5. **Tool lấy từ GitHub:** notebook `git clone`/`git pull` nhánh `explore/official-code` để lấy `tools/official/`. Sửa tool trên máy thì phải **commit + push** trước khi chạy lại trên Colab.

## 2. Mở notebook

- **Repo public:** mở link
  - `https://colab.research.google.com/github/TrNguyenMQuan/VLM2Rec/blob/explore/official-code/notebooks/official/01_official_data_prep_cpu.ipynb`
  - `https://colab.research.google.com/github/TrNguyenMQuan/VLM2Rec/blob/explore/official-code/notebooks/official/02_official_stage1_stage2_gpu.ipynb`
- **Repo private:** Colab → *File → Open notebook → GitHub* → tick *Include private repos* → chọn repo, nhánh `explore/official-code`, rồi chọn notebook.
- Hoặc tải file `.ipynb` trong `notebooks/official/` lên qua *File → Upload notebook*.

> Muốn lưu thay đổi của notebook: *File → Save a copy in Drive*. Notebook trong repo nên giữ nguyên làm bản gốc.

## 3. Notebook 01 — chuẩn bị dữ liệu (CPU)

| Bước | Làm gì | Kỳ vọng |
|---|---|---|
| Cấu hình | `DATASET = "Beauty"` (nên bắt đầu với Beauty: paper dùng nó cho mọi phân tích); `DATA_MODE = "tail10"` (đúng code gốc) hoặc `"full"` (không cắt) | — |
| Mount + clone | cho phép truy cập Drive | in ra commit mới nhất của nhánh |
| Cài thư viện | `pandas<3` (code gốc hỏng với pandas 3) | in phiên bản |
| Tiền xử lý | `prep_amazon.py` (~15–30 phút) | in thống kê và tiến trình tải ảnh |
| Bảng so sánh | in `paper table` / `checkpoint_A` / `official_output` | **Checkpoint A ≈ 22,363 / 12,077 / 198,064** (Beauty) |
| Lưu Drive | `data/Beauty_processed.tar.gz` (`tail10`) hoặc `data/Beauty_full_processed.tar.gz` (`full`) | ~74 MB (`tail10`, Beauty) |

Cần ghi lại: Checkpoint A có khớp paper không; `output (tail10)` (sau khi cắt 10 item) còn bao nhiêu user/item; số ảnh lỗi.

`DATA_MODE = "full"` chạy đúng hàm của tác giả với `max_seq_len=None` (không cắt, không lọc ảnh, không 5-core lại) và ghi vào `datasets/processed_full/` + `prep_report_<DS>_full.json`. Kết quả phải trùng Checkpoint A (Beauty: 22,363 / 12,094 / 198,371). Dùng cho Phần B2 của notebook 02. Thư mục riêng là bắt buộc: sid được đánh số lại, nếu dùng chung `<DS>_image_pool` thì ảnh sẽ bị lệch.

## 4. Notebook 02 — chạy Stage 1 + Stage 2 (GPU)

Chạy từ trên xuống. Thời gian: xem bảng đầu notebook (đã đo một phần trên T4 ngày 04/12/2026).

| Phần | Làm gì | Cần nhìn vào đâu | Paper (Beauty) |
|---|---|---|---|
| 0 Setup | kiểm GPU/bf16, clone, giải nén dữ liệu, cài `transformers==4.55.0 peft==0.17.0 qwen-vl-utils==0.0.14 accelerate` | không có lỗi; phiên bản đúng | — |
| A Probe | `audit_probes.py` | các dòng `[PROBE ..] OK/DIFF/WARN` | — |
| B SASRec ID | `run_stage2.py --mode id_only`, 5 seed | bảng từng seed + `mean±std` cuối output | .0713 / .1053 / .0397 / **.0483** |
| B2 SASRec ID, dữ liệu không cắt | `run_stage2.py --data_dir ../datasets/processed_full/ --data_mode full` (cần notebook 01 `DATA_MODE="full"`) | so với Phần B và paper | **.0483** |
| C Vanilla | `fullrank_eval.py` (không adapter) rồi plug với 2 mode | dòng `equivalence check ... 'ok'`; `main` (FUSION, masked, dot), `dropout`, `sampled100`; plug: `modality_only` vs `concat` | Stage 1 **.0442**; plug **.0463** |
| D Smoke | `main.py` của tác giả: `--data_sample_K 256 --epochs 1 --phase embed` | có chạy hết không, loss có giảm không, thời gian/bước, VRAM | (không so số) |
| E Full (tuỳ chọn) | `RUN_FULL=True`: 3 epoch, batch 8 | Stage 1 & plug | Stage 1 **.0784**; plug **.0728** |
| F Tổng hợp | `summarize.py` | bảng Markdown `summary_Beauty.md` | — |

Mẹo:
- `EVAL_MAX_USERS = 2000` (mặc định, hợp với T4) cho số dao động hơn; bản cuối để so với paper hãy dùng `0` (toàn bộ user) trên L4/A100.
- `STAGE2_SEEDS = "42 43 44 45 46"` là mặc định (5 seed như paper). Kết quả lưu sau mỗi seed; chạy lại chỉ chạy các seed còn thiếu (`--rerun` để chạy lại hết).
- Runtime ngắt: chạy lại Phần 0 (tự chép bảng item từ Drive về) rồi chạy lại cell đang dở; `fullrank_eval.py` chạy tiếp từ `<out_json>.partial.pt`.
- Phần E: trainer của tác giả **không resume được**. Nếu runtime ngắt giữa chừng, phải chạy lại Phần 0 rồi Phần E. Checkpoint epoch 1 vẫn còn trên Drive và có thể đem đi đánh giá.

## 5. Đưa kết quả về repo và đánh giá

1. Trên Drive, tải `MyDrive/VLM2Rec_work/audit_results/` gồm `prep_report_*.json`, `probes_*.json`, `fullrank_*.json`, `stage2_*.json`, `summary_*.md`. **Không** tải checkpoint.
2. Chép vào `docs/official_code/results/` trên nhánh này → commit.
3. Mở `docs/official_code/AUDIT.md` và điền mục 3–5, hoặc nói với Claude: *"đọc docs/official_code/results và cập nhật AUDIT.md + DECISIONS.md"*.

## 6. Lỗi thường gặp

| Lỗi | Nguyên nhân | Cách xử lý |
|---|---|---|
| `process_vision_info() got an unexpected keyword argument 'image_patch_size'` | qwen-vl-utils cũ | `pip install qwen-vl-utils==0.0.14` |
| `ValueError: ... is already used by a Transformers model` | sai bản transformers (`models.py` đăng ký lại lớp Qwen) | `pip install transformers==4.55.0` |
| `... requires accelerate` | `device_map="auto"` cần accelerate (requirements của tác giả thiếu) | `pip install accelerate` |
| `KeyError: 'user_id'` khi tiền xử lý | pandas 3 đổi hành vi của `groupby().apply` | `pip install "pandas<3"` |
| `FileNotFoundError: .../<sid>.jpg` | thiếu ảnh | chạy lại notebook 01 (ảnh đã có sẽ được bỏ qua) |
| HTTP 403/429 khi tải ảnh | tải quá nhanh | giảm `WORKERS` xuống 4–8 rồi chạy lại |
| `CUDA out of memory` ở `fullrank_eval.py` ("Tried to allocate 4.11 GiB", `lm_head`) | code gốc tính logits toàn bộ từ vựng ở mọi vị trí | đã sửa (mục 7); nếu vẫn OOM: giảm `EVAL_BATCH` xuống 4 |
| `CUDA out of memory` khi train (Phần D/E) | GPU nhỏ / batch lớn | dùng L4/A100; hoặc giảm `SMOKE_BATCH`/`FULL_BATCH` (ghi lại vào AUDIT) |
| GPU là T4 | T4 không có bf16 gốc (giả lập, chậm) | Phần 0–C chạy được; train (D/E) cần L4/A100 |
| `equivalence check ... MISMATCH` | bản transformers khác làm `logits_to_keep` đổi kết quả | chạy lại với `--official_forward` (và `EVAL_BATCH = 4`) |
| `item table has N rows but ... has M items` | bảng item dở dang hoặc của bản dữ liệu khác | xoá thư mục bảng item (cả bản trên Drive `results/`) rồi chạy lại |
| Lỗi lạ ở torch mới của Colab | Colab dùng torch mới hơn bản 2.7 của tác giả | chạy cell tuỳ chọn cài `torch==2.7.0` → *Runtime → Restart* → chạy lại từ Phần 0 |
| Clone thất bại (repo private) | thiếu secret `GITHUB_TOKEN` | xem mục 1.2 |

## 7. Bản sửa ngày 04/12/2026 (sau lần chạy T4)

Lần chạy T4 ngày 04/12 (bản có output: `docs/official_code/results/colab_runs/`) gặp 3 vấn đề, đã sửa như sau:

| Vấn đề | Nguyên nhân | Sửa |
|---|---|---|
| Phần C hết VRAM khi encode lịch sử user | `VLEmbedder.forward` của tác giả gọi trọn forward của Qwen → tính logits 151,936 từ ở mọi vị trí (4.1 GiB với 16 user × ~900 token), dù chỉ dùng hidden state cuối | `fullrank_eval.py` encode user bằng `light_forward` (`logits_to_keep=1`); hidden state không đổi. Batch đầu chạy cả 2 cách và so (`equivalence_check`). Thêm: sắp user từ ngắn đến dài, `expandable_segments`, `EVAL_BATCH` tự chọn 8 trên T4, lưu tiến độ `.partial.pt`, chép bảng item lên Drive ngay khi sinh xong |
| Chỉ có 1 seed; output plug bị cắt mất phần `mean` | `STAGE2_SEEDS = "42"`; `tail -n 8` chỉ còn phần `std` | Mặc định 5 seed; `run_stage2.py` lưu sau mỗi seed, dùng lại seed đã có, in bảng gọn ở cuối (`tail -n 15`) |
| SASRec ID trên `tail10` cao hơn paper ~37% | nghi do dữ liệu (paper thống kê trên dữ liệu chưa cắt) | `prep_amazon.py --max_seq_len 0 --out_subdir processed_full` (notebook 01 `DATA_MODE="full"`) + Phần B2 ở notebook 02 |

Đã kiểm tra trên máy (không chạy code tác giả): `light_forward` cho embedding giống hệt từng bit với forward kiểu gốc trên một Qwen2.5-VL tí hon (transformers 4.55, input chữ và ảnh); logic dùng lại seed và bảng tổng hợp chạy đúng trên dữ liệu giả; selftest xếp hạng OK.

