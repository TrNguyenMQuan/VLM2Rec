<!-- Extracted from the Phần F output of 2026-12-04_nb02_Beauty_T4_executed.ipynb (= audit_results/summary_Beauty.md of that run). GPU: Tesla T4, torch 2.14.1, transformers 4.55.0, peft 0.17.0, Stage 2 seed 42 only; Stage 1 full ranking did not finish (OOM). -->

# Official-code audit — Beauty

## 1. Data

| Stage | Users | Items | Interactions | Avg len |
|---|---|---|---|---|
| Paper table | 22363 | 12077 | 198064 | 8.9 |
| Raw 5-core file | 22363 | 12101 | 198502 | 8.88 |
| After 5-core (re-run) | 22363 | 12101 | 198502 | 8.88 |
| **Checkpoint A** (5-core + meta join) | 22363 | 12094 | 198371 | 8.87 |
| Official output (tail10 + img check + re-5-core) | 19757 | 9311 | 137300 | 6.95 |

Checkpoint A vs paper: users +0.0%, items +0.1%, interactions +0.2%.
Image URL check: {'valid': 12094, 'invalid': 0}; images: 0 missing of 9311.

## 2. Runtime probes

| Probe | Status | Message |
|---|---|---|
| P1a | INFO | versions: {'torch': '2.14.1+cu130', 'transformers': '4.55.0', 'peft': '0.17.0', 'accelerate': '1.16.0', 'qwen_vl_utils': '0.0.14', 'pandas': '2.2.3', 'PIL': '11.3.0'} |
| P1b | OK | process_vision_info supports image_patch_size |
| P1c | WARN | requirements.txt lacks ['accelerate'] although models.py uses device_map='auto' |
| P1d | OK | transformers 4.55.0 (authors tested 4.55; models.py re-registers Qwen classes in AutoModelForCausalLM) |
| P1e | OK | pandas 2.2.3 (preprocess uses groupby().apply(tail) which changes behaviour in pandas 3) |
| P2a | INFO | text history prompt: 'Describe this item title sequence in one word., 0). 63cm Long Zipper Beige+pink Wavy Cosplay Hair Wig Rw157, 1). MapofBeauty Long Wave Curly Hair Wig Full Wig for Women Long (Black), 2). MapofBeauty Cosplay Costume Long Curly Hair Wig Ladies Synthetic Wigs (White), 3). 32&quot  80cm Long Hair Heat R' |
| P2b | INFO | text target prompt (train): 'Describe this item title sequence in one word., 0). MapofBeauty 28&quot  70cm Long Curly Hair Ends Costume Cosplay Wig (Brown)' |
| P2c | DIFF | item-table text prompt at embedding time is 'one word., 0){title}' (no '. ') — differs from the train-time target prompt 'one word., 0). {title}' |
| P2d | DIFF | item-table image prompt numbers the image with the global sid '{sid})' instead of '0)' used for train-time targets |
| P2e | DIFF | paper prompt says 'Describe this item text sequence in one word, 0) t1, ...'; code uses 'title sequence', 'one word.,' and '0). ' |
| P3a | INFO | image chat prompt (head): '<\|im_start\|>system\nYou are a helpful assistant.<\|im_end\|>\n<\|im_start\|>user\nDescribe this item image sequence in one word., 0)<\|vision_start\|><\|image_pad\|><\|vision_end\|>1)<\|vision_start\|><\|image_pad\|><\|vision_end\|>2)<\|vision_start\|><\|image_pad\|><\|vision_end\|>3)' |
| P3b | OK | 16.0 visual tokens per 112x112 image (expected 16); 4 images; total tokens 106 |
| P3c | INFO | pooled last token of image prompt = '\n' (chat template ends with <\|im_end\|>\n); system prompt included: True |
| P3d | OK | tokenizer padding_side='right' (official pooling assumes right padding) |
| P4 | DIFF | on cuda: WPCL registers 0 parameters; beta/tau are plain tensors -> never optimized, w = 1 + 0.690*softplus(0.622*gap) |
| P5 | DIFF | official CRTR(temp_aux=0.1)/CRTR(temp_aux=1.0) = 10.000 (≈10 => temperature acts as a loss multiplier: softmax(s)/tau). Paper form softmax(s/tau): tau=0.1 -> 2.5646, tau=1.0 -> 0.0365 |
| P6 | DIFF | same random batch: official WPCL=11.6920 vs paper-form WPCL=4.9393 (paper w range 1.722-2.162). Official: symmetric NT-Xent over 2B, pairwise margins in logit units, cosine replaced by dot of un-normalized fused sums |
| P7 | DIFF | Stage-1 eval default num_neg_sample=100 (True) -> target vs 100 sampled negatives, not the paper's full ranking; full-ranking branch sets every target index to 0 (True) -> unusable. Use tools/official/fullrank_eval.py for paper-comparable numbers. |
| P8a | DIFF | Stage-2 default emb_fusion=['concat'] lm_embed=[True] loss=['ce'] num_negatives=[0] hidden=[128] (paper: adapter W e_i only, d=128) |
| P8b | INFO | Stage-2 fixed params: {'output_dir': './output/', 'data_dir': '../datasets/processed/', 'item_emb_root': '../datasets/item_emb/', 'batch_size': 256, 'inner_size': 256, 'max_seq_length': 50, 'num_attention_heads': 2, 'num_hidden_layers': 2, 'hidden_dropout_prob': 0.5, 'attn_dropout_prob': 0.5, 'epochs': 300, 'initializer_range': 0.02, 'layer_norm_eps': 1e-12, 'adam_beta1': 0.9, 'adam_beta2': 0.999, |
| P8c | INFO | Stage-2 registry only has SASRec (GRU4Rec/FMLP/DiffuRec of the paper are not released); history masking sets scores to 0 (not -inf) |

## 3. VLM2Rec setting (Stage 1, full ranking, FUSION|masked|dot)

| Run (tag) | paper_key | users | H@10 ours / paper (Δ) | H@20 ours / paper (Δ) | N@10 ours / paper (Δ) | N@20 ours / paper (Δ) | sampled-100 N@20 |
|---|---|---|---|---|---|---|---|

### Dropout test (N@20, masked, dot): ours / paper (Fig. 1, approx.)

| Run | TEXT | VISION | FUSION | Gap (T−V)/V |
|---|---|---|---|---|


## 4. Plug setting (Stage 2, official SASRec, full ranking)

| Label | mode | seeds | epochs run | H@10 ours / paper (Δ) | H@20 ours / paper (Δ) | N@10 ours / paper (Δ) | N@20 ours / paper (Δ) |
|---|---|---|---|---|---|---|---|
| SASRec_ID | id_only | 1 | 22 | 0.0962 / 0.0713 (+34.9%) | 0.1307 / 0.1053 (+24.1%) | 0.0574 / 0.0397 (+44.6%) | 0.0661 / 0.0483 (+36.9%) |
| VLM_Vanilla_plug_modality_only | modality_only | 1 | 79 | 0.0843 / 0.0685 (+23.1%) | 0.1240 / 0.1031 (+20.3%) | 0.0466 / 0.0374 (+24.6%) | 0.0566 / 0.0463 (+22.2%) |
| VLM_Vanilla_plug_concat | concat | 1 | 19 | 0.0972 / 0.0685 (+41.9%) | 0.1312 / 0.1031 (+27.3%) | 0.0579 / 0.0374 (+54.8%) | 0.0664 / 0.0463 (+43.4%) |

Paper keys: sasrec = ID-only SASRec row; *_plug = VLM2Rec_plug setting rows of the main table.

