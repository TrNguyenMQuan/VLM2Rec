import argparse
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import codever
from fullrank_eval import (
    light_forward,
    load_item_table,
    rank_metrics,
    select_users,
    sort_users_by_length,
)

POOLS = ("code_last", "gen_prompt", "vision_end", "visual_mean", "official_mean", "last_visual")
LETTER = dict(zip(POOLS, "abcdef"))
GEN_SUFFIX = "<|im_start|>assistant\n"
TAIL = "<|im_end|>\n" + GEN_SUFFIX


def special_ids(tok):
    sp = {name: tok.convert_tokens_to_ids(t) for name, t in (
        ("im_end", "<|im_end|>"), ("image_pad", "<|image_pad|>"), ("vision_end", "<|vision_end|>"))}
    sp["tail"] = tok(TAIL, add_special_tokens=False)["input_ids"]
    return sp


def positions(ids, sp):
    n = len(ids)
    tail = sp["tail"]
    if ids[n - len(tail):] != tail:
        raise ValueError(f"sequence does not end with the generation prompt tail {tail}: {ids[-len(tail):]}")
    end = n - len(tail)
    visual = [i for i in range(end) if ids[i] == sp["image_pad"]]
    n_img = sum(1 for i in range(end) if ids[i] == sp["vision_end"])
    if ids[end - 1] != sp["vision_end"]:
        raise ValueError(f"token before the last <|im_end|> is {ids[end - 1]}, not <|vision_end|>")
    if n_img == 0 or not visual or len(visual) % n_img:
        raise ValueError(f"{len(visual)} image tokens for {n_img} images")
    return {"code_last": end + 1, "gen_prompt": n - 1, "vision_end": end - 1, "visual": visual,
            "official_mean_last": end + 1, "last_visual": visual[-1], "n_images": n_img,
            "tokens_per_image": len(visual) // n_img}


def pool_batch(hidden, input_ids, attn, sp):
    import torch
    import torch.nn.functional as F

    out = {p: [] for p in POOLS}
    meta = []
    lens = attn.sum(dim=1).tolist()
    for r in range(hidden.size(0)):
        n = int(lens[r])
        if int(attn[r, :n].sum()) != n:
            raise ValueError("attention mask is not right-padded")
        pos = positions(input_ids[r, :n].tolist(), sp)
        h = hidden[r, :n].float()
        out["code_last"].append(h[pos["code_last"]])
        out["gen_prompt"].append(h[pos["gen_prompt"]])
        out["vision_end"].append(h[pos["vision_end"]])
        out["visual_mean"].append(h[pos["visual"]].mean(dim=0))
        out["official_mean"].append(h[: pos["official_mean_last"] + 1].mean(dim=0))
        out["last_visual"].append(h[pos["last_visual"]])
        meta.append({"n_images": pos["n_images"], "tokens_per_image": pos["tokens_per_image"]})
    return {p: F.normalize(torch.stack(v), dim=-1) for p, v in out.items()}, meta


def selftest():
    import torch

    sp = {"im_end": 90, "image_pad": 91, "vision_end": 92, "tail": [90, 5, 93, 94, 5]}
    seqs = [
        [1, 2, 3, 88, 91, 91, 91, 91, 92, 90, 5, 93, 94, 5],
        [1, 7, 88, 91, 91, 91, 91, 92, 8, 88, 91, 91, 91, 91, 92, 90, 5, 93, 94, 5],
    ]
    L = max(len(s) for s in seqs)
    ids = torch.zeros(len(seqs), L, dtype=torch.long)
    attn = torch.zeros(len(seqs), L, dtype=torch.long)
    for r, s in enumerate(seqs):
        ids[r, :len(s)] = torch.tensor(s)
        attn[r, :len(s)] = 1
    hidden = torch.eye(L).unsqueeze(0).repeat(len(seqs), 1, 1)
    pooled, meta = pool_batch(hidden, ids, attn, sp)
    for r, s in enumerate(seqs):
        n = len(s)
        end = n - 5
        assert int(pooled["code_last"][r].argmax()) == end + 1
        assert int(pooled["gen_prompt"][r].argmax()) == n - 1
        assert int(pooled["vision_end"][r].argmax()) == end - 1
        vis = [i for i, t in enumerate(s) if t == 91]
        assert int(pooled["last_visual"][r].argmax()) == vis[-1]
        assert set(torch.nonzero(pooled["visual_mean"][r]).flatten().tolist()) == set(vis)
        assert set(torch.nonzero(pooled["official_mean"][r]).flatten().tolist()) == set(range(end + 2))
        assert meta[r]["tokens_per_image"] == 4
    assert meta[1]["n_images"] == 2
    bad = list(seqs[0])
    bad[-6] = 91
    try:
        positions(bad, sp)
        raise AssertionError("missing <|vision_end|> was not detected")
    except ValueError:
        pass
    print("selftest OK: pooling positions (code_last, gen_prompt, vision_end, visual_mean, official_mean, last_visual)")


def chat_pair(processor, msgs):
    a = [processor.apply_chat_template(m, tokenize=False, add_generation_prompt=False) for m in msgs]
    b = [processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
    for x, y in zip(a, b):
        if not (x.endswith("<|im_end|>\n") and y == x + GEN_SUFFIX):
            raise ValueError("chat template with generation prompt is not the code string + generation prompt")
    return a, b


def encode_images(embedder, processor, U, msgs, sp, check=False, min_cos=0.999):
    import torch

    chat_a, chat_b = chat_pair(processor, msgs)
    imgs = [U.process_vision_info(m, image_patch_size=14)[0] for m in msgs]
    inp = processor(text=chat_b, images=imgs, return_tensors="pt", padding=True, truncation=True).to(dtype=torch.bfloat16)
    dev = next(embedder.model.parameters()).device
    with torch.no_grad():
        out = embedder.model(**{k: v.to(dev) for k, v in inp.items()}, output_hidden_states=True, logits_to_keep=1)
    pooled, meta = pool_batch(out.hidden_states[-1], inp["input_ids"].to(dev), inp["attention_mask"].to(dev), sp)
    info = None
    if check:
        inp_a = processor(text=chat_a, images=imgs, return_tensors="pt", padding=True, truncation=True).to(dtype=torch.bfloat16)
        ids_a, ids_b = inp_a["input_ids"], inp["input_ids"]
        prefix_ok = all(
            ids_b[r, :int(inp_a["attention_mask"][r].sum())].tolist() == ids_a[r, :int(inp_a["attention_mask"][r].sum())].tolist()
            for r in range(ids_a.size(0)))
        if not prefix_ok:
            raise RuntimeError("token ids with the generation prompt do not start with the code token ids")
        with torch.no_grad():
            ref = embedder(dict(inp_a)).float().cpu()
        ours = pooled["code_last"].float().cpu()
        diff = (ref - ours).abs().max().item()
        cos = torch.nn.functional.cosine_similarity(ref, ours, dim=-1).min().item()
        info = {"prefix_ok": True, "max_abs_diff_code_last_vs_official": diff, "min_cos_code_last_vs_official": cos,
                "min_cos": min_cos, "status": "ok" if cos >= min_cos else "MISMATCH", "meta_first_row": meta[0]}
        if cos < min_cos:
            raise RuntimeError(f"code_last from the generation-prompt pass differs from the official forward: cos {cos}")
    return {p: v.float().cpu() for p, v in pooled.items()}, meta, info


def load_embedder(args, device):
    import torch
    from models import VLEmbedder
    from peft import PeftModel

    embedder = VLEmbedder(
        args.model_name, pooling_type="last", use_lora=False, padding_side="right", target_modules="auto",
        include_xmodal=False, use_gc=False, cache_dir=args.vlm_cache_dir,
        from_pretrained_kwargs={"torch_dtype": torch.bfloat16, "trust_remote_code": True},
    )
    embedder.to(device)
    embedder.eval()
    if args.adapter_path:
        embedder.model = PeftModel.from_pretrained(embedder.model, os.path.abspath(args.adapter_path))
    return embedder


def table_dir(root, tag, pool, model_name):
    return os.path.join(root, f"{tag}_img_{pool}", "epoch_0", model_name.replace("/", "_"))


def write_table(dst, sids, text_bf16, image_f32, pool, rows_per_file=8):
    import torch

    os.makedirs(dst, exist_ok=True)
    image_bf16 = image_f32.to(torch.bfloat16)
    for k, s in enumerate(range(0, sids.numel(), rows_per_file)):
        e = min(sids.numel(), s + rows_per_file)
        t, v = text_bf16[s:e].clone(), image_bf16[s:e].clone()
        torch.save({"sids": sids[s:e].clone(), "prompt_version": codever.PAPER_V1, "image_pooling": pool,
                    "fused_embeddings": t + v, "text_embeddings": t, "image_embeddings": v},
                   os.path.join(dst, f"item_emb_{k + 1}.pt"))


def file_sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def table_sha(tab):
    return hashlib.sha256(tab["fused_embeddings"].contiguous().numpy().tobytes()).hexdigest()


def text_items(embedder, processor, U, ds_obj, meta, batch, dev):
    import torch

    rows = []
    for s in range(0, len(meta), batch):
        titles = meta["title"].iloc[s:s + batch].tolist()
        prompts = [ds_obj.make_prompt(t, mode="target") for t in titles]
        inp = U.process_inputs(prompts, None, processor, modality="text").to(dtype=torch.bfloat16)
        with torch.no_grad():
            rows.append(light_forward(embedder, {k: v.to(dev) for k, v in inp.items()}).float().cpu())
    return torch.cat(rows)


def phase_items(args, embedder, processor, U, ds_obj, meta, sp, img_dir, device, record):
    import torch
    from tqdm import tqdm

    n_items = len(meta)
    sids = torch.tensor(meta["sid"].astype(int).tolist())
    if not torch.equal(sids, torch.arange(1, n_items + 1)):
        raise RuntimeError("item meta sids are not 1..N in order")
    if args.text_table_dir:
        ref, _ = load_item_table(os.path.abspath(args.text_table_dir))
        ref_sha = table_sha(ref)
        if args.expect_text_table_sha and ref_sha != args.expect_text_table_sha:
            raise RuntimeError(f"text table {args.text_table_dir} has fused SHA {ref_sha}, expected {args.expect_text_table_sha}")
        text = ref["text_embeddings"]
        record["text_source"] = {"table": os.path.abspath(args.text_table_dir), "fused_sha256": ref_sha}
        first = text_items(embedder, processor, U, ds_obj, meta.iloc[:args.item_batch_size], args.item_batch_size, device)
        cos = torch.nn.functional.cosine_similarity(first, text[:first.size(0)], dim=-1)
        record["text_source"]["recomputed_first_batch_min_cos"] = round(cos.min().item(), 6)
    else:
        ref = None
        text = text_items(embedder, processor, U, ds_obj, meta, args.item_batch_size, device)
        record["text_source"] = {"table": None, "computed": "official text prompt, last token"}
    image = {p: [] for p in POOLS}
    check = None
    tok_meta = None
    t0 = time.time()
    for s in tqdm(range(0, n_items, args.item_batch_size), desc="encode items (image)"):
        idx = list(range(s + 1, min(n_items, s + args.item_batch_size) + 1))
        msgs = [U._build_target_messages(i, img_dir, args.image_prompt) for i in idx]
        pooled, m, info = encode_images(embedder, processor, U, msgs, sp, check=check is None)
        if info is not None:
            check, tok_meta = info, m[0]
        for p in POOLS:
            image[p].append(pooled[p])
    image = {p: torch.cat(v) for p, v in image.items()}
    record["items"] = {"n_items": n_items, "seconds": round(time.time() - t0, 1), "equivalence_check": check,
                       "tokens": tok_meta}
    if ref is not None:
        cos = torch.nn.functional.cosine_similarity(image["code_last"], ref["image_embeddings"], dim=-1)
        record["items"]["code_last_vs_reference_image_cos"] = {"mean": round(cos.mean().item(), 6), "min": round(cos.min().item(), 6)}
        if cos.min().item() < args.min_ref_cos:
            raise RuntimeError(f"code_last image rows differ from the reference table (min cos {cos.min().item():.4f})")
    text_bf16 = text.to(torch.bfloat16)
    record["tables"] = {}
    for p in POOLS:
        dst = table_dir(args.tables_root, args.tag, p, args.model_name)
        write_table(dst, sids, text_bf16, image[p], p)
        tab, _ = load_item_table(dst)
        record["tables"][p] = {"dir": dst, "letter": LETTER[p], "fused_sha256": table_sha(tab)}
    return record


def phase_users(args, embedder, processor, U, ds_obj, sp, img_dir, device, record, data_file):
    import torch
    from fullrank_eval import equivalence_check
    from tqdm import tqdm

    users, n_all = select_users(data_file, args.max_users, args.seed)
    users = sort_users_by_length(users, ds_obj.id2title)
    tables = {}
    for p in POOLS:
        tab, _ = load_item_table(table_dir(args.tables_root, args.tag, p, args.model_name))
        tables[p] = tab
    n_items = tables[POOLS[0]]["fused_embeddings"].size(0)
    text_chunks, img_chunks = [], {p: [] for p in POOLS}
    equiv_text, check = None, None
    t0 = time.time()
    for s in tqdm(range(0, len(users), args.batch_size), desc="encode users"):
        batch = users[s:s + args.batch_size]
        prompts, msgs = [], []
        for _, seq in batch:
            _, hist_str = ds_obj.make_history_string(seq[:-1])
            prompts.append(ds_obj.make_prompt(hist_str, mode="input"))
            msgs.append(U._build_messages({"input_ids": seq[:-1]}, img_dir, args.image_prompt))
        inp_t = U.process_inputs(prompts, None, processor, modality="text").to(dtype=torch.bfloat16)
        with torch.no_grad():
            if equiv_text is None:
                equiv_text = equivalence_check(embedder, dict(inp_t))
                if equiv_text.get("status") == "MISMATCH":
                    raise RuntimeError(f"light_forward differs from the official forward on text: {equiv_text}")
            text_chunks.append(light_forward(embedder, dict(inp_t)).float().cpu())
        pooled, _, info = encode_images(embedder, processor, U, msgs, sp, check=check is None)
        if info is not None:
            check = info
        for p in POOLS:
            img_chunks[p].append(pooled[p])
    e_text = torch.cat(text_chunks)
    e_img = {p: torch.cat(v) for p, v in img_chunks.items()}
    targets = torch.tensor([seq[-1] - 1 for _, seq in users])
    hist = [[x - 1 for x in seq[:-1]] for _, seq in users]
    dev = device
    direct = {}
    for p in POOLS:
        items_f = tables[p]["fused_embeddings"].to(dev)
        items_v = tables[p]["image_embeddings"].to(dev)
        u_f = (e_text + e_img[p]).to(dev)
        res = {}
        for mod, vec, items in (("TEXT", e_text.to(dev), items_f), ("VISION", e_img[p].to(dev), items_f),
                                ("FUSION", u_f, items_f), ("VISION_vs_image", e_img[p].to(dev), items_v)):
            for sim in ("cosine", "dot"):
                res[f"{mod}|masked|{sim}"] = rank_metrics(vec, items, targets, hist, mask=True, cosine=(sim == "cosine"))
        direct[p] = {
            "letter": LETTER[p], "all": res,
            "N@20": {m: res[f"{m}|masked|cosine"]["N@20"] for m in ("TEXT", "VISION", "FUSION", "VISION_vs_image")},
            "VISION_H@20_over_random": round(res["VISION|masked|cosine"]["H@20"] / (20 / n_items), 2),
            "VISION_vs_image_H@20_over_random": round(res["VISION_vs_image|masked|cosine"]["H@20"] / (20 / n_items), 2),
        }
    record["users"] = {"n_users": len(users), "n_users_all": n_all, "seconds": round(time.time() - t0, 1),
                       "equivalence_check_text": equiv_text, "equivalence_check_image": check, "main_sim": "cosine",
                       "split": "test (history = seq[:-1], target = seq[-1])"}
    record["direct"] = direct
    if args.save_user_emb:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_user_emb)), exist_ok=True)
        torch.save({"uids": [u for u, _ in users], "targets": targets, "text": e_text.half(),
                    "image": {p: v.half() for p, v in e_img.items()}, "pools": list(POOLS)}, args.save_user_emb)
    return record


def main():
    ap = argparse.ArgumentParser(description=(
        "Image read-out variants (D-28): one forward pass over the chat sequence with the generation prompt yields six "
        "pooled image embeddings per item (table per variant, text side fixed) and per user (direct ranking)."))
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--official_dir")
    ap.add_argument("--data_name")
    ap.add_argument("--data_path", default=None)
    ap.add_argument("--model_name", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--vlm_cache_dir", default="./pretrained_vlm")
    ap.add_argument("--adapter_path", default=None)
    ap.add_argument("--phase", choices=("items", "users", "all"), default="all")
    ap.add_argument("--tag", default="vanilla_pv1")
    ap.add_argument("--tables_root", default=None, help="default <official_dir>/results/vlm_item_emb/<data_name>")
    ap.add_argument("--text_table_dir", default=None, help="official table whose text side is reused (e.g. V0 Vanilla)")
    ap.add_argument("--expect_text_table_sha", default=None)
    ap.add_argument("--min_ref_cos", type=float, default=0.99)
    ap.add_argument("--image_prompt", default=None)
    ap.add_argument("--item_batch_size", type=int, default=8)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--max_users", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save_user_emb", default=None)
    ap.add_argument("--out_json", default=None)
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    if not args.official_dir or not args.data_name or not args.out_json:
        ap.error("--official_dir, --data_name and --out_json are required (or --selftest)")

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import pandas as pd
    import torch
    from transformers import AutoProcessor

    off = os.path.abspath(args.official_dir)
    data_path = os.path.abspath(args.data_path or os.path.join(off, "datasets", "processed"))
    args.out_json = os.path.abspath(args.out_json)
    if args.save_user_emb:
        args.save_user_emb = os.path.abspath(args.save_user_emb)
    if args.text_table_dir:
        args.text_table_dir = os.path.abspath(args.text_table_dir)
    args.tables_root = os.path.abspath(args.tables_root or os.path.join(off, "results", "vlm_item_emb", args.data_name))
    version = codever.code_version(off)
    if version != codever.PAPER_V1:
        raise RuntimeError(f"{off} is {version}; readout_probe is written for paper-v1")
    if args.image_prompt is None:
        args.image_prompt = codever.official_image_prompt(off)
    os.chdir(off)
    sys.path.insert(0, off)
    import utils as U
    from dataset import SRDataset

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta = pd.read_csv(os.path.join(data_path, f"{args.data_name}_item_meta.csv"))
    meta["sid"] = meta["sid"].astype(str)
    ds_obj = SRDataset.__new__(SRDataset)
    ds_obj.id2title = dict(zip(meta["sid"], meta["title"]))
    img_dir = os.path.join(data_path, f"{args.data_name}_image_pool")
    data_file = os.path.join(data_path, f"{args.data_name}.txt")

    record = {}
    if os.path.exists(args.out_json):
        with open(args.out_json, encoding="utf-8") as f:
            record = json.load(f)
    record.update({
        "tool": "readout_probe", "tag": args.tag, "data_name": args.data_name, "model_name": args.model_name,
        "adapter_path": os.path.abspath(args.adapter_path) if args.adapter_path else None, "code_version": version,
        "image_prompt": args.image_prompt, "pools": {p: LETTER[p] for p in POOLS},
        "data_sha256": file_sha(data_file),
    })
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(args.model_name, trust_remote_code=True)
    sp = special_ids(processor.tokenizer)
    record["special_ids"] = {k: v for k, v in sp.items()}
    embedder = load_embedder(args, device)
    if args.phase in ("items", "all"):
        record = phase_items(args, embedder, processor, U, ds_obj, meta, sp, img_dir, device, record)
        tmp = args.out_json + ".tmp"
        os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(record, f, indent=1)
        os.replace(tmp, args.out_json)
    if args.phase in ("users", "all"):
        record = phase_users(args, embedder, processor, U, ds_obj, sp, img_dir, device, record, data_file)
    record["seconds_last_call"] = round(time.time() - t0, 1)
    record["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    record["versions"] = {"torch": torch.__version__}
    try:
        import peft
        import transformers

        record["versions"].update({"transformers": transformers.__version__, "peft": peft.__version__})
    except ImportError:
        pass
    tmp = args.out_json + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=1)
    os.replace(tmp, args.out_json)
    if "direct" in record:
        for p in POOLS:
            d = record["direct"][p]
            print(f"[readout] ({LETTER[p]}) {p:14s} N@20 cos TEXT {d['N@20']['TEXT']:.4f} VISION {d['N@20']['VISION']:.4f} "
                  f"FUSION {d['N@20']['FUSION']:.4f} | VISION H@20 / random {d['VISION_H@20_over_random']}")
    print(f"[readout] -> {args.out_json}")


if __name__ == "__main__":
    main()
