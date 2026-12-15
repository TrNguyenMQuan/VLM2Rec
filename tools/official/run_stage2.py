#!/usr/bin/env python3

import argparse
import ast
import glob
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import codever

MODES = ("id_only", "concat", "modality_only", "add")
SHOW = ("H@10", "H@20", "N@10", "N@20")
DEFAULT_DATA_DIR = "../datasets/processed/"


def read_official_defaults(run_backbone_py):
    tree = ast.parse(open(run_backbone_py, encoding="utf-8").read())
    params, space = {}, {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "Params":
            for st in node.body:
                if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name):
                    params[st.target.id] = ast.literal_eval(st.value)
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "search_space" for t in node.targets):
            space = ast.literal_eval(node.value)
    if not params or not space:
        raise RuntimeError("could not parse Params/search_space from run_backbone.py")
    merged = dict(params)
    merged.update({k: v[0] for k, v in space.items()})
    return merged


def link_embeddings(emb_dir, dst):
    src_files = sorted(glob.glob(os.path.join(emb_dir, "item_emb_*.pt")))
    if not src_files:
        raise FileNotFoundError(f"no item_emb_*.pt in {emb_dir}")
    os.makedirs(dst, exist_ok=True)
    existing = glob.glob(os.path.join(dst, "item_emb_*.pt"))
    if len(existing) != len(src_files):
        for f in existing:
            os.remove(f)
        for f in src_files:
            shutil.copy2(f, dst)
    return len(src_files)


def table_prompt_versions(emb_dir):
    import torch

    return [torch.load(f, map_location="cpu", weights_only=True).get("prompt_version")
            for f in sorted(glob.glob(os.path.join(emb_dir, "item_emb_*.pt")))]


def run_dropout(cf, p, log_path, emb_dir, out_json, test_metrics):
    ckpt = log_path[:-4] + ".pt"
    if not os.path.exists(ckpt):
        print(f"[stage2] dropout test skipped: checkpoint {ckpt} not found", flush=True)
        return None
    q = dict(p, output_dir="./output_dropout/", checkpoint_path=ckpt)
    cmd = [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "plug_dropout_eval.py")]
    for k, v in q.items():
        cmd += [f"--{k}", str(v)]
    cmd += ["--dropout_emb_dir", emb_dir, "--dropout_out", out_json]
    subprocess.run(cmd, cwd=cf, check=True)
    with open(out_json, encoding="utf-8") as f:
        res = json.load(f)
    res["fusion_matches_test"] = all(abs(res["FUSION"][k] - test_metrics[k]) <= 1e-4 for k in ("H@20", "N@20"))
    if not res["fusion_matches_test"]:
        print(f"[stage2] WARNING dropout FUSION {res['FUSION']} != test {test_metrics}", flush=True)
    return {k: res[k] for k in ("TEXT", "VISION", "FUSION", "gap_pct", "fusion_matches_test")}


def dropout_summary(per_seed):
    rows = [r["dropout"] for r in per_seed if r.get("dropout")]
    if not rows:
        return None
    mean = {m: statistics.mean(r[m]["N@20"] for r in rows) for m in ("TEXT", "VISION", "FUSION")}
    mean["gap_pct"] = round((mean["TEXT"] - mean["VISION"]) / mean["VISION"] * 100, 2) if mean["VISION"] else None
    mean["n_seeds"] = len(rows)
    mean["all_fusion_match"] = all(r["fusion_matches_test"] for r in rows)
    return mean


def parse_test_metrics(log_path):
    text = open(log_path, encoding="utf-8").read()
    idx = text.rfind("Test Score")
    if idx < 0:
        raise RuntimeError(f"'Test Score' not found in {log_path}")
    dicts = re.findall(r"\{'Epoch'.*?\}", text[idx:])
    if not dicts:
        raise RuntimeError(f"no metric dict after 'Test Score' in {log_path}")
    d = ast.literal_eval(dicts[-1])
    m = {
        "H@5": float(d["HR@5"]), "H@10": float(d["HR@10"]), "H@20": float(d["HR@20"]),
        "N@5": float(d["NDCG@5"]), "N@10": float(d["NDCG@10"]), "N@20": float(d["NDCG@20"]),
    }
    n_epochs = len(re.findall(r"'rec_loss'", text))
    return m, n_epochs


def signature(rec):
    return {
        "mode": rec.get("mode"), "emb_name": rec.get("emb_name"), "emb_dir": rec.get("emb_dir"),
        "code_version": rec.get("code_version", codever.LEGACY),
        "n_emb_files": rec.get("n_emb_files"), "data_name": rec.get("data_name"),
        "data_dir": rec.get("data_dir", DEFAULT_DATA_DIR), "model_name": rec.get("model_name", "sasrec"),
        "overrides": list(rec.get("overrides") or []), "params": rec.get("params"),
        "hist_modality": rec.get("hist_modality"),
    }


def aggregate(per_seed):
    keys = per_seed[0]["metrics"].keys()
    mean = {k: statistics.mean(r["metrics"][k] for r in per_seed) for k in keys}
    std = {k: (statistics.stdev(r["metrics"][k] for r in per_seed) if len(per_seed) > 1 else 0.0) for k in keys}
    return mean, std


def format_summary(record):
    head = (f"[stage2] {record['label']}  data={record.get('data_mode')}  mode={record['mode']}  "
            f"seeds={len(record['per_seed'])}")
    lines = [head]
    for r in sorted(record["per_seed"], key=lambda r: r["seed"]):
        cells = "  ".join(f"{k} {r['metrics'][k]:.4f}" for k in SHOW)
        lines.append(f"  seed {r['seed']}: {cells}  (epochs {r.get('epochs_run')}{', reused' if r.get('reused') else ''})")
    cells = "  ".join(f"{k} {record['mean'][k]:.4f}±{record['std'][k]:.4f}" for k in SHOW)
    lines.append(f"  mean±std: {cells}")
    dp = record.get("dropout")
    if dp:
        lines.append(f"  plug dropout N@20 (mean of {dp['n_seeds']} seeds): TEXT {dp['TEXT']:.4f}  VISION {dp['VISION']:.4f}  "
                     f"FUSION {dp['FUSION']:.4f}  gap {dp['gap_pct']}%  FUSION==test: {dp['all_fusion_match']}")
    return "\n".join(lines)


def save_record(out_json, record):
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    data = []
    if os.path.exists(out_json):
        with open(out_json, encoding="utf-8") as f:
            data = json.load(f)
    idx = next((i for i, r in enumerate(data) if r.get("label") == record["label"]), None)
    if idx is None:
        data.append(record)
    else:
        data[idx] = record
    tmp = out_json + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, out_json)


def previous_seeds(out_json, label, sig, rerun):
    if rerun or not out_json or not os.path.exists(out_json):
        return {}
    with open(out_json, encoding="utf-8") as f:
        records = json.load(f)
    for rec in records:
        if rec.get("label") != label:
            continue
        if signature(rec) != sig:
            print(f"[stage2] existing record '{label}' has a different configuration -> it will be replaced", flush=True)
            return {}
        return {r["seed"]: dict(r, reused=True) for r in rec.get("per_seed", [])}
    return {}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--official_dir", required=True)
    ap.add_argument("--data_name", required=True)
    ap.add_argument("--mode", required=True, choices=MODES)
    ap.add_argument("--emb_dir", default=None, help="dir with item_emb_*.pt (not needed for id_only)")
    ap.add_argument("--emb_name", default=None, help="sub-folder name under datasets/item_emb/<DS>/")
    ap.add_argument("--model_name", default="sasrec")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--label", default=None)
    ap.add_argument("--paper_key", default="none")
    ap.add_argument("--out_json", default=None)
    ap.add_argument("--gpu_id", default="0")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="extra overrides, e.g. max_seq_length=50")
    ap.add_argument("--data_dir", default=None,
                    help=f"processed data folder for the official loader (default {DEFAULT_DATA_DIR}, relative to cf_baselines/)")
    ap.add_argument("--data_mode", default="tail10", help="tag stored in the JSON, e.g. tail10 | full")
    ap.add_argument("--rerun", action="store_true", help="run every seed again even if --out_json already has it")
    ap.add_argument("--dropout_test", action="store_true",
                    help="after each seed, evaluate the checkpoint with text-only / vision-only / fused history tables "
                         "(modality_only only); FUSION must equal the test metrics")
    ap.add_argument("--hist_modality", default=None, choices=("FUSION", "TEXT", "VISION"),
                    help="train SASRec with history items from this table of --emb_dir (candidates stay fused; "
                         "plug_hist_train.py, D-27); default: the official main.py")
    ap.add_argument("--allow_other_tables", action="store_true",
                    help="accept item tables whose prompt_version does not match the code version (smoke tests only)")
    args = ap.parse_args()

    off = os.path.abspath(args.official_dir)
    version = codever.code_version(off)
    cf = os.path.join(off, "cf_baselines")
    base = read_official_defaults(os.path.join(cf, "run_backbone.py"))
    data_dir = args.data_dir or DEFAULT_DATA_DIR
    if not data_dir.endswith("/"):
        data_dir += "/"
    data_file = os.path.normpath(os.path.join(cf, data_dir, f"{args.data_name}.txt"))
    if not os.path.exists(data_file):
        ap.error(f"data file not found: {data_file}")

    default_emb = "idonly" if args.mode == "id_only" else "emb"
    if args.data_mode != "tail10":
        default_emb += f"_{args.data_mode}"
    emb_name = args.emb_name or default_emb
    n_emb_files = None
    if args.mode != "id_only":
        if not args.emb_dir:
            ap.error("--emb_dir is required unless --mode id_only")
        try:
            codever.check_table_versions(table_prompt_versions(args.emb_dir), version, args.emb_dir)
        except RuntimeError:
            if not args.allow_other_tables:
                raise
            print("[stage2] WARNING table/code version mismatch accepted (--allow_other_tables)", flush=True)
        n_emb_files = link_embeddings(args.emb_dir, os.path.join(off, "datasets", "item_emb", args.data_name, emb_name))

    label = args.label or f"{args.model_name}_{args.mode}_{emb_name}"
    if args.dropout_test and args.mode != "modality_only":
        ap.error("--dropout_test needs --mode modality_only")
    if args.hist_modality and args.mode != "modality_only":
        ap.error("--hist_modality needs --mode modality_only")
    if args.dropout_test and args.hist_modality not in (None, "FUSION"):
        ap.error("--dropout_test is defined for checkpoints trained with fused history only")
    record = {
        "label": label, "paper_key": args.paper_key, "code_version": version,
        "data_name": args.data_name, "data_mode": args.data_mode,
        "data_dir": data_dir, "mode": args.mode, "model_name": args.model_name,
        "emb_name": emb_name, "emb_dir": args.emb_dir, "n_emb_files": n_emb_files,
        "params": {k: str(v) for k, v in base.items()}, "overrides": args.set,
        "hist_modality": args.hist_modality,
    }
    done = previous_seeds(args.out_json, label, signature(record), args.rerun)
    per_seed = []
    for seed in args.seeds:
        if seed in done:
            print(f"[stage2] {label} seed={seed}: already in {args.out_json} -> reused", flush=True)
            r = done[seed]
            if args.dropout_test and not r.get("dropout") and r.get("log", "").endswith(".log"):
                p_seed = dict(r.get("run_params") or {})
                if p_seed:
                    r["dropout"] = run_dropout(cf, p_seed, r["log"], args.emb_dir,
                                               os.path.join(os.path.dirname(os.path.abspath(args.out_json)),
                                                            f"plug_dropout_{label}_s{seed}.json"), r["metrics"])
            per_seed.append(r)
            continue
        p = dict(base)
        p.update({
            "model_name": args.model_name,
            "emb_model": emb_name,
            "data_name": args.data_name,
            "data_dir": data_dir,
            "lm_embed": args.mode != "id_only",
            "emb_fusion": args.mode if args.mode != "id_only" else base.get("emb_fusion", "concat"),
            "seed": seed,
            "gpu_id": args.gpu_id,
            "do_eval": False,
        })
        for kv in args.set:
            k, v = kv.split("=", 1)
            p[k] = v
        if args.hist_modality:
            cmd = [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "plug_hist_train.py")]
        else:
            cmd = [sys.executable, "main.py"]
        for k, v in p.items():
            cmd += [f"--{k}", str(v)]
        if args.hist_modality:
            cmd += ["--hist_table_dir", os.path.abspath(args.emb_dir), "--hist_modality", args.hist_modality]
        print(f"[stage2] {label} seed={seed}\n  cd {cf} && {' '.join(cmd)}", flush=True)
        t0 = time.time()
        subprocess.run(cmd, cwd=cf, check=True)
        folder = os.path.join(cf, str(p["output_dir"]), f"{emb_name}_{args.model_name}_{args.data_name}")
        logs = [f for f in glob.glob(os.path.join(folder, "*.log")) if os.path.getmtime(f) >= t0 - 1]
        if not logs:
            raise RuntimeError(f"no new log in {folder}")
        log_path = max(logs, key=os.path.getmtime)
        metrics, n_epochs = parse_test_metrics(log_path)
        entry = {"seed": seed, "metrics": metrics, "epochs_run": n_epochs, "log": log_path,
                 "seconds": round(time.time() - t0, 1), "run_params": {k: str(v) for k, v in p.items()}}
        print(f"[stage2] {label} seed={seed} -> {metrics}", flush=True)
        if args.dropout_test:
            dj = os.path.join(os.path.dirname(os.path.abspath(args.out_json or log_path)), f"plug_dropout_{label}_s{seed}.json")
            entry["dropout"] = run_dropout(cf, p, log_path, args.emb_dir, dj, metrics)
        per_seed.append(entry)
        if args.out_json:
            mean, std = aggregate(per_seed)
            save_record(args.out_json, dict(record, seeds=[r["seed"] for r in per_seed], per_seed=per_seed,
                                            mean=mean, std=std, dropout=dropout_summary(per_seed),
                                            time=time.strftime("%Y-%m-%d %H:%M:%S")))

    mean, std = aggregate(per_seed)
    record.update(seeds=[r["seed"] for r in per_seed], per_seed=per_seed, mean=mean, std=std,
                  dropout=dropout_summary(per_seed), time=time.strftime("%Y-%m-%d %H:%M:%S"))
    if args.out_json:
        save_record(args.out_json, record)
    print(format_summary(record))
    if args.out_json:
        print(f"[stage2] saved -> {args.out_json}")


if __name__ == "__main__":
    main()
