import argparse
import glob
import json
import math
import os
import re

import torch
import torch.nn.functional as F

KEYS = ("text_embeddings", "image_embeddings", "fused_embeddings")


def load_table(d):
    files = sorted(glob.glob(os.path.join(d, "item_emb_*.pt")), key=lambda p: int(re.findall(r"\d+", os.path.basename(p))[-1]))
    if not files:
        raise FileNotFoundError(f"no item_emb_*.pt in {d}")
    parts = [torch.load(f, map_location="cpu", weights_only=True) for f in files]
    sids = torch.cat([p["sids"] for p in parts]).long()
    if not torch.equal(sids, torch.arange(1, sids.numel() + 1)):
        raise RuntimeError(f"rows of {d} are not sids 1..N in order")
    tab = {k: torch.cat([p[k] for p in parts]).float() for k in KEYS}
    tab["prompt_version"] = sorted({str(p.get("prompt_version")) for p in parts})
    return tab


def item_geometry(x, n_pairs=200000, seed=0):
    g = torch.Generator().manual_seed(seed)
    xn = F.normalize(x, dim=-1)
    a = torch.randint(0, x.size(0), (n_pairs,), generator=g)
    b = torch.randint(0, x.size(0), (n_pairs,), generator=g)
    keep = a != b
    cos = (xn[a[keep]] * xn[b[keep]]).sum(-1)
    c = xn - xn.mean(0)
    ev = torch.linalg.svdvals(c) ** 2
    p = ev / ev.sum()
    return {
        "mean_cos": round(cos.mean().item(), 4),
        "U_item": round(torch.log(torch.exp(-2 * (2 - 2 * cos)).mean()).item(), 4),
        "eff_rank_centered": round(math.exp(-(p * torch.log(p + 1e-12)).sum().item()), 1),
        "norm_mean": round(x.norm(dim=-1).mean().item(), 4),
    }


def load_users(path):
    users = []
    with open(path) as f:
        for line in f:
            seq = [int(t) - 1 for t in line.split()[1:]]
            if len(seq) >= 3:
                users.append(seq)
    return users


def next_item_probe(emb, users, query="last", center=False, ks=(10, 20), chunk=2048):
    x = emb - emb.mean(0, keepdim=True) if center else emb
    x = F.normalize(x, dim=-1)
    acc = {f"{m}@{k}": 0.0 for m in ("H", "N") for k in ks}
    for s in range(0, len(users), chunk):
        batch = users[s:s + chunk]
        if query == "last":
            q = x[torch.tensor([u[-2] for u in batch])]
        else:
            q = torch.stack([x[torch.tensor(u[:-1])].mean(0) for u in batch])
        sc = q @ x.T
        for r, u in enumerate(batch):
            sc[r, torch.tensor(u[:-1])] = -float("inf")
        tgt = torch.tensor([u[-1] for u in batch])
        rank = (sc > sc[torch.arange(len(batch)), tgt][:, None]).sum(1)
        for k in ks:
            hit = rank < k
            acc[f"H@{k}"] += hit.sum().item()
            acc[f"N@{k}"] += (hit.float() / torch.log2(rank.float() + 2)).sum().item()
    return {k: round(v / len(users), 4) for k, v in acc.items()}


def main():
    ap = argparse.ArgumentParser(description=(
        "Model-free probes of official item tables (item_emb_*.pt): per-modality geometry and a last-item kNN "
        "next-item test with full ranking and history masking."))
    ap.add_argument("--data", required=True, help="<DS>.txt with 'uid sid1 sid2 ...' lines")
    ap.add_argument("--table", action="append", required=True, metavar="NAME=DIR")
    ap.add_argument("--ref", default=None, help="table NAME that drift is measured against")
    ap.add_argument("--compare", action="append", default=[], metavar="NAME_A:NAME_B", help="bitwise comparison of two tables")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tabs = {}
    for spec in args.table:
        name, d = spec.split("=", 1)
        tabs[name] = load_table(d)
    users = load_users(args.data)
    n_items = next(iter(tabs.values()))["text_embeddings"].size(0)
    out = {"n_users": len(users), "n_items": n_items, "random_H@20": round(20 / n_items, 5),
           "prompt_version": {n: t["prompt_version"] for n, t in tabs.items()},
           "compare": {}, "drift": {}, "geometry": {}, "probe": {}}
    for spec in args.compare:
        a, b = spec.split(":")
        out["compare"][spec] = {k: {"identical": bool(torch.equal(tabs[a][k], tabs[b][k])),
                                    "max_abs": float((tabs[a][k] - tabs[b][k]).abs().max())} for k in KEYS}
    for name, tab in tabs.items():
        if args.ref and name != args.ref:
            out["drift"][name] = {k: round(F.cosine_similarity(tab[k], tabs[args.ref][k], dim=-1).mean().item(), 4) for k in KEYS}
        out["geometry"][name] = {k.split("_")[0]: item_geometry(tab[k]) for k in KEYS}
        res = {}
        for k in KEYS:
            mod = k.split("_")[0]
            res[f"{mod}|last"] = next_item_probe(tab[k], users, "last")
            res[f"{mod}|mean"] = next_item_probe(tab[k], users, "mean")
            if mod == "image":
                res[f"{mod}|last|centered"] = next_item_probe(tab[k], users, "last", center=True)
        out["probe"][name] = res
        print(name, json.dumps(res), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"[table_probe] wrote {args.out}")


if __name__ == "__main__":
    main()
