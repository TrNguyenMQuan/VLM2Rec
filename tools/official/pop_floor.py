import argparse
import hashlib
import json
import math
import random
from collections import Counter


def load(path):
    seqs = []
    for line in open(path):
        p = line.split()
        seqs.append([int(x) for x in p[1:]])
    return seqs


def floor(seqs, cut, k=20, eval_idx=None):
    n_items = max(max(s) for s in seqs)
    cnt = Counter(i for s in seqs for i in s[:cut])
    order = sorted(range(1, n_items + 1), key=lambda i: (-cnt[i], i))
    hit = ndcg = 0.0
    evals = seqs if eval_idx is None else [seqs[i] for i in eval_idx]
    for s in evals:
        hist, tgt, r = set(s[:-1]), s[-1], 0
        for i in order:
            if i in hist:
                continue
            if i == tgt:
                break
            r += 1
            if r >= k:
                break
        if r < k:
            hit += 1
            ndcg += 1 / math.log2(r + 2)
    n = len(evals)
    return {"H@20": round(hit / n, 4), "N@20": round(ndcg / n, 4), "random_H@20": round(k / n_items, 5),
            "n_users": n, "n_items": n_items}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out")
    ap.add_argument("--max_users", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    seqs = [s for s in load(a.data) if len(s) >= 3]
    rec = {"tool": "pop_floor", "split": "test (history = seq[:-1] masked, target = seq[-1], full ranking)",
           "data_sha256": hashlib.sha256(open(a.data, "rb").read()).hexdigest(),
           "counts_from_train_seq[:-2]": floor(seqs, -2), "counts_from_seq[:-1]": floor(seqs, -1)}
    if a.max_users and a.max_users < len(seqs):
        idx = sorted(random.Random(a.seed).sample(range(len(seqs)), a.max_users))
        rec[f"eval_users_{a.max_users}_seed{a.seed}"] = {
            "selection": "fullrank_eval.select_users", "counts_from_train_seq[:-2]": floor(seqs, -2, eval_idx=idx),
            "counts_from_seq[:-1]": floor(seqs, -1, eval_idx=idx)}
    print(json.dumps(rec, indent=1))
    if a.out:
        json.dump(rec, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
