import argparse
import glob
import json
import math
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from table_probe import load_table, load_users

K = 20
WS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
NB = 5
STAGE1 = {"pool": "visual_mean", "ratio": 2.0, "min_gain": 0.05}


def split_batches(users, split, chunk):
    out = []
    for s in range(0, len(users), chunk):
        b = users[s:s + chunk] if split == "test" else [u[:-1] for u in users[s:s + chunk]]
        out.append((b, torch.tensor([u[-2] for u in b]), torch.tensor([u[-1] for u in b])))
    return out


def hist_mask(b, n):
    m = torch.zeros(len(b), n, dtype=torch.bool)
    for r, u in enumerate(b):
        m[r, torch.tensor(u[:-1])] = True
    return m


def ranks(sc, tgt):
    t = sc[torch.arange(sc.size(0)), tgt][:, None]
    return (sc > t).sum(1), (sc >= t).sum(1) - 1


def collect(a, c, batches):
    out = {k: [] for k in ("conf", "a", "c", "a_pess", "c_pess", "in_hist")}
    late, late_pess = {w: [] for w in WS}, {w: [] for w in WS}
    ninf = -float("inf")
    for b, q, tgt in batches:
        m = hist_mask(b, a.size(0))
        raw_a, raw_c = a[q] @ a.T, c[q] @ c.T
        sa, sc = raw_a.masked_fill(m, ninf), raw_c.masked_fill(m, ninf)
        top = sa.topk(K, dim=1).values
        out["conf"].append(top[:, 0] - top[:, -1])
        out["in_hist"].append(m[torch.arange(len(b)), tgt])
        for key, sx in (("a", sa), ("c", sc)):
            o, pz = ranks(sx, tgt)
            out[key].append(o)
            out[key + "_pess"].append(pz)
        for w in WS:
            o, pz = ranks((raw_a + w * raw_c).masked_fill(m, ninf), tgt)
            late[w].append(o)
            late_pess[w].append(pz)
    res = {k: torch.cat(v) for k, v in out.items()}
    res["late"] = {w: torch.cat(v) for w, v in late.items()}
    res["late_pess"] = {w: torch.cat(v) for w, v in late_pess.items()}
    return res


def gain(r):
    return (r < K).float() / torch.log2(r.float() + 2)


def nd(r):
    return gain(r).mean().item()


def hr(r):
    return (r < K).float().mean().item()


def r4(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(x, 4)


def redundancy(ha, hc):
    p_c = hc.float().mean().item()
    p_c_miss = hc[~ha].float().mean().item() if (~ha).any() else float("nan")
    return p_c, p_c_miss, (p_c_miss / p_c if p_c else None)


def pair_metrics(a, c, valid, test):
    v, t = collect(a, c, valid), collect(a, c, test)
    w_star = max(WS, key=lambda w: nd(v["late"][w]))
    ra, rc = t["a"], t["c"]
    ha, hc = ra < K, rc < K
    union = (ha | hc).float().mean().item()
    p_c, p_c_miss, red = redundancy(ha, hc)
    edges = torch.quantile(v["conf"], torch.linspace(0, 1, NB + 1)[1:-1])
    bv, bt = torch.bucketize(v["conf"], edges), torch.bucketize(t["conf"], edges)
    w_bins, g = [], torch.zeros(len(t["conf"]))
    for k in range(NB):
        mv, mt = bv == k, bt == k
        wk = max(WS, key=lambda w: gain(v["late"][w][mv]).mean().item() if mv.any() else 0.0)
        w_bins.append(wk)
        g[mt] = gain(t["late"][wk][mt])
    base_n, base_h = nd(ra), hr(ra)
    late_n, late_h = nd(t["late"][w_star]), hr(t["late"][w_star])
    free = ~t["in_hist"]
    pa, pc, pl = t["a_pess"], t["c_pess"], t["late_pess"][w_star]
    _, _, red_p = redundancy(pa < K, pc < K)
    tie = lambda o, pz: r4(((pz > o) & free).float().sum().item() / max(1, int(free.sum())))
    return {
        "A_N@20": r4(base_n), "A_H@20": r4(base_h), "B_N@20": r4(nd(rc)), "B_H@20": r4(p_c),
        "w_star_valid": w_star, "valid_N@20_by_w": {str(w): r4(nd(v["late"][w])) for w in WS},
        "late_N@20": r4(late_n), "late_H@20": r4(late_h),
        "rel_gain_N@20": r4(late_n / base_n - 1) if base_n else None,
        "rel_gain_H@20": r4(late_h / base_h - 1) if base_h else None,
        "P(B hit | A miss)": r4(p_c_miss), "P(B hit)": r4(p_c), "redundancy_ratio": r4(red),
        "H@20_union": r4(union), "oracle_rel_gain_H@20": r4(union / base_h - 1) if base_h else None,
        "B_only_share_of_union": r4((~ha & hc).float().mean().item() / union) if union else None,
        "gate_w_bins": w_bins, "gate_N@20": r4(g.mean().item()),
        "gate_minus_fixed_N@20": r4(g.mean().item() - late_n),
        "report_only_ties": {
            "target_in_history_share_test": r4(t["in_hist"].float().mean().item()),
            "target_tied_share_A": tie(ra, pa), "target_tied_share_B": tie(rc, pc),
            "target_tied_share_late": tie(t["late"][w_star], pl),
            "pessimistic_rel_gain_N@20": r4(nd(pl) / nd(pa) - 1) if nd(pa) else None,
            "pessimistic_redundancy_ratio": r4(red_p),
        },
        "_w0_equals_A": bool(torch.equal(t["late"][0.0], ra) and torch.equal(v["late"][0.0], v["a"])),
    }


def dup_rows(x):
    return round(1 - torch.unique(x, dim=0).size(0) / x.size(0), 4)


def dup_titles(path):
    import csv

    with open(path, encoding="utf-8", newline="") as f:
        titles = [r["title"].strip().lower() for r in csv.DictReader(f)]
    counts = {}
    for t in titles:
        counts[t] = counts.get(t, 0) + 1
    return round(sum(1 for t in titles if counts[t] > 1) / len(titles), 4) if titles else None


def find_table(d):
    hits = sorted(glob.glob(os.path.join(d, "**", "item_emb_1.pt"), recursive=True))
    if not hits:
        raise FileNotFoundError(f"no item_emb_1.pt under {d}")
    return os.path.dirname(hits[0])


def load_views(d):
    tab = load_table(find_table(d))
    dup = {"text": dup_rows(tab["text_embeddings"]), "image": dup_rows(tab["image_embeddings"])}
    return F.normalize(tab["text_embeddings"], dim=-1), F.normalize(tab["image_embeddings"], dim=-1), dup


def screen(data, tables, partners, item_meta=None, chunk=2048):
    users = load_users(data)
    valid, test = split_batches(users, "valid", chunk), split_batches(users, "test", chunk)
    n_items = max(max(u) for u in users) + 1
    out = {"data": os.path.abspath(data), "n_users": len(users), "n_items": n_items, "K": K, "w_grid": list(WS),
           "query": "last history item", "splits": "w and gate bins chosen on valid (target u[-2]), reported on test (target u[-1])",
           "tables": {}, "text_partners": {},
           "report_only_duplicate_title_share": dup_titles(item_meta) if item_meta else None}
    views = {}
    for name, d in tables:
        t, v, dup = load_views(d)
        views[name] = (t, v)
        m = pair_metrics(t, v, valid, test)
        if not m.pop("_w0_equals_A"):
            raise RuntimeError(f"{name}: late fusion at w = 0 differs from text alone")
        out["tables"][name] = {"dir": os.path.abspath(d), "report_only_duplicate_rows": dup, "text+image": m}
        m = out["tables"][name]["text+image"]
        print(f"{name}: text N@20 {m['A_N@20']} image {m['B_N@20']} | w* {m['w_star_valid']} late {m['late_N@20']} "
              f"rel {m['rel_gain_N@20']} | R {m['redundancy_ratio']} | oracle {m['oracle_rel_gain_H@20']} | gate-fixed {m['gate_minus_fixed_N@20']}",
              flush=True)
    for a, b in partners:
        for n in (a, b):
            if n not in views:
                raise SystemExit(f"--text_partner {a}:{b}: unknown table {n}")
        m = pair_metrics(views[a][0], views[b][0], valid, test)
        m.pop("_w0_equals_A")
        out["text_partners"][f"{a}:{b}"] = m
        print(f"text {a} + text {b}: rel {m['rel_gain_N@20']} | R {m['redundancy_ratio']} | oracle {m['oracle_rel_gain_H@20']}", flush=True)
    return out


def stage1_verdict(clothing, beauty, pool_key=None):
    pool = pool_key or STAGE1["pool"]

    def pick(s):
        names = [n for n in s["tables"] if n.endswith(pool)]
        if len(names) != 1:
            raise SystemExit(f"need exactly one table ending with {pool}, got {names}")
        return names[0], s["tables"][names[0]]["text+image"]

    nc, mc = pick(clothing)
    nb, mb = pick(beauty)
    gc, gb = mc["rel_gain_N@20"], mb["rel_gain_N@20"]
    rc, rb = mc["redundancy_ratio"], mb["redundancy_ratio"]
    bar = max(STAGE1["ratio"] * gb, STAGE1["min_gain"])
    cond_gain = gc is not None and gb is not None and gc >= bar
    cond_red = rc is not None and rb is not None and rc > rb
    return {
        "rule": f"D-33 stage 1: PASS iff rel_gain_C >= max({STAGE1['ratio']} x rel_gain_B, {STAGE1['min_gain']}) and redundancy_ratio_C > redundancy_ratio_B ({pool} tables, Vanilla)",
        "clothing_table": nc, "beauty_table": nb,
        "rel_gain_N@20": {"clothing": gc, "beauty": gb, "bar": r4(bar), "ok": cond_gain},
        "redundancy_ratio": {"clothing": rc, "beauty": rb, "ok": cond_red},
        "report_only": {k: {"clothing": mc[k], "beauty": mb[k]} for k in
                        ("oracle_rel_gain_H@20", "B_only_share_of_union", "gate_minus_fixed_N@20", "w_star_valid", "A_N@20", "B_N@20")},
        "verdict": "PASS" if cond_gain and cond_red else "FAIL",
    }


def selftest():
    g = torch.Generator().manual_seed(0)
    n, d, n_users = 400, 32, 1500
    ct, ci = torch.randint(0, 20, (n,), generator=g), torch.randint(0, 20, (n,), generator=g)
    ca, cb = torch.randn(20, d, generator=g), torch.randn(20, d, generator=g)
    text = ca[ct] + 0.3 * torch.randn(n, d, generator=g)
    image = cb[ci] + 0.3 * torch.randn(n, d, generator=g)
    users = []
    for _ in range(n_users):
        seq = [int(torch.randint(0, n, (1,), generator=g))]
        while len(seq) < 5:
            last = seq[-1]
            pool = (ct == ct[last]) if torch.rand(1, generator=g).item() < 0.5 else (ci == ci[last])
            cand = [int(x) for x in torch.nonzero(pool).flatten() if int(x) not in seq]
            seq.append(cand[int(torch.randint(0, len(cand), (1,), generator=g))] if cand else int(torch.randint(0, n, (1,), generator=g)))
        users.append(seq)
    for k in range(0, n_users, 7):
        users[k][-1] = users[k][0]
    for k in range(3, n_users, 11):
        users[k][-2] = users[k][1]
    tn, vn = F.normalize(text, dim=-1), F.normalize(image, dim=-1)
    valid, test = split_batches(users, "valid", 512), split_batches(users, "test", 512)
    comp = pair_metrics(tn, vn, valid, test)
    same = pair_metrics(tn, tn.clone(), valid, test)
    assert comp["_w0_equals_A"] and same["_w0_equals_A"], "w = 0 must equal text alone when targets repeat history"
    assert comp["report_only_ties"]["target_in_history_share_test"] > 0.1, comp["report_only_ties"]
    tied = torch.cat([tn, tn[:50]])
    assert dup_rows(tied) > 0 and dup_rows(tn) == 0.0
    assert comp["rel_gain_N@20"] > 0.05, comp
    assert comp["redundancy_ratio"] > 0.5, comp
    assert abs(same["rel_gain_N@20"]) < 1e-6 and same["redundancy_ratio"] == 0.0, same
    assert same["B_only_share_of_union"] == 0.0, same
    mk = lambda gn, rr: {"tables": {"van_img_visual_mean": {"text+image": {"rel_gain_N@20": gn, "redundancy_ratio": rr,
                                                                           **{k: 0 for k in ("oracle_rel_gain_H@20", "B_only_share_of_union", "gate_minus_fixed_N@20", "w_star_valid", "A_N@20", "B_N@20")}}}}}
    assert stage1_verdict(mk(0.12, 0.5), mk(0.05, 0.4))["verdict"] == "PASS"
    assert stage1_verdict(mk(0.09, 0.5), mk(0.05, 0.4))["verdict"] == "FAIL"
    assert stage1_verdict(mk(0.04, 0.5), mk(0.0, 0.4))["verdict"] == "FAIL"
    assert stage1_verdict(mk(0.2, 0.3), mk(0.05, 0.4))["verdict"] == "FAIL"
    print(f"selftest ok: complementary rel {comp['rel_gain_N@20']} R {comp['redundancy_ratio']} | duplicate rel {same['rel_gain_N@20']} R {same['redundancy_ratio']}")


def parse_pairs(items, sep):
    out = []
    for s in items or []:
        if sep not in s:
            raise SystemExit(f"expected A{sep}B, got {s}")
        a, b = s.split(sep, 1)
        out.append((a, b))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--data")
    ap.add_argument("--table", action="append", help="NAME=DIR (searched recursively for item_emb_1.pt)")
    ap.add_argument("--text_partner", action="append", help="A:B = second text view from table B for table A")
    ap.add_argument("--item_meta", default=None, help="<DS>_item_meta.csv, for the report-only duplicate-title share")
    ap.add_argument("--verdict", action="store_true")
    ap.add_argument("--clothing")
    ap.add_argument("--beauty")
    ap.add_argument("--pool", default=None)
    ap.add_argument("--out")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    if args.verdict:
        with open(args.clothing) as fc, open(args.beauty) as fb:
            res = stage1_verdict(json.load(fc), json.load(fb), args.pool)
        print(json.dumps(res, indent=1))
    else:
        if not args.data or not args.table:
            ap.error("--data and --table are required")
        res = screen(args.data, parse_pairs(args.table, "="), parse_pairs(args.text_partner, ":"), args.item_meta)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
