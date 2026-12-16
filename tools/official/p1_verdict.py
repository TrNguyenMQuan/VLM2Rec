#!/usr/bin/env python3

import argparse
import glob
import json
import os
import re
import statistics as st

ARMS = ("sft", "msc")
HISTS = ("FUSION", "TEXT", "VISION")
MIN_DELTA = 0.003
MIN_T = 2.0
IMAGE_POOL = "visual_mean"
MSC_WEIGHT = 0.5
REFERENCE = {"sft_pv1_K1024_s42 (code_last)": 0.0736, "vlm2rec_pv1_K1024_s42 (code_last)": 0.0737,
             "vanilla_pv1 (code_last, 5 seeds)": 0.0580, "sasrec_id_pv1 (5 seeds)": 0.0665}
RID = re.compile(r"^(sft|msc)_(\w+?)_K(\d+)_s(\d+)$")


def welch(a, b):
    if len(a) < 2 or len(b) < 2:
        return None
    se = (st.variance(a) / len(a) + st.variance(b) / len(b)) ** 0.5
    return round((st.mean(a) - st.mean(b)) / se, 2) if se > 0 else None


def collect(audit_dirs, tag):
    runs = {}
    for d in audit_dirs:
        for p in glob.glob(os.path.join(d, "**", "stage2_*_p1.json"), recursive=True):
            for rec in json.load(open(p)):
                rid, _, hist = rec["label"].rpartition("_hist")
                m = RID.match(rid)
                if not m or m.group(2) != tag or hist not in HISTS:
                    continue
                r = runs.setdefault(rid, {"arm": m.group(1), "seed": int(m.group(4)), "hist": {}, "src": set()})
                r["hist"][hist] = {"N@20": rec["mean"]["N@20"], "H@20": rec["mean"]["H@20"],
                                   "sasrec_seeds": [s["seed"] for s in rec["per_seed"]],
                                   "per_seed_N@20": [s["metrics"]["N@20"] for s in rec["per_seed"]],
                                   "eval_swap_dropout": rec.get("dropout")}
                r["src"].add(os.path.abspath(p))
        for p in glob.glob(os.path.join(d, "**", "sample_*.json"), recursive=True):
            rid = os.path.basename(p)[len("sample_"):-len(".json")]
            if RID.match(rid) and RID.match(rid).group(2) == tag:
                s = json.load(open(p))
                runs.setdefault(rid, {"arm": s["arm"], "seed": s["seed"], "hist": {}, "src": set()})["sample"] = {
                    k: s.get(k) for k in ("sha256_sorted_uids", "image_pool", "text_pool", "msc_weight", "n_users",
                                          "code_version")}
        for p in glob.glob(os.path.join(d, "**", "table_probe_*.json"), recursive=True):
            tp = json.load(open(p))
            for name, probe in tp.get("probe", {}).items():
                if name in runs or (RID.match(name) and RID.match(name).group(2) == tag):
                    geo = tp.get("geometry", {}).get(name, {})
                    runs.setdefault(name, {"arm": RID.match(name).group(1), "seed": int(RID.match(name).group(4)),
                                           "hist": {}, "src": set()})["table"] = {
                        "knn_image_N@20": probe.get("image|last", {}).get("N@20"),
                        "knn_text_N@20": probe.get("text|last", {}).get("N@20"),
                        "knn_fused_N@20": probe.get("fused|last", {}).get("N@20"),
                        "image_mean_cos": geo.get("image", {}).get("mean_cos"),
                        "image_eff_rank": geo.get("image", {}).get("eff_rank_centered")}
    for r in runs.values():
        r["src"] = sorted(r["src"])
    return runs


def blockers(runs):
    out = []
    for rid, r in sorted(runs.items()):
        smp = r.get("sample")
        if not smp:
            out.append(f"{rid}: no sample_{rid}.json")
            continue
        if smp.get("image_pool") != IMAGE_POOL:
            out.append(f"{rid}: image_pool {smp.get('image_pool')} != {IMAGE_POOL}")
        if smp.get("code_version") not in (None, "paper-v1"):
            out.append(f"{rid}: code_version {smp.get('code_version')}")
        if r["arm"] == "msc" and smp.get("msc_weight") != MSC_WEIGHT:
            out.append(f"{rid}: msc_weight {smp.get('msc_weight')} != {MSC_WEIGHT}")
    for seed in sorted({r["seed"] for r in runs.values()}):
        hs = {r["arm"]: r.get("sample", {}).get("sha256_sorted_uids") for r in runs.values() if r["seed"] == seed}
        if len(hs) == 2 and len(set(hs.values())) != 1:
            out.append(f"seed {seed}: sft and msc trained on different K_u users")
    return out


def verdict(runs):
    complete = {rid: r for rid, r in runs.items() if all(h in r["hist"] for h in ("FUSION", "TEXT"))}
    by_arm = {a: sorted((r for r in complete.values() if r["arm"] == a), key=lambda r: r["seed"]) for a in ARMS}
    fus = {a: [r["hist"]["FUSION"]["N@20"] for r in by_arm[a]] for a in ARMS}
    f_minus_t = {a: [r["hist"]["FUSION"]["N@20"] - r["hist"]["TEXT"]["N@20"] for r in by_arm[a]] for a in ARMS}
    out = {"n_encoder_seeds": {a: len(by_arm[a]) for a in ARMS},
           "seeds": {a: [r["seed"] for r in by_arm[a]] for a in ARMS}}
    for a in ARMS:
        vals = {h: [r["hist"][h]["N@20"] for r in by_arm[a] if h in r["hist"]] for h in HISTS}
        out[a] = {h: {"mean": round(st.mean(v), 4) if v else None, "sd": round(st.stdev(v), 4) if len(v) > 1 else None,
                      "per_encoder_seed": [round(x, 4) for x in v]} for h, v in vals.items()}
        out[a]["FUSION_minus_TEXT_mean"] = round(st.mean(f_minus_t[a]), 4) if f_minus_t[a] else None
    if not fus["sft"] or not fus["msc"]:
        out["verdict"] = "NO DATA"
        return out
    blocked = blockers(runs)
    if blocked:
        out.update({"verdict": "BLOCKED", "blockers": blocked})
        return out
    delta = st.mean(fus["msc"]) - st.mean(fus["sft"])
    t = welch(fus["msc"], fus["sft"])
    crit_a = delta >= MIN_DELTA and t is not None and t >= MIN_T
    fmt = {a: st.mean(f_minus_t[a]) for a in ARMS}
    crit_b = fmt["msc"] > 0 and fmt["msc"] > fmt["sft"]
    if crit_a and crit_b:
        v = "PASS"
    elif crit_a or crit_b:
        v = "PARTIAL"
    elif delta <= 0:
        v = "FAIL"
    else:
        v = "UNDECIDED"
    full = min(len(fus["sft"]), len(fus["msc"])) >= 3
    out.update({"delta_msc_minus_sft": round(delta, 4), "welch_t": t, "criterion_a": crit_a, "criterion_b": crit_b,
                "verdict": v, "status": "screening (D-31)" if full else "INCOMPLETE: fewer than 3 encoder seeds per arm"})
    pairs = {}
    for seed in sorted({r["seed"] for r in runs.values()}):
        hs = {a: r.get("sample", {}).get("sha256_sorted_uids") for a in ARMS for r in runs.values()
              if r["arm"] == a and r["seed"] == seed}
        pools = {r.get("sample", {}).get("image_pool") for r in runs.values() if r["seed"] == seed}
        pairs[seed] = {"same_users": len(set(hs.values())) == 1 and None not in hs.values() and len(hs) == 2,
                       "image_pools": sorted(p for p in pools if p)}
    out["pairing"] = pairs
    out["mechanism"] = {rid: {"seed": r["seed"], "arm": r["arm"], **r.get("table", {}),
                              "VISION_hist": r["hist"].get("VISION", {}).get("N@20"),
                              "eval_swap": r["hist"].get("FUSION", {}).get("eval_swap_dropout")}
                        for rid, r in sorted(runs.items())}
    out["reference_plug_N@20"] = REFERENCE
    out["rule"] = (f"D-31: (a) msc - sft >= {MIN_DELTA} and Welch t >= {MIN_T} on per-encoder-seed plug means; "
                   "(b) mean(FUSION - TEXT history) of msc > 0 and > that of sft; PASS = a and b, PARTIAL = one, "
                   "FAIL = delta <= 0 and not b, UNDECIDED otherwise")
    return out


def selftest():
    import tempfile

    tmp = tempfile.mkdtemp()
    vals = {("sft", 42): (0.074, 0.076, 0.045), ("sft", 43): (0.073, 0.075, 0.044), ("sft", 44): (0.075, 0.076, 0.046),
            ("msc", 42): (0.079, 0.077, 0.055), ("msc", 43): (0.080, 0.077, 0.056), ("msc", 44): (0.078, 0.076, 0.054)}
    for (arm, seed), (f, t, v) in vals.items():
        rid = f"{arm}_pv1vm_K1024_s{seed}"
        d = os.path.join(tmp, rid)
        os.makedirs(d)
        recs = [{"label": f"{rid}_hist{h}", "hist_modality": h, "mean": {"N@20": x, "H@20": 2 * x},
                 "per_seed": [{"seed": s, "metrics": {"N@20": x}} for s in (42, 43, 44)], "dropout": None}
                for h, x in zip(HISTS, (f, t, v))]
        json.dump(recs, open(os.path.join(d, "stage2_Beauty_p1.json"), "w"))
        json.dump({"arm": arm, "seed": seed, "sha256_sorted_uids": f"h{seed}", "image_pool": "visual_mean",
                   "msc_weight": 0.5 if arm == "msc" else None, "code_version": "paper-v1"},
                  open(os.path.join(d, f"sample_{rid}.json"), "w"))
        json.dump({"probe": {rid: {"image|last": {"N@20": 0.02}}}, "geometry": {rid: {"image": {"mean_cos": 0.8}}}},
                  open(os.path.join(d, f"table_probe_{rid}.json"), "w"))
    out = verdict(collect([tmp], "pv1vm"))
    assert out["verdict"] == "PASS" and out["criterion_a"] and out["criterion_b"], out
    assert out["n_encoder_seeds"] == {"sft": 3, "msc": 3} and all(p["same_users"] for p in out["pairing"].values())
    assert abs(out["delta_msc_minus_sft"] - 0.005) < 1e-9
    vals2 = {k: (v[0] - 0.006 if k[0] == "msc" else v[0], v[1], v[2]) for k, v in vals.items()}
    for (arm, seed), (f, t, v) in vals2.items():
        rid = f"{arm}_pv1vm_K1024_s{seed}"
        recs = [{"label": f"{rid}_hist{h}", "hist_modality": h, "mean": {"N@20": x, "H@20": 2 * x},
                 "per_seed": [{"seed": 42, "metrics": {"N@20": x}}]} for h, x in zip(HISTS, (f, t, v))]
        json.dump(recs, open(os.path.join(tmp, rid, "stage2_Beauty_p1.json"), "w"))
    assert verdict(collect([tmp], "pv1vm"))["verdict"] == "FAIL"
    bad = os.path.join(tmp, "msc_pv1vm_K1024_s43", "sample_msc_pv1vm_K1024_s43.json")
    json.dump({"arm": "msc", "seed": 43, "sha256_sorted_uids": "other", "image_pool": "visual_mean", "msc_weight": 0.5},
              open(bad, "w"))
    out = verdict(collect([tmp], "pv1vm"))
    assert out["verdict"] == "BLOCKED" and any("different K_u users" in b for b in out["blockers"]), out
    print("selftest OK: D-31 verdict (PASS on a +0.005 synthetic gain with fused > text; FAIL when msc < sft; "
          "BLOCKED when paired seeds used different users)")


def main():
    ap = argparse.ArgumentParser(description="D-31 verdict for P1-MSC from merged notebook 05 audit folders")
    ap.add_argument("--audit_dir", action="append", default=[])
    ap.add_argument("--tag", default="pv1vm")
    ap.add_argument("--out")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    if not a.audit_dir:
        ap.error("--audit_dir is required")
    runs = collect(a.audit_dir, a.tag)
    out = verdict(runs)
    out["runs"] = runs
    print(json.dumps({k: v for k, v in out.items() if k not in ("runs", "mechanism")}, indent=1))
    for rid, m in out.get("mechanism", {}).items():
        print(f"  {rid}: kNN image {m.get('knn_image_N@20')} | image cos {m.get('image_mean_cos')} | "
              f"VISION history {m.get('VISION_hist')}")
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
