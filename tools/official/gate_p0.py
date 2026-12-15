import argparse
import glob
import json
import os
import statistics

DATA_SHA = "54160191f4a293a9267f2657e1aaad17bd2bffeeb39d51c69eabd20c6f332273"
SEED42_K1024_USERS_SHA = "67a453937388ff201fcbbfbba8b68b0edd75bc11131725d1b5c8e1bf7fcb85fa"
PAPER = {"vlm2rec_plug_k1024": 0.0662, "sasrec": 0.0483, "vanilla_plug": 0.0463}
ARMS = ("sft", "vlm2rec")
DESCRIPTION = ("Apply the pre-registered P0 gate (DECISIONS D-25, paper-v1 version of 2026-12-15) to one or more unpacked "
               "audit_results/ folders of notebook 03 (one per Kaggle account); records are merged by run id. "
               "Missing runs give INCOMPLETE; BLOCKED means a necessary condition is violated.")


def load_all(dirs, pattern):
    out = []
    for d in dirs:
        for p in sorted(glob.glob(os.path.join(d, pattern))):
            with open(p, encoding="utf-8") as f:
                out.append((p, json.load(f)))
    return out


def rid(arm, tag, k, seed):
    return f"{arm}_{tag}_K{k}_s{seed}"


def main():
    ap = argparse.ArgumentParser(description=DESCRIPTION)
    ap.add_argument("--audit_dir", action="append", required=True)
    ap.add_argument("--data_name", default="Beauty")
    ap.add_argument("--tag", default="pv1")
    ap.add_argument("--k_u", type=int, default=1024)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    ds, tag, k = args.data_name, args.tag, args.k_u

    samples = {}
    for p, r in load_all(args.audit_dir, "sample_*.json"):
        samples[(r["arm"], r["seed"], r["data_sample_K"])] = r
    fullrank = {}
    for p, r in load_all(args.audit_dir, f"fullrank_{ds}_*.json"):
        fullrank[r["tag"]] = r
    stage2 = {}
    for p, recs in load_all(args.audit_dir, f"stage2_{ds}.json"):
        for r in recs:
            if r["label"] in stage2 and len(stage2[r["label"]]["per_seed"]) >= len(r["per_seed"]):
                continue
            stage2[r["label"]] = r
    probes = {}
    for p, r in load_all(args.audit_dir, f"table_probe_{ds}.json"):
        probes.update(r.get("probe", {}))

    issues, missing = [], []
    seeds_ok = []
    for s in args.seeds:
        rec = {a: samples.get((a, s, k)) for a in ARMS}
        if not all(rec.values()):
            missing.append(f"seed {s}: no sample log for {[a for a, v in rec.items() if not v]}")
            continue
        hashes = {a: v["sha256_sorted_uids"] for a, v in rec.items()}
        if len(set(hashes.values())) != 1:
            issues.append(f"seed {s}: user sets differ between arms {hashes}")
        if s == 42 and k == 1024 and hashes["sft"] != SEED42_K1024_USERS_SHA:
            issues.append(f"seed 42: user hash {hashes['sft'][:8]} != {SEED42_K1024_USERS_SHA[:8]} (sampling changed)")
        if any(v.get("code_version") != "paper-v1" for v in rec.values()):
            issues.append(f"seed {s}: sample log not from paper-v1 code")
        seeds_ok.append(s)

    for t, r in fullrank.items():
        if not t.endswith(tuple(f"_{tag}_K{k}_s{s}" for s in args.seeds)) and t != f"vanilla_{tag}":
            continue
        if r.get("code_version") != "paper-v1" or r.get("prompt_version") != "paper-v1":
            issues.append(f"{t}: code/prompt version {r.get('code_version')}/{r.get('prompt_version')}")
        if r.get("data_sha256") != DATA_SHA:
            issues.append(f"{t}: data sha {str(r.get('data_sha256'))[:8]} != {DATA_SHA[:8]}")
        eq = r.get("equivalence_check") or {}
        if any(v.get("status") != "ok" for v in eq.values()):
            issues.append(f"{t}: equivalence check {eq}")

    def plug(arm, s):
        r = stage2.get(f"{rid(arm, tag, k, s)}_plug_modality_only")
        if not r or r.get("code_version") != "paper-v1":
            return None
        return r["mean"]["N@20"], len(r["per_seed"])

    van = stage2.get(f"VLM_Vanilla_{tag}_plug_modality_only")
    sas = stage2.get(f"SASRec_ID_{tag}")
    van_mean = van["mean"]["N@20"] if van else None
    per_seed, diffs = {}, []
    for s in seeds_ok:
        a, b = plug("sft", s), plug("vlm2rec", s)
        if a is None or b is None:
            missing.append(f"seed {s}: no plug result for {'sft' if a is None else 'vlm2rec'}")
            continue
        per_seed[s] = {"sft": a[0], "vlm2rec": b[0], "sasrec_seeds": [a[1], b[1]], "diff": b[0] - a[0]}
        diffs.append(b[0] - a[0])

    if van_mean is None:
        missing.append("no Vanilla plug result")
    complete = len(per_seed) == len(args.seeds) and van_mean is not None
    wins = sum(d > 0 for d in diffs)
    a_ok = complete and wins == len(args.seeds)
    b_ok = complete and all(statistics.mean(v[arm] for v in per_seed.values()) > van_mean for arm in ARMS)
    stop = bool(diffs) and (statistics.mean(diffs) <= 0 or sum(d <= 0 for d in diffs) >= 2)

    mech = {}
    for s in per_seed:
        fr = {a: fullrank.get(rid(a, tag, k, s)) for a in ARMS}
        if all(fr.values()) and all((v.get("vision_H@20_over_random") or 0) >= 5 for v in fr.values()):
            g = {a: fr[a]["dropout_N@20_main"]["gap_pct"] for a in ARMS}
            mech[s] = {"metric": "direct dropout gap % (lower is better)", "sft": g["sft"], "vlm2rec": g["vlm2rec"],
                       "vlm2rec_better": abs(g["vlm2rec"]) < abs(g["sft"])}
        else:
            pr = {a: probes.get(rid(a, tag, k, s), {}).get("image|last", {}).get("N@20") for a in ARMS}
            if None in pr.values():
                mech[s] = {"metric": "item-table image kNN N@20", "missing": True}
            else:
                mech[s] = {"metric": "item-table image kNN N@20 (higher is better)", "sft": pr["sft"], "vlm2rec": pr["vlm2rec"],
                           "vlm2rec_better": pr["vlm2rec"] > pr["sft"]}
    c_ok = complete and sum(bool(m.get("vlm2rec_better")) for m in mech.values()) >= 2

    if issues:
        verdict = "BLOCKED (necessary conditions not met)"
    elif not complete:
        verdict = "INCOMPLETE"
    elif stop:
        verdict = "STOP (VLM2Rec <= SFT): revisit the plan (PROPOSAL P0 rule)"
    elif a_ok and b_ok and c_ok:
        verdict = "PASS (performance + mechanism)"
    elif a_ok and b_ok:
        verdict = "PASS-PERFORMANCE (mechanism not reproduced at this K_u)"
    else:
        verdict = "UNDECIDED: add encoder seeds 45, 46"

    report = {"verdict": verdict, "issues": issues, "missing": missing, "per_seed": per_seed, "vanilla_plug_mean": van_mean,
              "mean_diff": statistics.mean(diffs) if diffs else None, "wins": f"{wins}/{len(args.seeds)}",
              "criteria": {"a": a_ok, "b": b_ok, "c": c_ok, "stop": stop}, "mechanism": mech}
    if per_seed:
        v_mean = statistics.mean(v["vlm2rec"] for v in per_seed.values())
        report["report_only"] = {
            "vlm2rec_plug_mean": v_mean, "paper_vlm2rec_plug_k1024": PAPER["vlm2rec_plug_k1024"],
            "lift_vs_our_sasrec_id": (v_mean / sas["mean"]["N@20"] - 1) if sas else None,
            "paper_lift_vs_sasrec": PAPER["vlm2rec_plug_k1024"] / PAPER["sasrec"] - 1,
            "lift_vs_our_vanilla": (v_mean / van_mean - 1) if van_mean else None,
            "paper_lift_vs_vanilla": PAPER["vlm2rec_plug_k1024"] / PAPER["vanilla_plug"] - 1,
        }
    for line in (f"verdict: {verdict}", f"issues: {issues or 'none'}", f"missing: {missing or 'none'}"):
        print(line)
    print(json.dumps({k: v for k, v in report.items() if k not in ("verdict", "issues", "missing")}, indent=1))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
