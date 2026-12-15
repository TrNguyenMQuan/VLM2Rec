import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from readout_probe import LETTER, POOLS

RULE = ("D-28 (registered 2026-12-16, before any B3 number): against (a) code_last from the same pass, the winner is the "
        "variant with the largest gain in item-table image kNN N@20 (table_probe image|last), provided the gain is "
        ">= min_gain and the mean cosine between two items decreases. Direct is reported for every variant; F3 (D-29) "
        "is judged on the winner only: winner exists and VISION direct H@20 >= factor x random (cosine, masked).")


def decide(probe, readout, prefix, min_gain=0.002, factor=5.0, baseline="code_last"):
    def knn(p, key="image|last"):
        return probe["probe"][f"{prefix}{p}"][key]["N@20"]

    def cos(p):
        return probe["geometry"][f"{prefix}{p}"]["image"]["mean_cos"]

    base_knn, base_cos = knn(baseline), cos(baseline)
    rows = {}
    for p in POOLS:
        geo = probe["geometry"][f"{prefix}{p}"]["image"]
        d = readout.get("direct", {}).get(p, {})
        gain = round(knn(p) - base_knn, 6)
        rows[p] = {
            "letter": LETTER[p], "knn_image_N@20": knn(p), "knn_image_centered_N@20": knn(p, "image|last|centered"),
            "knn_fused_N@20": knn(p, "fused|last"), "mean_cos": geo["mean_cos"], "eff_rank_centered": geo["eff_rank_centered"],
            "gain_vs_a": gain, "qualifies": p != baseline and gain >= min_gain and geo["mean_cos"] < base_cos,
            "direct_N@20_cosine": d.get("N@20"), "VISION_H@20_over_random": d.get("VISION_H@20_over_random"),
        }
    cands = [p for p in POOLS if rows[p]["qualifies"]]
    winner = max(cands, key=lambda p: rows[p]["gain_vs_a"]) if cands else None
    f3 = None
    if winner is not None:
        ratio = rows[winner]["VISION_H@20_over_random"]
        f3 = {"vision_over_random": ratio, "threshold": factor, "pass": ratio is not None and ratio >= factor}
    return {"rule": RULE, "min_gain": min_gain, "factor": factor, "baseline": baseline, "rows": rows,
            "winner": winner, "winner_letter": LETTER.get(winner), "F3": f3 if f3 else {"pass": False, "reason": "no variant qualifies"}}


def selftest():
    probe = {"probe": {}, "geometry": {}}
    readout = {"direct": {}}
    vals = {"code_last": (0.0150, 0.996, 1.0), "gen_prompt": (0.0165, 0.99, 3.0), "vision_end": (0.0190, 0.997, 9.0),
            "visual_mean": (0.0200, 0.95, 6.0), "official_mean": (0.0151, 0.90, 2.0), "last_visual": (0.0185, 0.97, 4.0)}
    for p, (k, c, r) in vals.items():
        probe["probe"][f"img_{p}"] = {"image|last": {"N@20": k}, "image|last|centered": {"N@20": k}, "fused|last": {"N@20": k}}
        probe["geometry"][f"img_{p}"] = {"image": {"mean_cos": c, "eff_rank_centered": 30.0}}
        readout["direct"][p] = {"N@20": {}, "VISION_H@20_over_random": r}
    out = decide(probe, readout, "img_")
    assert out["winner"] == "visual_mean" and out["F3"]["pass"], out["winner"]
    assert not out["rows"]["vision_end"]["qualifies"] and not out["rows"]["official_mean"]["qualifies"]
    readout["direct"]["visual_mean"]["VISION_H@20_over_random"] = 4.9
    assert decide(probe, readout, "img_")["F3"]["pass"] is False
    for p in vals:
        probe["probe"][f"img_{p}"]["image|last"]["N@20"] = 0.0150
    assert decide(probe, readout, "img_")["winner"] is None
    print("selftest OK: B3 selection rule (gain >= min_gain and lower mean cos; F3 on the winner)")


def main():
    ap = argparse.ArgumentParser(description=RULE)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--probe")
    ap.add_argument("--readout")
    ap.add_argument("--prefix", default="img_")
    ap.add_argument("--min_gain", type=float, default=0.002)
    ap.add_argument("--factor", type=float, default=5.0)
    ap.add_argument("--out")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    with open(args.probe, encoding="utf-8") as f:
        probe = json.load(f)
    with open(args.readout, encoding="utf-8") as f:
        readout = json.load(f)
    out = decide(probe, readout, args.prefix, args.min_gain, args.factor)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    for p, r in out["rows"].items():
        print(f"({r['letter']}) {p:14s} kNN image N@20 {r['knn_image_N@20']:.4f} (gain {r['gain_vs_a']:+.4f}) "
              f"cos {r['mean_cos']:.4f} | VISION direct / random {r['VISION_H@20_over_random']} | qualifies {r['qualifies']}")
    print(f"winner: {out['winner']} | F3: {out['F3']}")


if __name__ == "__main__":
    main()
