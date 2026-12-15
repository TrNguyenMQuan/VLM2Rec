import ast
import glob
import json
import os
import re
import sys

MODALITIES = (("FUSION", "fused_embeddings"), ("TEXT", "text_embeddings"), ("VISION", "image_embeddings"))


def parse_cli(argv):
    parsed = {}
    for i in range(0, len(argv), 2):
        key = argv[i].lstrip("-")
        value = argv[i + 1]
        try:
            value = eval(value)
        except Exception:
            pass
        parsed[key] = value
    return parsed


def load_tables(emb_dir):
    import torch

    files = sorted(glob.glob(os.path.join(emb_dir, "item_emb_*.pt")), key=lambda p: int(re.findall(r"\d+", os.path.basename(p))[-1]))
    parts = [torch.load(f, map_location="cpu", weights_only=True) for f in files]
    sids = torch.cat([p["sids"] for p in parts]).long()
    if not torch.equal(sids, torch.arange(1, sids.numel() + 1)):
        raise RuntimeError(f"rows of {emb_dir} are not sids 1..N in order")
    out = {}
    for name, key in MODALITIES:
        t = torch.cat([p[key] for p in parts]).float()
        out[name] = torch.cat([torch.zeros(1, t.size(1)), t], dim=0)
    return out


def to_metrics(post_fix):
    d = ast.literal_eval(post_fix)
    return {"H@5": float(d["HR@5"]), "H@10": float(d["HR@10"]), "H@20": float(d["HR@20"]),
            "N@5": float(d["NDCG@5"]), "N@10": float(d["NDCG@10"]), "N@20": float(d["NDCG@20"])}


def main():
    params = parse_cli(sys.argv[1:])
    emb_dir = params.pop("dropout_emb_dir")
    out_json = params.pop("dropout_out")
    if params.get("emb_fusion") != "modality_only" or not params.get("lm_embed"):
        raise SystemExit("plug dropout test is defined for lm_embed=True, emb_fusion=modality_only")
    if not os.path.exists(params["checkpoint_path"]):
        raise SystemExit(f"checkpoint not found: {params['checkpoint_path']}")
    params["do_eval"] = True

    sys.path.insert(0, os.getcwd())
    import main as cfmain
    import trainer as cftrainer
    from model.abstract_model import Emb

    tables = load_tables(emb_dir)
    state = {"table": None, "post_fix": None}
    original_forward = Emb.forward
    original_score = cftrainer.Trainer._full_sort_score

    def forward(self, sequence):
        if state["table"] is None:
            return original_forward(self, sequence)
        return self.projector(state["table"].to(sequence.device)[sequence])

    def score(self, epoch, answers, pred_list):
        res = original_score(self, epoch, answers, pred_list)
        state["post_fix"] = res[1]
        return res

    Emb.forward = forward
    cftrainer.Trainer._full_sort_score = score

    class Args:
        def __init__(self, **entries):
            self.__dict__.update(entries)

        def __str__(self):
            return "\n".join(f"{k} : {v}" for k, v in sorted(self.__dict__.items()))

    result = {"checkpoint_path": params["checkpoint_path"], "emb_dir": emb_dir}
    for name, _ in MODALITIES:
        state["table"] = tables[name]
        state["post_fix"] = None
        cfmain.main(Args(**dict(params)))
        if state["post_fix"] is None:
            raise RuntimeError(f"{name}: no test score captured")
        result[name] = to_metrics(state["post_fix"])
        print(f"[plug_dropout] {name}: {result[name]}", flush=True)
    t, v = result["TEXT"]["N@20"], result["VISION"]["N@20"]
    result["gap_pct"] = round((t - v) / v * 100, 2) if v else None
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print(f"[plug_dropout] -> {out_json}")


if __name__ == "__main__":
    main()
