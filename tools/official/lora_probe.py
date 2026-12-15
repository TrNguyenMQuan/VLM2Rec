import collections
import json
import os
import re
import sys

import torch
from safetensors.torch import load_file


def summarize(adapter_dir):
    sd = load_file(os.path.join(adapter_dir, "adapter_model.safetensors"))
    with open(os.path.join(adapter_dir, "adapter_config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    pairs = collections.defaultdict(dict)
    for k, v in sd.items():
        m = re.match(r"(.*)\.lora_([AB])(?:\.default)?\.weight$", k)
        if m:
            pairs[m.group(1)][m.group(2)] = v.float()
    scale = cfg["lora_alpha"] / cfg["r"]
    groups = collections.defaultdict(list)
    for name, ab in pairs.items():
        if "A" not in ab or "B" not in ab:
            continue
        dw = (ab["B"] @ ab["A"]) * scale
        g = "vision" if ".visual." in name else "lm"
        sub = name.split(".")[-1]
        groups[(g, sub)].append((dw.norm().item(), ab["B"].norm().item()))
    out = {}
    for (g, sub), vals in sorted(groups.items()):
        out[f"{g}:{sub}"] = {"n": len(vals), "mean_dW": sum(a for a, _ in vals) / len(vals),
                             "mean_B": sum(b for _, b in vals) / len(vals)}
    tot = collections.defaultdict(float)
    for (g, _sub), vals in groups.items():
        tot[g] += sum(a * a for a, _ in vals)
    out["_total_dW_norm"] = {g: v ** 0.5 for g, v in tot.items()}
    out["_cfg"] = {"r": cfg["r"], "alpha": cfg["lora_alpha"], "dropout": cfg.get("lora_dropout"),
                   "n_targets": len(pairs), "target_modules_sample": sorted(pairs)[:3] + sorted(pairs)[-3:]}
    return out


def wpcl(path):
    if not os.path.exists(path):
        return "missing"
    s = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(s, dict):
        return {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in s.items()}
    return str(s)


def main():
    for d in sys.argv[1:]:
        print("=====", d)
        print(json.dumps(summarize(os.path.join(d, "hf_model")), indent=1))
        print("wpcl_state:", wpcl(os.path.join(d, "wpcl_state.pt")))


if __name__ == "__main__":
    main()
