import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

NOTE = ("WPCL penalty of the paper-v1 code evaluated on saved user vectors: in-batch groups of B users, cosine margins "
        "pos - mean(neg) per modality, gap = strong - weak, penalty = 1 + beta * softplus(alpha * gap). Uses the test "
        "split (history seq[:-1], target seq[-1]); training uses seq[:-2] -> seq[-2], so this is an approximation.")


def softplus(x):
    return math.log1p(math.exp(-abs(x))) + max(x, 0.0)


def quantiles(t, qs=(0.1, 0.5, 0.9)):
    import torch

    return {f"p{int(q * 100)}": round(torch.quantile(t, q).item(), 6) for q in qs}


def summarize(t):
    out = {"mean": round(t.mean().item(), 6), "std": round(t.std().item(), 6),
           "min": round(t.min().item(), 6), "max": round(t.max().item(), 6)}
    out.update(quantiles(t))
    return out


def probe(u_text, u_image, i_text, i_image, targets, alpha, beta, temp=0.05, batch=8, rounds=50, seed=0):
    import torch
    import torch.nn.functional as F

    u_t, u_v = F.normalize(u_text.float(), dim=-1), F.normalize(u_image.float(), dim=-1)
    t_t, t_v = F.normalize(i_text.float()[targets], dim=-1), F.normalize(i_image.float()[targets], dim=-1)
    g = torch.Generator().manual_seed(seed)
    n = u_t.size(0) // batch * batch
    eye = torch.eye(batch, dtype=torch.bool)
    m_t, m_v, gaps, logp, spread = [], [], [], [], []
    for _ in range(rounds):
        perm = torch.randperm(u_t.size(0), generator=g)[:n].view(-1, batch)
        for idx in perm:
            st, sv = u_t[idx] @ t_t[idx].T, u_v[idx] @ t_v[idx].T
            mt = st.diagonal() - st.masked_fill(eye, 0).sum(1) / (batch - 1)
            mv = sv.diagonal() - sv.masked_fill(eye, 0).sum(1) / (batch - 1)
            gap = torch.maximum(mt, mv) - torch.minimum(mt, mv)
            pen = 1 + beta * F.softplus(alpha * gap)
            fused = F.normalize(u_t[idx] + u_v[idx], dim=-1) @ F.normalize(t_t[idx] + t_v[idx], dim=-1).T / temp
            m_t.append(mt)
            m_v.append(mv)
            gaps.append(gap)
            logp.append(pen.log())
            spread.append(fused.masked_select(~eye).std().unsqueeze(0))
    m_t, m_v, gaps, logp, spread = (torch.cat(x) for x in (m_t, m_v, gaps, logp, spread))
    dlogp = beta * alpha * torch.sigmoid(alpha * gaps) / torch.exp(logp)
    return {
        "note": NOTE, "alpha": alpha, "beta": beta, "temp_cf": temp, "batch": batch, "rounds": rounds,
        "n_users": int(u_t.size(0)), "n_user_draws": int(gaps.numel()),
        "margin_text": summarize(m_t), "margin_image": summarize(m_v),
        "share_image_weak": round((m_v < m_t).float().mean().item(), 4),
        "gap": summarize(gaps), "log_penalty": summarize(logp),
        "log_penalty_cv": round((logp.std() / logp.mean()).item(), 6),
        "fused_negative_logit_std": summarize(spread),
        "dlogpenalty_dgap_mean": round(dlogp.mean().item(), 6),
        "fused_logit_per_unit_cosine": 1.0 / temp,
        "ratio_penalty_path_to_fused_path": round(dlogp.mean().item() * temp, 6),
    }


def wpcl_params(path):
    import torch

    st = torch.load(path, map_location="cpu", weights_only=True)
    return softplus(float(st["raw_alpha"])), softplus(float(st["raw_beta"]))


def load_tables(d):
    from fullrank_eval import load_item_table

    tab, _ = load_item_table(d)
    return tab["text_embeddings"], tab["image_embeddings"]


def selftest():
    import torch

    torch.manual_seed(0)
    n, h = 64, 16
    i_text = torch.randn(40, h)
    targets = torch.randint(0, 40, (n,))
    u_text = i_text[targets] + 0.1 * torch.randn(n, h)
    common = torch.randn(h)
    u_image = common + 0.01 * torch.randn(n, h)
    i_image2 = common + 0.01 * torch.randn(40, h)
    out = probe(u_text, u_image, i_text, i_image2, targets, 0.5, 0.8, rounds=5)
    assert out["share_image_weak"] > 0.9, out["share_image_weak"]
    assert out["margin_text"]["mean"] > 0.5 > abs(out["margin_image"]["mean"])
    assert 1.5 < math.exp(out["log_penalty"]["mean"]) < 2.0
    zero = probe(u_text, u_image, i_text, i_image2, targets, 0.5, 0.0, rounds=2)
    assert abs(zero["log_penalty"]["max"]) < 1e-6
    assert abs(softplus(math.log(math.expm1(0.5))) - 0.5) < 1e-9
    print("selftest OK: margins, gap, penalty (beta = 0 gives penalty 1), softplus decode")


def main():
    ap = argparse.ArgumentParser(description=NOTE)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--user_emb", help=".pt from readout_probe (--save_user_emb) or fullrank_eval (--save_user_emb)")
    ap.add_argument("--pool", default=None, help="image pooling key for readout_probe files (e.g. code_last)")
    ap.add_argument("--table_dir", help="official-format item table whose text/image rows are the targets")
    ap.add_argument("--wpcl_state", default=None, help="wpcl_state.pt; default alpha 0.5, beta 0.8 (init)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--rounds", type=int, default=50)
    ap.add_argument("--label", required=False, default="run")
    ap.add_argument("--out")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    import torch

    d = torch.load(args.user_emb, map_location="cpu", weights_only=False)
    image = d["image"][args.pool] if isinstance(d["image"], dict) else d["image"]
    i_text, i_image = load_tables(args.table_dir)
    alpha, beta = wpcl_params(args.wpcl_state) if args.wpcl_state else (0.5, 0.8)
    res = probe(d["text"], image, i_text, i_image, d["targets"].long(), alpha, beta, batch=args.batch, rounds=args.rounds)
    res.update({"label": args.label, "user_emb": os.path.abspath(args.user_emb), "pool": args.pool,
                "table_dir": os.path.abspath(args.table_dir), "wpcl_state": args.wpcl_state})
    data = {}
    if args.out and os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as f:
            data = json.load(f)
    data[args.label] = res
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1)
    print(f"[penalty] {args.label}: margin text {res['margin_text']['mean']:.4f} image {res['margin_image']['mean']:.4f} | "
          f"image weak {res['share_image_weak']:.2%} | penalty exp(log) mean {math.exp(res['log_penalty']['mean']):.3f}, "
          f"log std {res['log_penalty']['std']:.4f} | penalty path / fused path {res['ratio_penalty_path_to_fused_path']}")


if __name__ == "__main__":
    main()
