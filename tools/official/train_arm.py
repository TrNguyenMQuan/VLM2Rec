#!/usr/bin/env python3

import argparse
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import codever
import image_pool

ARMS = ("vlm2rec", "sft", "msc")
STAGES = ("all", "train", "embed")


def sft_forward_legacy(self, fused_seq_repr, fused_target_repr, item_repr):
    import torch

    B = fused_seq_repr.size(0)
    N = 2 * B
    z_f = torch.cat((fused_seq_repr, fused_target_repr), dim=0)
    sim_f = torch.mm(z_f, z_f.T) / self.args.temp_cf
    mask = self.mask_correlated_samples(B)
    pos_f = torch.cat((torch.diag(sim_f, B), torch.diag(sim_f, -B)), dim=0).reshape(N, 1)
    neg_f = sim_f[mask].reshape(N, -1)
    logits = torch.cat((pos_f, neg_f), dim=1)
    labels = torch.zeros(N, dtype=torch.long, device=logits.device)
    return self.ce(logits, labels)


def make_sft_forward_paper_v1(loss_module):
    def sft_forward(self, fused_seq_repr, fused_target_repr, item_repr):
        import torch
        import torch.nn.functional as F

        if fused_seq_repr.size(0) < 2:
            raise ValueError("SFT needs at least two sequence-target pairs per batch")
        logits = loss_module._cosine_scores(fused_seq_repr, fused_target_repr) / self.temperature
        labels = torch.arange(logits.size(0), device=logits.device)
        return F.cross_entropy(logits, labels)

    return sft_forward


def make_msc_forward_paper_v1(loss_module, weight):
    def msc_forward(self, fused_seq_repr, fused_target_repr, item_repr):
        import torch
        import torch.nn.functional as F

        if fused_seq_repr.size(0) < 2:
            raise ValueError("MSC needs at least two sequence-target pairs per batch")
        text_seq, text_target, image_seq, image_target = item_repr
        labels = torch.arange(fused_seq_repr.size(0), device=fused_seq_repr.device)

        def ce(seq, target):
            return F.cross_entropy(loss_module._cosine_scores(seq, target) / self.temperature, labels)

        return ce(fused_seq_repr, fused_target_repr) + weight * (ce(text_seq, text_target) + ce(image_seq, image_target))

    return msc_forward


def is_paper_v1(loss_module):
    return hasattr(loss_module.WPCL, "alpha") and hasattr(loss_module, "_cosine_scores")


def selftest(official_dir):
    from types import SimpleNamespace

    import torch

    sys.path.insert(0, os.path.abspath(official_dir))
    import loss

    torch.manual_seed(0)
    B, d = 8, 32
    reps = [torch.nn.functional.normalize(torch.randn(B, d), dim=-1) for _ in range(4)]
    fused_seq, fused_tgt = reps[0] + reps[2], reps[1] + reps[3]
    if is_paper_v1(loss):
        wpcl = loss.WPCL(SimpleNamespace(temp_cf=0.05))
        sft = make_sft_forward_paper_v1(loss).__get__(wpcl)
        ours = sft(fused_seq, fused_tgt, tuple(reps))
        cos = torch.nn.functional.normalize(fused_seq, dim=-1) @ torch.nn.functional.normalize(fused_tgt, dim=-1).T
        manual = torch.nn.functional.cross_entropy(cos / 0.05, torch.arange(B))
        with torch.no_grad():
            wpcl.raw_beta.fill_(-60.0)
        official_w1 = wpcl(fused_seq, fused_tgt, tuple(reps))
        assert abs(ours.item() - manual.item()) < 1e-5, (ours.item(), manual.item())
        assert abs(ours.item() - official_w1.item()) < 1e-5, (ours.item(), official_w1.item())
        with torch.no_grad():
            wpcl.raw_beta.fill_(0.0)
        assert wpcl(fused_seq, fused_tgt, tuple(reps)).item() > ours.item() - 1e-6
        print(f"selftest OK ({codever.PAPER_V1}): SFT = CE(cos/tau) = official WPCL with beta -> 0 "
              f"({ours.item():.6f} / {manual.item():.6f} / {official_w1.item():.6f})")
        msc0 = make_msc_forward_paper_v1(loss, 0.0).__get__(wpcl)
        assert abs(msc0(fused_seq, fused_tgt, tuple(reps)).item() - ours.item()) < 1e-6
        leaves = [r.clone().requires_grad_(True) for r in reps]
        msc = make_msc_forward_paper_v1(loss, 0.5).__get__(wpcl)
        value = msc(leaves[0] + leaves[2], leaves[1] + leaves[3], tuple(leaves))
        labels = torch.arange(B)

        def ce(a, b):
            cs = torch.nn.functional.normalize(a, dim=-1) @ torch.nn.functional.normalize(b, dim=-1).T
            return torch.nn.functional.cross_entropy(cs / 0.05, labels)

        want = ce(fused_seq, fused_tgt) + 0.5 * (ce(reps[0], reps[1]) + ce(reps[2], reps[3]))
        assert abs(value.item() - want.item()) < 1e-5, (value.item(), want.item())
        value.backward()
        g_img = leaves[2].grad.norm().item()
        sft_leaves = [r.clone().requires_grad_(True) for r in reps]
        sft(sft_leaves[0] + sft_leaves[2], sft_leaves[1] + sft_leaves[3], tuple(sft_leaves)).backward()
        g_img_sft = sft_leaves[2].grad.norm().item()
        assert g_img > g_img_sft > 0, (g_img, g_img_sft)
        print(f"selftest OK: MSC = CE_fused + 0.5 (CE_text + CE_image) ({value.item():.6f} / {want.item():.6f}); "
              f"weight 0 -> SFT; image-branch grad norm {g_img:.3f} vs SFT {g_img_sft:.3f}")
    else:
        wpcl = loss.WPCL(SimpleNamespace(temp_cf=0.05, device="cpu"))
        with torch.no_grad():
            wpcl.beta.fill_(-60.0)
        official_w1 = wpcl(fused_seq, fused_tgt, tuple(reps))
        ours = sft_forward_legacy(wpcl, fused_seq, fused_tgt, tuple(reps))
        assert abs(ours.item() - official_w1.item()) < 1e-4, (ours.item(), official_w1.item())
        print(f"selftest OK ({codever.LEGACY}): SFT = official symmetric NT-Xent with w -> 1 "
              f"({ours.item():.6f} / {official_w1.item():.6f})")


def sample_record(arm, args, users, light_forward=False, code_version=None, pool="code_last", msc_weight=None):
    import torch

    uids = [u for u, _ in users]
    return {
        "arm": arm,
        "code_version": code_version,
        "seed": args.seed,
        "data_sample_K": args.data_sample_K,
        "light_forward": light_forward,
        "image_pool": pool,
        "text_pool": "code_last",
        "msc_weight": msc_weight,
        "gpu_id": args.gpu_id,
        "cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "n_users": len(uids),
        "sha256_sorted_uids": hashlib.sha256("\n".join(sorted(uids)).encode()).hexdigest(),
        "sha256_sampled_order": hashlib.sha256("\n".join(uids).encode()).hexdigest(),
        "first_uids": uids[:10],
        "uids": uids,
    }


def main():
    ap = argparse.ArgumentParser(
        description="Run the official VLM2Rec main.py as one arm; arguments after the known ones go to main.py")
    ap.add_argument("--selftest", action="store_true", help="check the SFT patch against the working copy's loss.py and exit")
    ap.add_argument("--arm", choices=ARMS,
                    help="vlm2rec = official WPCL + CRTR; sft = the same contrastive loss with penalty 1 and no CRTR (D-12); "
                         "msc = sft + msc_weight * (CE_text + CE_image), per-modality in-batch contrastive (D-31)")
    ap.add_argument("--image_pool", default="code_last", choices=image_pool.IMAGE_POOLS,
                    help="image-side read-out: code_last = official last token; visual_mean = mean of <|image_pad|> "
                         "hidden states (D-30). Text always keeps the last token")
    ap.add_argument("--msc_weight", type=float, default=0.5, help="weight of each per-modality term of --arm msc (D-31)")
    ap.add_argument("--official_dir", required=True, help="working copy of third_party/vlm2rec_anon or vlm2rec_anon_v2")
    ap.add_argument("--sample_log", help="JSON written with the hash of the sampled training users")
    ap.add_argument("--stage", default="all", choices=STAGES,
                    help="all = official run_pipeline (train, then item table in the same process); "
                         "train = Trainer only; embed = item table only, from the saved adapter")
    ap.add_argument("--light_forward", action="store_true",
                    help="encode with logits_to_keep=1 and without labels (same hidden states, less memory)")
    known, rest = ap.parse_known_args()
    if known.selftest:
        selftest(known.official_dir)
        return
    if not known.arm or not known.sample_log:
        ap.error("--arm and --sample_log are required")

    off = os.path.abspath(known.official_dir)
    version = codever.code_version(off)
    sample_log = os.path.abspath(known.sample_log)
    os.makedirs(os.path.dirname(sample_log), exist_ok=True)
    os.chdir(off)
    sys.path.insert(0, off)

    import dataset
    import loss
    import main as official_main
    import models

    if is_paper_v1(loss) != (version == codever.PAPER_V1):
        ap.error(f"loss.py and utils.py of {off} disagree about the code version ({version})")
    sys.argv = ["main.py"] + rest
    args = official_main.parse_args()
    if known.arm == "sft" and args.aux_loss != "none":
        ap.error("--arm sft needs --aux_loss none (D-12: no CRTR)")
    if known.arm == "vlm2rec" and args.aux_loss != "crtr":
        ap.error("--arm vlm2rec needs --aux_loss crtr")
    if known.arm == "msc" and (args.aux_loss != "none" or version != codever.PAPER_V1):
        ap.error("--arm msc needs --aux_loss none and code paper-v1 (D-31)")
    msc_weight = known.msc_weight if known.arm == "msc" else None

    original_init = dataset.SRDataset.__init__

    def logged_init(self, a, mode="train", *pargs, **kwargs):
        original_init(self, a, mode, *pargs, **kwargs)
        if mode == "train":
            rec = sample_record(known.arm, a, self.user_histories, known.light_forward, version, known.image_pool,
                                msc_weight)
            with open(sample_log, "w", encoding="utf-8") as f:
                json.dump(rec, f, indent=1)
            print(f"[train_arm] {rec['n_users']} training users, sha256 {rec['sha256_sorted_uids']} -> {sample_log}")

    dataset.SRDataset.__init__ = logged_init
    if known.arm == "sft" and version == codever.PAPER_V1:
        loss.WPCL.forward = make_sft_forward_paper_v1(loss)
        print("[train_arm] code paper-v1, arm sft: CE(cos(fused_seq, fused_target) / temp_cf) over in-batch targets "
              "(paper Eq. 2 = WPCL with penalty 1), no CRTR; WPCL alpha/beta receive no gradient")
    elif known.arm == "sft":
        loss.WPCL.forward = sft_forward_legacy
        print("[train_arm] code anon-2611, arm sft: symmetric NT-Xent with w = 1, no CRTR")
    elif known.arm == "msc":
        loss.WPCL.forward = make_msc_forward_paper_v1(loss, msc_weight)
        print(f"[train_arm] code paper-v1, arm msc: CE_fused + {msc_weight} * (CE_text + CE_image), CE = CE(cos / temp_cf) "
              "over in-batch targets, no CRTR; WPCL alpha/beta receive no gradient")
    else:
        print(f"[train_arm] code {version}, arm vlm2rec: official WPCL + CRTR")
    if known.light_forward or known.image_pool != "code_last":
        image_pool.install(models, known.image_pool, light=known.light_forward)
        print(f"[train_arm] forward: image read-out {known.image_pool}, text last token, light {known.light_forward}")

    print("\n" + "=" * 60)
    print(f"{'stage':<20}: {known.stage}")
    for k, v in vars(args).items():
        print(f"{k:<20}: {v}")
    print("=" * 60 + "\n")
    t0 = time.time()
    if known.stage == "all":
        official_main.run_pipeline(args)
    elif known.stage == "train":
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        official_main.Trainer(args).train()
    else:
        args.phase = "embed"
        official_main.eval_main(args)
    if known.stage in ("all", "embed"):
        emb_dir = os.path.join(off, "results", "vlm_item_emb", args.data_name, args.save_desc, f"epoch_{args.epochs}",
                               args.model_name.replace("/", "_"))
        with open(os.path.join(emb_dir, "readout.json"), "w", encoding="utf-8") as f:
            json.dump({"text_pool": "code_last", "image_pool": known.image_pool, "arm": known.arm,
                       "msc_weight": msc_weight, "code_version": version}, f, indent=1)
        print(f"[train_arm] read-out recorded -> {emb_dir}/readout.json")
    print(f"[train_arm] stage {known.stage} finished in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
