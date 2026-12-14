#!/usr/bin/env python3

import argparse
import hashlib
import json
import os
import sys
import time

ARMS = ("vlm2rec", "sft")
STAGES = ("all", "train", "embed")


def light_embed_forward(self, inputs):
    import torch

    entry_device = next(self.model.parameters()).device
    inputs = {k: v.to(entry_device) for k, v in inputs.items() if k != "labels"}
    outputs = self.model(**inputs, output_hidden_states=True, logits_to_keep=1)
    last_hidden = self._get_last_hidden(outputs)
    attn = inputs.get("attention_mask", None)
    if attn is None:
        last_idx = torch.full((last_hidden.size(0),), last_hidden.size(1) - 1, dtype=torch.long,
                              device=last_hidden.device)
    else:
        last_idx = attn.sum(dim=1) - 1
    return self._pooling(last_hidden, last_idx)


def sft_forward(self, fused_seq_repr, fused_target_repr, item_repr):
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


def sample_record(arm, args, users, light_forward=False):
    import torch

    uids = [u for u, _ in users]
    return {
        "arm": arm,
        "seed": args.seed,
        "data_sample_K": args.data_sample_K,
        "light_forward": light_forward,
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
    ap.add_argument("--arm", required=True, choices=ARMS,
                    help="vlm2rec = official WPCL + CRTR; sft = same NT-Xent with penalty weight w = 1 (D-12)")
    ap.add_argument("--official_dir", required=True, help="working copy of third_party/vlm2rec_anon")
    ap.add_argument("--sample_log", required=True, help="JSON written with the hash of the sampled training users")
    ap.add_argument("--stage", default="all", choices=STAGES,
                    help="all = official run_pipeline (train, then item table in the same process); "
                         "train = Trainer only; embed = item table only, from the saved adapter")
    ap.add_argument("--light_forward", action="store_true",
                    help="encode with logits_to_keep=1 and without labels (same hidden states, less memory)")
    known, rest = ap.parse_known_args()

    off = os.path.abspath(known.official_dir)
    sample_log = os.path.abspath(known.sample_log)
    os.makedirs(os.path.dirname(sample_log), exist_ok=True)
    os.chdir(off)
    sys.path.insert(0, off)

    import dataset
    import loss
    import main as official_main
    import models

    sys.argv = ["main.py"] + rest
    args = official_main.parse_args()
    if known.arm == "sft" and args.aux_loss != "none":
        ap.error("--arm sft needs --aux_loss none (D-12: no CRTR)")
    if known.arm == "vlm2rec" and args.aux_loss != "crtr":
        ap.error("--arm vlm2rec needs --aux_loss crtr")

    original_init = dataset.SRDataset.__init__

    def logged_init(self, a, mode="train", *pargs, **kwargs):
        original_init(self, a, mode, *pargs, **kwargs)
        if mode == "train":
            rec = sample_record(known.arm, a, self.user_histories, known.light_forward)
            with open(sample_log, "w", encoding="utf-8") as f:
                json.dump(rec, f, indent=1)
            print(f"[train_arm] {rec['n_users']} training users, sha256 {rec['sha256_sorted_uids']} -> {sample_log}")

    dataset.SRDataset.__init__ = logged_init
    if known.arm == "sft":
        loss.WPCL.forward = sft_forward
        print("[train_arm] arm sft: WPCL penalty disabled (w = 1), no CRTR")
    else:
        print("[train_arm] arm vlm2rec: official WPCL + CRTR")
    if known.light_forward:
        models.VLEmbedder.forward = light_embed_forward
        print("[train_arm] light forward: logits_to_keep=1, labels dropped (hidden states unchanged)")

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
    print(f"[train_arm] stage {known.stage} finished in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
