import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plug_dropout_eval import load_tables, parse_cli

HIST = ("FUSION", "TEXT", "VISION")


def main():
    params = parse_cli(sys.argv[1:])
    table_dir = params.pop("hist_table_dir")
    modality = params.pop("hist_modality")
    if modality not in HIST:
        raise SystemExit(f"--hist_modality must be one of {HIST}")
    if params.get("emb_fusion") != "modality_only" or not params.get("lm_embed"):
        raise SystemExit("history-table training is defined for lm_embed=True, emb_fusion=modality_only")
    if str(params.get("loss", "ce")) != "ce":
        raise SystemExit("history-table training needs loss=ce (targets then come from the fused table only)")

    import torch

    sys.path.insert(0, os.getcwd())
    import main as cfmain
    from model.abstract_model import Emb

    tables = load_tables(table_dir)
    hist = tables[modality]
    cache = {}
    original_init = Emb.__init__

    def init(self, args):
        original_init(self, args)
        fused = self.pretrained_item_embeddings.weight.detach().float().cpu()
        if not torch.equal(fused, tables["FUSION"]):
            raise RuntimeError("fused table loaded by the official code differs from --hist_table_dir")

    def forward(self, sequence):
        dev = sequence.device
        if dev not in cache:
            cache[dev] = hist.to(dev)
        return self.projector(cache[dev][sequence])

    Emb.__init__ = init
    Emb.forward = forward
    print(f"[plug_hist] history items from the {modality} table, candidates from the fused table, shared projector",
          flush=True)

    class Args:
        def __init__(self, **entries):
            self.__dict__.update(entries)

        def __str__(self):
            return "\n".join(f"{k} : {v}" for k, v in sorted(self.__dict__.items()))

    cfmain.main(Args(**params))


if __name__ == "__main__":
    main()
