"""Load the trained ReliabilityFlow checkpoint (flow network after the curriculum)."""
from rf_paths import P, RESULTS_ROOT  # local paths, see README

import torch

from models.reliability_flow_net import ReliabilityFlow

CKPT = P(RESULTS_ROOT, "checkpoints", "checkpoint_final.pth")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ITERS = 20


def load_ours(ckpt_path=CKPT):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model_cfg = ckpt.get("cfg", {}).get("model", {})
    model = ReliabilityFlow(
        feature_dim=model_cfg.get("feature_dim", 256),
        hidden_dim=model_cfg.get("hidden_dim", 128),
        context_dim=model_cfg.get("context_dim", 128),
        corr_levels=model_cfg.get("corr_levels", 4),
        corr_radius=model_cfg.get("corr_radius", 4),
        iters=ITERS,
        upsample=model_cfg.get("upsample", True),
        predict_failure=model_cfg.get("predict_failure", True),
    )
    state = {
        (k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k): v
        for k, v in ckpt["model"].items()
    }
    model.load_state_dict(state)
    model.to(DEVICE).eval()
    return model
