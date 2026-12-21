"""
reliability_flow_net.py
=======================
ReliabilityFlow: a RAFT-derived two-head optical-flow network that jointly
predicts dense motion vectors and a calibrated reliability map (log-variance,
confidence score, and optional binary failure mask).

Key design choices
------------------
* The backbone follows RAFT's feature encoder, all-pairs correlation volume,
  and recurrent GRU update operator — preserving the correlation and update
  design, so that the only change is the reliability head.
* A parallel ConfidenceHead (inside the UpdateBlock) reads from the GRU hidden
  state at every iteration and predicts per-pixel log-variance and confidence.
* At inference, the final-iteration outputs are used; during training, all
  intermediate predictions are used for deep-supervision.
* An optional mask-guided upsampling (from RAFT's convex upsampler) restores
  the flow to full resolution.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .feature_encoder import FeatureEncoder, ContextEncoder
from .correlation import CorrBlock
from .update_block import UpdateBlock
from utils.flow_utils import coords_grid, upflow


# ---------------------------------------------------------------------------
# Convex upsampler (RAFT)
# ---------------------------------------------------------------------------

class ConvexUpsampler(nn.Module):
    """
    Predict a (B, 8*8*9, H, W) mask used to combine a 9-neighbourhood of
    low-res flow values into a high-res (×8) output via a soft convex
    combination.  Produces sharper edges than bilinear upsampling.
    """

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.mask_head = nn.Sequential(
            nn.Conv2d(hidden_dim, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 64 * 9, 1),
        )

    def forward(self, h: torch.Tensor, flow: torch.Tensor, scale: int = 8) -> torch.Tensor:
        """
        h    : (B, hidden_dim, H, W)
        flow : (B, 2, H, W)
        Returns upsampledflow (B, 2, H*scale, W*scale)
        """
        mask = self.mask_head(h)                      # (B, 576, H, W)
        B, _, H, W = flow.shape

        # Unfold: for each pixel collect 3×3 neighbourhood
        up_flow = F.unfold(flow, kernel_size=3, padding=1)  # (B, 2*9, H*W)
        up_flow = up_flow.view(B, 2, 9, H, W)

        mask = mask.view(B, 1, 9, scale, scale, H, W)
        mask = torch.softmax(mask, dim=2)

        up_flow = up_flow.view(B, 2, 9, 1, 1, H, W)
        up_flow = (mask * up_flow).sum(dim=2)              # (B, 2, scale, scale, H, W)
        up_flow = up_flow.permute(0, 1, 4, 2, 5, 3)       # (B, 2, H, scale, W, scale)
        up_flow = up_flow.reshape(B, 2, H * scale, W * scale)
        return up_flow * scale                             # rescale magnitude


# ---------------------------------------------------------------------------
# Confidence upsampler (simpler bilinear — confidence doesn't need sharp edges)
# ---------------------------------------------------------------------------

def _upsample_conf(conf: torch.Tensor, scale: int = 8) -> torch.Tensor:
    return F.interpolate(conf, scale_factor=scale, mode="bilinear", align_corners=False)


# ---------------------------------------------------------------------------
# ReliabilityFlow model
# ---------------------------------------------------------------------------

class ReliabilityFlow(nn.Module):
    """
    Reliability-aware optical flow model.

    Parameters
    ----------
    feature_dim   : encoder output channels (default 256)
    hidden_dim    : GRU hidden channels (default 128)
    context_dim   : context channels (default 128)
    corr_levels   : correlation pyramid levels (default 4)
    corr_radius   : neighbourhood radius per level (default 4)
    iters         : number of GRU update iterations (default 12)
    upsample      : if True, use convex upsampler; else bilinear ×8
    predict_failure: if True, confidence head also predicts binary failure mask
    """

    def __init__(
        self,
        feature_dim: int = 256,
        hidden_dim: int = 128,
        context_dim: int = 128,
        corr_levels: int = 4,
        corr_radius: int = 4,
        iters: int = 12,
        upsample: bool = True,
        predict_failure: bool = True,
    ) -> None:
        super().__init__()

        self.iters = iters
        self.hidden_dim = hidden_dim
        self.context_dim = context_dim
        self.corr_levels = corr_levels
        self.corr_radius = corr_radius
        self.upsample = upsample

        corr_dim = corr_levels * (2 * corr_radius + 1) ** 2

        # Encoders
        self.feature_enc = FeatureEncoder(output_dim=feature_dim)
        # Context encoder outputs hidden_dim + context_dim channels; we split in forward
        self.context_enc = ContextEncoder(output_dim=hidden_dim + context_dim)

        # Recurrent update
        self.update_block = UpdateBlock(
            hidden_dim=hidden_dim,
            context_dim=context_dim,
            corr_dim=corr_dim,
            predict_failure=predict_failure,
        )

        # Convex upsampler (flow)
        if upsample:
            self.upsampler = ConvexUpsampler(hidden_dim)

    # ------------------------------------------------------------------
    # Helper: build initial zero flow at 1/8 resolution
    # ------------------------------------------------------------------

    def _init_flow(self, fmap: torch.Tensor) -> torch.Tensor:
        B, _, H, W = fmap.shape
        return torch.zeros(B, 2, H, W, device=fmap.device, dtype=fmap.dtype)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        img1: torch.Tensor,
        img2: torch.Tensor,
        iters: Optional[int] = None,
        flow_init: Optional[torch.Tensor] = None,
        test_mode: bool = False,
    ) -> dict:
        """
        img1, img2 : (B, 3, H, W) normalized RGB, H/W divisible by 8.
        iters      : override self.iters (e.g. fewer steps at inference).
        flow_init  : optional warm-start flow (B, 2, H/8, W/8).
        test_mode  : if True, only return final prediction (no lists).

        Returns
        -------
        dict with keys:
          'flows'     : list of (B, 2, H, W) upsampled flow at each iteration
                        (only the last element in test_mode)
          'log_vars'  : list of (B, 1, H, W) log-variance maps (upsampled)
          'confs'     : list of (B, 1, H, W) confidence maps (upsampled)
          'fail_masks': list of (B, 1, H, W) failure masks (upsampled), if available
          'flow_low'  : final flow at 1/8 resolution
        """
        iters = iters or self.iters

        # ---- Feature extraction ----
        fmap1 = self.feature_enc(img1)              # (B, feat_dim, H/8, W/8)
        fmap2 = self.feature_enc(img2)

        # ---- Context ----
        # Split context encoder output into initial hidden state and context features
        ctx_feat = self.context_enc(img1)           # (B, hidden+ctx, H/8, W/8)
        h, ctx = torch.split(ctx_feat, [self.hidden_dim, self.context_dim], dim=1)
        h   = torch.tanh(h)                         # (B, hidden, H/8, W/8)
        ctx = F.relu(ctx)                           # (B, ctx, H/8, W/8)

        # ---- Correlation volume ----
        corr_block = CorrBlock(
            fmap1, fmap2,
            num_levels=self.corr_levels,
            radius=self.corr_radius,
        )

        # ---- Initial flow ----
        B, _, H, W = fmap1.shape
        coords0 = coords_grid(B, H, W, device=fmap1.device)   # (B, 2, H, W)
        if flow_init is not None:
            coords1 = coords0 + flow_init
        else:
            coords1 = coords0.clone()

        # ---- Iterative refinement ----
        flows, log_vars, confs, fail_masks = [], [], [], []

        for _ in range(iters):
            coords1 = coords1.detach()
            corr = corr_block(coords1)                          # lookup at current estimate

            flow = coords1 - coords0
            h, delta, conf_out = self.update_block(h, ctx, corr, flow)
            coords1 = coords1 + delta

            if not test_mode or _ == iters - 1:
                flow_up = self._upsample_flow(h, coords1 - coords0)
                lv_up   = _upsample_conf(conf_out["log_var"])
                cf_up   = _upsample_conf(conf_out["conf"])
                flows.append(flow_up)
                log_vars.append(lv_up)
                confs.append(cf_up)
                if "fail_mask" in conf_out:
                    fail_masks.append(_upsample_conf(conf_out["fail_mask"]))

        result = {
            "flows": flows,
            "log_vars": log_vars,
            "confs": confs,
            "flow_low": coords1 - coords0,
        }
        if fail_masks:
            result["fail_masks"] = fail_masks
        return result

    # ------------------------------------------------------------------

    def _upsample_flow(self, h: torch.Tensor, flow_low: torch.Tensor) -> torch.Tensor:
        if self.upsample:
            return self.upsampler(h, flow_low, scale=8)
        return upflow(flow_low, factor=8)

    # ------------------------------------------------------------------
    # Inference helpers
    # ------------------------------------------------------------------

    @torch.no_grad()
    def predict(
        self,
        img1: torch.Tensor,
        img2: torch.Tensor,
        iters: int = 20,
    ) -> dict[str, Optional[torch.Tensor]]:
        """
        Convenience inference entry-point.  Returns final flow, confidence, and
        log-variance at full image resolution.  'fail_mask' is None when the
        model was built without predict_failure=True.
        """
        out = self.forward(img1, img2, iters=iters, test_mode=True)
        # fail_mask is stored as logits inside the model (for autocast-safe loss);
        # apply sigmoid here so callers always receive a probability in (0, 1).
        fm = out["fail_masks"][-1] if "fail_masks" in out else None
        return {
            "flow": out["flows"][-1],
            "conf": out["confs"][-1],
            "log_var": out["log_vars"][-1],
            "fail_mask": fm.sigmoid() if fm is not None else None,
        }

    # ------------------------------------------------------------------
    # Bidirectional forward (for consistency losses / occlusion)
    # ------------------------------------------------------------------

    def forward_backward(
        self,
        img1: torch.Tensor,
        img2: torch.Tensor,
        iters: Optional[int] = None,
    ) -> tuple[dict, dict]:
        """Compute forward (1→2) and backward (2→1) flow in one call."""
        fwd = self.forward(img1, img2, iters=iters, test_mode=False)
        bwd = self.forward(img2, img1, iters=iters, test_mode=False)
        return fwd, bwd
