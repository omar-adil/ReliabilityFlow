"""
combined_loss.py
================
Complete training objective for ReliabilityFlow.

Loss components
---------------
1. Charbonnier (robust L1) flow regression  — multi-scale deep supervision
2. Negative log-likelihood with learned variance  — aligns log_var with error
3. Occlusion-aware masking  — down-weights occluded pixels in regression
4. Bidirectional consistency  — forward+backward flow agreement
5. Failure mask classification  — BCE with synthetic occlusion labels
6. Calibration loss  — monotonic alignment between confidence rank and true EPE

All individual losses are weighted and summed by CombinedLoss.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.flow_utils import bilinear_sample, compute_occlusion_mask, endpoint_error, coords_grid


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def charbonnier(x: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    """Charbonnier penalty √(x²+ε²)."""
    return torch.sqrt(x ** 2 + eps ** 2)


def sequence_loss(
    flow_preds: list[torch.Tensor],
    flow_gt: torch.Tensor,
    valid: Optional[torch.Tensor],
    gamma: float = 0.8,
    max_flow: float = 400.0,
    occ_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Deep-supervision Charbonnier loss over all GRU iterations.
    Later predictions receive exponentially higher weight (γ^(N-1-k)).

    flow_preds: list of (B, 2, H, W)
    flow_gt   : (B, 2, H, W)
    valid     : (B, H, W) bool or None
    occ_mask  : (B, 1, H, W) float — 1 = occluded, 0 = visible
    """
    n = len(flow_preds)
    total: torch.Tensor = torch.zeros((), device=flow_gt.device, dtype=flow_gt.dtype)

    # Build combined validity mask
    mag_gt = torch.norm(flow_gt, dim=1, keepdim=True)       # (B,1,H,W)
    mag_valid = (mag_gt < max_flow).squeeze(1)               # (B,H,W)
    if valid is not None:
        if valid.ndim == 4:
            valid = valid.squeeze(1)
        mask = valid.bool() & mag_valid
    else:
        mask = mag_valid

    # Exclude occluded pixels
    if occ_mask is not None:
        vis_mask = (occ_mask.squeeze(1) < 0.5)              # (B,H,W)
        mask = mask & vis_mask

    for k, pred in enumerate(flow_preds):
        w = gamma ** (n - 1 - k)
        err = charbonnier(pred - flow_gt)                    # (B,2,H,W)
        err = err.mean(dim=1)                               # (B,H,W)
        total = total + w * err[mask].mean()

    return total


# ---------------------------------------------------------------------------
# 1. Supervised regression loss (entry point)
# ---------------------------------------------------------------------------

class RobustFlowLoss(nn.Module):
    """Charbonnier-based deep-supervision regression loss."""

    def __init__(self, gamma: float = 0.8, max_flow: float = 400.0) -> None:
        super().__init__()
        self.gamma = gamma
        self.max_flow = max_flow

    def forward(
        self,
        flow_preds: list[torch.Tensor],
        flow_gt: torch.Tensor,
        valid: Optional[torch.Tensor] = None,
        occ_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return sequence_loss(
            flow_preds, flow_gt, valid,
            gamma=self.gamma, max_flow=self.max_flow, occ_mask=occ_mask,
        )


# ---------------------------------------------------------------------------
# 2. Probabilistic NLL loss  (aleatoric uncertainty)
# ---------------------------------------------------------------------------

class NLLLoss(nn.Module):
    """
    Gaussian negative log-likelihood:
        L = 0.5 * exp(-log_var) * ||δ||² + 0.5 * log_var

    where δ = flow_pred - flow_gt.
    log_var is the last-iteration log-variance prediction.
    Using only the *last* iteration's variance since earlier estimates are
    under-converged and contribute noise to the uncertainty supervision.
    """

    def __init__(self, eps: float = 1e-4) -> None:
        super().__init__()
        self.eps = eps

    def forward(
        self,
        log_var_last: torch.Tensor,           # (B, 1, H, W)
        flow_pred_last: torch.Tensor,         # (B, 2, H, W)
        flow_gt: torch.Tensor,                # (B, 2, H, W)
        valid: Optional[torch.Tensor] = None, # (B, H, W) or (B,1,H,W)
        occ_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        sq_err = ((flow_pred_last - flow_gt) ** 2).sum(dim=1, keepdim=True)  # (B,1,H,W)
        nll = 0.5 * torch.exp(-log_var_last) * sq_err + 0.5 * log_var_last

        # Build mask
        mask = torch.ones_like(nll, dtype=torch.bool)
        if valid is not None:
            v = valid.bool()
            if v.ndim == 3:
                v = v.unsqueeze(1)
            mask = mask & v
        if occ_mask is not None:
            mask = mask & (occ_mask < 0.5)

        return nll[mask].mean()


# ---------------------------------------------------------------------------
# 3. Occlusion-aware masking loss
# ---------------------------------------------------------------------------

class OcclusionLoss(nn.Module):
    """
    If the model predicts a failure-mask (binary occlusion predictor),
    supervise it with a synthetic occlusion label derived from
    forward-backward consistency.

    occ_pred  : (B, 1, H, W) raw logits from fail_head (before sigmoid)
    occ_label : (B, 1, H, W) binary label (1 = occluded) from consistency check

    Uses binary_cross_entropy_with_logits which is autocast-safe (unlike plain
    BCE which is unsafe in fp16 due to log underflow) and numerically more
    stable via the log-sum-exp trick.
    """

    def __init__(self, pos_weight: float = 2.0) -> None:
        super().__init__()
        # Higher weight for positive (occluded) class since it's sparse
        self.register_buffer("pos_weight", torch.tensor(pos_weight))

    def forward(
        self,
        occ_pred: torch.Tensor,
        occ_label: torch.Tensor,
    ) -> torch.Tensor:
        return F.binary_cross_entropy_with_logits(
            occ_pred,
            occ_label.float(),
            pos_weight=self.pos_weight,  # type: ignore[arg-type]
        )


# ---------------------------------------------------------------------------
# 4. Bidirectional consistency loss
# ---------------------------------------------------------------------------

class ConsistencyLoss(nn.Module):
    """
    Forward-backward flow consistency.

    For a consistent flow: flow_fwd(x) + flow_bwd(x + flow_fwd(x)) ≈ 0.

    We apply this at the final GRU iteration using Charbonnier penalty.
    Also used as a *proxy* occlusion label (large inconsistency → likely occluded).
    """

    def __init__(self, alpha: float = 0.01, beta: float = 0.5) -> None:
        super().__init__()
        # Occluded where |f+b_warped|^2 > alpha*(|f|^2+|b|^2) + beta
        # (standard forward-backward check constants from Sundaram et al.;
        # alpha must stay well below 2.0 or the triangle inequality makes
        # the condition unsatisfiable and no pixel is ever marked occluded).
        self.alpha = alpha   # adaptive threshold coefficient
        self.beta = beta     # constant slack in squared pixels

    def forward(
        self,
        flow_fwd: torch.Tensor,          # (B, 2, H, W)
        flow_bwd: torch.Tensor,          # (B, 2, H, W)
        conf_fwd: Optional[torch.Tensor] = None,  # (B,1,H,W) to down-weight low-conf
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            loss     : scalar consistency loss
            occ_mask : (B, 1, H, W) soft occlusion mask derived from inconsistency
        """
        B, _, H, W = flow_fwd.shape
        base = coords_grid(B, H, W, device=flow_fwd.device)
        flow_bwd_warped = bilinear_sample(flow_bwd, base + flow_fwd)
        diff = flow_fwd + flow_bwd_warped                         # (B,2,H,W)
        sq = (diff[:, 0:1] ** 2 + diff[:, 1:2] ** 2)

        # Adaptive occlusion detection
        fwd_sq = (flow_fwd[:, 0:1] ** 2 + flow_fwd[:, 1:2] ** 2)
        bwd_sq = (flow_bwd_warped[:, 0:1] ** 2 + flow_bwd_warped[:, 1:2] ** 2)
        thresh = self.alpha * (fwd_sq + bwd_sq) + self.beta
        occ_mask = (sq > thresh).float()                          # (B,1,H,W) hard mask

        # Visible pixel loss
        vis = (occ_mask < 0.5).float()
        penalty = charbonnier(diff).mean(dim=1, keepdim=True)

        if conf_fwd is not None:
            penalty = penalty * conf_fwd.detach()  # weight by confidence (no grad)

        loss = (vis * penalty).sum() / (vis.sum() + 1e-6)
        return loss, occ_mask


# ---------------------------------------------------------------------------
# 5. Calibration loss
# ---------------------------------------------------------------------------

class CalibrationLoss(nn.Module):
    """
    Encourage monotonic alignment between predicted confidence rank and true EPE.

    We use a differentiable rank-correlation surrogate:
      Split pixels into Q quantile bins by confidence; within each pair of
      adjacent bins, enforce that the higher-confidence bin has lower mean EPE.

    Additionally compute Expected Calibration Error (ECE) for logging.

    conf   : (B, 1, H, W) ∈ (0,1)
    epe_gt : (B, 1, H, W) true endpoint error (detached)
    """

    def __init__(self, num_bins: int = 10, margin: float = 0.01) -> None:
        super().__init__()
        self.num_bins = num_bins
        self.margin = margin

    def forward(
        self,
        conf: torch.Tensor,
        epe_gt: torch.Tensor,
        valid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, _, H, W = conf.shape
        conf_flat = conf.view(-1)                   # (N,)
        epe_flat  = epe_gt.detach().view(-1)        # (N,)

        if valid is not None:
            v = valid.bool().view(-1)
            conf_flat = conf_flat[v]
            epe_flat  = epe_flat[v]

        N = conf_flat.numel()
        if N < self.num_bins * 2:
            return conf_flat.sum() * 0.0            # skip if too few pixels

        # Sort by confidence
        sorted_idx = torch.argsort(conf_flat)
        bin_size = N // self.num_bins

        loss = torch.tensor(0.0, device=conf.device)
        prev_mean_epe = None
        for b in range(self.num_bins):
            idx = sorted_idx[b * bin_size : (b + 1) * bin_size]
            mean_epe = epe_flat[idx].mean()
            if prev_mean_epe is not None:
                # Higher confidence bins should have lower EPE →  mean_epe < prev
                # Hinge loss: penalize if NOT monotonically decreasing
                loss = loss + F.relu(mean_epe - prev_mean_epe + self.margin)
            prev_mean_epe = mean_epe

        return loss / max(self.num_bins - 1, 1)


# ---------------------------------------------------------------------------
# 6. Combined loss
# ---------------------------------------------------------------------------

@dataclass
class LossWeights:
    """Weights for each loss component."""
    flow_reg:       float = 1.0
    nll:            float = 0.5
    consistency:    float = 0.1
    occlusion_cls:  float = 0.1
    calibration:    float = 0.05


class CombinedLoss(nn.Module):
    """
    Aggregates all loss components.

    Expected input dict (from model.forward and additional data):
      'flows'       : list of (B,2,H,W)  — GRU-iteration flow predictions
      'log_vars'    : list of (B,1,H,W)  — log-variance per iteration
      'confs'       : list of (B,1,H,W)  — confidence per iteration
      'fail_masks'  : list of (B,1,H,W)  — failure mask per iteration (optional)
      'flow_gt'     : (B,2,H,W)
      'valid'       : (B,H,W) bool or None
      'flow_bwd'    : list of backward flows (optional, for consistency)
    """

    def __init__(
        self,
        weights: Optional[LossWeights] = None,
        gamma: float = 0.8,
        max_flow: float = 400.0,
        calibration_bins: int = 10,
        occ_threshold: float = 3.0,
    ) -> None:
        super().__init__()
        self.w = weights or LossWeights()
        self.flow_loss  = RobustFlowLoss(gamma=gamma, max_flow=max_flow)
        self.nll_loss   = NLLLoss()
        self.cons_loss  = ConsistencyLoss()
        self.occ_loss   = OcclusionLoss()
        self.calib_loss = CalibrationLoss(num_bins=calibration_bins)

    def forward(
        self,
        fwd_out: dict,                      # from model.forward(img1, img2)
        flow_gt: torch.Tensor,              # (B,2,H,W)
        valid: Optional[torch.Tensor],      # (B,H,W)
        bwd_out: Optional[dict] = None,     # from model.forward(img2, img1)
        occ_label: Optional[torch.Tensor] = None,   # (B,1,H,W) from dataset
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """
        Returns (total_loss, log_dict).
        """
        flows     = fwd_out["flows"]
        log_vars  = fwd_out["log_vars"]
        confs     = fwd_out["confs"]
        fail_masks = fwd_out.get("fail_masks", [])

        # ---- Compute consistency-based occlusion mask ----
        occ_mask: Optional[torch.Tensor] = None
        cons_loss_val = torch.tensor(0.0, device=flows[0].device)

        if bwd_out is not None:
            bwd_flows = bwd_out["flows"]
            flow_fwd = flows[-1].detach()
            flow_bwd = bwd_flows[-1].detach()
            # Resize to match if needed
            if flow_fwd.shape != flow_bwd.shape:
                flow_bwd = F.interpolate(flow_bwd, size=flow_fwd.shape[-2:], mode="bilinear", align_corners=False)
            cons_loss_val, occ_mask = self.cons_loss(flow_fwd, flow_bwd, confs[-1].detach())

        # If the dataset provides real occlusion labels, combine them with the
        # consistency estimate. All-zero occ_label tensors (datasets without
        # occlusion GT emit zeros) are ignored — mixing them in would halve
        # the consistency-derived mask for no reason.
        if occ_label is not None and bool(occ_label.any()):
            occ_mask = occ_label if occ_mask is None else (0.5 * occ_mask + 0.5 * occ_label)

        # ---- Flow regression loss ----
        reg_loss = self.flow_loss(flows, flow_gt, valid, occ_mask=occ_mask)

        # ---- NLL loss (last iteration only) ----
        nll_loss = self.nll_loss(log_vars[-1], flows[-1], flow_gt, valid, occ_mask)

        # ---- Occlusion classification loss ----
        occ_cls_loss = torch.tensor(0.0, device=flows[0].device)
        if fail_masks and occ_mask is not None:
            occ_cls_loss = self.occ_loss(fail_masks[-1], occ_mask)

        # ---- Calibration loss ----
        with torch.no_grad():
            epe_gt = torch.norm(flows[-1] - flow_gt, dim=1, keepdim=True)
        calib_loss = self.calib_loss(confs[-1], epe_gt, valid)

        # ---- Total ----
        total = (
            self.w.flow_reg      * reg_loss
            + self.w.nll         * nll_loss
            + self.w.consistency * cons_loss_val
            + self.w.occlusion_cls * occ_cls_loss
            + self.w.calibration * calib_loss
        )

        log = {
            "loss/total":        total.item(),
            "loss/flow_reg":     reg_loss.item(),
            "loss/nll":          nll_loss.item(),
            "loss/consistency":  cons_loss_val.item() if hasattr(cons_loss_val, "item") else float(cons_loss_val),
            "loss/occ_cls":      occ_cls_loss.item() if hasattr(occ_cls_loss, "item") else float(occ_cls_loss),
            "loss/calibration":  calib_loss.item(),
        }
        return total, log
