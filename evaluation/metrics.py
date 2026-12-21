"""
metrics.py
==========
Complete evaluation metric suite for ReliabilityFlow.

Metrics implemented
-------------------
1.  EPE               — endpoint error (mean over valid pixels)
2.  Fl-all            — fraction of pixels where EPE > 3px or > 5% of GT
3.  ECE               — Expected Calibration Error (confidence vs accuracy bins)
4.  MCE               — Maximum Calibration Error
5.  AUSE              — Area Under Sparsification Error curve (Oracle vs model)
6.  AURC              — Area Under Risk-Coverage curve
7.  RobustnessDrop    — relative EPE increase under corruption
8.  FailureDetection  — AUROC of failure-mask vs occlusion labels
9.  CalibrationPlot   — (confidence, mean_epe) pairs for reliability diagram
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score


# ---------------------------------------------------------------------------
# Utility: collect predictions into arrays
# ---------------------------------------------------------------------------

def _flatten(
    pred: torch.Tensor,
    gt: torch.Tensor,
    conf: torch.Tensor,
    valid: Optional[torch.Tensor],
    fail_pred: Optional[torch.Tensor] = None,
    fail_gt: Optional[torch.Tensor] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Flatten all tensors to 1-D numpy arrays, applying the validity mask.
    Returns: epe, conf_np, fail_pred_np (or None), fail_gt_np (or None)
    """
    epe = torch.norm(pred - gt, dim=1)          # (B, H, W)
    c   = conf.squeeze(1)                        # (B, H, W)

    if valid is not None:
        if valid.ndim == 4:
            valid = valid.squeeze(1)
        v = valid.bool()
        epe = epe[v].cpu().numpy()
        c   = c  [v].cpu().numpy()
        fp  = fail_pred.squeeze(1)[v].cpu().numpy() if fail_pred is not None else None
        fg  = fail_gt  .squeeze(1)[v].cpu().numpy() if fail_gt   is not None else None
    else:
        epe = epe.flatten().cpu().numpy()
        c   =   c.flatten().cpu().numpy()
        fp  = fail_pred.flatten().cpu().numpy() if fail_pred is not None else None
        fg  = fail_gt  .flatten().cpu().numpy() if fail_gt   is not None else None

    return epe, c, fp, fg


# ---------------------------------------------------------------------------
# 1. EPE
# ---------------------------------------------------------------------------

def compute_epe(
    pred: torch.Tensor,
    gt: torch.Tensor,
    valid: Optional[torch.Tensor] = None,
) -> float:
    epe = torch.norm(pred - gt, dim=1)
    if valid is not None:
        if valid.ndim == 4:
            valid = valid.squeeze(1)
        epe = epe[valid.bool()]
    return epe.mean().item()


# ---------------------------------------------------------------------------
# 2. Fl-all
# ---------------------------------------------------------------------------

def compute_fl_all(
    pred: torch.Tensor,
    gt: torch.Tensor,
    valid: Optional[torch.Tensor] = None,
    thresh: float = 3.0,
) -> float:
    epe = torch.norm(pred - gt, dim=1)
    mag = torch.norm(gt, dim=1)
    bad = ((epe > thresh) & (epe / (mag + 1e-5) > 0.05)).float()
    if valid is not None:
        if valid.ndim == 4:
            valid = valid.squeeze(1)
        bad = bad[valid.bool()]
    return bad.mean().item()


# ---------------------------------------------------------------------------
# 3 & 4. ECE and MCE
# ---------------------------------------------------------------------------

def compute_ece_mce(
    conf: np.ndarray,
    epe: np.ndarray,
    n_bins: int = 10,
    epe_thresh: float = 3.0,
) -> Tuple[float, float]:
    """
    Treat confidence as "P(correct)" and correct = EPE < threshold.
    ECE = Σ |bin_size/N * |acc(b) - conf(b)||
    MCE = max_b |acc(b) - conf(b)|
    """
    is_correct = (epe < epe_thresh).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece, mce = 0.0, 0.0
    N = len(conf)

    for lo, hi in zip(bins[:-1], bins[1:]):
        # Last bin is closed on the right so conf == 1.0 is counted
        mask = (conf >= lo) & ((conf < hi) if hi < 1.0 else (conf <= hi))
        if mask.sum() == 0:
            continue
        acc_b  = is_correct[mask].mean()
        conf_b = conf[mask].mean()
        gap    = abs(acc_b - conf_b)
        ece   += (mask.sum() / N) * gap
        mce    = max(mce, gap)

    return ece, mce


# ---------------------------------------------------------------------------
# 5. AUSE (Area Under Sparsification Error)
# ---------------------------------------------------------------------------

def compute_ause(
    epe: np.ndarray,
    conf: np.ndarray,
    n_steps: int = 100,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Sort pixels by ascending confidence (least confident removed first).
    At each removal fraction, record the mean EPE of remaining pixels.
    AUSE = area between model sparsification curve and oracle curve.
    Oracle removes pixels in ascending EPE order.
    """
    fractions = np.linspace(0, 0.99, n_steps)

    # Model curve: sort by confidence (low → remove first)
    order_model = np.argsort(conf)
    model_epe   = [np.mean(epe[order_model[int(f * len(epe)):]])
                   for f in fractions]

    # Oracle curve: remove highest-EPE pixels first, i.e. keep the
    # lowest-EPE (1 - f) fraction at each removal fraction f.
    order_oracle = np.argsort(epe)
    oracle_epe   = [np.mean(epe[order_oracle[: max(1, int((1 - f) * len(epe)))]])
                    for f in fractions]

    model_arr  = np.array(model_epe)
    oracle_arr = np.array(oracle_epe)
    ause = float(np.trapz(model_arr - oracle_arr, fractions))
    return ause, model_arr, oracle_arr


# ---------------------------------------------------------------------------
# 6. AURC (Area Under Risk-Coverage curve)
# ---------------------------------------------------------------------------

def compute_aurc(
    epe: np.ndarray,
    conf: np.ndarray,
    n_steps: int = 100,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Coverage τ = fraction of pixels retained (highest confidence first).
    Risk(τ) = mean EPE of retained pixels.
    AURC = integral of risk over coverage.
    Lower is better.
    """
    # Sort by descending confidence (keep most confident first)
    order = np.argsort(conf)[::-1]
    sorted_epe = epe[order]

    coverages = np.linspace(0.01, 1.0, n_steps)
    risks = [np.mean(sorted_epe[:max(1, int(c * len(epe)))]) for c in coverages]
    risks = np.array(risks)
    aurc  = float(np.trapz(risks, coverages))
    return aurc, coverages, risks


# ---------------------------------------------------------------------------
# 7. Robustness drop
# ---------------------------------------------------------------------------

def compute_robustness_drop(
    epe_clean: float,
    epe_corrupted: float,
) -> float:
    """Relative EPE increase under corruption: (epe_corr - epe_clean) / epe_clean."""
    return (epe_corrupted - epe_clean) / (epe_clean + 1e-8)


# ---------------------------------------------------------------------------
# 8. Failure detection AUROC
# ---------------------------------------------------------------------------

def compute_failure_auroc(
    fail_pred: np.ndarray,     # predicted failure probability
    fail_gt: np.ndarray,       # binary ground-truth (1 = failure / occluded)
) -> float:
    """AUROC of the failure mask predictor."""
    if fail_gt.sum() == 0 or fail_gt.sum() == len(fail_gt):
        return float("nan")
    return float(roc_auc_score(fail_gt.astype(int), fail_pred))


# ---------------------------------------------------------------------------
# 9. Reliability diagram data
# ---------------------------------------------------------------------------

def reliability_diagram_data(
    conf: np.ndarray,
    epe: np.ndarray,
    n_bins: int = 10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns: (bin_centers, mean_epe_per_bin, fraction_per_bin)
    Used to plot the confidence vs EPE reliability diagram.
    """
    bins = np.linspace(0, 1, n_bins + 1)
    centers   = (bins[:-1] + bins[1:]) / 2
    mean_epes = np.zeros(n_bins)
    fractions = np.zeros(n_bins)
    N = len(conf)

    for i, (lo, hi) in enumerate(zip(bins[:-1], bins[1:])):
        mask = (conf >= lo) & ((conf < hi) if hi < 1.0 else (conf <= hi))
        fractions[i] = mask.sum() / max(N, 1)
        mean_epes[i] = epe[mask].mean() if mask.sum() > 0 else 0.0

    return centers, mean_epes, fractions


def reliability_accuracy_data(
    conf: np.ndarray,
    epe: np.ndarray,
    n_bins: int = 20,
    epe_thresh: float = 3.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Per-bin empirical accuracy P(EPE < epe_thresh | conf in bin), the
    quantity ECE actually compares against raw confidence. Unlike
    reliability_diagram_data (which stores mean EPE per bin), this is
    exactly the calibration curve needed to fit a post-hoc recalibration
    map (e.g. histogram-binning or isotonic regression), since the
    training-time CalibrationLoss only enforces rank-monotonicity and
    never anchors conf's absolute scale to this quantity.

    Returns: (bin_centers, accuracy_per_bin, fraction_per_bin, count_per_bin)
    """
    is_correct = (epe < epe_thresh).astype(np.float64)
    bins = np.linspace(0, 1, n_bins + 1)
    centers   = (bins[:-1] + bins[1:]) / 2
    accuracy  = np.full(n_bins, np.nan)
    fractions = np.zeros(n_bins)
    counts    = np.zeros(n_bins, dtype=np.int64)
    N = len(conf)

    for i, (lo, hi) in enumerate(zip(bins[:-1], bins[1:])):
        mask = (conf >= lo) & ((conf < hi) if hi < 1.0 else (conf <= hi))
        counts[i] = mask.sum()
        fractions[i] = counts[i] / max(N, 1)
        if counts[i] > 0:
            accuracy[i] = is_correct[mask].mean()

    return centers, accuracy, fractions, counts


# ---------------------------------------------------------------------------
# Complete evaluator
# ---------------------------------------------------------------------------

@dataclass
class EvaluationResult:
    epe:              float = 0.0
    fl_all:           float = 0.0
    ece:              float = 0.0
    mce:              float = 0.0
    ause:             float = 0.0
    aurc:             float = 0.0
    failure_auroc:    float = float("nan")
    robustness_drop:  float = float("nan")
    sparsification_curve: Optional[Tuple[np.ndarray, np.ndarray]] = None
    risk_coverage_curve:  Optional[Tuple[np.ndarray, np.ndarray]] = None
    reliability_diagram:  Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None
    reliability_accuracy: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None

    def to_dict(self) -> Dict[str, float]:
        return {
            "EPE":           self.epe,
            "Fl-all":        self.fl_all,
            "ECE":           self.ece,
            "MCE":           self.mce,
            "AUSE":          self.ause,
            "AURC":          self.aurc,
            "Failure_AUROC": self.failure_auroc,
            "RobustnessDrop":self.robustness_drop,
        }

    def __str__(self) -> str:
        d = self.to_dict()
        lines = [f"  {k:<20}: {v:.4f}" for k, v in d.items()]
        return "EvaluationResult:\n" + "\n".join(lines)


class Evaluator:
    """
    Collects per-batch predictions and computes all metrics at the end.

    Usage
    -----
        evaluator = Evaluator()
        for batch in dataloader:
            out = model.predict(batch['img1'], batch['img2'])
            evaluator.add_batch(
                flow_pred=out['flow'],
                conf=out['conf'],
                flow_gt=batch['flow'],
                valid=batch['valid'],
                fail_mask_pred=out.get('fail_mask'),
                fail_mask_gt=batch.get('occ_mask'),
            )
        result = evaluator.compute()
        print(result)
    """

    def __init__(self, epe_thresh: float = 3.0) -> None:
        self.epe_thresh = epe_thresh
        self._epe_list:       List[np.ndarray] = []
        self._conf_list:      List[np.ndarray] = []
        self._fail_pred_list: List[np.ndarray] = []
        self._fail_gt_list:   List[np.ndarray] = []
        self._fl_all_list:    List[float] = []

    def add_batch(
        self,
        flow_pred: torch.Tensor,
        conf: torch.Tensor,
        flow_gt: torch.Tensor,
        valid: Optional[torch.Tensor] = None,
        fail_mask_pred: Optional[torch.Tensor] = None,
        fail_mask_gt: Optional[torch.Tensor] = None,
    ) -> None:
        with torch.no_grad():
            fl = compute_fl_all(flow_pred, flow_gt, valid, self.epe_thresh)
            self._fl_all_list.append(fl)

            epe, c, fp, fg = _flatten(
                flow_pred, flow_gt, conf, valid, fail_mask_pred, fail_mask_gt
            )
            self._epe_list.append(epe)
            self._conf_list.append(c)
            if fp is not None:
                self._fail_pred_list.append(fp)
            if fg is not None:
                self._fail_gt_list.append(fg)

    def compute(self) -> EvaluationResult:
        epe  = np.concatenate(self._epe_list)
        conf = np.concatenate(self._conf_list)

        ece, mce = compute_ece_mce(conf, epe, epe_thresh=self.epe_thresh)
        ause, model_spar, oracle_spar = compute_ause(epe, conf)
        aurc, coverages, risks        = compute_aurc(epe, conf)
        diag = reliability_diagram_data(conf, epe)
        acc_bin_centers, acc_per_bin, acc_fractions, acc_counts = reliability_accuracy_data(
            conf, epe, epe_thresh=self.epe_thresh
        )

        fail_auroc = float("nan")
        if self._fail_pred_list and self._fail_gt_list:
            fp = np.concatenate(self._fail_pred_list)
            fg = np.concatenate(self._fail_gt_list)
            fail_auroc = compute_failure_auroc(fp, fg)

        return EvaluationResult(
            epe=float(epe.mean()),
            fl_all=float(np.mean(self._fl_all_list)),
            ece=ece,
            mce=mce,
            ause=ause,
            aurc=aurc,
            failure_auroc=fail_auroc,
            sparsification_curve=(model_spar, oracle_spar),
            risk_coverage_curve=(coverages, risks),
            reliability_diagram=diag,
            reliability_accuracy=(acc_bin_centers, acc_per_bin, acc_fractions, acc_counts),
        )

    def reset(self) -> None:
        self.__init__(self.epe_thresh)
