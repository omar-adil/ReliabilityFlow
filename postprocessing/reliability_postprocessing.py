"""
reliability_postprocessing.py
==============================
Confidence-guided post-processing modules that improve downstream tasks by
leveraging the ReliabilityFlow confidence map.

Modules
-------
1.  ConfidenceGuidedSmoothing   — edge-preserving bilateral-like smoothing
2.  ConfidenceBasedRejection    — reject low-confidence pixels before use
3.  ConfidenceMotionSegmentation— cluster motion with trust-weighted optimization
4.  ConfidenceGuidedInterpolation — frame interpolation with confidence masking
5.  ConfidenceGatedTracker      — suppress unreliable optical-flow tracking paths
6.  DownstreamDecisionRules     — high-level decision utilities
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from utils.flow_utils import bilinear_sample, coords_grid


# ---------------------------------------------------------------------------
# 1. Confidence-guided flow smoothing
# ---------------------------------------------------------------------------

class ConfidenceGuidedSmoothing:
    """
    Smooth the flow field using a confidence-weighted bilateral filter.

    High-confidence pixels anchor the smooth; low-confidence pixels borrow
    from nearby high-confidence neighbours.  This is equivalent to a
    confidence-weighted joint bilateral filter with the confidence map as
    the range kernel and the image as the guide.

    Parameters
    ----------
    sigma_s : spatial Gaussian σ (pixels)
    sigma_c : confidence range σ (dimensionless)
    iters   : number of smoothing iterations
    """

    def __init__(
        self,
        sigma_s: float = 5.0,
        sigma_c: float = 0.3,
        iters: int = 1,
    ) -> None:
        self.sigma_s = sigma_s
        self.sigma_c = sigma_c
        self.iters = iters

    def __call__(
        self,
        flow: torch.Tensor,          # (B, 2, H, W)
        conf: torch.Tensor,          # (B, 1, H, W)
        image: Optional[torch.Tensor] = None,   # (B, 3, H, W) optional guide
    ) -> torch.Tensor:
        """Returns smoothed flow (B, 2, H, W)."""
        B, _, H, W = flow.shape
        out_flow = flow.clone()

        # Build spatial Gaussian kernel (approximated with Gaussian blur)
        ks = max(3, int(3 * self.sigma_s) * 2 + 1)   # odd kernel size
        ks = ks if ks % 2 == 1 else ks + 1

        for _ in range(self.iters):
            # Weighted flow: weight each pixel by its confidence
            weighted_flow = out_flow * conf            # (B, 2, H, W)

            # Spatially blur both weighted flow and confidence
            wf_blurred = self._gauss_blur(weighted_flow, ks, self.sigma_s)
            c_blurred  = self._gauss_blur(conf,          ks, self.sigma_s)

            smooth = wf_blurred / (c_blurred + 1e-6)   # (B, 2, H, W)

            # Only update low-confidence pixels
            conf_threshold = self.sigma_c
            low_conf = (conf < conf_threshold).expand_as(out_flow)
            out_flow = torch.where(low_conf, smooth, out_flow)

        return out_flow

    @staticmethod
    def _gauss_blur(x: torch.Tensor, ks: int, sigma: float) -> torch.Tensor:
        """Apply a Gaussian blur to (B, C, H, W)."""
        # Build 1-D kernel
        kernel_1d = torch.exp(
            -torch.arange(-(ks // 2), ks // 2 + 1, dtype=torch.float32) ** 2
            / (2 * sigma ** 2)
        )
        kernel_1d = kernel_1d / kernel_1d.sum()
        kernel_1d = kernel_1d.to(x.device)
        C = x.shape[1]

        # Separable 2-D convolution
        kh = kernel_1d.view(1, 1, ks, 1).expand(C, 1, ks, 1)
        kw = kernel_1d.view(1, 1, 1, ks).expand(C, 1, 1, ks)
        x = F.conv2d(x, kh, padding=(ks // 2, 0), groups=C)
        x = F.conv2d(x, kw, padding=(0, ks // 2), groups=C)
        return x


# ---------------------------------------------------------------------------
# 2. Confidence-based rejection
# ---------------------------------------------------------------------------

class ConfidenceBasedRejection:
    """
    Return a boolean mask of pixels that should be *used* (trusted).
    Two modes:
    - threshold: keep pixels with conf > tau
    - top_k:     keep the top-k fraction of pixels sorted by confidence
    """

    def __init__(
        self,
        mode: str = "threshold",
        tau: float = 0.5,
        top_k_fraction: float = 0.8,
    ) -> None:
        assert mode in {"threshold", "top_k"}
        self.mode = mode
        self.tau  = tau
        self.top_k = top_k_fraction

    def __call__(
        self,
        conf: torch.Tensor,          # (B, 1, H, W) or (B, H, W)
    ) -> torch.Tensor:               # bool (B, H, W)
        if conf.ndim == 4:
            conf = conf.squeeze(1)   # (B, H, W)

        if self.mode == "threshold":
            return conf >= self.tau

        # top-k per batch item
        B, H, W = conf.shape
        flat = conf.view(B, -1)
        k = max(1, int(self.top_k * H * W))
        kth_val = flat.kthvalue(H * W - k + 1, dim=1).values  # (B,)
        return conf >= kth_val.view(B, 1, 1)


# ---------------------------------------------------------------------------
# 3. Confidence-weighted motion segmentation
# ---------------------------------------------------------------------------

class ConfidenceMotionSegmentation:
    """
    K-means motion segmentation where each pixel's weight is proportional
    to its confidence.  Low-confidence pixels contribute minimally to
    cluster centroid updates, making the segmentation robust to unreliable
    flow regions.

    Parameters
    ----------
    n_clusters : number of motion clusters
    n_iters    : K-means iterations
    """

    def __init__(self, n_clusters: int = 4, n_iters: int = 10) -> None:
        self.K = n_clusters
        self.n_iters = n_iters

    def __call__(
        self,
        flow: torch.Tensor,          # (1, 2, H, W)
        conf: torch.Tensor,          # (1, 1, H, W)
    ) -> np.ndarray:                 # (H, W) int32 label map
        _, _, H, W = flow.shape
        f_np = flow[0].permute(1, 2, 0).cpu().numpy().reshape(-1, 2)  # (N, 2)
        c_np = conf[0, 0].cpu().numpy().reshape(-1)                    # (N,)
        c_np = np.clip(c_np, 1e-4, 1.0)

        # Weighted K-means init (KMeans++ style)
        N = len(f_np)
        rng = np.random.default_rng(42)
        centers = f_np[rng.choice(N, self.K, replace=False)]

        for _ in range(self.n_iters):
            # Assignment
            dists = np.linalg.norm(f_np[:, None] - centers[None], axis=-1)  # (N, K)
            labels = np.argmin(dists, axis=1)                                # (N,)

            # Weighted update
            new_centers = np.zeros_like(centers)
            for k in range(self.K):
                mask = labels == k
                if mask.sum() == 0:
                    new_centers[k] = centers[k]
                else:
                    w = c_np[mask]
                    new_centers[k] = (f_np[mask] * w[:, None]).sum(0) / (w.sum() + 1e-8)
            centers = new_centers

        return labels.reshape(H, W).astype(np.int32)


# ---------------------------------------------------------------------------
# 4. Confidence-guided frame interpolation
# ---------------------------------------------------------------------------

class ConfidenceGuidedInterpolation:
    """
    Interpolate frame t + α by warping both frame t and frame t+1 toward the
    midpoint and blending using the confidence maps.

    Where confidence is high, trust the flow warp.
    Where confidence is low, fall back to linear blending.
    """

    def __init__(self, alpha: float = 0.5) -> None:
        self.alpha = alpha

    def __call__(
        self,
        img1: torch.Tensor,          # (B, 3, H, W) frame t
        img2: torch.Tensor,          # (B, 3, H, W) frame t+1
        flow_fwd: torch.Tensor,      # (B, 2, H, W) flow t→t+1
        flow_bwd: torch.Tensor,      # (B, 2, H, W) flow t+1→t
        conf_fwd: torch.Tensor,      # (B, 1, H, W) confidence of fwd flow
        conf_bwd: torch.Tensor,      # (B, 1, H, W) confidence of bwd flow
    ) -> torch.Tensor:               # (B, 3, H, W) interpolated frame
        alpha = self.alpha

        # Warp both frames to the interpolated time step
        B, _, H, W = img1.shape
        base = coords_grid(B, H, W, device=img1.device)
        warped1 = bilinear_sample(img1, base + flow_fwd * alpha)        # frame t → t+α
        warped2 = bilinear_sample(img2, base + flow_bwd * (1 - alpha))  # frame t+1 → t+α

        # Confidence-weighted blend
        w1 = conf_fwd * (1 - alpha)
        w2 = conf_bwd * alpha
        w_total = w1 + w2 + 1e-6
        blended = (w1 * warped1 + w2 * warped2) / w_total

        # Low-confidence fallback: linear blend
        min_conf = torch.min(conf_fwd, conf_bwd)
        linear = (1 - alpha) * img1 + alpha * img2
        return torch.where(min_conf > 0.2, blended, linear)


# ---------------------------------------------------------------------------
# 5. Confidence-gated tracker
# ---------------------------------------------------------------------------

class ConfidenceGatedTracker:
    """
    Track a set of 2-D points through a video using optical flow, but suppress
    or re-initialise tracks when the local confidence falls below a threshold.

    Parameters
    ----------
    conf_thresh : minimum confidence to trust a flow update
    max_age     : number of consecutive low-confidence frames before the
                  track is marked as lost
    """

    def __init__(self, conf_thresh: float = 0.4, max_age: int = 3) -> None:
        self.conf_thresh = conf_thresh
        self.max_age = max_age
        # Track state: dict mapping track_id → {pos, age, active}
        self._tracks: Dict[int, dict] = {}
        self._next_id = 0

    def initialize(self, points: np.ndarray) -> List[int]:
        """points: (N, 2) float32 [x, y] in pixel coordinates."""
        ids = []
        for pt in points:
            tid = self._next_id
            self._tracks[tid] = {"pos": pt.copy(), "age": 0, "active": True}
            self._next_id += 1
            ids.append(tid)
        return ids

    def step(
        self,
        flow: torch.Tensor,          # (1, 2, H, W)
        conf: torch.Tensor,          # (1, 1, H, W)
    ) -> Dict[int, Optional[np.ndarray]]:
        """
        Advance all active tracks by one frame.
        Returns dict: track_id → new position (or None if lost).
        """
        flow_np = flow[0].permute(1, 2, 0).cpu().numpy()   # (H, W, 2)
        conf_np = conf[0, 0].cpu().numpy()                  # (H, W)
        H, W = flow_np.shape[:2]

        results = {}
        for tid, state in self._tracks.items():
            if not state["active"]:
                results[tid] = None
                continue

            x, y = state["pos"]
            xi, yi = int(np.clip(x, 0, W - 1)), int(np.clip(y, 0, H - 1))
            local_conf = conf_np[yi, xi]

            if local_conf < self.conf_thresh:
                state["age"] += 1
                if state["age"] >= self.max_age:
                    state["active"] = False
                    results[tid] = None
                else:
                    results[tid] = state["pos"].copy()  # hold position
                continue

            state["age"] = 0
            dx, dy = flow_np[yi, xi]
            state["pos"] = np.array([x + dx, y + dy], dtype=np.float32)
            results[tid] = state["pos"].copy()

        return results


# ---------------------------------------------------------------------------
# 6. High-level decision rules
# ---------------------------------------------------------------------------

class DownstreamDecisionRules:
    """
    Stateless decision utilities used by downstream systems.
    """

    @staticmethod
    def should_use_flow(
        conf: torch.Tensor,
        min_fraction_trusted: float = 0.5,
        conf_thresh: float = 0.4,
    ) -> bool:
        """
        Return True if enough of the frame is trusted for flow to be useful.
        """
        trusted = (conf > conf_thresh).float().mean().item()
        return trusted >= min_fraction_trusted

    @staticmethod
    def adaptive_smoothing_sigma(conf_map: torch.Tensor) -> float:
        """Scale smoothing σ inversely with mean confidence."""
        mean_conf = conf_map.mean().item()
        # Low confidence → more smoothing
        return float(2.0 + 8.0 * (1 - mean_conf))

    @staticmethod
    def confidence_reweighted_loss(
        loss_per_pixel: torch.Tensor,
        conf: torch.Tensor,
        min_weight: float = 0.1,
    ) -> torch.Tensor:
        """
        Re-weight a per-pixel loss map by confidence (use in downstream training).
        loss_per_pixel : (B, H, W)
        conf           : (B, 1, H, W) or (B, H, W)
        """
        if conf.ndim == 4:
            conf = conf.squeeze(1)
        w = torch.clamp(conf, min=min_weight)
        return (loss_per_pixel * w.detach()).mean()

    @staticmethod
    def region_proposal_from_motion(
        flow: torch.Tensor,
        conf: torch.Tensor,
        conf_thresh: float = 0.5,
        mag_thresh: float = 1.5,
    ) -> np.ndarray:
        """
        Return a binary mask of high-confidence, high-motion regions for
        downstream object detection / segmentation proposals.
        """
        mag  = torch.norm(flow, dim=1, keepdim=True)   # (B,1,H,W)
        mask = ((conf > conf_thresh) & (mag > mag_thresh)).squeeze().cpu().numpy()
        return mask.astype(np.uint8)


# ---------------------------------------------------------------------------
# Convenience: apply all post-processing in one shot
# ---------------------------------------------------------------------------

def apply_reliability_postprocessing(
    flow: torch.Tensor,
    conf: torch.Tensor,
    image: Optional[torch.Tensor] = None,
    rejection_tau: float = 0.3,
    smooth_sigma_s: float = 5.0,
) -> Dict[str, torch.Tensor]:
    """
    Convenience wrapper: smooth + reject + return decision mask.

    Returns dict:
      'flow_smooth'    : smoothed flow
      'trust_mask'     : pixels to trust (bool)
      'flow_masked'    : flow where trust_mask=True, else 0
    """
    smoother  = ConfidenceGuidedSmoothing(sigma_s=smooth_sigma_s)
    rejector  = ConfidenceBasedRejection(mode="threshold", tau=rejection_tau)

    flow_smooth = smoother(flow, conf, image)
    trust_mask  = rejector(conf)

    flow_masked = flow_smooth * trust_mask.unsqueeze(1).float()

    return {
        "flow_smooth": flow_smooth,
        "trust_mask":  trust_mask,
        "flow_masked": flow_masked,
    }
