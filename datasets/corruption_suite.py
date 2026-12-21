"""
corruption_suite.py
===================
Controlled image degradation pipeline for robustness curriculum training and
benchmark evaluation.

Corruptions implemented
-----------------------
1.  GaussianNoise          — additive i.i.d. Gaussian noise
2.  DefocusBlur            — disk kernel convolution
3.  MotionBlur             — directional linear kernel
4.  RainStreaks             — synthetic rain using alpha compositing
5.  ContrastLoss           — global contrast reduction toward gray
6.  JPEGCompression        — encode/decode JPEG at low quality
7.  LowLight               — gamma darkening + clipping noise
8.  Haze                   — fog / haze via atmospheric scattering model
9.  ReflectiveOverlay      — additive Gaussian-blurred layer (glass reflection)
10. SaltPepperNoise        — random black/white pixels

All corruptions operate on numpy (H,W,3) uint8 arrays, accept a severity
level 1-5, and are composable via CorruptionPipeline.
"""

from __future__ import annotations

import io
import math
import random
from abc import ABC, abstractmethod
from typing import Callable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------

class Corruption(ABC):
    """Abstract base — each subclass receives severity ∈ {1,2,3,4,5}."""

    def __call__(self, img: np.ndarray, severity: int = 3) -> np.ndarray:
        assert img.dtype == np.uint8, "Expected uint8 image"
        assert 1 <= severity <= 5
        return self.apply(img, severity)

    @abstractmethod
    def apply(self, img: np.ndarray, severity: int) -> np.ndarray:
        ...


# ---------------------------------------------------------------------------
# 1. Gaussian noise
# ---------------------------------------------------------------------------

class GaussianNoise(Corruption):
    _SIGMA = [5, 15, 30, 50, 75]

    def apply(self, img: np.ndarray, severity: int) -> np.ndarray:
        sigma = self._SIGMA[severity - 1]
        noise = np.random.normal(0, sigma, img.shape).astype(np.float32)
        return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 2. Defocus blur
# ---------------------------------------------------------------------------

class DefocusBlur(Corruption):
    _RADIUS = [2, 4, 6, 8, 10]

    def apply(self, img: np.ndarray, severity: int) -> np.ndarray:
        r = self._RADIUS[severity - 1]
        k = 2 * r + 1
        kernel = np.zeros((k, k), dtype=np.float32)
        cv2.circle(kernel, (r, r), r, (1.0,), -1)
        kernel /= kernel.sum()
        return cv2.filter2D(img, -1, kernel)


# ---------------------------------------------------------------------------
# 3. Motion blur
# ---------------------------------------------------------------------------

class MotionBlur(Corruption):
    _KSIZE = [5, 10, 15, 20, 30]

    def apply(self, img: np.ndarray, severity: int) -> np.ndarray:
        ks = self._KSIZE[severity - 1]
        angle = random.uniform(0, 180)
        kernel = np.zeros((ks, ks), dtype=np.float32)
        kernel[ks // 2, :] = 1.0 / ks
        M = cv2.getRotationMatrix2D((ks / 2, ks / 2), angle, 1)
        kernel = cv2.warpAffine(kernel, M, (ks, ks))
        kernel /= kernel.sum() + 1e-9
        return cv2.filter2D(img, -1, kernel)


# ---------------------------------------------------------------------------
# 4. Rain streaks
# ---------------------------------------------------------------------------

class RainStreaks(Corruption):
    _N_DROPS = [200, 400, 600, 900, 1200]
    _ALPHA   = [0.2, 0.3, 0.4, 0.55, 0.7]

    def apply(self, img: np.ndarray, severity: int) -> np.ndarray:
        h, w = img.shape[:2]
        n = self._N_DROPS[severity - 1]
        alpha = self._ALPHA[severity - 1]

        # np.zeros (not zeros_like): guarantees C-contiguous layout for cv2.line
        layer = np.zeros(img.shape, dtype=np.float32)
        for _ in range(n):
            x0 = random.randint(0, w - 1)
            y0 = random.randint(0, h // 2)
            length = random.randint(10, 40)
            angle = random.uniform(-20, 20)
            x1 = int(x0 + length * math.sin(math.radians(angle)))
            y1 = int(y0 + length * math.cos(math.radians(angle)))
            color = random.randint(180, 255)
            cv2.line(layer, (x0, y0), (x1, y1), (color, color, color), 1)

        return np.clip(
            img.astype(np.float32) * (1 - alpha) + layer * alpha, 0, 255
        ).astype(np.uint8)


# ---------------------------------------------------------------------------
# 5. Contrast loss
# ---------------------------------------------------------------------------

class ContrastLoss(Corruption):
    _FACTOR = [0.8, 0.6, 0.4, 0.25, 0.1]

    def apply(self, img: np.ndarray, severity: int) -> np.ndarray:
        factor = self._FACTOR[severity - 1]
        mean = img.mean()
        return np.clip(mean + factor * (img.astype(np.float32) - mean), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 6. JPEG compression
# ---------------------------------------------------------------------------

class JPEGCompression(Corruption):
    _QUALITY = [80, 60, 40, 25, 10]

    def apply(self, img: np.ndarray, severity: int) -> np.ndarray:
        q = self._QUALITY[severity - 1]
        pil_img = Image.fromarray(img)
        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=q)
        buf.seek(0)
        return np.array(Image.open(buf))


# ---------------------------------------------------------------------------
# 7. Low light
# ---------------------------------------------------------------------------

class LowLight(Corruption):
    _GAMMA = [1.5, 2.0, 2.8, 3.5, 4.5]
    _NOISE = [2,   5,   10,  15,  25]

    def apply(self, img: np.ndarray, severity: int) -> np.ndarray:
        gamma = self._GAMMA[severity - 1]
        sigma = self._NOISE[severity - 1]
        f = (img.astype(np.float32) / 255.0) ** gamma * 255.0
        f += np.random.normal(0, sigma, f.shape)
        return np.clip(f, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 8. Haze / fog
# ---------------------------------------------------------------------------

class Haze(Corruption):
    _DENSITY = [0.1, 0.2, 0.35, 0.5, 0.65]
    _AIRLIGHT = [200, 210, 220, 230, 240]

    def apply(self, img: np.ndarray, severity: int) -> np.ndarray:
        t = 1.0 - self._DENSITY[severity - 1]
        A = self._AIRLIGHT[severity - 1]
        hazy = img.astype(np.float32) * t + A * (1 - t)
        return np.clip(hazy, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 9. Reflective overlay (glass reflection simulation)
# ---------------------------------------------------------------------------

class ReflectiveOverlay(Corruption):
    _ALPHA = [0.05, 0.1, 0.2, 0.3, 0.45]
    _BLUR  = [21,   35,  51,  71,  101]

    def apply(self, img: np.ndarray, severity: int) -> np.ndarray:
        alpha = self._ALPHA[severity - 1]
        blur_k = self._BLUR[severity - 1]
        # Random Gaussian blob as synthetic reflection source
        reflection = np.random.randint(120, 255, img.shape, dtype=np.uint8)
        reflection = cv2.GaussianBlur(reflection, (blur_k, blur_k), 0)
        out = img.astype(np.float32) * (1 - alpha) + reflection.astype(np.float32) * alpha
        return np.clip(out, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 10. Salt-and-pepper noise
# ---------------------------------------------------------------------------

class SaltPepperNoise(Corruption):
    _PROB = [0.01, 0.03, 0.06, 0.10, 0.15]

    def apply(self, img: np.ndarray, severity: int) -> np.ndarray:
        p = self._PROB[severity - 1]
        out = img.copy()
        mask_salt = np.random.rand(*img.shape[:2]) < p / 2
        mask_pepp = np.random.rand(*img.shape[:2]) < p / 2
        out[mask_salt] = 255
        out[mask_pepp] = 0
        return out


# ---------------------------------------------------------------------------
# Registry of all corruptions
# ---------------------------------------------------------------------------

ALL_CORRUPTIONS: dict[str, type] = {
    "gaussian_noise":      GaussianNoise,
    "defocus_blur":        DefocusBlur,
    "motion_blur":         MotionBlur,
    "rain_streaks":        RainStreaks,
    "contrast_loss":       ContrastLoss,
    "jpeg_compression":    JPEGCompression,
    "low_light":           LowLight,
    "haze":                Haze,
    "reflective_overlay":  ReflectiveOverlay,
    "salt_pepper":         SaltPepperNoise,
}


# ---------------------------------------------------------------------------
# Curriculum-aware pipeline
# ---------------------------------------------------------------------------

class CorruptionPipeline:
    """
    Sample and apply a random set of corruptions to an image pair.

    curriculum_stage:
      0 — no corruption (standard training)
      1 — mild: severity 1-2, 1-2 corruptions
      2 — moderate: severity 2-3, 1-3 corruptions
      3 — heavy: severity 3-4, 2-4 corruptions
      4 — severe: severity 4-5, 3-5 corruptions

    Only img1 and/or img2 may be corrupted; flow ground truth is unchanged.
    """

    CURRICULUM_PARAMS = {
        0: dict(min_sev=0, max_sev=0, min_n=0, max_n=0),
        1: dict(min_sev=1, max_sev=2, min_n=1, max_n=2),
        2: dict(min_sev=2, max_sev=3, min_n=1, max_n=3),
        3: dict(min_sev=3, max_sev=4, min_n=2, max_n=4),
        4: dict(min_sev=4, max_sev=5, min_n=3, max_n=5),
    }

    def __init__(
        self,
        corruption_names: Optional[Sequence[str]] = None,
        corrupt_both: bool = False,
        p_corrupt_img1: float = 0.3,
        p_corrupt_img2: float = 0.7,
    ) -> None:
        names = corruption_names or list(ALL_CORRUPTIONS.keys())
        self.corruptions = {n: ALL_CORRUPTIONS[n]() for n in names}
        self.corrupt_both = corrupt_both
        self.p1 = p_corrupt_img1
        self.p2 = p_corrupt_img2

    def _apply_random(
        self,
        img: np.ndarray,
        names: list[str],
        severity: int,
    ) -> np.ndarray:
        for n in names:
            img = self.corruptions[n](img, severity)
        return img

    def __call__(
        self,
        img1: np.ndarray,
        img2: np.ndarray,
        stage: int = 0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        params = self.CURRICULUM_PARAMS[stage]
        if params["max_sev"] == 0:
            return img1, img2

        severity = random.randint(params["min_sev"], params["max_sev"])
        n_corrupt = random.randint(params["min_n"], params["max_n"])
        chosen = random.sample(list(self.corruptions.keys()), k=min(n_corrupt, len(self.corruptions)))

        if random.random() < self.p1:
            img1 = self._apply_random(img1, chosen, severity)
        if random.random() < self.p2:
            img2 = self._apply_random(img2, chosen, severity)

        return img1, img2


# ---------------------------------------------------------------------------
# Benchmark corruption evaluation
# ---------------------------------------------------------------------------

class CorruptionBenchmark:
    """
    Apply each corruption at each severity level and collect results.
    Usage:
        bench = CorruptionBenchmark()
        results = bench.run(model_fn, dataset_iter, metric_fn)
    """

    def __init__(self, severities: Sequence[int] = (1, 2, 3, 4, 5)) -> None:
        self.severities = list(severities)
        self.corruptions = {n: cls() for n, cls in ALL_CORRUPTIONS.items()}

    def run(
        self,
        model_fn: Callable,                     # callable(img1, img2) → flow
        dataset_items: List[Tuple],             # list of (img1, img2, flow_gt, valid)
        metric_fn: Callable,                    # callable(pred, gt, valid) → float
    ) -> dict:
        results = {}
        for corr_name, corr_fn in self.corruptions.items():
            results[corr_name] = {}
            for sev in self.severities:
                scores = []
                for img1, img2, flow_gt, valid in dataset_items:
                    img1_c = corr_fn(img1, sev)
                    img2_c = corr_fn(img2, sev)
                    flow_pred = model_fn(img1_c, img2_c)
                    scores.append(metric_fn(flow_pred, flow_gt, valid))
                results[corr_name][sev] = float(np.mean(scores))
        return results
