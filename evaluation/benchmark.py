"""
benchmark.py
============
ReliabilityBenchmark: evaluate a trained ReliabilityFlow model on Sintel,
KITTI-2015, and corruption robustness benchmarks.

Interface expected by trainer.py / train.py:
    bench = ReliabilityBenchmark(model, device=device, batch_size=4, iters=20)
    results = bench.run_sintel(sintel_root, passes=("clean",))
    # results["sintel_clean"].epe / .ece / .ause  ...
    r = bench.run_kitti(kitti_root)
    # r.epe / r.fl_all ...
    bench.run_corruption_benchmark(sintel_root)
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from evaluation.metrics import Evaluator, EvaluationResult
from utils.flow_utils import normalize_image, pad_to_divisible, unpad

logger = logging.getLogger(__name__)


class ReliabilityBenchmark:
    """
    Evaluation harness for ReliabilityFlow.

    Parameters
    ----------
    model     : trained ReliabilityFlow instance (eval mode will be set internally)
    device    : 'cuda' or 'cpu'
    batch_size: samples per forward pass
    iters     : number of GRU update iterations at evaluation
    """

    def __init__(
        self,
        model: nn.Module,
        device: str = "cuda",
        batch_size: int = 1,
        iters: int = 20,
        results_dir: Optional[str] = None,
        tag: Optional[str] = None,
    ) -> None:
        self.model       = model
        self.device      = torch.device(device)
        self.batch_size  = batch_size
        self.iters       = iters
        # When set, every benchmark run persists the FULL metric dict as JSON
        # and the raw curve arrays (sparsification / risk-coverage /
        # reliability diagram) as .npz, which would otherwise only be partially
        # printed.
        self.results_dir = results_dir
        self.tag         = tag

    # ------------------------------------------------------------------
    # Result persistence
    # ------------------------------------------------------------------

    def _persist(self, name: str, result: EvaluationResult) -> None:
        if not self.results_dir:
            return
        os.makedirs(self.results_dir, exist_ok=True)
        suffix = f"_{self.tag}" if self.tag is not None else ""
        base = os.path.join(self.results_dir, f"{name}{suffix}")

        payload: Dict[str, Any] = dict(result.to_dict())
        payload["tag"]       = self.tag
        payload["iters"]     = self.iters
        payload["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(base + ".json", "w") as f:
            json.dump(payload, f, indent=2)

        arrays: Dict[str, np.ndarray] = {}
        if result.sparsification_curve is not None:
            arrays["sparsification_model"]  = result.sparsification_curve[0]
            arrays["sparsification_oracle"] = result.sparsification_curve[1]
        if result.risk_coverage_curve is not None:
            arrays["coverages"] = result.risk_coverage_curve[0]
            arrays["risks"]     = result.risk_coverage_curve[1]
        if result.reliability_diagram is not None:
            arrays["reliability_bin_centers"] = result.reliability_diagram[0]
            arrays["reliability_mean_epe"]    = result.reliability_diagram[1]
            arrays["reliability_bin_fraction"] = result.reliability_diagram[2]
        if result.reliability_accuracy is not None:
            arrays["accuracy_bin_centers"]  = result.reliability_accuracy[0]
            arrays["accuracy_per_bin"]      = result.reliability_accuracy[1]
            arrays["accuracy_bin_fraction"] = result.reliability_accuracy[2]
            arrays["accuracy_bin_count"]    = result.reliability_accuracy[3]
        if arrays:
            np.savez(base + "_curves.npz", **arrays)
        logger.info(f"Saved evaluation artifacts: {base}.json / _curves.npz")

    # ------------------------------------------------------------------
    # Sintel
    # ------------------------------------------------------------------

    def run_sintel(
        self,
        sintel_root: str,
        passes: Sequence[str] = ("clean", "final"),
    ) -> Dict[str, EvaluationResult]:
        """
        Evaluate on MPI-Sintel training set.

        Returns a dict keyed by e.g. "sintel_clean", "sintel_final".
        """
        from datasets.flow_datasets import MPISintel

        results: Dict[str, EvaluationResult] = {}

        for pass_name in passes:
            key = f"sintel_{pass_name}"
            try:
                dataset = MPISintel(sintel_root, split="train", pass_name=pass_name)
            except Exception as e:
                logger.warning(f"Could not load Sintel {pass_name}: {e}")
                continue

            if len(dataset) == 0:
                logger.warning(f"Sintel {pass_name}: empty dataset at {sintel_root}")
                continue

            loader = DataLoader(
                dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=0,
                drop_last=False,
            )

            evaluator = Evaluator()
            self.model.eval()
            self.model.to(self.device)

            with torch.no_grad():
                for batch in loader:
                    img1    = normalize_image(batch["img1"]).to(self.device)
                    img2    = normalize_image(batch["img2"]).to(self.device)
                    flow_gt = batch["flow"].to(self.device)
                    valid   = batch["valid"].to(self.device)
                    fail_gt = batch.get("occ_mask")
                    if fail_gt is not None:
                        fail_gt = fail_gt.to(self.device)

                    # Pad to multiple of 8
                    img1_p, pad = pad_to_divisible(img1, 8)
                    img2_p, _   = pad_to_divisible(img2, 8)

                    out = self.model.predict(img1_p, img2_p, iters=self.iters)

                    flow_pred = unpad(out["flow"], pad)
                    conf      = unpad(out["conf"], pad)
                    fail_pred = unpad(out["fail_mask"], pad) if out.get("fail_mask") is not None else None

                    evaluator.add_batch(
                        flow_pred=flow_pred,
                        conf=conf,
                        flow_gt=flow_gt,
                        valid=valid,
                        fail_mask_pred=fail_pred,
                        fail_mask_gt=fail_gt,
                    )

            result = evaluator.compute()
            results[key] = result
            self._persist(key, result)
            logger.info(
                f"Sintel {pass_name}: EPE={result.epe:.4f}  Fl={result.fl_all:.4f}  "
                f"ECE={result.ece:.4f}  MCE={result.mce:.4f}  "
                f"AUSE={result.ause:.4f}  AURC={result.aurc:.4f}  "
                f"FailAUROC={result.failure_auroc:.4f}"
            )

        return results

    # ------------------------------------------------------------------
    # KITTI-2015
    # ------------------------------------------------------------------

    def run_kitti(
        self,
        kitti_root: str,
    ) -> EvaluationResult:
        """Evaluate on KITTI-2015 training set."""
        from datasets.flow_datasets import KITTI2015

        try:
            dataset = KITTI2015(kitti_root, split="train")
        except Exception as e:
            logger.warning(f"Could not load KITTI2015: {e}")
            return EvaluationResult()

        if len(dataset) == 0:
            logger.warning(f"KITTI2015: empty dataset at {kitti_root}")
            return EvaluationResult()

        # KITTI-2015 has genuinely variable native image resolution per scene
        # (e.g. 375x1242 vs 370x1224) -- unlike Sintel's fixed 1024x436, the
        # default collate_fn cannot torch.stack a batch of differently-sized
        # images. batch_size=1 is hardcoded here regardless of self.batch_size
        # (a caller requesting batch_size>1 for Sintel would otherwise crash
        # this method with a collate RuntimeError partway through evaluation).
        loader = DataLoader(
            dataset,
            batch_size=1,
            shuffle=False,
            num_workers=0,
            drop_last=False,
        )

        evaluator = Evaluator()
        self.model.eval()
        self.model.to(self.device)

        with torch.no_grad():
            for batch in loader:
                img1    = normalize_image(batch["img1"]).to(self.device)
                img2    = normalize_image(batch["img2"]).to(self.device)
                flow_gt = batch["flow"].to(self.device)
                valid   = batch["valid"].to(self.device)

                img1_p, pad = pad_to_divisible(img1, 8)
                img2_p, _   = pad_to_divisible(img2, 8)

                out = self.model.predict(img1_p, img2_p, iters=self.iters)

                flow_pred = unpad(out["flow"], pad)
                conf      = unpad(out["conf"], pad)

                evaluator.add_batch(
                    flow_pred=flow_pred,
                    conf=conf,
                    flow_gt=flow_gt,
                    valid=valid,
                )

        result = evaluator.compute()
        self._persist("kitti2015", result)
        logger.info(
            f"KITTI-2015: EPE={result.epe:.4f}  Fl-all={result.fl_all:.4f}  "
            f"ECE={result.ece:.4f}  MCE={result.mce:.4f}  "
            f"AUSE={result.ause:.4f}  AURC={result.aurc:.4f}"
        )
        return result

    # ------------------------------------------------------------------
    # Corruption robustness
    # ------------------------------------------------------------------

    def run_corruption_benchmark(
        self,
        sintel_root: str,
        pass_name: str = "clean",
        severities: Sequence[int] = (1, 2, 3, 4, 5),
        n_samples: int = 50,
        conf_thresh: float = 0.5,
    ) -> Dict[str, Dict[int, float]]:
        """
        Evaluate EPE across all 10 corruption types × 5 severity levels,
        plus a matched (same samples, uncorrupted) clean baseline so
        RobustnessDrop = compute_robustness_drop(epe_clean, epe_corrupted)
        compares like with like. The subset is strided across the full
        dataset rather than taking the first n_samples, since MPISintel
        orders samples scene-by-scene and the first scene alphabetically
        is not representative of overall difficulty.

        Also computes a confidence-filtered variant (pixels with conf >
        conf_thresh only), reusing the same forward pass -- no extra
        compute. `coverage` (fraction of valid pixels retained by the
        filter) is reported alongside so the filtered EPE isn't read
        without the context of how much of the image it actually covers.

        Returns dict: corruption_name → {severity: epe} (raw, unfiltered).
        """
        import numpy as _np
        from datasets.flow_datasets import MPISintel
        from datasets.corruption_suite import ALL_CORRUPTIONS
        from evaluation.metrics import compute_robustness_drop

        try:
            dataset = MPISintel(sintel_root, split="train", pass_name=pass_name)
        except Exception as e:
            logger.warning(f"Corruption benchmark: could not load Sintel: {e}")
            return {}

        n_samples = min(n_samples, len(dataset))
        stride = max(1, len(dataset) // n_samples)
        indices = list(range(0, len(dataset), stride))[:n_samples]

        results: Dict[str, Dict[int, float]] = {}
        results_filtered: Dict[str, Dict[int, float]] = {}
        coverage_by_bin: Dict[str, Dict[int, float]] = {}
        robustness_drop: Dict[str, Dict[int, float]] = {}
        robustness_drop_filtered: Dict[str, Dict[int, float]] = {}

        self.model.eval()
        self.model.to(self.device)

        def _predict(img1_np, img2_np, flow_gt, valid):
            """Returns (raw_epe, filtered_epe, coverage) from one forward pass."""
            def _to_t(arr):
                return normalize_image(
                    torch.from_numpy(arr).permute(2, 0, 1).float().unsqueeze(0)
                ).to(self.device)

            img1_p, pad = pad_to_divisible(_to_t(img1_np), 8)
            img2_p, _   = pad_to_divisible(_to_t(img2_np), 8)

            with torch.no_grad():
                out = self.model.predict(img1_p, img2_p, iters=self.iters)
            flow_pred = unpad(out["flow"], pad)
            conf_pred = unpad(out["conf"], pad) if out.get("conf") is not None else None

            if not valid.any():
                return float("nan"), float("nan"), float("nan")

            v = valid.bool()
            per_pixel_epe = torch.norm(flow_pred - flow_gt, dim=1)[v]
            raw_epe = float(per_pixel_epe.mean().cpu().numpy())

            if conf_pred is not None:
                conf_v = conf_pred.squeeze(1)[v]
                keep = conf_v > conf_thresh
                cov = float(keep.float().mean().cpu().numpy())
                filt_epe = float(per_pixel_epe[keep].mean().cpu().numpy()) if keep.any() else float("nan")
            else:
                filt_epe, cov = float("nan"), float("nan")

            return raw_epe, filt_epe, cov

        clean_epes, clean_epes_f, clean_covs = [], [], []
        for idx in indices:
            sample  = dataset[idx]
            img1_np = sample["img1"].permute(1, 2, 0).numpy().astype(_np.uint8)
            img2_np = sample["img2"].permute(1, 2, 0).numpy().astype(_np.uint8)
            flow_gt = sample["flow"].unsqueeze(0).to(self.device)
            valid   = sample["valid"].unsqueeze(0).to(self.device)
            e, ef, cov = _predict(img1_np, img2_np, flow_gt, valid)
            if not _np.isnan(e):
                clean_epes.append(e)
            if not _np.isnan(ef):
                clean_epes_f.append(ef)
                clean_covs.append(cov)
        epe_clean_subset = float(_np.mean(clean_epes)) if clean_epes else float("nan")
        epe_clean_subset_filtered = float(_np.mean(clean_epes_f)) if clean_epes_f else float("nan")
        coverage_clean_subset = float(_np.mean(clean_covs)) if clean_covs else float("nan")
        logger.info(
            f"  Matched clean baseline (n={len(indices)}): EPE={epe_clean_subset:.4f}  "
            f"EPE(conf>{conf_thresh})={epe_clean_subset_filtered:.4f}  "
            f"coverage={coverage_clean_subset:.4f}"
        )

        for corr_name, corr_cls in ALL_CORRUPTIONS.items():
            corr_fn = corr_cls()
            results[corr_name] = {}
            results_filtered[corr_name] = {}
            coverage_by_bin[corr_name] = {}
            robustness_drop[corr_name] = {}
            robustness_drop_filtered[corr_name] = {}

            for sev in severities:
                epes, epes_f, covs = [], [], []
                for idx in indices:
                    sample  = dataset[idx]
                    img1_np = sample["img1"].permute(1, 2, 0).numpy().astype(_np.uint8)
                    img2_np = sample["img2"].permute(1, 2, 0).numpy().astype(_np.uint8)
                    flow_gt = sample["flow"].unsqueeze(0).to(self.device)
                    valid   = sample["valid"].unsqueeze(0).to(self.device)

                    img1_c = corr_fn(img1_np, sev)
                    img2_c = corr_fn(img2_np, sev)
                    e, ef, cov = _predict(img1_c, img2_c, flow_gt, valid)
                    if not _np.isnan(e):
                        epes.append(e)
                    if not _np.isnan(ef):
                        epes_f.append(ef)
                        covs.append(cov)

                epe_corr = float(_np.mean(epes)) if epes else float("nan")
                epe_corr_f = float(_np.mean(epes_f)) if epes_f else float("nan")
                cov_mean = float(_np.mean(covs)) if covs else float("nan")

                results[corr_name][sev] = epe_corr
                results_filtered[corr_name][sev] = epe_corr_f
                coverage_by_bin[corr_name][sev] = cov_mean
                robustness_drop[corr_name][sev] = compute_robustness_drop(epe_clean_subset, epe_corr)
                robustness_drop_filtered[corr_name][sev] = compute_robustness_drop(
                    epe_clean_subset_filtered, epe_corr_f
                )
                logger.info(
                    f"  {corr_name:20s}  sev={sev}  EPE={epe_corr:.4f}  "
                    f"RobustnessDrop={robustness_drop[corr_name][sev]:+.4f}  "
                    f"EPE(conf>{conf_thresh})={epe_corr_f:.4f}  coverage={cov_mean:.3f}"
                )

        if self.results_dir:
            os.makedirs(self.results_dir, exist_ok=True)
            suffix = f"_{self.tag}" if self.tag is not None else ""
            path = os.path.join(self.results_dir, f"corruption_benchmark{suffix}.json")
            with open(path, "w") as f:
                json.dump(
                    {"pass": pass_name, "n_samples": n_samples,
                     "iters": self.iters, "conf_thresh": conf_thresh,
                     "epe_clean_subset": epe_clean_subset,
                     "epe_clean_subset_filtered": epe_clean_subset_filtered,
                     "coverage_clean_subset": coverage_clean_subset,
                     "results": results, "robustness_drop": robustness_drop,
                     "results_filtered": results_filtered,
                     "robustness_drop_filtered": robustness_drop_filtered,
                     "coverage": coverage_by_bin,
                     "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")},
                    f, indent=2,
                )
            logger.info(f"Saved corruption benchmark: {path}")

        return results
