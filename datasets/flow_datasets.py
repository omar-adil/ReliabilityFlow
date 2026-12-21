"""
flow_datasets.py
================
Dataset implementations for all training and evaluation sources.

Supported datasets
------------------
- FlyingChairs         (large-scale pretraining)
- FlyingThings3D       (large-scale pretraining)
- MPI Sintel Clean/Final  (benchmark)
- KITTI 2015            (benchmark)
- Spring               (high-quality / diverse)
- HD1K                 (HDR / diverse)
- A corruption test set that wraps any base dataset

All datasets return:
    img1      : (3, H, W)  float32 tensor, values in [0, 255]
    img2      : (3, H, W)  float32 tensor, values in [0, 255]
    flow      : (2, H, W)  float32 tensor
    valid     : (H, W)     bool tensor
    occ_mask  : (1, H, W)  float32 tensor (if available, else zeros)
    meta      : dict       with dataset name, scene, frame index, etc.
"""

from __future__ import annotations

import os
import re
import random
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, ConcatDataset
from PIL import Image

from utils.flow_utils import read_flo, read_png_flow, read_pfm, read_flo5


# ---------------------------------------------------------------------------
# Common helpers
# ---------------------------------------------------------------------------

def _load_rgb(path: str | Path) -> np.ndarray:
    """Load image → uint8 (H, W, 3) RGB."""
    img = np.array(Image.open(str(path)).convert("RGB"), dtype=np.uint8)
    return img


def _to_tensor(img: np.ndarray) -> torch.Tensor:
    """(H, W, 3) uint8 → (3, H, W) float32 [0, 255]."""
    return torch.from_numpy(img).permute(2, 0, 1).float()


def _flow_to_tensor(flow: np.ndarray) -> torch.Tensor:
    """(H, W, 2) float32 → (2, H, W)."""
    return torch.from_numpy(flow).permute(2, 0, 1).float()


# ---------------------------------------------------------------------------
# Augmentation helpers
# ---------------------------------------------------------------------------

class FlowAugmentor:
    """
    Random augmentation for training: spatial transforms + photometric noise.
    Applied consistently to img1, img2 and flow.
    """

    def __init__(
        self,
        crop_size: Tuple[int, int] = (368, 496),
        min_scale: float = -0.2,
        max_scale: float = 0.6,
        do_flip: bool = True,
        yjitter: bool = False,
        saturation_range: Tuple[float, float] = (0.6, 1.4),
        gamma_range: Tuple[float, float] = (0.8, 1.2),
    ) -> None:
        self.crop_h, self.crop_w = crop_size
        self.min_scale = min_scale
        self.max_scale = max_scale
        self.do_flip = do_flip
        self.yjitter = yjitter
        self.saturation_range = saturation_range
        self.gamma_range = gamma_range

    def color_transform(self, img1: np.ndarray, img2: np.ndarray):
        """Independently jitter brightness/contrast/saturation."""
        # Asymmetric color jitter (applied independently to each frame)
        def jitter(img):
            img = img.astype(np.float32)
            # Brightness
            img += random.uniform(-0.2, 0.2) * 255
            # Contrast
            mean = img.mean()
            img = mean + (img - mean) * random.uniform(0.6, 1.4)
            # Gamma
            img = np.clip(img, 0, 255)
            gamma = random.uniform(*self.gamma_range)
            img = (img / 255.0) ** gamma * 255.0
            return np.clip(img, 0, 255).astype(np.uint8)

        # 80% chance to apply asymmetric jitter
        if random.random() < 0.8:
            img1 = jitter(img1)
        if random.random() < 0.8:
            img2 = jitter(img2)
        return img1, img2

    def spatial_transform(
        self,
        img1: np.ndarray,
        img2: np.ndarray,
        flow: np.ndarray,
        valid: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
        from PIL import Image as _Img

        H, W = img1.shape[:2]
        # Random scale
        scale = 2 ** random.uniform(self.min_scale, self.max_scale)
        new_w = max(int(W * scale), self.crop_w + 8)
        new_h = max(int(H * scale), self.crop_h + 8)

        img1 = np.array(_Img.fromarray(img1).resize((new_w, new_h), _Img.Resampling.BILINEAR))
        img2 = np.array(_Img.fromarray(img2).resize((new_w, new_h), _Img.Resampling.BILINEAR))
        flow = flow * scale
        # PIL only supports float32 for single-channel ('F' mode) images.
        # Resize each flow component independently.
        flow_u = np.array(
            _Img.fromarray(flow[..., 0].astype(np.float32), mode='F')
            .resize((new_w, new_h), _Img.Resampling.NEAREST)
        )
        flow_v = np.array(
            _Img.fromarray(flow[..., 1].astype(np.float32), mode='F')
            .resize((new_w, new_h), _Img.Resampling.NEAREST)
        )
        flow_pil = np.stack([flow_u, flow_v], axis=-1)

        # Random crop
        y0 = random.randint(0, new_h - self.crop_h)
        x0 = random.randint(0, new_w - self.crop_w)
        img1 = img1[y0:y0+self.crop_h, x0:x0+self.crop_w]
        img2 = img2[y0:y0+self.crop_h, x0:x0+self.crop_w]
        flow = flow_pil[y0:y0+self.crop_h, x0:x0+self.crop_w]

        # Horizontal flip
        if self.do_flip and random.random() < 0.5:
            img1 = img1[:, ::-1].copy()
            img2 = img2[:, ::-1].copy()
            flow = flow[:, ::-1].copy()
            flow[:, :, 0] *= -1

        # Vertical flip
        if self.do_flip and random.random() < 0.1:
            img1 = img1[::-1].copy()
            img2 = img2[::-1].copy()
            flow = flow[::-1].copy()
            flow[:, :, 1] *= -1

        return img1, img2, flow, valid

    def __call__(self, img1, img2, flow):
        img1, img2 = self.color_transform(img1, img2)
        img1, img2, flow, _ = self.spatial_transform(img1, img2, flow)
        return img1, img2, flow


class SparseFlowAugmentor(FlowAugmentor):
    """Augmentor for KITTI-style sparse flow (valid mask must be resized properly)."""

    def spatial_transform(self, img1, img2, flow, valid=None):
        H, W = img1.shape[:2]
        from PIL import Image as _Img

        scale_x = random.uniform(-0.1, 0.9)
        scale_y = random.uniform(-0.1, 0.9)
        scale_x = 2 ** scale_x
        scale_y = 2 ** scale_y

        new_w = max(int(W * scale_x), self.crop_w + 8)
        new_h = max(int(H * scale_y), self.crop_h + 8)

        img1 = np.array(_Img.fromarray(img1).resize((new_w, new_h), _Img.Resampling.BILINEAR))
        img2 = np.array(_Img.fromarray(img2).resize((new_w, new_h), _Img.Resampling.BILINEAR))

        # For sparse flow: nearest-neighbour resize then scale
        flow_u = np.array(_Img.fromarray(flow[..., 0]).resize((new_w, new_h), _Img.Resampling.NEAREST)) * scale_x
        flow_v = np.array(_Img.fromarray(flow[..., 1]).resize((new_w, new_h), _Img.Resampling.NEAREST)) * scale_y
        flow_r = np.stack([flow_u, flow_v], axis=-1)

        if valid is not None:
            valid_r = np.array(_Img.fromarray(valid.astype(np.uint8)).resize((new_w, new_h), _Img.Resampling.NEAREST)).astype(bool)
        else:
            valid_r = np.ones((new_h, new_w), dtype=bool)

        # Crop
        y0 = random.randint(0, new_h - self.crop_h)
        x0 = random.randint(0, new_w - self.crop_w)

        img1   = img1  [y0:y0+self.crop_h, x0:x0+self.crop_w]
        img2   = img2  [y0:y0+self.crop_h, x0:x0+self.crop_w]
        flow_r = flow_r[y0:y0+self.crop_h, x0:x0+self.crop_w]
        valid_r= valid_r[y0:y0+self.crop_h, x0:x0+self.crop_w]

        return img1, img2, flow_r, valid_r


# ---------------------------------------------------------------------------
# Base dataset
# ---------------------------------------------------------------------------

class FlowDataset(Dataset):
    """
    Abstract base dataset.  Subclasses only need to populate:
        self.image_list : list of [img1_path, img2_path]
        self.flow_list  : list of flow_path  (or None for evaluation)
        self.occ_list   : list of occ_path   (or None)
    """

    def __init__(
        self,
        augmentor: Optional[FlowAugmentor] = None,
        sparse: bool = False,
        root: str = "",
    ) -> None:
        self.augmentor = augmentor
        self.sparse = sparse
        self.image_list: list = []
        self.flow_list: list = []
        self.occ_list: list = []
        self.extra_info: list = []

    def __len__(self) -> int:
        return len(self.image_list)

    def __getitem__(self, idx: int) -> dict:
        img1 = _load_rgb(self.image_list[idx][0])
        img2 = _load_rgb(self.image_list[idx][1])

        # Flow
        flow_path = str(self.flow_list[idx]) if self.flow_list[idx] is not None else None
        if flow_path is None:
            h, w = img1.shape[:2]
            flow = np.zeros((h, w, 2), dtype=np.float32)
            valid = np.zeros((h, w), dtype=bool)
        elif flow_path.endswith(".png"):
            flow, valid = read_png_flow(flow_path)
            valid = valid.astype(bool)
        elif flow_path.endswith(".pfm"):
            # FlyingThings3D stores flow as 3-channel PFM; channel 2 is unused
            flow = read_pfm(flow_path)[:, :, :2]
            valid = np.ones(flow.shape[:2], dtype=bool)
        elif flow_path.endswith(".flo5"):
            flow = read_flo5(flow_path)
            valid = np.ones(flow.shape[:2], dtype=bool)
        else:
            flow = read_flo(flow_path)
            valid = np.ones(flow.shape[:2], dtype=bool)

        # Spring GT flow is stored at 2x image resolution — subsample to match
        if flow.shape[0] == 2 * img1.shape[0] and flow.shape[1] == 2 * img1.shape[1]:
            flow = np.ascontiguousarray(flow[::2, ::2])
            valid = np.ascontiguousarray(valid[::2, ::2])

        # Occlusion
        if idx < len(self.occ_list) and self.occ_list[idx] is not None:
            occ = np.array(Image.open(str(self.occ_list[idx])).convert("L")) > 127
            occ = occ.astype(np.float32)[np.newaxis]       # (1, H, W)
        else:
            occ = np.zeros((1, *img1.shape[:2]), dtype=np.float32)

        # Augmentation
        if self.augmentor is not None:
            if self.sparse:
                img1, img2, flow, valid = self.augmentor.spatial_transform(img1, img2, flow, valid)
                img1, img2 = self.augmentor.color_transform(img1, img2)
                # occ was created at the original image size; the sparse
                # augmentor crops img/flow/valid, so re-derive occ at the
                # cropped size like the dense branch below (KITTI/HD1K have
                # no occlusion GT — occ is always zeros).
                crop_h, crop_w = flow.shape[:2]
                occ = np.zeros((1, crop_h, crop_w), dtype=np.float32)
            else:
                img1, img2, flow = self.augmentor(img1, img2, flow)
                # Dense augmentor randomly crops images.  valid was set at the
                # original (pre-crop) size; occ may also be at original size.
                # Re-derive both from the cropped flow shape so all tensors
                # have matching spatial dimensions when the DataLoader stacks
                # them into a batch.
                crop_h, crop_w = flow.shape[:2]
                valid = np.ones((crop_h, crop_w), dtype=bool)
                occ   = np.zeros((1, crop_h, crop_w), dtype=np.float32)

        img1 = _to_tensor(img1)
        img2 = _to_tensor(img2)
        flow = _flow_to_tensor(flow)
        # valid may be None after sparse augmentor (type annotation allows it);
        # fall back to all-valid mask using flow spatial dimensions
        valid_arr: np.ndarray = valid if valid is not None else np.ones(flow.shape[1:], dtype=np.uint8)
        valid = torch.from_numpy(valid_arr.astype(np.uint8)).bool()
        occ   = torch.from_numpy(occ).float()

        # Normalize meta to a fixed schema: dataset classes store different
        # keys in extra_info, and default_collate requires identical dict
        # keys across every sample in a batch (mixed-dataset stages).
        info = self.extra_info[idx] if idx < len(self.extra_info) else {}
        meta = {
            "dataset": str(info.get("dataset", "")),
            "scene": str(info.get("scene", info.get("idx", ""))),
            "frame": int(info.get("frame", -1)),
        }

        return {
            "img1": img1,
            "img2": img2,
            "flow": flow,
            "valid": valid,
            "occ_mask": occ,
            "meta": meta,
        }


# ---------------------------------------------------------------------------
# FlyingChairs
# ---------------------------------------------------------------------------

class FlyingChairs(FlowDataset):
    """
    Directory layout:
        root/
          FlyingChairs_release/data/
            XXXXX_img1.ppm, XXXXX_img2.ppm, XXXXX_flow.flo
          FlyingChairs_release_train_val.txt
    """

    def __init__(
        self,
        root: str,
        split: str = "train",
        augmentor: Optional[FlowAugmentor] = None,
    ) -> None:
        super().__init__(augmentor=augmentor)
        data_dir = Path(root) / "FlyingChairs_release" / "data"

        split_file = Path(root) / "FlyingChairs_release_train_val.txt"
        if split_file.exists():
            with open(split_file) as f:
                split_labels = [int(x.strip()) for x in f.readlines()]
        else:
            split_labels = None

        all_flows = sorted(data_dir.glob("*_flow.flo"))
        for i, flo in enumerate(all_flows):
            stem = flo.stem.replace("_flow", "")
            img1 = data_dir / f"{stem}_img1.ppm"
            img2 = data_dir / f"{stem}_img2.ppm"
            if not img1.exists() or not img2.exists():
                continue
            if split_labels is not None:
                label = split_labels[i] if i < len(split_labels) else 1
                if split == "train" and label != 1:
                    continue
                if split == "val" and label != 2:
                    continue
            self.image_list.append([str(img1), str(img2)])
            self.flow_list.append(str(flo))
            self.occ_list.append(None)
            self.extra_info.append({"dataset": "FlyingChairs", "idx": i})


# ---------------------------------------------------------------------------
# FlyingThings3D
# ---------------------------------------------------------------------------

class FlyingThings3D(FlowDataset):
    """
    Directory layout (subset: frames_cleanpass):
        root/
          frames_cleanpass/TRAIN|TEST/A|B|C/0000/left/*.png
          optical_flow/TRAIN|TEST/A|B|C/0000/into_future/left/*.pfm
    """

    def __init__(
        self,
        root: str,
        split: str = "train",
        pass_name: str = "cleanpass",   # or "finalpass"
        augmentor: Optional[FlowAugmentor] = None,
    ) -> None:
        super().__init__(augmentor=augmentor)
        tag = "TRAIN" if split == "train" else "TEST"
        img_root  = Path(root) / f"frames_{pass_name}" / tag
        flow_root = Path(root) / "optical_flow" / tag

        for subset in sorted(img_root.iterdir()):
            for scene in sorted(subset.iterdir()):
                imgs = sorted((scene / "left").glob("*.png"))
                for i in range(len(imgs) - 1):
                    img1 = imgs[i]
                    img2 = imgs[i + 1]
                    flo_dir = flow_root / subset.name / scene.name / "into_future" / "left"
                    flo = flo_dir / (imgs[i].stem + ".pfm")
                    if not flo.exists():
                        # Official archive naming: OpticalFlowIntoFuture_0006_L.pfm
                        flo = flo_dir / f"OpticalFlowIntoFuture_{imgs[i].stem}_L.pfm"
                    if flo.exists():
                        self.image_list.append([str(img1), str(img2)])
                        self.flow_list.append(str(flo))
                        self.occ_list.append(None)
                        self.extra_info.append({"dataset": "FlyingThings3D", "scene": scene.name})


# ---------------------------------------------------------------------------
# MPI Sintel
# ---------------------------------------------------------------------------

class MPISintel(FlowDataset):
    """
    Directory layout:
        root/
          training/
            clean|final/<scene>/<frame>.png
            flow/<scene>/<frame>.flo
            occlusions/<scene>/<frame>.png     (optional)
          test/
            clean|final/<scene>/<frame>.png
    """

    def __init__(
        self,
        root: str,
        split: str = "train",
        pass_name: str = "clean",       # or "final"
        augmentor: Optional[FlowAugmentor] = None,
    ) -> None:
        super().__init__(augmentor=augmentor)
        tag = "training" if split == "train" else "test"
        img_root  = Path(root) / tag / pass_name
        flow_root = Path(root) / tag / "flow"
        occ_root  = Path(root) / tag / "occlusions"

        for scene in sorted(img_root.iterdir()):
            imgs = sorted(scene.glob("*.png"))
            for i in range(len(imgs) - 1):
                img1 = imgs[i]
                img2 = imgs[i + 1]
                flo = flow_root / scene.name / (imgs[i].stem + ".flo")
                occ = occ_root  / scene.name / (imgs[i].stem + ".png")
                self.image_list.append([str(img1), str(img2)])
                self.flow_list.append(str(flo) if flo.exists() else None)
                self.occ_list.append(str(occ) if occ.exists() else None)
                self.extra_info.append({
                    "dataset": f"Sintel_{pass_name}",
                    "scene": scene.name,
                    "frame": i,
                })


# ---------------------------------------------------------------------------
# KITTI 2015
# ---------------------------------------------------------------------------

class KITTI2015(FlowDataset):
    """
    Directory layout:
        root/
          training/
            image_2/<scene>_10.png, <scene>_11.png
            flow_occ/<scene>_10.png     (GT flow + occlusion)
          testing/
            image_2/<scene>_10.png, <scene>_11.png
    """

    def __init__(
        self,
        root: str,
        split: str = "train",
        augmentor: Optional[SparseFlowAugmentor] = None,
    ) -> None:
        super().__init__(augmentor=augmentor, sparse=True)
        tag = "training" if split == "train" else "testing"
        img_dir  = Path(root) / tag / "image_2"
        # GT flow only exists for the training split; using the training
        # flow_occ folder for the testing split would silently pair test
        # images with unrelated training ground truth (stems overlap).
        flow_dir = Path(root) / tag / "flow_occ"

        for img1 in sorted(img_dir.glob("*_10.png")):
            stem = img1.stem.replace("_10", "")
            img2 = img_dir / f"{stem}_11.png"
            flo  = flow_dir / f"{stem}_10.png"
            if img2.exists():
                self.image_list.append([str(img1), str(img2)])
                self.flow_list.append(str(flo) if flo.exists() else None)
                self.occ_list.append(None)
                self.extra_info.append({"dataset": "KITTI2015", "scene": stem})


# ---------------------------------------------------------------------------
# Spring
# ---------------------------------------------------------------------------

class Spring(FlowDataset):
    """
    Directory layout (supports split downloads from spring-benchmark.org):

    Merged layout (single root):
        root/train/<scene>/frame_left/<frame>.png
        root/train/<scene>/flow_FW/left/<frame>.flo5

    Split layout (separate frame and flow roots, as downloaded separately):
        frames_root/train/<scene>/frame_left/<frame>.png
        flow_root/train/<scene>/flow_FW_left/<frame>.flo5

    Pass flow_root=None to fall back to the merged layout.
    """

    def __init__(
        self,
        root: str,
        split: str = "train",
        augmentor: Optional[FlowAugmentor] = None,
        flow_root: Optional[str] = None,
    ) -> None:
        super().__init__(augmentor=augmentor)
        base = Path(root) / split
        if not base.exists():
            return

        # Separate flow root (split download) or same root (merged download)
        if flow_root is not None:
            flow_base = Path(flow_root) / split
        else:
            flow_base = base

        for scene in sorted(base.iterdir()):
            if not scene.is_dir():
                continue
            imgs = sorted((scene / "frame_left").glob("*.png"))
            flow_scene = flow_base / scene.name

            for i in range(len(imgs) - 1):
                img1, img2 = imgs[i], imgs[i + 1]
                stem = imgs[i].stem

                # Try merged layout: flow_FW/left/
                flo = flow_scene / "flow_FW" / "left" / f"{stem}.flo5"
                if not flo.exists():
                    flo = flow_scene / "flow_FW" / "left" / f"{stem}.flo"
                # Try split-download layout: flow_FW_left/
                if not flo.exists():
                    flo = flow_scene / "flow_FW_left" / f"{stem}.flo5"
                if not flo.exists():
                    flo = flow_scene / "flow_FW_left" / f"{stem}.flo"

                self.image_list.append([str(img1), str(img2)])
                self.flow_list.append(str(flo) if flo.exists() else None)
                self.occ_list.append(None)
                self.extra_info.append({"dataset": "Spring", "scene": scene.name, "frame": i})


# ---------------------------------------------------------------------------
# HD1K
# ---------------------------------------------------------------------------

class HD1K(FlowDataset):
    """
    Directory layout:
        root/
          hd1k_input/image_2/<seq_id>_<frame>.png
          hd1k_flow_gt/flow_occ/<seq_id>_<frame>.png
    """

    def __init__(
        self,
        root: str,
        augmentor: Optional[FlowAugmentor] = None,
    ) -> None:
        super().__init__(augmentor=augmentor, sparse=True)
        img_dir  = Path(root) / "hd1k_input" / "image_2"
        flow_dir = Path(root) / "hd1k_flow_gt" / "flow_occ"

        all_imgs = sorted(img_dir.glob("*.png"))
        for i in range(len(all_imgs) - 1):
            img1, img2 = all_imgs[i], all_imgs[i + 1]
            # Only pair consecutive frames in the same sequence
            seq1 = "_".join(img1.stem.split("_")[:-1])
            seq2 = "_".join(img2.stem.split("_")[:-1])
            if seq1 != seq2:
                continue
            flo = flow_dir / img1.name.replace("image_2", "flow_occ")
            self.image_list.append([str(img1), str(img2)])
            self.flow_list.append(str(flo) if flo.exists() else None)
            self.occ_list.append(None)
            self.extra_info.append({"dataset": "HD1K", "scene": seq1})


# ---------------------------------------------------------------------------
# Corruption test set (wrapper)
# ---------------------------------------------------------------------------

class CorruptionTestSet(Dataset):
    """
    Wraps any base dataset and applies a fixed corruption for evaluation.
    """

    def __init__(
        self,
        base_dataset: FlowDataset,
        corruption_name: str,
        severity: int,
    ) -> None:
        from datasets.corruption_suite import ALL_CORRUPTIONS
        self.base = base_dataset
        self.corr_fn = ALL_CORRUPTIONS[corruption_name]()
        self.severity = severity
        self.corruption_name = corruption_name

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> dict:
        sample = self.base[idx]
        # Convert back to numpy, corrupt, convert to tensor
        for key in ("img1", "img2"):
            img_np = sample[key].permute(1, 2, 0).numpy().astype(np.uint8)
            img_c  = self.corr_fn(img_np, self.severity)
            sample[key] = _to_tensor(img_c)
        sample["meta"]["corruption"] = self.corruption_name
        sample["meta"]["severity"] = self.severity
        return sample


# ---------------------------------------------------------------------------
# Factory: build combined training dataset from curriculum stage
# ---------------------------------------------------------------------------

def build_train_dataset(
    chairs_root:      Optional[str] = None,
    things_root:      Optional[str] = None,
    sintel_root:      Optional[str] = None,
    kitti_root:       Optional[str] = None,
    spring_root:      Optional[str] = None,
    spring_flow_root: Optional[str] = None,
    hd1k_root:        Optional[str] = None,
    crop_size: Tuple[int, int] = (368, 496),
    curriculum_stage: int = 0,
    dataset_names: Optional[List[str]] = None,
) -> ConcatDataset:
    """Build a ConcatDataset from available roots, filtered by dataset_names.

    If *dataset_names* is None every available root is included (backward
    compatible).  When provided only datasets whose name appears in the list
    are added, regardless of whether a root path exists for others.
    """
    aug = FlowAugmentor(crop_size=crop_size)
    sparse_aug = SparseFlowAugmentor(crop_size=crop_size)
    datasets = []

    def _include(name: str) -> bool:
        return dataset_names is None or name in dataset_names

    if _include("FlyingChairs") and chairs_root and Path(chairs_root).exists():
        datasets.append(FlyingChairs(chairs_root, "train", augmentor=aug))

    if _include("FlyingThings3D") and things_root and Path(things_root).exists():
        datasets.append(FlyingThings3D(things_root, "train", augmentor=aug))

    if _include("MpiSintel") and sintel_root and Path(sintel_root).exists():
        datasets.append(MPISintel(sintel_root, "train", "clean", augmentor=aug))
        datasets.append(MPISintel(sintel_root, "train", "final", augmentor=aug))

    if _include("KITTI2015") and kitti_root and Path(kitti_root).exists():
        datasets.append(KITTI2015(kitti_root, "train", augmentor=sparse_aug))

    if _include("Spring") and spring_root and Path(spring_root).exists():
        datasets.append(Spring(spring_root, "train", augmentor=aug, flow_root=spring_flow_root))

    if _include("HD1K") and hd1k_root and Path(hd1k_root).exists():
        datasets.append(HD1K(hd1k_root, augmentor=sparse_aug))

    assert len(datasets) > 0, (
        f"No valid dataset roots provided for stage dataset_names={dataset_names}."
    )
    return ConcatDataset(datasets)
