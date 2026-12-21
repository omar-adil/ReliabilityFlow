"""
Optical flow utility functions.

This module provides I/O, processing, and visualization utilities for optical flow.
Handles Middlebury .flo files, KITTI 16-bit PNG flow, and flow visualization.
"""

import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from typing import Optional, Tuple, cast
import struct


def read_flo(path: str) -> np.ndarray:
    """
    Read optical flow from Middlebury .flo file.

    The .flo format is a custom binary format:
    - 4 bytes: magic number (0x202F3CF2, little-endian)
    - 4 bytes: width (int32, little-endian)
    - 4 bytes: height (int32, little-endian)
    - width*height*8 bytes: flow data (float32 pairs)

    Args:
        path: Path to .flo file

    Returns:
        Flow array of shape (H, W, 2) with dtype float32
    """
    with open(path, 'rb') as f:
        magic = np.fromfile(f, np.float32, count=1)[0]
        if magic != 202021.25:
            raise ValueError(f"Invalid .flo magic number: {magic}")

        w = np.fromfile(f, np.int32, count=1)[0]
        h = np.fromfile(f, np.int32, count=1)[0]

        flow = np.fromfile(f, np.float32, count=2 * h * w)
        flow = flow.reshape((h, w, 2))

    return flow.astype(np.float32)


def write_flo(path: str, flow: np.ndarray) -> None:
    """
    Write optical flow to Middlebury .flo file.

    Args:
        path: Output file path
        flow: Flow array of shape (H, W, 2) with dtype float32
    """
    h, w = flow.shape[:2]

    with open(path, 'wb') as f:
        np.array([202021.25], dtype=np.float32).tofile(f)
        np.array([w], dtype=np.int32).tofile(f)
        np.array([h], dtype=np.int32).tofile(f)
        flow.astype(np.float32).tofile(f)


def read_png_flow(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Read KITTI-style 16-bit PNG optical flow.

    KITTI stores flow in a 3-channel 16-bit PNG (RGB order):
    - channel 0: u component, encoded as u * 64 + 2^15
    - channel 1: v component, encoded as v * 64 + 2^15
    - channel 2: valid flag, 1 = valid, 0 = invalid

    OpenCV is used because PIL cannot decode 16-bit RGB PNGs; cv2 returns
    BGR order, so channels are reversed before decoding.

    Args:
        path: Path to KITTI flow PNG file

    Returns:
        (flow, valid): flow (H, W, 2) float32, valid (H, W) uint8
    """
    try:
        import cv2
    except ImportError:
        raise ImportError("opencv-python is required for KITTI PNG flow reading")

    raw = cv2.imread(str(path), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)
    if raw is None:
        raise FileNotFoundError(f"Could not read flow PNG: {path}")
    flow_data = raw[:, :, ::-1].astype(np.float32)   # BGR -> RGB (u, v, valid)

    valid = flow_data[..., 2] > 0
    u = (flow_data[..., 0] - 32768.0) / 64.0
    v = (flow_data[..., 1] - 32768.0) / 64.0
    u[~valid] = 0.0
    v[~valid] = 0.0

    flow = np.stack([u, v], axis=-1)
    return flow.astype(np.float32), valid.astype(np.uint8)


def read_pfm(path: str) -> np.ndarray:
    """
    Read a PFM file (used by FlyingThings3D optical flow).

    Returns:
        Array of shape (H, W, 3) for color PFM or (H, W) for grayscale,
        with rows flipped to top-to-bottom order.
    """
    with open(path, "rb") as f:
        header = f.readline().rstrip()
        if header == b"PF":
            color = True
        elif header == b"Pf":
            color = False
        else:
            raise ValueError(f"Not a PFM file: {path}")

        dims = f.readline().decode("ascii").split()
        w, h = int(dims[0]), int(dims[1])
        scale = float(f.readline().decode("ascii").rstrip())
        endian = "<" if scale < 0 else ">"

        data = np.fromfile(f, endian + "f")

    shape = (h, w, 3) if color else (h, w)
    data = data.reshape(shape)
    # PFM stores rows bottom-to-top
    return np.ascontiguousarray(np.flipud(data)).astype(np.float32)


def read_flo5(path: str) -> np.ndarray:
    """
    Read a Spring-benchmark .flo5 flow file (HDF5 container).

    Returns:
        Flow array of shape (H, W, 2) with dtype float32
    """
    try:
        import h5py
    except ImportError:
        raise ImportError(
            "h5py is required to read Spring .flo5 flow files (pip install h5py)"
        )
    with h5py.File(path, "r") as f:
        dset = cast("h5py.Dataset", f["flow"])
        flow = dset[()]
    return np.asarray(flow, dtype=np.float32)


def coords_grid(
    batch: int,
    ht: int,
    wd: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Create a coordinate grid for image of given shape.

    Args:
        batch: Batch size
        ht: Image height
        wd: Image width
        device: Torch device
        dtype: Data type (default: float32)

    Returns:
        Coordinate grid of shape (batch, 2, ht, wd) with coordinates in pixel space
    """
    coords = torch.arange(wd, dtype=dtype, device=device).reshape(1, 1, 1, wd)
    coords = coords.repeat(batch, 1, ht, 1)
    coords_x = coords

    coords = torch.arange(ht, dtype=dtype, device=device).reshape(1, 1, ht, 1)
    coords = coords.repeat(batch, 1, 1, wd)
    coords_y = coords

    return torch.cat([coords_x, coords_y], dim=1)


def upflow(flow: torch.Tensor, factor: int = 8) -> torch.Tensor:
    """
    Upsample flow by bilinear interpolation and scale accordingly.

    Args:
        flow: Flow tensor of shape (B, 2, H, W)
        factor: Upsampling factor (default: 8)

    Returns:
        Upsampled flow of shape (B, 2, H*factor, W*factor)
    """
    h, w = flow.shape[-2:]
    upsampled = F.interpolate(
        flow, size=(h * factor, w * factor),
        mode='bilinear', align_corners=False
    )
    upsampled[:, 0, :, :] *= factor
    upsampled[:, 1, :, :] *= factor
    return upsampled


def bilinear_sample(
    img: torch.Tensor,
    coords: torch.Tensor,
    mode: str = 'bilinear',
    padding_mode: str = 'zeros',
    align_corners: bool = False,
) -> torch.Tensor:
    """
    Bilinear sampling of image at given coordinates.

    This is a wrapper around grid_sample that converts from pixel space to
    normalized space [-1, 1].

    Args:
        img: Image tensor of shape (B, C, H, W)
        coords: Coordinates in pixel space, shape (B, 2, H, W)
        mode: Interpolation mode ('bilinear', 'nearest', 'bicubic')
        padding_mode: How to handle out-of-bounds ('zeros', 'border', 'reflection')
        align_corners: Whether to align corner pixels

    Returns:
        Sampled values of shape (B, C, H, W)
    """
    h, w = img.shape[-2:]
    grid = coords.clone()

    # The pixel-to-normalized mapping must match grid_sample's convention:
    #   align_corners=True : centers at 2*i/(size-1) - 1
    #   align_corners=False: centers at (2*i + 1)/size - 1
    # Mixing them shifts every sample by up to half a pixel.
    if align_corners:
        grid[:, 0, :, :] = 2.0 * grid[:, 0, :, :] / (w - 1) - 1.0
        grid[:, 1, :, :] = 2.0 * grid[:, 1, :, :] / (h - 1) - 1.0
    else:
        grid[:, 0, :, :] = (2.0 * grid[:, 0, :, :] + 1.0) / w - 1.0
        grid[:, 1, :, :] = (2.0 * grid[:, 1, :, :] + 1.0) / h - 1.0

    grid = grid.permute(0, 2, 3, 1)

    sampled = F.grid_sample(
        img, grid, mode=mode, padding_mode=padding_mode,
        align_corners=align_corners
    )

    return sampled


def normalize_image(
    img: torch.Tensor,
    mean: Optional[Tuple[float, float, float]] = None,
    std: Optional[Tuple[float, float, float]] = None,
) -> torch.Tensor:
    """
    Normalize image to [-1, 1] range (with default mean/std of 0.5).

    Accepts uint8 [0, 255], float [0, 255], or float [0, 1] input; the
    result is (img/255 - mean) / std applied per channel.  Images that
    already contain negative values are assumed normalized and returned
    unchanged.

    Args:
        img: Input image tensor (..., 3, H, W)
        mean: Per-channel mean in [0, 1] space (default: [0.5, 0.5, 0.5])
        std: Per-channel std in [0, 1] space (default: [0.5, 0.5, 0.5])

    Returns:
        Normalized image tensor
    """
    if mean is None:
        mean = (0.5, 0.5, 0.5)
    if std is None:
        std = (0.5, 0.5, 0.5)

    if img.dtype == torch.uint8:
        img = img.float()

    if img.min() < 0:
        return img  # already normalized

    if img.max() > 1.0:
        img = img / 255.0

    m = torch.tensor(mean, device=img.device, dtype=img.dtype).view(-1, 1, 1)
    s = torch.tensor(std,  device=img.device, dtype=img.dtype).view(-1, 1, 1)
    return (img - m) / s


def pad_to_divisible(
    img: torch.Tensor,
    divisible: int = 8,
) -> Tuple[torch.Tensor, Tuple[int, int, int, int]]:
    """
    Pad image to make dimensions divisible by a factor.

    Args:
        img: Input image tensor of shape (B, C, H, W)
        divisible: Factor to be divisible by

    Returns:
        Padded image and padding tuple (top, bottom, left, right)
    """
    h, w = img.shape[-2:]

    pad_h = (divisible - h % divisible) % divisible
    pad_w = (divisible - w % divisible) % divisible

    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left

    padded = F.pad(img, (pad_left, pad_right, pad_top, pad_bottom))

    return padded, (pad_top, pad_bottom, pad_left, pad_right)


def unpad(
    img: torch.Tensor,
    padding: Tuple[int, int, int, int],
) -> torch.Tensor:
    """
    Remove padding from image.

    Args:
        img: Padded image tensor
        padding: Padding tuple (top, bottom, left, right)

    Returns:
        Unpadded image
    """
    pad_top, pad_bottom, pad_left, pad_right = padding

    h, w = img.shape[-2:]

    return img[
        ...,
        pad_top : h - pad_bottom if pad_bottom > 0 else h,
        pad_left : w - pad_right if pad_right > 0 else w
    ]


def compute_occlusion_mask(
    flow_fwd: torch.Tensor,
    flow_bwd: torch.Tensor,
    threshold: float = 0.5,
) -> torch.Tensor:
    """
    Compute forward-backward consistency occlusion mask.

    Occlusion is detected where forward and backward flows are inconsistent.

    Args:
        flow_fwd: Forward optical flow (frame 0 -> frame 1), shape (B, 2, H, W)
        flow_bwd: Backward optical flow (frame 1 -> frame 0), shape (B, 2, H, W)
        threshold: Consistency threshold in pixels

    Returns:
        Occlusion mask of shape (B, 1, H, W) with 1 for occluded, 0 for valid
    """
    b, _, h, w = flow_fwd.shape
    device = flow_fwd.device

    coords = coords_grid(b, h, w, device)

    warped_coords_fwd = coords + flow_fwd
    warped_fwd = bilinear_sample(flow_bwd, warped_coords_fwd, padding_mode='border')

    consistency = torch.norm(
        flow_fwd + warped_fwd, dim=1, keepdim=True
    )

    occlusion = (consistency > threshold).float()

    return occlusion


def endpoint_error(
    pred_flow: torch.Tensor,
    gt_flow: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Compute endpoint error (EPE) between predicted and ground-truth flow.

    Args:
        pred_flow: Predicted flow of shape (B, 2, H, W)
        gt_flow: Ground-truth flow of shape (B, 2, H, W)
        valid_mask: Valid pixel mask of shape (B, 1, H, W) or (B, H, W)

    Returns:
        Mean endpoint error as a scalar tensor
    """
    if valid_mask is not None:
        if valid_mask.dim() == 3:
            valid_mask = valid_mask.unsqueeze(1)
        epe = torch.norm(pred_flow - gt_flow, dim=1, keepdim=True)
        epe = epe[valid_mask.bool()].mean()
    else:
        epe = torch.norm(pred_flow - gt_flow, dim=1, keepdim=True).mean()

    return epe


def flow_to_rgb(
    flow: np.ndarray,
    max_flow: Optional[float] = None,
) -> np.ndarray:
    """
    Convert optical flow to RGB visualization using HSV color wheel.

    Args:
        flow: Optical flow of shape (H, W, 2) with dtype float32
        max_flow: Maximum flow magnitude for color scaling (auto-computed if None)

    Returns:
        RGB image of shape (H, W, 3) with dtype uint8
    """
    if isinstance(flow, torch.Tensor):
        flow = flow.cpu().numpy()

    h, w = flow.shape[:2]

    u = flow[..., 0]
    v = flow[..., 1]

    rad = np.sqrt(u**2 + v**2)
    angle = np.arctan2(-v, -u) / np.pi

    if max_flow is None:
        max_flow = float(np.max(rad))
    if max_flow > 0:
        rad = rad / max_flow

    rad = np.clip(rad, 0, 1)

    angle = (angle + 1.0) / 2.0

    hsv = np.zeros((h, w, 3), dtype=np.float32)
    hsv[..., 0] = angle
    hsv[..., 1] = rad
    hsv[..., 2] = 1.0

    try:
        from matplotlib.colors import hsv_to_rgb
        rgb = hsv_to_rgb(hsv)
    except ImportError:
        rgb = hsv_to_rgb_manual(hsv)

    rgb = (rgb * 255).astype(np.uint8)

    return rgb


def confidence_to_rgb(
    conf: np.ndarray,
) -> np.ndarray:
    """
    Convert a 2-D confidence map (H, W) to an RGB image using a blue→red
    heat-map: high confidence = warm red, low confidence = cool blue.

    Args:
        conf: Confidence map of shape (H, W) with values in [0, 1]

    Returns:
        RGB image of shape (H, W, 3) with dtype uint8
    """
    conf = np.clip(conf, 0.0, 1.0)

    # Colour map: blue (0,0,1) → cyan (0,1,1) → green (0,1,0) → yellow (1,1,0) → red (1,0,0)
    # We tile this 4-segment ramp with c in [0,1]
    r = np.zeros_like(conf)
    g = np.zeros_like(conf)
    b = np.zeros_like(conf)

    # Segment 0→0.25: blue→cyan
    m = (conf < 0.25)
    t = conf[m] * 4.0
    b[m] = 1.0
    g[m] = t

    # Segment 0.25→0.5: cyan→green
    m = (conf >= 0.25) & (conf < 0.5)
    t = (conf[m] - 0.25) * 4.0
    g[m] = 1.0
    b[m] = 1.0 - t

    # Segment 0.5→0.75: green→yellow
    m = (conf >= 0.5) & (conf < 0.75)
    t = (conf[m] - 0.5) * 4.0
    g[m] = 1.0
    r[m] = t

    # Segment 0.75→1.0: yellow→red
    m = (conf >= 0.75)
    t = (conf[m] - 0.75) * 4.0
    r[m] = 1.0
    g[m] = 1.0 - t

    rgb = np.stack([r, g, b], axis=-1)
    return (rgb * 255).astype(np.uint8)


def hsv_to_rgb_manual(hsv: np.ndarray) -> np.ndarray:
    """Manual HSV to RGB conversion."""
    h = hsv[..., 0] * 6.0
    s = hsv[..., 1]
    v = hsv[..., 2]

    i = np.floor(h).astype(int)
    f = h - i

    p = v * (1.0 - s)
    q = v * (1.0 - s * f)
    t = v * (1.0 - s * (1.0 - f))

    i = i % 6

    mask0 = (i == 0)
    mask1 = (i == 1)
    mask2 = (i == 2)
    mask3 = (i == 3)
    mask4 = (i == 4)
    mask5 = (i == 5)

    rgb = np.zeros((*hsv.shape[:2], 3), dtype=np.float32)

    rgb[mask0, 0] = v[mask0]
    rgb[mask0, 1] = t[mask0]
    rgb[mask0, 2] = p[mask0]

    rgb[mask1, 0] = q[mask1]
    rgb[mask1, 1] = v[mask1]
    rgb[mask1, 2] = p[mask1]

    rgb[mask2, 0] = p[mask2]
    rgb[mask2, 1] = v[mask2]
    rgb[mask2, 2] = t[mask2]

    rgb[mask3, 0] = p[mask3]
    rgb[mask3, 1] = q[mask3]
    rgb[mask3, 2] = v[mask3]

    rgb[mask4, 0] = t[mask4]
    rgb[mask4, 1] = p[mask4]
    rgb[mask4, 2] = v[mask4]

    rgb[mask5, 0] = v[mask5]
    rgb[mask5, 1] = p[mask5]
    rgb[mask5, 2] = q[mask5]

    return rgb
