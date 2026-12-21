"""
Correlation Volume Module for RAFT.

Efficient all-pairs correlation with multi-level pyramid lookup.

Memory strategy
---------------
The full H×W × H×W dot-product correlation between the two L2-normalised
feature maps is computed **once** in ``__init__`` and stored as a pyramid.
``__call__`` then performs cheap bilinear neighbourhood lookups via
``grid_sample`` — no large intermediate tensors are materialised per
recurrent iteration.

Memory budget (B=8, crop 368×496, C=256, feature stride=8)
  feature map H×W = 46×62 = 2852 pixels
  full corr level-0:  (B·H·W, 1, H, W) = (22816, 1, 46, 62)  ≈ 260 MB
  pyramid total:      level-0..3                               ≈ 345 MB
  per __call__:       grid + sampled (all levels)              ≈ 150 MB

Compare with the naive approach (sample C-dim features per query):
  sampled per level:  (B, C, K·H·W, 1) = (8, 256, 230 796, 1) ≈ 1.9 GB
  → 4 levels × 12 iters ≈ 15 GB peak → OOM on 8 GB GPU
"""

import torch
import torch.nn.functional as F


class CorrBlock:
    """
    Correlation lookup block.

    Usage (plain Python object — *not* an nn.Module):
        corr_block = CorrBlock(fmap1, fmap2, num_levels=4, radius=4)
        corr_feats = corr_block(coords)   # coords: (B, 2, H, W)

    Parameters
    ----------
    fmap1, fmap2 : (B, C, H, W) feature maps at 1/8 resolution
    num_levels   : pyramid depth (default 4)
    radius       : neighbourhood half-width (default 4)

    Returns from __call__
    ----------------------
    Tensor of shape (B, num_levels * (2*radius+1)^2, H, W)
    """

    def __init__(
        self,
        fmap1: torch.Tensor,
        fmap2: torch.Tensor,
        num_levels: int = 4,
        radius: int = 4,
    ) -> None:
        self.num_levels = num_levels
        self.radius = radius

        B, C, H, W = fmap1.shape
        self.B = B
        self.H = H
        self.W = W

        # L2-normalise so dot products lie in [-1, 1]
        fmap1 = F.normalize(fmap1, dim=1)
        fmap2 = F.normalize(fmap2, dim=1)

        # All-pairs dot product ─────────────────────────────────────────────
        # (B, H*W, C) @ (B, C, H*W)  →  (B, H*W, H*W)
        # Represents: corr[b, i, j] = dot(fmap1[b,:,i], fmap2[b,:,j])
        # where i and j are flattened spatial indices.
        fmap1_flat = fmap1.permute(0, 2, 3, 1).reshape(B, H * W, C)
        fmap2_flat = fmap2.reshape(B, C, H * W)
        corr = torch.bmm(fmap1_flat, fmap2_flat)   # (B, H*W, H*W)

        # Reshape to (B*H*W, 1, H, W) so that avg_pool2d pools the *fmap2*
        # spatial dimensions (the search space), and the batch dimension
        # encodes all query pixel locations.
        corr = corr.reshape(B * H * W, 1, H, W)

        # Build average-pooling pyramid ─────────────────────────────────────
        self.corr_pyramid: list[torch.Tensor] = [corr]
        for _ in range(num_levels - 1):
            corr = F.avg_pool2d(corr, kernel_size=2, stride=2)
            self.corr_pyramid.append(corr)

    # ------------------------------------------------------------------

    def __call__(self, coords: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        coords : (B, 2, H, W)
            Current flow estimate in 1/8-resolution feature-map pixel space.
            coords[:, 0] = x (width axis), coords[:, 1] = y (height axis).

        Returns
        -------
        Tensor of shape (B, num_levels * K, H, W) where K = (2r+1)^2.
        """
        r = self.radius
        K = (2 * r + 1) ** 2
        B, H, W = self.B, self.H, self.W

        # Pre-compute flattened neighbourhood offsets (length K each)
        d = torch.arange(-r, r + 1, device=coords.device, dtype=coords.dtype)
        dy_grid, dx_grid = torch.meshgrid(d, d, indexing="ij")   # (2r+1, 2r+1)
        dx_flat = dx_grid.reshape(K)    # (K,)
        dy_flat = dy_grid.reshape(K)    # (K,)

        corr_levels: list[torch.Tensor] = []

        for level, corr in enumerate(self.corr_pyramid):
            # corr : (B*H*W, 1, Hf, Wf) — correlation values for query pixels
            scale = 2 ** level
            Hf = corr.shape[2]
            Wf = corr.shape[3]

            # Scale query coordinates to this pyramid level
            cx = coords[:, 0] / scale   # (B, H, W) — x (width)
            cy = coords[:, 1] / scale   # (B, H, W) — y (height)

            # Add neighbourhood offsets → (B*H*W, K)
            cx_nb = cx.reshape(B * H * W, 1) + dx_flat.reshape(1, K)
            cy_nb = cy.reshape(B * H * W, 1) + dy_flat.reshape(1, K)

            # Normalise to [-1, 1] for grid_sample
            cx_norm = 2.0 * cx_nb / (Wf - 1) - 1.0
            cy_norm = 2.0 * cy_nb / (Hf - 1) - 1.0

            # grid : (B*H*W, 1, K, 2)
            grid = torch.stack([cx_norm, cy_norm], dim=-1).view(B * H * W, 1, K, 2)

            # Lookup: (B*H*W, 1, Hf, Wf) sampled at (1, K) → (B*H*W, 1, 1, K)
            out = F.grid_sample(
                corr, grid,
                mode="bilinear", padding_mode="zeros", align_corners=True,
            )

            # Reshape to (B, K, H, W)
            out = out.view(B * H * W, K)    # (B*H*W, K)
            out = out.view(B, H * W, K)     # (B, H*W, K)
            out = out.permute(0, 2, 1)      # (B, K, H*W)
            out = out.view(B, K, H, W)      # (B, K, H, W)
            corr_levels.append(out)

        return torch.cat(corr_levels, dim=1)    # (B, num_levels*K, H, W)
