"""
update_block.py
===============
RAFT-style recurrent update operator.

The update block is called at every iteration of the flow estimator.  It
receives:
  - the current GRU hidden state  h  (B, hidden_dim, H, W)
  - a context vector               c  (B, context_dim, H, W)   (constant)
  - correlation features           x  (B, corr_dim, H, W)
  - the current flow estimate      f  (B, 2, H, W)

and outputs an updated hidden state and a flow-delta (B, 2, H, W).

Additionally a *confidence branch* reads from the same hidden state and
outputs per-pixel log-variance and a scalar confidence score map.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Motion encoder (projects corr + flow into a compact feature)
# ---------------------------------------------------------------------------

class MotionEncoder(nn.Module):
    """
    Compress (correlation, flow) into a single feature vector per pixel.
    Output dimension: *out_dim* (default 128).
    """

    def __init__(self, corr_dim: int, out_dim: int = 128) -> None:
        super().__init__()
        # Correlation branch
        self.corr_enc = nn.Sequential(
            nn.Conv2d(corr_dim, 256, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 192, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        # Flow branch
        self.flow_enc = nn.Sequential(
            nn.Conv2d(2, 128, 7, padding=3),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        # Fusion
        fusion_in = 192 + 64
        self.fusion = nn.Sequential(
            nn.Conv2d(fusion_in, out_dim - 2, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.out_dim = out_dim

    def forward(self, corr: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
        corr_feat = self.corr_enc(corr)
        flow_feat = self.flow_enc(flow)
        fused = self.fusion(torch.cat([corr_feat, flow_feat], dim=1))
        # Append raw flow as 2 channels (helps with scale awareness)
        return torch.cat([fused, flow], dim=1)


# ---------------------------------------------------------------------------
# Separable ConvGRU
# ---------------------------------------------------------------------------

class SepConvGRU(nn.Module):
    """
    Separable (horizontal + vertical) ConvGRU from RAFT.
    Kernel size 5 for the hidden-input gates.
    """

    def __init__(self, hidden_dim: int, inp_dim: int) -> None:
        super().__init__()
        # Horizontal pass
        self.convz1 = nn.Conv2d(inp_dim + hidden_dim, hidden_dim, (1, 5), padding=(0, 2))
        self.convr1 = nn.Conv2d(inp_dim + hidden_dim, hidden_dim, (1, 5), padding=(0, 2))
        self.convq1 = nn.Conv2d(inp_dim + hidden_dim, hidden_dim, (1, 5), padding=(0, 2))
        # Vertical pass
        self.convz2 = nn.Conv2d(inp_dim + hidden_dim, hidden_dim, (5, 1), padding=(2, 0))
        self.convr2 = nn.Conv2d(inp_dim + hidden_dim, hidden_dim, (5, 1), padding=(2, 0))
        self.convq2 = nn.Conv2d(inp_dim + hidden_dim, hidden_dim, (5, 1), padding=(2, 0))

    def forward(
        self, h: torch.Tensor, x: torch.Tensor
    ) -> torch.Tensor:
        """
        h : (B, hidden_dim, H, W)
        x : (B, inp_dim,    H, W)  — motion + context concatenated
        """
        # --- Horizontal ---
        hx = torch.cat([h, x], dim=1)
        z = torch.sigmoid(self.convz1(hx))
        r = torch.sigmoid(self.convr1(hx))
        q = torch.tanh(self.convq1(torch.cat([r * h, x], dim=1)))
        h = (1 - z) * h + z * q

        # --- Vertical ---
        hx = torch.cat([h, x], dim=1)
        z = torch.sigmoid(self.convz2(hx))
        r = torch.sigmoid(self.convr2(hx))
        q = torch.tanh(self.convq2(torch.cat([r * h, x], dim=1)))
        h = (1 - z) * h + z * q
        return h


# ---------------------------------------------------------------------------
# Flow head
# ---------------------------------------------------------------------------

class FlowHead(nn.Module):
    """Predict a (B, 2, H, W) flow residual from the hidden state."""

    def __init__(self, hidden_dim: int, hidden_size: int = 256) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(hidden_dim, hidden_size, 3, padding=1)
        self.conv2 = nn.Conv2d(hidden_size, 2, 3, padding=1)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.conv2(F.relu(self.conv1(h)))


# ---------------------------------------------------------------------------
# Confidence / uncertainty head
# ---------------------------------------------------------------------------

class ConfidenceHead(nn.Module):
    """
    Parallel reliability head.  Given the GRU hidden state it predicts:

      log_var  : (B, 1, H, W) — log-variance of aleatoric uncertainty.
                  Variance = exp(log_var).  Used in NLL loss.
      conf     : (B, 1, H, W) — sigmoid confidence ∈ (0, 1).  Used for
                  downstream filtering and calibration.
      fail_mask: (B, 1, H, W) — optional binary failure probability ∈ (0,1).
                  Supervised by synthetic occlusion labels.

    The two outputs are related but serve different roles:
      - log_var → captures aleatoric (data) uncertainty.
      - conf    → aggregated reliability score (used at inference).
      - fail    → hard failure prediction (e.g., occlusion / corruption).
    """

    def __init__(
        self,
        hidden_dim: int,
        hidden_size: int = 256,
        predict_failure: bool = True,
    ) -> None:
        super().__init__()
        self.predict_failure = predict_failure

        self.shared = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_size, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_size, hidden_size // 2, 3, padding=1),
            nn.ReLU(inplace=True),
        )

        half = hidden_size // 2
        # Log-variance head: unbounded
        self.log_var_head = nn.Conv2d(half, 1, 3, padding=1)

        # Confidence head: sigmoid output
        self.conf_head = nn.Conv2d(half, 1, 3, padding=1)

        # Optional failure mask head: sigmoid output
        if predict_failure:
            self.fail_head = nn.Conv2d(half, 1, 3, padding=1)

        # Initialize log_var to 0 (variance=1) so training is numerically stable
        nn.init.zeros_(self.log_var_head.weight)
        if self.log_var_head.bias is not None:
            nn.init.zeros_(self.log_var_head.bias)

    def forward(
        self, h: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        feat = self.shared(h)
        log_var = self.log_var_head(feat)           # (B,1,H,W) unclamped
        log_var = torch.clamp(log_var, -10, 10)     # numerical safety

        conf = torch.sigmoid(self.conf_head(feat))  # (B,1,H,W) in (0,1)

        out = {"log_var": log_var, "conf": conf}
        if self.predict_failure:
            # Store raw logits — OcclusionLoss uses binary_cross_entropy_with_logits
            # (autocast-safe).  Callers that need a probability must apply .sigmoid().
            fail = self.fail_head(feat)
            out["fail_mask"] = fail
        return out


# ---------------------------------------------------------------------------
# Update block (ties everything together)
# ---------------------------------------------------------------------------

class UpdateBlock(nn.Module):
    """
    One GRU update step.  Takes hidden state + inputs, returns new hidden
    state, flow delta, and confidence outputs.
    """

    def __init__(
        self,
        hidden_dim: int,
        context_dim: int,
        corr_dim: int,
        predict_failure: bool = True,
    ) -> None:
        super().__init__()
        self.motion_encoder = MotionEncoder(corr_dim, out_dim=128)
        gru_inp_dim = 128 + context_dim
        self.gru = SepConvGRU(hidden_dim, gru_inp_dim)
        self.flow_head = FlowHead(hidden_dim)
        self.conf_head = ConfidenceHead(hidden_dim, predict_failure=predict_failure)

        self.hidden_dim = hidden_dim

    def forward(
        self,
        h: torch.Tensor,
        ctx: torch.Tensor,
        corr: torch.Tensor,
        flow: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """
        Returns:
            h_new   : (B, hidden_dim, H, W)
            delta   : (B, 2, H, W)
            conf_out: dict with 'log_var', 'conf', optionally 'fail_mask'
        """
        motion = self.motion_encoder(corr, flow)          # (B,128,H,W)
        inp = torch.cat([motion, ctx], dim=1)              # (B,128+ctx,H,W)
        h_new = self.gru(h, inp)
        delta = self.flow_head(h_new)
        conf_out = self.conf_head(h_new)
        return h_new, delta, conf_out
