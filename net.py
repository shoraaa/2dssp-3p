# neural_solver_fast.py
from __future__ import annotations
from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------
# Small, fast CNN blocks
# ----------------------------

class ConvBNReLU(nn.Module):
    def __init__(self, c_in, c_out, k=3, s=1, p=1, depthwise=False):
        super().__init__()
        if depthwise and c_in == c_out:
            self.conv = nn.Sequential(
                nn.Conv2d(c_in, c_in, k, s, p, groups=c_in, bias=False),
                nn.Conv2d(c_in, c_out, 1, 1, 0, bias=True),
                nn.ReLU(inplace=True),
            )
        else:
            self.conv = nn.Sequential(
                nn.Conv2d(c_in, c_out, k, s, p, bias=True),
                nn.ReLU(inplace=True),
            )

    def forward(self, x):  # (B, C, H, W)
        return self.conv(x)


class RasterCNN(nn.Module):
    """Very small raster encoder -> (B, d_model)."""
    def __init__(self, in_ch: int, d_model: int, base: int = 32):
        super().__init__()
        C = base
        self.net = nn.Sequential(
            ConvBNReLU(in_ch, C, 3, 1, 1, depthwise=False),
            ConvBNReLU(C, C, 3, 1, 1, depthwise=True),
            nn.MaxPool2d(2),
            ConvBNReLU(C, 2*C, 3, 1, 1, depthwise=False),
            nn.MaxPool2d(2),
            ConvBNReLU(2*C, 2*C, 3, 1, 1, depthwise=True),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(2*C, d_model),
            nn.ReLU(inplace=True),
        )

    def forward(self, occ):  # (B, C_occ, H, W)
        x = self.net(occ)
        return self.head(x)   # (B, d_model)


class TileCNN(nn.Module):
    """Tiny tile encoder -> (…, d_tile)."""
    def __init__(self, in_ch: int, d_tile: int, base: int = 32):
        super().__init__()
        C = base
        self.net = nn.Sequential(
            ConvBNReLU(in_ch, C, 3, 1, 1),
            ConvBNReLU(C, C, 3, 1, 1, depthwise=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(C, d_tile),
            nn.ReLU(inplace=True),
        )

    def forward(self, tiles):
        # tiles: (B,M,C,n,n) or (B*C,C,n,n)
        if tiles.dim() == 5:
            B, M = tiles.shape[:2]
            x = tiles.view(B*M, *tiles.shape[2:])
            x = self.net(x).view(B, M, -1)
        else:
            x = self.net(tiles)
        return x


# ----------------------------
# Simple Set Encoder (DeepSets-ish)
# ----------------------------

class SetEncoder(nn.Module):
    """
    Masked mean + small MLP. Fast and stable for medium M.
    tiles: (B, M, d_in), mask: (B, M) True=valid
    """
    def __init__(self, d_in: int, d_model: int, hidden: int | None = None):
        super().__init__()
        h = hidden or d_model
        self.proj = nn.Sequential(
            nn.Linear(d_in, h),
            nn.ReLU(inplace=True),
            nn.Linear(h, d_model),
            nn.ReLU(inplace=True),
        )

    def forward(self, tiles: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = self.proj(tiles)  # (B, M, d_model)
        m = mask.unsqueeze(-1).float()  # (B, M, 1)
        x = x * m
        denom = m.sum(dim=1).clamp_min(1.0)
        pooled = x.sum(dim=1) / denom     # (B, d_model)
        return pooled


# ----------------------------
# Policy-Value Model (fast heads)
# ----------------------------

class NeuralSolver(nn.Module):
    """
    Faster 3-Phase policy:
      - State = fuse(raster, left_set, placed_set)
      - Phase1 logits via batched dot(state, W * [tile_emb + overlap_feat])
      - Phase2 logits via dot(state, Wp * [pivot_feat+placed_emb+overlap_feat])
      - Phase3 logits via dot(state + A*selected_tile, Wo * offset_feat)
    """
    def __init__(self, c_occ: int, d_tile: int, d_model: int,
                 offset_feat_dim: int = 2):
        super().__init__()
        self.d_model = d_model
        self.raster = RasterCNN(c_occ, d_model, base=24)  # smaller base for speed
        self.set_left = SetEncoder(d_tile, d_model)
        self.set_placed = SetEncoder(d_tile, d_model)

        # State fusion
        self.fuse = nn.Sequential(
            nn.Linear(3*d_model, d_model),
            nn.ReLU(inplace=True),
        )

        # Phase 1: score tiles with a single matmul (tile_emb + overlap_feat)
        self.tile_lin = nn.Linear(d_tile + 1, d_model, bias=True)   # projects [tile, overlap] -> key space
        self.state_q1 = nn.Linear(d_model, d_model, bias=False)     # state -> query

        # Phase 2: pivot scoring (pivot_feats are tile embeddings + overlap, concat with placed_emb -> project)
        # input is 2*d_tile + 1 (pivot_feat + placed_emb + overlap)
        self.pivot_in = nn.Linear(2 * d_tile + 1, d_model, bias=True)
        self.state_q2 = nn.Linear(d_model, d_model, bias=False)

        # Phase 3: offset scoring (offset_feats: overlap_size + bbox_increase)
        self.offset_in = nn.Linear(offset_feat_dim, d_model, bias=True)
        self.state_q3 = nn.Linear(d_model, d_model, bias=False)
        self.tile_ctx = nn.Linear(d_tile, d_model, bias=False)  # inject selected tile

        # Value head (cheap)
        self.value = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(inplace=True),
            nn.Linear(d_model // 2, 1),
        )

    # --------- shared state ----------
    def encode_state(
        self,
        occ: torch.Tensor,
        tiles_left: torch.Tensor,
        tiles_left_mask: torch.Tensor,
        tiles_placed: torch.Tensor,
        tiles_placed_mask: torch.Tensor,
    ) -> torch.Tensor:
        e_r = self.raster(occ)                                     # (B, d)
        e_l = self.set_left(tiles_left, tiles_left_mask)           # (B, d)
        e_p = self.set_placed(tiles_placed, tiles_placed_mask)     # (B, d)
        e = torch.cat([e_r, e_l, e_p], dim=-1)
        return self.fuse(e)                                        # (B, d)

    # --------- phase 1 ----------
    def forward_phase1(
        self,
        occ, tiles_left, tiles_left_mask,
        tiles_placed, tiles_placed_mask,
        overlap_feats,  # (B, M, 1) - max overlap with all placed tiles
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
          tile_logits: (B, M)
          value: (B,)
        """
        B, M = tiles_left.shape[:2]
        state = self.encode_state(occ, tiles_left, tiles_left_mask, tiles_placed, tiles_placed_mask)  # (B,d)
        q = self.state_q1(state)                       # (B,d)
        
        # Concatenate tile embeddings with overlap features
        tiles_with_ov = torch.cat([tiles_left, overlap_feats], dim=-1)  # (B, M, d_tile+1)
        keys = self.tile_lin(tiles_with_ov)            # (B,M,d)
        
        # logits = <q, key> = (B,1,d) · (B,d,M) -> (B,M)
        logits = torch.einsum('bd,bmd->bm', q, keys)
        logits = logits.masked_fill(~tiles_left_mask.bool(), torch.finfo(logits.dtype).min)
        val = self.value(state).squeeze(-1)
        return logits, val

    # --------- phase 2 ----------
    def forward_phase2(
        self,
        occ, tiles_left, tiles_left_mask,
        tiles_placed, tiles_placed_mask,
        tile_idx,  # (B,)
        pivot_feats,  # (B,P,Fp)
        pivot_mask,   # (B,P)
        pivot_overlap_feats,  # (B, P, 1) - overlap with selected tile
    ) -> torch.Tensor:
        """
        Returns:
          pivot_logits: (B, P)
        """
        B, P = tiles_placed.shape[:2]
        state = self.encode_state(occ, tiles_left, tiles_left_mask, tiles_placed, tiles_placed_mask)
        q = self.state_q2(state)                                    # (B,d)
        
        # Concatenate pivot features with placed embeddings and overlap features
        piv_tok = torch.cat([pivot_feats, tiles_placed, pivot_overlap_feats], dim=-1)  # (B,P,2*d_tile+1)
        keys = self.pivot_in(piv_tok)                               # (B,P,d)
        
        logits = torch.einsum('bd,bpd->bp', q, keys)
        logits = logits.masked_fill(~pivot_mask.bool(), torch.finfo(logits.dtype).min)
        return logits

    # --------- phase 3 ----------
    def forward_phase3(
        self,
        occ, tiles_left, tiles_left_mask,
        tiles_placed, tiles_placed_mask,
        tile_idx,  # (B,)
        pivot_idx, # (B,)
        offset_feats,  # (B,O,Fo)
        offset_mask,   # (B,O)
    ) -> torch.Tensor:
        """
        Returns:
          offset_logits: (B, O)
        """
        # --- inside NeuralSolver.forward_phase3 ---

        B, O = offset_feats.shape[:2]
        state = self.encode_state(occ, tiles_left, tiles_left_mask, tiles_placed, tiles_placed_mask)

        # Ensure tile_idx is (B,)
        if tile_idx.dim() == 2 and tile_idx.size(-1) == 1:
            tile_idx = tile_idx.squeeze(-1)
        elif tile_idx.dim() == 0:
            tile_idx = tile_idx.unsqueeze(0).expand(B)

        # Gather selected tile embedding -> (B, d_tile)
        # tiles_left: (B, M, d_tile), tile_idx: (B,)
        t_emb = tiles_left.gather(
            dim=1,
            index=tile_idx.view(B, 1, 1).expand(-1, 1, tiles_left.size(-1))
        ).squeeze(1)  # (B, d_tile)

        # Inject tile context
        ctx = state + self.tile_ctx(t_emb)   # (B, d_model)
        q = self.state_q3(ctx)               # (B, d_model)

        # Offsets
        keys = self.offset_in(offset_feats)  # (B, O, d_model)
        logits = torch.einsum('bd,bod->bo', q, keys)
        logits = logits.masked_fill(~offset_mask.bool(), torch.finfo(logits.dtype).min)
        return logits

