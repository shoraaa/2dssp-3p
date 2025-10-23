"""
2D Tile Placement Environment

This module provides the core environment and utilities for the 2D tile placement problem,
where tiles must be placed on a canvas such that overlapping regions match exactly.

Key Components:
- TilePlacementEnv: Main environment class for single-instance tile placement
- Synthetic tile generation utilities
- Tile embedding precomputation
- Step batch construction for neural network training
- Occupancy grid and bounding box management utilities
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Tuple, List, Optional, Any
import random
import numpy as np
import torch
import torch.nn.functional as F

# ===== Core Utility Functions =====

Coordinate = Tuple[int, int]
Placement  = Dict[int, Coordinate]

def feasible_on_occupancy(tile: np.ndarray, x: int, y: int, occ: Dict[Tuple[int,int],int]) -> bool:
    """
    Check if a tile can be placed at position (x, y) without conflicts.
    """
    n = tile.shape[0]
    for i in range(n):
        xi = x + i
        row = tile[i]
        for j in range(n):
            coord = (xi, y+j)
            val = int(row[j])
            ov = occ.get(coord)
            if ov is not None and ov != val:
                return False
    return True

def write_to_occupancy(tile: np.ndarray, x: int, y: int, occ: Dict[Tuple[int,int],int]) -> None:
    """
    Write a tile to the occupancy grid at position (x, y).
    """
    n = tile.shape[0]
    for i in range(n):
        xi = x + i
        row = tile[i]
        for j in range(n):
            occ[(xi, y+j)] = int(row[j])

def update_bbox_for_tile(x: int, y: int, n: int, bbox: List[int]) -> None:
    """
    Update bounding box to include a new n×n tile at position (x, y).
    """
    xmin, xmax, ymin, ymax = bbox
    if x < xmin: xmin = x
    if y < ymin: ymin = y
    tx = x+n-1; ty = y+n-1
    if tx > xmax: xmax = tx
    if ty > ymax: ymax = ty
    bbox[0], bbox[1], bbox[2], bbox[3] = xmin, xmax, ymin, ymax

def bbox_increase_if_place(x: int, y: int, n: int, bbox: List[int]) -> int:
    """
    Calculate how much the maximum dimension would increase if placing a tile.
    """
    xmin, xmax, ymin, ymax = bbox
    nxmin = min(xmin, x); nymin = min(ymin, y)
    nxmax = max(xmax, x+n-1); nymax = max(ymax, y+n-1)
    old_m = max(xmax-xmin+1, ymax-ymin+1)
    new_m = max(nxmax-nxmin+1, nymax-nymin+1)
    return max(0, new_m-old_m)

def layout_bbox(placements: Dict[int,Tuple[int,int]], n: int):
    """
    Calculate the bounding box and maximum dimension of a layout.
    """
    xmin = ymin = 10**9
    xmax = ymax = -10**9
    for (x, y) in placements.values():
        if x < xmin: xmin = x
        if y < ymin: ymin = y
        tx = x+n-1; ty = y+n-1
        if tx > xmax: xmax = tx
        if ty > ymax: ymax = ty
    m = max(xmax-xmin+1, ymax-ymin+1)
    return m, [xmin, xmax, ymin, ymax]

def _adjacent_offsets(n: int) -> List[Tuple[int,int]]:
    """
    Generate adjacency offset positions for a tile of size n×n. (4n+4 total)
    """
    offs = []
    for dy in range(-n, 1):        # left/right (n+1)
        offs.append((-n, dy))
        offs.append((+n, dy))
    for dx in range(-n, 1):        # up/down (n+1)
        offs.append((dx, -n))
        offs.append((dx, +n))
    return offs  # 4n+4

# ===== On-Demand Overlap Computation =====

def compute_tile_pair_overlaps(tile_a: np.ndarray, tile_b: np.ndarray, n: int) -> List[Tuple[int,int,int]]:
    """
    Compute all possible overlaps between two tiles on-demand.
    
    Args:
        tile_a: First tile (placed tile)
        tile_b: Second tile (tile to place)
        n: Tile size
    
    Returns:
        List of (dx, dy, overlap_size) tuples
    """
    entries: List[Tuple[int,int,int]] = []
    
    for dx in range(-(n-1), n):
        ai0 = 0 if dx <= 0 else dx
        ai1 = n if dx >= 0 else n + dx
        if ai0 >= ai1: 
            continue
            
        for dy in range(-(n-1), n):
            aj0 = 0 if dy <= 0 else dy
            aj1 = n if dy >= 0 else n + dy
            if aj0 >= aj1: 
                continue
                
            bi0 = ai0 - dx
            bj0 = aj0 - dy
            bi1 = ai1 - dx
            bj1 = aj1 - dy
            
            Aov = tile_a[ai0:ai1, aj0:aj1]
            Bov = tile_b[bi0:bi1, bj0:bj1]
            
            if np.any(Aov != Bov):
                continue
                
            ov = Aov.size
            if ov > 0:
                entries.append((dx, dy, int(ov)))
    
    return entries


def compute_tile_pair_overlap_count(tile_a: np.ndarray, tile_b: np.ndarray, n: int) -> float:
    """
    Compute the count of valid overlap placements between two tiles (lazy computation).
    
    Args:
        tile_a: First tile (pivot tile)
        tile_b: Second tile (tile to place)
        n: Tile size
    
    Returns:
        Count of valid overlap placements when placing tile_b relative to tile_a
    """
    if np.array_equal(tile_a, tile_b):
        return 0.0
    
    # Compute all overlaps between the two tiles
    overlaps = compute_tile_pair_overlaps(tile_a, tile_b, n)
    
    # Return the count of valid overlap placements
    return float(len(overlaps))

# ===== Synthetic Tile Generation =====

def make_synthetic_tiles(T: int, n: int, alphabet: int, seed: Optional[int] = 0) -> List[np.ndarray]:
    """
    Generate synthetic tiles for testing and training.
    """
    rng = np.random.RandomState(seed)
    all_tiles = rng.randint(0, alphabet, size=(T, n, n), dtype=np.int32)
    tiles = [all_tiles[i] for i in range(T)]
    return tiles

# ===== Rasterization =====

def rasterize_occ_crop(
    occ: Dict[Tuple[int,int], int],
    bbox: List[int],
    alphabet: int,
    pad: int = 1,
    max_hw: Optional[int] = None,
):
    """
    Convert occupancy grid to a tensor representation within a cropped region.
    """
    xmin, xmax, ymin, ymax = bbox
    xmin_c = xmin - pad
    ymin_c = ymin - pad
    xmax_c = xmax + pad
    ymax_c = ymax + pad

    H = ymax_c - ymin_c + 1  # along y
    W = xmax_c - xmin_c + 1  # along x

    if max_hw is not None:
        H = min(H, max_hw)
        W = min(W, max_hw)

    C = alphabet + 1  # extra channel for empty
    arr = np.zeros((C, H, W), dtype=np.float32)
    arr[-1, :, :] = 1.0  # empty channel = 1.0 by default

    for (X, Y), val in occ.items():
        if X < xmin_c or X > xmax_c or Y < ymin_c or Y > ymax_c:
            continue
        i = X - xmin_c  # x offset
        j = Y - ymin_c  # y offset
        if 0 <= j < H and 0 <= i < W:
            arr[-1, j, i] = 0.0
            arr[val, j, i] = 1.0

    return torch.from_numpy(arr)

# ===== Main Environment Class =====

@dataclass
class Phase1Batch:
    """Batch for Phase 1: Tile selection"""
    occ: torch.Tensor  # (B, C_occ, H, W)
    tiles_left: torch.Tensor  # (B, M, d_tile)
    tiles_left_mask: torch.Tensor  # (B, M)
    tiles_placed: torch.Tensor  # (B, P, d_tile)
    tiles_placed_mask: torch.Tensor  # (B, P)
    overlap_feats: torch.Tensor  # (B, M, 1) - total count of overlap placements with all placed tiles
    
    def to(self, device: torch.device | str) -> "Phase1Batch":
        dev = torch.device(device)
        return Phase1Batch(
            occ=self.occ.to(dev),
            tiles_left=self.tiles_left.to(dev),
            tiles_left_mask=self.tiles_left_mask.to(dev),
            tiles_placed=self.tiles_placed.to(dev),
            tiles_placed_mask=self.tiles_placed_mask.to(dev),
            overlap_feats=self.overlap_feats.to(dev),
        )


@dataclass
class Phase2Batch:
    """Batch for Phase 2: Pivot selection"""
    occ: torch.Tensor  # (B, C_occ, H, W)
    tiles_left: torch.Tensor  # (B, M, d_tile)
    tiles_left_mask: torch.Tensor  # (B, M)
    tiles_placed: torch.Tensor  # (B, P, d_tile)
    tiles_placed_mask: torch.Tensor  # (B, P)
    pivot_feats: torch.Tensor  # (B, P, F_pivot)
    pivot_mask: torch.Tensor  # (B, P)
    pivot_tile_ids: List[int]  # List of placed tile IDs for indexing
    pivot_overlap_feats: torch.Tensor  # (B, P, 1) - count of overlap placements with selected tile
    
    def to(self, device: torch.device | str) -> "Phase2Batch":
        dev = torch.device(device)
        return Phase2Batch(
            occ=self.occ.to(dev),
            tiles_left=self.tiles_left.to(dev),
            tiles_left_mask=self.tiles_left_mask.to(dev),
            tiles_placed=self.tiles_placed.to(dev),
            tiles_placed_mask=self.tiles_placed_mask.to(dev),
            pivot_feats=self.pivot_feats.to(dev),
            pivot_mask=self.pivot_mask.to(dev),
            pivot_tile_ids=self.pivot_tile_ids,
            pivot_overlap_feats=self.pivot_overlap_feats.to(dev),
        )


@dataclass
class Phase3Batch:
    """Batch for Phase 3: Offset selection"""
    occ: torch.Tensor  # (B, C_occ, H, W)
    tiles_left: torch.Tensor  # (B, M, d_tile)
    tiles_left_mask: torch.Tensor  # (B, M)
    tiles_placed: torch.Tensor  # (B, P, d_tile)
    tiles_placed_mask: torch.Tensor  # (B, P)
    offset_feats: torch.Tensor  # (B, O, F_offset)
    offset_mask: torch.Tensor  # (B, O)
    offsets: List[Tuple[int, int, int]]  # List of (dx, dy, overlap_size) for each offset
    
    def to(self, device: torch.device | str) -> "Phase3Batch":
        dev = torch.device(device)
        return Phase3Batch(
            occ=self.occ.to(dev),
            tiles_left=self.tiles_left.to(dev),
            tiles_left_mask=self.tiles_left_mask.to(dev),
            tiles_placed=self.tiles_placed.to(dev),
            tiles_placed_mask=self.tiles_placed_mask.to(dev),
            offset_feats=self.offset_feats.to(dev),
            offset_mask=self.offset_mask.to(dev),
            offsets=self.offsets,
        )

class TilePlacementEnv:
    """
    Environment for single-instance tile placement problem.
    """

    def __init__(self, tiles: List[np.ndarray], alphabet: int, possible_ov: Optional[np.ndarray] = None):
        assert len(tiles) >= 1
        self.tiles = tiles
        self.n = tiles[0].shape[0]
        self.T = len(tiles)
        self.alphabet = alphabet
        
        # Lazy overlap cache: computed on-demand and cached
        # _overlap_cache[(pivot_id, tile_id)] = max_overlap_value
        self._overlap_cache: Dict[Tuple[int, int], float] = {}

        self.adj_offs = _adjacent_offsets(self.n)
        self.reset()
    
    def get_overlap_value(self, pivot_id: int, tile_id: int) -> float:
        """
        Get the count of valid overlap placements between pivot and tile (lazy with caching).
        
        Args:
            pivot_id: ID of the pivot tile
            tile_id: ID of the tile to place
            
        Returns:
            Count of valid overlap placements when placing tile_id relative to pivot_id
        """
        if pivot_id == tile_id:
            return 0.0
        
        # Check cache first
        key = (pivot_id, tile_id)
        if key in self._overlap_cache:
            return self._overlap_cache[key]
        
        # Compute and cache
        overlap_val = compute_tile_pair_overlap_count(
            self.tiles[pivot_id], 
            self.tiles[tile_id], 
            self.n
        )
        self._overlap_cache[key] = overlap_val
        return overlap_val

    def reset(self, start_tile: int = 0):
        n = self.n
        self.placements: Dict[int, Tuple[int, int]] = {start_tile: (0, 0)}
        self.placed_ids: List[int] = [start_tile]
        self.remaining: List[int] = [i for i in range(self.T) if i != start_tile]
        self.occ: Dict[Tuple[int, int], int] = {}
        write_to_occupancy(self.tiles[start_tile], 0, 0, self.occ)
        self.bbox: List[int] = [0, n-1, 0, n-1]
        self.done = False
        return self.state()

    def spawn_clone(self) -> "TilePlacementEnv":
        clone = TilePlacementEnv.__new__(TilePlacementEnv)
        clone.tiles = self.tiles
        clone.n = self.n
        clone.T = self.T
        clone.alphabet = self.alphabet
        clone._overlap_cache = self._overlap_cache  # Share the same cache
        clone.adj_offs = self.adj_offs
        clone.reset()
        return clone

    def state(self):
        return {
            "placements": dict(self.placements),
            "placed_ids": list(self.placed_ids),
            "remaining": list(self.remaining),
            "bbox": list(self.bbox),
        }
    
    def get_state_dict(self):
        """Get a complete state dictionary including occupancy grid."""
        return {
            "placements": dict(self.placements),
            "placed_ids": list(self.placed_ids),
            "remaining": list(self.remaining),
            "occ": dict(self.occ),
            "bbox": list(self.bbox),
            "done": self.done,
        }
    
    def load_state_dict(self, state_dict):
        """Load state from a state dictionary."""
        self.placements = dict(state_dict["placements"])
        self.placed_ids = list(state_dict["placed_ids"])
        self.remaining = list(state_dict["remaining"])
        self.occ = dict(state_dict["occ"])
        self.bbox = list(state_dict["bbox"])
        self.done = state_dict["done"]

    # ===== 3-Phase Action Methods =====
    def _pivot_has_any_feasible_offset(self, tile_id: int, pivot_id: int) -> bool:
        """
        Internal: True iff there exists at least one feasible (dx, dy) for tile_id wrt pivot_id.
        """
        tile = self.tiles[tile_id]
        n = self.n
        px, py = self.placements[pivot_id]

        # 1) Try overlap-based first (sorted largest-first by compute_tile_pair_overlaps)
        overlaps = compute_tile_pair_overlaps(self.tiles[pivot_id], tile, n)
        for (dx, dy, _) in overlaps:
            x, y = px + dx, py + dy
            if feasible_on_occupancy(tile, x, y, self.occ):
                return True

        # 2) Fall back to adjacency (still need occupancy check)
        for (dx, dy) in self.adj_offs:
            x, y = px + dx, py + dy
            if feasible_on_occupancy(tile, x, y, self.occ):
                return True

        return False


    def list_feasible_pivots(self, tile_id: int) -> List[int]:
        """
        Full generation: return ALL pivot_ids that admit at least one feasible offset.
        No early-exit across pivots.
        """
        pivots: List[int] = []
        for pivot_id in self.placed_ids:
            if self._pivot_has_any_feasible_offset(tile_id, pivot_id):
                pivots.append(pivot_id)
        return pivots


    def exists_feasible_pivot(self, tile_id: int) -> bool:
        """
        Fast check: return True as soon as we find any pivot with a feasible offset.
        """
        for pivot_id in self.placed_ids:
            if self._pivot_has_any_feasible_offset(tile_id, pivot_id):
                return True
        return False

    def generate_pivot_candidates(self, tile_id: int) -> List[Tuple[int, bool]]:
        """
        Backward-compat: full list of pivots that have ANY feasible offset.
        Returns [(pivot_id, True), ...] for all feasible pivots.
        """
        feasible_ids = self.list_feasible_pivots(tile_id)
        return [(pid, True) for pid in feasible_ids]


    def generate_offset_candidates(
        self, tile_id: int, pivot_id: int
    ) -> List[Tuple[int, int, int, bool]]:
        """
        Generate feasible offsets for placing tile_id relative to pivot_id.
        
        Args:
            tile_id: The unplaced tile to place
            pivot_id: The placed pivot tile
            
        Returns:
            List of (dx, dy, overlap_size, is_adjacent) tuples
        """
        offsets = []
        tile = self.tiles[tile_id]
        tile_pivot = self.tiles[pivot_id]
        px, py = self.placements[pivot_id]
        n = self.n
        
        # Overlap-based offsets
        # Compute overlaps on-demand
        overlaps = compute_tile_pair_overlaps(tile_pivot, tile, n)
        for (dx, dy, ov) in overlaps:
            x, y = px + dx, py + dy
            if feasible_on_occupancy(tile, x, y, self.occ):
                offsets.append((dx, dy, ov, False))
        
        # Adjacency-based offsets (ALWAYS allowed - they expand the bbox)
        for (dx, dy) in self.adj_offs:
            x, y = px + dx, py + dy
            if feasible_on_occupancy(tile, x, y, self.occ):
                offsets.append((dx, dy, 0, True))
        
        return offsets

    def step_3phase(self, tile_id: int, pivot_id: int, dx: int, dy: int):
        """
        Apply a 3-phase action: tile + pivot + offset.
        
        Args:
            tile_id: ID of the tile to place
            pivot_id: ID of the pivot tile
            dx, dy: Offset relative to pivot
        """
        assert tile_id in self.remaining, f"Tile {tile_id} is not in remaining tiles"
        assert pivot_id in self.placed_ids, f"Pivot {pivot_id} is not in placed tiles"
        
        px, py = self.placements[pivot_id]
        x, y = px + dx, py + dy
        
        write_to_occupancy(self.tiles[tile_id], x, y, self.occ)
        update_bbox_for_tile(x, y, self.n, self.bbox)
        
        self.placements[tile_id] = (x, y)
        self.placed_ids.append(tile_id)
        self.remaining.remove(tile_id)
        
        if len(self.placed_ids) == self.T:
            self.done = True
        
        return self.state()

# ===== Tile Embedding Utilities =====

def precompute_tile_embeddings(
    tiles: List[np.ndarray],
    alphabet: int,
    tile_cnn: torch.nn.Module,
    device: torch.device,
    keep_on_device: bool = False,
) -> torch.Tensor:
    """
    Convert tiles to one-hot representation and compute embeddings using a CNN.
    """
    T = len(tiles)
    if T == 0:
        return torch.empty(0, 0, device='cpu')

    n = tiles[0].shape[0]
    X = np.stack(tiles, axis=0)  # (T, n, n)
    oh = np.zeros((T, alphabet, n, n), dtype=np.float32)
    for t in range(T):
        oh[t, X[t], np.arange(n)[:,None], np.arange(n)[None,:]] = 1.0

    x = torch.from_numpy(oh)  # (T, C_sym, n, n)
    with torch.no_grad():
        x = x.to(device)
        emb = tile_cnn(x)      # (T, d_tile)
    return emb if keep_on_device else emb.cpu()


# ===== 3-Phase Batch Building =====

@dataclass
class BatchCache:
    """Cache shared components across all 3 phases within a step."""
    occ: torch.Tensor  # (1, C_occ, H, W)
    tiles_left: torch.Tensor  # (1, M, d_tile)
    tiles_left_mask: torch.Tensor  # (1, M)
    tiles_placed: torch.Tensor  # (1, P, d_tile)
    tiles_placed_mask: torch.Tensor  # (1, P)
    placed_ids: List[int]  # IDs of placed tiles
    
    def to(self, device: torch.device | str) -> "BatchCache":
        dev = torch.device(device)
        return BatchCache(
            occ=self.occ.to(dev),
            tiles_left=self.tiles_left.to(dev),
            tiles_left_mask=self.tiles_left_mask.to(dev),
            tiles_placed=self.tiles_placed.to(dev),
            tiles_placed_mask=self.tiles_placed_mask.to(dev),
            placed_ids=self.placed_ids,
        )


def build_batch_cache(
    env: TilePlacementEnv,
    tile_embs: torch.Tensor,
    raster_pad: int = 1,
    max_crop_hw: Optional[int] = None,
    device: Optional[torch.device | str] = None,
) -> BatchCache:
    """
    Build cached components shared across all 3 phases.
    
    This should be called once per step, then reused for all 3 phases.
    """
    assert not env.done, "Episode already finished."
    
    # Rasterize occupancy (expensive operation - do once)
    occ = rasterize_occ_crop(env.occ, env.bbox, alphabet=env.alphabet, pad=raster_pad, max_hw=max_crop_hw)
    occ = occ.unsqueeze(0)  # (1, C_occ, H, W)
    
    # Unplaced tiles
    remaining = env.remaining
    M = len(remaining)
    tiles_left = tile_embs[remaining].unsqueeze(0)  # (1, M, d_tile)
    tiles_left_mask = torch.ones(1, M, dtype=torch.bool)
    
    # Placed tiles
    placed = env.placed_ids
    P = len(placed)
    if P > 0:
        tiles_placed = tile_embs[placed].unsqueeze(0)  # (1, P, d_tile)
        tiles_placed_mask = torch.ones(1, P, dtype=torch.bool)
    else:
        d_tile = tile_embs.size(-1)
        tiles_placed = torch.zeros(1, 1, d_tile)
        tiles_placed_mask = torch.zeros(1, 1, dtype=torch.bool)
    
    cache = BatchCache(
        occ=occ,
        tiles_left=tiles_left,
        tiles_left_mask=tiles_left_mask,
        tiles_placed=tiles_placed,
        tiles_placed_mask=tiles_placed_mask,
        placed_ids=placed,
    )
    
    return cache if device is None else cache.to(device)


def build_phase1_batch_from_cache(env: TilePlacementEnv, cache: BatchCache) -> Phase1Batch:
    """Build Phase 1 batch from cached components."""
    # Compute overlap features for each unplaced tile with all placed tiles
    # overlap_feats[i] = total count of overlap placements between remaining[i] and all placed tiles
    device = cache.occ.device
    remaining = env.remaining
    placed = cache.placed_ids
    
    M = len(remaining)
    if len(placed) > 0:
        # Use lazy getter with caching
        overlap_vals = []
        for tile_id in remaining:
            # Get total overlap count across all placed tiles
            total_ov = sum(env.get_overlap_value(pivot_id, tile_id) for pivot_id in placed)
            overlap_vals.append(total_ov)
        overlap_feats = torch.tensor(overlap_vals, dtype=torch.float32, device=device).view(1, M, 1)
    else:
        overlap_feats = torch.zeros(1, M, 1, dtype=torch.float32, device=device)
    
    return Phase1Batch(
        occ=cache.occ,
        tiles_left=cache.tiles_left,
        tiles_left_mask=cache.tiles_left_mask,
        tiles_placed=cache.tiles_placed,
        tiles_placed_mask=cache.tiles_placed_mask,
        overlap_feats=overlap_feats,
    )


def build_phase2_batch_from_cache(
    env: TilePlacementEnv,
    cache: BatchCache,
    tile_id: int,
) -> Phase2Batch:
    """
    Build Phase 2 batch from cached components.
    
    Only checks if pivots have ANY feasible offset (lazy evaluation).
    """
    assert tile_id in env.remaining, f"Tile {tile_id} is not in remaining tiles"
    
    # Fast feasibility check: vectorized check for all placed tiles
    pivot_mask_list = [
        env._pivot_has_any_feasible_offset(tile_id, pivot_id)
        for pivot_id in cache.placed_ids
    ]
    
    # Compute overlap features for each pivot with the selected tile
    # pivot_overlap_feats[i] = count of overlap placements between pivot i and tile_id
    device = cache.occ.device
    pivot_overlap_vals = [
        env.get_overlap_value(pivot_id, tile_id)
        for pivot_id in cache.placed_ids
    ]
    pivot_overlap_feats = torch.tensor(pivot_overlap_vals, dtype=torch.float32, device=device).view(1, -1, 1)
    
    # Create tensors on same device as cache
    pivot_mask = torch.tensor(pivot_mask_list, dtype=torch.bool, device=device).unsqueeze(0)  # (1, P)
    
    # Use pivot tile embeddings as features (instead of normalized positions)
    pivot_feats = cache.tiles_placed  # (1, P, d_tile)
    
    return Phase2Batch(
        occ=cache.occ,
        tiles_left=cache.tiles_left,
        tiles_left_mask=cache.tiles_left_mask,
        tiles_placed=cache.tiles_placed,
        tiles_placed_mask=cache.tiles_placed_mask,
        pivot_feats=pivot_feats,
        pivot_mask=pivot_mask,
        pivot_tile_ids=cache.placed_ids,
        pivot_overlap_feats=pivot_overlap_feats,
    )


def build_phase3_batch_from_cache(
    env: TilePlacementEnv,
    cache: BatchCache,
    tile_id: int,
    pivot_id: int,
) -> Phase3Batch:
    """
    Build Phase 3 batch from cached components.
    
    Now generates the full offset list (only done when needed).
    """
    assert tile_id in env.remaining, f"Tile {tile_id} is not in remaining tiles"
    assert pivot_id in env.placed_ids, f"Pivot {pivot_id} is not in placed tiles"
    
    # Generate offset candidates (full list computed here)
    offset_cands = env.generate_offset_candidates(tile_id, pivot_id)
    
    # Build offset features
    px, py = env.placements[pivot_id]
    xmin, xmax, ymin, ymax = env.bbox
    old_m = max(xmax - xmin + 1, ymax - ymin + 1)
    n = env.n
    
    offset_feats_list = []
    offset_mask_list = []
    offsets_list = []
    
    for (dx, dy, overlap_size, is_adjacent) in offset_cands:
        x = px + dx
        y = py + dy
        
        # Compute features: only overlap_size and bbox_increase
        inc = bbox_increase_if_place(x, y, n, env.bbox)
        
        offset_feats_list.append([
            float(overlap_size),
            float(inc),
        ])
        offset_mask_list.append(True)
        offsets_list.append((dx, dy, overlap_size))
    
    if len(offset_cands) == 0:
        # No feasible offsets (shouldn't happen if pivot was selected correctly)
        offset_feats_list.append([0.0, 0.0])
        offset_mask_list.append(False)
        offsets_list.append((0, 0, 0))
    
    # Create tensors on same device as cache
    device = cache.occ.device
    offset_feats = torch.tensor(offset_feats_list, dtype=torch.float32, device=device).unsqueeze(0)  # (1, O, 2)
    offset_mask = torch.tensor(offset_mask_list, dtype=torch.bool, device=device).unsqueeze(0)  # (1, O)
    
    return Phase3Batch(
        occ=cache.occ,
        tiles_left=cache.tiles_left,
        tiles_left_mask=cache.tiles_left_mask,
        tiles_placed=cache.tiles_placed,
        tiles_placed_mask=cache.tiles_placed_mask,
        offset_feats=offset_feats,
        offset_mask=offset_mask,
        offsets=offsets_list,
    )


# ===== Legacy Individual Batch Builders (for backward compatibility) =====

def build_phase1_batch(
    env: TilePlacementEnv,
    tile_embs: torch.Tensor,
    raster_pad: int = 1,
    max_crop_hw: Optional[int] = None,
    device: Optional[torch.device | str] = None,
) -> Phase1Batch:
    """
    Build Phase 1 batch: tile selection.
    
    Args:
        env: The tile placement environment
        tile_embs: Precomputed tile embeddings (T, d_tile)
        raster_pad: Padding for rasterization
        max_crop_hw: Maximum crop size
        device: Device to place tensors on
    
    Returns:
        Phase1Batch for tile selection
    """
    assert not env.done, "Episode already finished."
    
    occ = rasterize_occ_crop(env.occ, env.bbox, alphabet=env.alphabet, pad=raster_pad, max_hw=max_crop_hw)
    occ = occ.unsqueeze(0)  # (1, C_occ, H, W)
    
    # Unplaced tiles
    remaining = env.remaining
    M = len(remaining)
    tiles_left = tile_embs[remaining].unsqueeze(0)  # (1, M, d_tile)
    tiles_left_mask = torch.ones(1, M, dtype=torch.bool)
    
    # Placed tiles
    placed = env.placed_ids
    P = len(placed)
    if P > 0:
        tiles_placed = tile_embs[placed].unsqueeze(0)  # (1, P, d_tile)
        tiles_placed_mask = torch.ones(1, P, dtype=torch.bool)
    else:
        d_tile = tile_embs.size(-1)
        tiles_placed = torch.zeros(1, 1, d_tile)
        tiles_placed_mask = torch.zeros(1, 1, dtype=torch.bool)
    
    # Compute overlap features for phase 1
    if len(placed) > 0:
        overlap_vals = []
        for tile_id in remaining:
            total_ov = sum(env.get_overlap_value(pivot_id, tile_id) for pivot_id in placed)
            overlap_vals.append(total_ov)
        overlap_feats = torch.tensor(overlap_vals, dtype=torch.float32).view(1, M, 1)
    else:
        overlap_feats = torch.zeros(1, M, 1, dtype=torch.float32)
    
    batch = Phase1Batch(
        occ=occ,
        tiles_left=tiles_left,
        tiles_left_mask=tiles_left_mask,
        tiles_placed=tiles_placed,
        tiles_placed_mask=tiles_placed_mask,
        overlap_feats=overlap_feats,
    )
    
    return batch if device is None else batch.to(device)


def build_phase2_batch(
    env: TilePlacementEnv,
    tile_embs: torch.Tensor,
    tile_id: int,
    raster_pad: int = 1,
    max_crop_hw: Optional[int] = None,
    device: Optional[torch.device | str] = None,
) -> Phase2Batch:
    """
    Build Phase 2 batch: pivot selection for a given tile.
    
    Args:
        env: The tile placement environment
        tile_embs: Precomputed tile embeddings (T, d_tile)
        tile_id: The selected tile ID
        raster_pad: Padding for rasterization
        max_crop_hw: Maximum crop size
        device: Device to place tensors on
    
    Returns:
        Phase2Batch for pivot selection
    """
    assert not env.done, "Episode already finished."
    assert tile_id in env.remaining, f"Tile {tile_id} is not in remaining tiles"
    
    occ = rasterize_occ_crop(env.occ, env.bbox, alphabet=env.alphabet, pad=raster_pad, max_hw=max_crop_hw)
    occ = occ.unsqueeze(0)  # (1, C_occ, H, W)
    
    # Unplaced tiles
    remaining = env.remaining
    M = len(remaining)
    tiles_left = tile_embs[remaining].unsqueeze(0)  # (1, M, d_tile)
    tiles_left_mask = torch.ones(1, M, dtype=torch.bool)
    
    # Placed tiles
    placed = env.placed_ids
    P = len(placed)
    tiles_placed = tile_embs[placed].unsqueeze(0)  # (1, P, d_tile)
    tiles_placed_mask = torch.ones(1, P, dtype=torch.bool)
    
    # Fast feasibility check: vectorized check for all placed tiles
    pivot_tile_ids = placed
    pivot_mask_list = [
        env._pivot_has_any_feasible_offset(tile_id, pivot_id)
        for pivot_id in placed
    ]
    pivot_mask = torch.tensor(pivot_mask_list, dtype=torch.bool).unsqueeze(0)  # (1, P)
    
    # Use pivot tile embeddings as features (instead of normalized positions)
    # pivot_feats = tiles_placed, so we reuse the same embeddings
    # This means the model directly uses each pivot's tile embedding
    pivot_feats = tiles_placed  # (1, P, d_tile)
    
    # Compute overlap features for phase 2
    pivot_overlap_vals = [
        env.get_overlap_value(pivot_id, tile_id)
        for pivot_id in placed
    ]
    pivot_overlap_feats = torch.tensor(pivot_overlap_vals, dtype=torch.float32).view(1, P, 1)
    
    batch = Phase2Batch(
        occ=occ,
        tiles_left=tiles_left,
        tiles_left_mask=tiles_left_mask,
        tiles_placed=tiles_placed,
        tiles_placed_mask=tiles_placed_mask,
        pivot_feats=pivot_feats,
        pivot_mask=pivot_mask,
        pivot_tile_ids=pivot_tile_ids,
        pivot_overlap_feats=pivot_overlap_feats,
    )
    
    return batch if device is None else batch.to(device)


def build_phase3_batch(
    env: TilePlacementEnv,
    tile_embs: torch.Tensor,
    tile_id: int,
    pivot_id: int,
    raster_pad: int = 1,
    max_crop_hw: Optional[int] = None,
    device: Optional[torch.device | str] = None,
) -> Phase3Batch:
    """
    Build Phase 3 batch: offset selection for a given tile and pivot.
    
    Args:
        env: The tile placement environment
        tile_embs: Precomputed tile embeddings (T, d_tile)
        tile_id: The selected tile ID
        pivot_id: The selected pivot ID
        raster_pad: Padding for rasterization
        max_crop_hw: Maximum crop size
        device: Device to place tensors on
    
    Returns:
        Phase3Batch for offset selection
    """
    assert not env.done, "Episode already finished."
    assert tile_id in env.remaining, f"Tile {tile_id} is not in remaining tiles"
    assert pivot_id in env.placed_ids, f"Pivot {pivot_id} is not in placed tiles"
    
    occ = rasterize_occ_crop(env.occ, env.bbox, alphabet=env.alphabet, pad=raster_pad, max_hw=max_crop_hw)
    occ = occ.unsqueeze(0)  # (1, C_occ, H, W)
    
    # Unplaced tiles
    remaining = env.remaining
    M = len(remaining)
    tiles_left = tile_embs[remaining].unsqueeze(0)  # (1, M, d_tile)
    tiles_left_mask = torch.ones(1, M, dtype=torch.bool)
    
    # Placed tiles
    placed = env.placed_ids
    P = len(placed)
    tiles_placed = tile_embs[placed].unsqueeze(0)  # (1, P, d_tile)
    tiles_placed_mask = torch.ones(1, P, dtype=torch.bool)
    
    # Generate offset candidates
    offset_cands = env.generate_offset_candidates(tile_id, pivot_id)
    
    # Build offset features
    px, py = env.placements[pivot_id]
    xmin, xmax, ymin, ymax = env.bbox
    old_m = max(xmax - xmin + 1, ymax - ymin + 1)
    n = env.n
    
    offset_feats_list = []
    offset_mask_list = []
    offsets_list = []
    
    for (dx, dy, overlap_size, is_adjacent) in offset_cands:
        x = px + dx
        y = py + dy
        
        # Compute features: only overlap_size and bbox_increase
        inc = bbox_increase_if_place(x, y, n, env.bbox)
        
        offset_feats_list.append([
            float(overlap_size),
            float(inc),
        ])
        offset_mask_list.append(True)
        offsets_list.append((dx, dy, overlap_size))
    
    if len(offset_cands) == 0:
        # No feasible offsets (shouldn't happen if pivot was selected correctly)
        offset_feats_list.append([0.0, 0.0])
        offset_mask_list.append(False)
        offsets_list.append((0, 0, 0))
    
    offset_feats = torch.tensor(offset_feats_list, dtype=torch.float32).unsqueeze(0)  # (1, O, 2)
    offset_mask = torch.tensor(offset_mask_list, dtype=torch.bool).unsqueeze(0)  # (1, O)
    
    batch = Phase3Batch(
        occ=occ,
        tiles_left=tiles_left,
        tiles_left_mask=tiles_left_mask,
        tiles_placed=tiles_placed,
        tiles_placed_mask=tiles_placed_mask,
        offset_feats=offset_feats,
        offset_mask=offset_mask,
        offsets=offsets_list,
    )
    
    return batch if device is None else batch.to(device)
