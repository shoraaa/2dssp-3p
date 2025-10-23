"""
Data Utilities for 2D Tile Placement

This module contains utilities for:
- Dataset creation and management
- Tile embedding computation
- Synthetic tile generation
"""

from typing import List, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from env import TilePlacementEnv, make_synthetic_tiles


def tiles_to_embs_train(tiles_np: np.ndarray, alphabet: int, tile_cnn: nn.Module, device) -> torch.Tensor:
    """
    Convert tiles to embeddings during training (with gradients).
    
    Args:
        tiles_np: (M, n, n) int np.ndarray in [0, alphabet)
        alphabet: Number of symbols
        tile_cnn: CNN module to encode tiles
        device: Device to compute on
        
    Returns:
        (M, d_tile) tensor with gradients enabled
    """
    x = torch.as_tensor(tiles_np, device=device, dtype=torch.long)           # (M,n,n)
    x = F.one_hot(x, num_classes=alphabet).float().permute(0, 3, 1, 2)      # (M,C,n,n)
    x = x.unsqueeze(0)                                                       # (1,M,C,n,n)
    embs = tile_cnn(x).squeeze(0)                                            # (M,d_tile)
    return embs


@torch.no_grad()
def tiles_to_embs_eval(tiles_np: np.ndarray, alphabet: int, tile_cnn: nn.Module, device) -> torch.Tensor:
    """
    Convert tiles to embeddings during evaluation (no gradients).
    
    Args:
        tiles_np: (M, n, n) int np.ndarray in [0, alphabet)
        alphabet: Number of symbols
        tile_cnn: CNN module to encode tiles
        device: Device to compute on
        
    Returns:
        (M, d_tile) tensor without gradients
    """
    x = torch.as_tensor(tiles_np, device=device, dtype=torch.long)           # (M,n,n)
    x = F.one_hot(x, num_classes=alphabet).float().permute(0, 3, 1, 2)      # (M,C,n,n)
    x = x.unsqueeze(0)                                                       # (1,M,C,n,n)
    return tile_cnn(x).squeeze(0)                                            # (M,d_tile)


def make_dataset(size: int, T: int, n: int, alphabet: int, seed: int) -> List[TilePlacementEnv]:
    """
    Create a dataset of tile placement environments.
    
    Args:
        size: Number of environments to create
        T: Number of tiles per environment
        n: Tile size (n x n)
        alphabet: Number of symbols
        seed: Random seed for reproducibility
        
    Returns:
        List of TilePlacementEnv instances
    """
    envs = []
    for i in range(size):
        tiles = make_synthetic_tiles(T=T, n=n, alphabet=alphabet, seed=seed + i)
        # No precomputation - overlap values will be computed lazily and cached
        envs.append(TilePlacementEnv(tiles, alphabet=alphabet))
    return envs
