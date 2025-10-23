"""
Utility Functions for 2D Tile Placement

This module contains common utility functions used across the project:
- Tensor operations and masking
- Timing utilities
- Return computation for RL
"""

from typing import List
import torch
import torch.nn.functional as F


def masked_log_softmax(logits: torch.Tensor, mask: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """
    Apply log softmax with masking for invalid actions.
    
    Args:
        logits: Raw model outputs (B, A)  
        mask: Boolean mask where True = valid action (B, A)
        dim: Dimension to apply softmax over
        
    Returns:
        Log probabilities with invalid actions set to very negative values
    """
    very_neg = torch.finfo(logits.dtype).min
    return F.log_softmax(logits.masked_fill(~mask.bool(), very_neg), dim=dim)


def masked_softmax(logits: torch.Tensor, mask: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """
    Apply softmax with masking for invalid actions.
    
    Args:
        logits: Raw model outputs (B, A)
        mask: Boolean mask where True = valid action (B, A)  
        dim: Dimension to apply softmax over
        
    Returns:
        Probabilities with invalid actions set to zero
    """
    very_neg = torch.finfo(logits.dtype).min
    logits = logits.masked_fill(~mask.bool(), very_neg)
    return F.softmax(logits, dim=dim)


def compute_returns(rewards: List[float], gamma: float) -> torch.Tensor:
    """
    Compute discounted returns from a list of rewards.
    
    Args:
        rewards: List of scalar rewards
        gamma: Discount factor
        
    Returns:
        Tensor of discounted returns
    """
    G = 0.0
    out = []
    for r in reversed(rewards):
        G = r + gamma * G
        out.append(G)
    out.reverse()
    return torch.tensor(out, dtype=torch.float32)

def masked_entropy_from_logits(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Stable entropy for a masked categorical.
    logits: (B, K), mask: (B, K) bool True=valid
    returns: () scalar tensor
    """
    # replace -inf for invalids
    masked_logits = logits.masked_fill(~mask, torch.finfo(logits.dtype).min)
    logp = F.log_softmax(masked_logits, dim=-1)
    p = logp.exp()
    ent = -(p * logp).sum(dim=-1)  # (B,)
    return ent.mean()              # scalar

def compute_gae(rewards: torch.Tensor, values: torch.Tensor, gamma: float, lam: float = 0.95):
    """
    rewards: (T,)  on device
    values:  (T,)  V(s_t) at the *start* of each step (you already store v1)
    Returns (adv, ret) each (T,)
    """
    T = rewards.size(0)
    # bootstrap value at terminal = 0
    next_values = torch.cat([values[1:], values.new_zeros(1)], dim=0)
    deltas = rewards + gamma * next_values - values

    adv = torch.zeros_like(rewards)
    last = torch.zeros((), device=rewards.device)
    for t in range(T - 1, -1, -1):
        last = deltas[t] + gamma * lam * last
        adv[t] = last

    ret = adv + values
    return adv, ret
