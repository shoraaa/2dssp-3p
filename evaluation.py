"""
Evaluation and Rollout Functions

This module contains functions for:
- Model evaluation on validation sets
- Episode rollouts for training (3-phase action selection)
- Batched parallel rollouts for efficient training
- Action selection during inference
"""

import time
from typing import Tuple, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from env import (
    TilePlacementEnv, layout_bbox,
    build_batch_cache, build_phase1_batch_from_cache,
    build_phase2_batch_from_cache, build_phase3_batch_from_cache
)
from net import NeuralSolver
from utils import compute_returns


@torch.no_grad()
def select_tile(
    model: NeuralSolver,
    batch,
    device,
    temperature: float = 1.0,
    argmax: bool = True
) -> int:
    """
    Phase 1: Select which tile to place.
    
    Args:
        model: Neural solver model
        batch: Phase1Batch
        device: Device to run on
        temperature: Temperature for softmax sampling
        argmax: If True, use greedy selection; otherwise sample
        
    Returns:
        Selected tile index (into remaining tiles)
    """
    batch = batch.to(device)
    logits, _ = model.forward_phase1(
        batch.occ, batch.tiles_left, batch.tiles_left_mask,
        batch.tiles_placed, batch.tiles_placed_mask,
        batch.overlap_feats
    )
    
    if argmax:
        # Greedy: just take argmax (no temperature needed)
        return int(logits.argmax(dim=-1).item())
    
    # Sampling: apply temperature
    logits = logits / max(1e-6, temperature)
    probs = F.softmax(logits, dim=-1).squeeze(0).cpu()
    probs[~batch.tiles_left_mask.squeeze(0).cpu()] = 0.0
    probs = probs / (probs.sum() + 1e-9)
    return int(torch.distributions.Categorical(probs).sample().item())


@torch.no_grad()
def select_pivot(
    model: NeuralSolver,
    batch,
    tile_idx: int,
    device,
    temperature: float = 1.0,
    argmax: bool = True
) -> int:
    """
    Phase 2: Select which pivot to use.
    
    Args:
        model: Neural solver model
        batch: Phase2Batch
        tile_idx: Selected tile index (into remaining tiles)
        device: Device to run on
        temperature: Temperature for softmax sampling
        argmax: If True, use greedy selection; otherwise sample
        
    Returns:
        Selected pivot index (into placed tiles)
    """
    batch = batch.to(device)
    tile_idx_tensor = torch.tensor([tile_idx], device=device)
    
    logits = model.forward_phase2(
        batch.occ, batch.tiles_left, batch.tiles_left_mask,
        batch.tiles_placed, batch.tiles_placed_mask,
        tile_idx_tensor, batch.pivot_feats, batch.pivot_mask,
        batch.pivot_overlap_feats
    )
    
    if argmax:
        # Greedy: just take argmax (no temperature needed)
        return int(logits.argmax(dim=-1).item())
    
    # Sampling: apply temperature
    logits = logits / max(1e-6, temperature)
    probs = F.softmax(logits, dim=-1).squeeze(0).cpu()
    probs[~batch.pivot_mask.squeeze(0).cpu()] = 0.0
    probs = probs / (probs.sum() + 1e-9)
    return int(torch.distributions.Categorical(probs).sample().item())


@torch.no_grad()
def select_offset(
    model: NeuralSolver,
    batch,
    tile_idx: int,
    pivot_idx: int,
    device,
    temperature: float = 1.0,
    argmax: bool = True
) -> int:
    """
    Phase 3: Select which offset to use.
    
    Args:
        model: Neural solver model
        batch: Phase3Batch
        tile_idx: Selected tile index (into remaining tiles)
        pivot_idx: Selected pivot index (into placed tiles)
        device: Device to run on
        temperature: Temperature for softmax sampling
        argmax: If True, use greedy selection; otherwise sample
        
    Returns:
        Selected offset index
    """
    batch = batch.to(device)
    tile_idx_tensor = torch.tensor([tile_idx], device=device)
    pivot_idx_tensor = torch.tensor([pivot_idx], device=device)
    
    logits = model.forward_phase3(
        batch.occ, batch.tiles_left, batch.tiles_left_mask,
        batch.tiles_placed, batch.tiles_placed_mask,
        tile_idx_tensor, pivot_idx_tensor,
        batch.offset_feats, batch.offset_mask
    )
    
    if argmax:
        # Greedy: just take argmax (no temperature needed)
        return int(logits.argmax(dim=-1).item())
    
    # Sampling: apply temperature
    logits = logits / max(1e-6, temperature)
    probs = F.softmax(logits, dim=-1).squeeze(0).cpu()
    probs[~batch.offset_mask.squeeze(0).cpu()] = 0.0
    probs = probs / (probs.sum() + 1e-9)
    return int(torch.distributions.Categorical(probs).sample().item())


@torch.no_grad()
def evaluate_instance(
    model: NeuralSolver,
    env: TilePlacementEnv,
    tile_embs: torch.Tensor,
    device,
    temperature: float = 0.7,
    greedy: bool = True
) -> float:
    """
    Evaluate the model on a single environment instance using 3-phase action selection.
    
    Args:
        model: Neural solver model
        env: Environment instance
        tile_embs: Precomputed tile embeddings
        device: Device to run on
        temperature: Temperature for action selection
        greedy: Whether to use greedy action selection
        
    Returns:
        final_m - Final bounding box size
    """
    env.reset()
    
    while not env.done:
        # Build cache once for all 3 phases
        cache = build_batch_cache(env, tile_embs, device=device)
        
        # Phase 1: Select tile
        batch1 = build_phase1_batch_from_cache(env, cache)
        tile_idx = select_tile(model, batch1, device, temperature=temperature, argmax=greedy)
        tile_id = env.remaining[tile_idx]
        
        # Phase 2: Select pivot
        batch2 = build_phase2_batch_from_cache(env, cache, tile_id)
        assert batch2.pivot_mask.any(), f"No feasible pivots for tile {tile_id}"
        pivot_idx = select_pivot(model, batch2, tile_idx, device, temperature=temperature, argmax=greedy)
        pivot_id = batch2.pivot_tile_ids[pivot_idx]
        
        # Phase 3: Select offset
        batch3 = build_phase3_batch_from_cache(env, cache, tile_id, pivot_id)
        assert batch3.offset_mask.any(), f"No feasible offsets for tile {tile_id}, pivot {pivot_id}"
        offset_idx = select_offset(model, batch3, tile_idx, pivot_idx, device, temperature=temperature, argmax=greedy)
        dx, dy, _ = batch3.offsets[offset_idx]
        
        # Execute action
        env.step_3phase(tile_id, pivot_id, dx, dy)
    
    m, _ = layout_bbox(env.placements, env.n)
    assert env.done
    return m

def rollout_episode(
    model: NeuralSolver,
    env: TilePlacementEnv,
    tile_embs: torch.Tensor,
    device,
    temperature: float,
    overlap_bonus_coef: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, torch.Tensor, int, float]:
    """
    Perform a single episode rollout for training using 3-phase action selection.

    Returns:
        (
          log_probs_per_step,   # (T-1,)
          rewards,              # (T-1,)
          values,               # (T-1,)  <-- V(s_t) from value head
          final_m,              # float
          entropy_sum,          # scalar tensor with grad
          entropy_den,          # int (# of entropy terms added; ≈ 3*(T-1))
          model_inference_time  # float (time spent in model forward passes)
        )
    """
    env.reset()
    logps = []
    rewards = []
    values = []

    entropy_sum = torch.zeros((), device=device)    # keep as tensor (preserve grad)
    entropy_den = 0

    # Timing: only track model inference
    model_inference_time = 0.0

    while not env.done:
        # Accumulate log probability for this step (sum of 3 phases)
        step_logp = torch.tensor(0.0, device=device)

        # Build cache once for all 3 phases
        cache = build_batch_cache(env, tile_embs, device=device)

        # ----- Phase 1: Select tile -----
        batch1 = build_phase1_batch_from_cache(env, cache)

        start_time = time.time()
        logits1, v1 = model.forward_phase1(
            batch1.occ, batch1.tiles_left, batch1.tiles_left_mask,
            batch1.tiles_placed, batch1.tiles_placed_mask,
            batch1.overlap_feats
        )
        # collect value baseline for this state (before the 3 decisions)
        values.append(v1.squeeze(-1))  # (1,) -> scalar tensor

        logits1 = logits1 / max(1e-6, temperature)
        logits1 = logits1.masked_fill(~batch1.tiles_left_mask, -1e9)
        logp1_all = F.log_softmax(logits1, dim=-1)
        p1_all = logp1_all.exp()

        tile_idx_tensor = torch.multinomial(p1_all, num_samples=1)
        tile_idx = int(tile_idx_tensor.item())
        logp1 = logp1_all.gather(-1, tile_idx_tensor).sum()
        step_logp = step_logp + logp1

        # entropy (mean across batch=1)
        entropy_sum = entropy_sum + (-(p1_all * logp1_all).sum(dim=-1)).mean()
        entropy_den += 1
        model_inference_time += time.time() - start_time

        tile_id = env.remaining[tile_idx]

        # ----- Phase 2: Select pivot -----
        batch2 = build_phase2_batch_from_cache(env, cache, tile_id)

        # Every 3-phase action should be feasible, so pivot_mask should never be empty
        assert batch2.pivot_mask.any(), f"No feasible pivots for tile {tile_id}"

        start_time = time.time()
        logits2 = model.forward_phase2(
            batch2.occ, batch2.tiles_left, batch2.tiles_left_mask,
            batch2.tiles_placed, batch2.tiles_placed_mask,
            tile_idx_tensor, batch2.pivot_feats, batch2.pivot_mask,
            batch2.pivot_overlap_feats
        )
        logits2 = logits2 / max(1e-6, temperature)
        logits2 = logits2.masked_fill(~batch2.pivot_mask, -1e9)
        logp2_all = F.log_softmax(logits2, dim=-1)
        p2_all = logp2_all.exp()

        pivot_idx_tensor = torch.multinomial(p2_all, num_samples=1)
        pivot_idx = int(pivot_idx_tensor.item())
        logp2 = logp2_all.gather(-1, pivot_idx_tensor).sum()
        step_logp = step_logp + logp2

        entropy_sum = entropy_sum + (-(p2_all * logp2_all).sum(dim=-1)).mean()
        entropy_den += 1
        model_inference_time += time.time() - start_time

        pivot_id = batch2.pivot_tile_ids[pivot_idx]

        # ----- Phase 3: Select offset -----
        batch3 = build_phase3_batch_from_cache(env, cache, tile_id, pivot_id)

        # Every 3-phase action should be feasible, so offset_mask should never be empty
        assert batch3.offset_mask.any(), f"No feasible offsets for tile {tile_id}, pivot {pivot_id}"

        start_time = time.time()
        logits3 = model.forward_phase3(
            batch3.occ, batch3.tiles_left, batch3.tiles_left_mask,
            batch3.tiles_placed, batch3.tiles_placed_mask,
            tile_idx_tensor, pivot_idx_tensor,
            batch3.offset_feats, batch3.offset_mask
        )
        logits3 = logits3 / max(1e-6, temperature)
        logits3 = logits3.masked_fill(~batch3.offset_mask, -1e9)
        logp3_all = F.log_softmax(logits3, dim=-1)
        p3_all = logp3_all.exp()

        offset_idx_tensor = torch.multinomial(p3_all, num_samples=1)
        offset_idx = int(offset_idx_tensor.item())
        logp3 = logp3_all.gather(-1, offset_idx_tensor).sum()
        step_logp = step_logp + logp3

        entropy_sum = entropy_sum + (-(p3_all * logp3_all).sum(dim=-1)).mean()
        entropy_den += 1
        model_inference_time += time.time() - start_time

        # Append combined log probability for this step
        logps.append(step_logp)

        dx, dy, overlap_size = batch3.offsets[offset_idx]

        # Compute reward with MUCH stronger signal
        px, py = env.placements[pivot_id]
        x, y = px + dx, py + dy

        # Compute bbox increase
        xmin, xmax, ymin, ymax = env.bbox
        nxmin = min(xmin, x)
        nymin = min(ymin, y)
        nxmax = max(xmax, x + env.n - 1)
        nymax = max(ymax, y + env.n - 1)
        old_max_dim = max(xmax - xmin + 1, ymax - ymin + 1)
        new_max_dim = max(nxmax - nxmin + 1, nymax - nymin + 1)
        delta_inc = max(0, new_max_dim - old_max_dim)

        delta_m = -float(delta_inc)
        H_sum = float(overlap_size)
        
        reward = delta_m + overlap_bonus_coef * H_sum
        rewards.append(reward)

        # Execute action
        env.step_3phase(tile_id, pivot_id, dx, dy)

    final_m, _ = layout_bbox(env.placements, env.n)

    # Every episode should complete successfully since all 3-phase actions are feasible
    assert env.done, f"Episode did not complete! T={len(env.tiles)}"
    assert len(logps) > 0, f"No log probs collected! env.done={env.done}"

    return (
        torch.stack(logps) if logps else torch.empty(0, device=device),           # (T-1,)
        torch.tensor(rewards, dtype=torch.float32, device=device),                # (T-1,)
        torch.stack(values) if values else torch.empty(0, device=device),         # (T-1,)
        float(final_m),
        entropy_sum,                                                              # tensor (with grad)
        entropy_den,                                                              # int
        model_inference_time,                                                     # float
    )


def rollout_episode_batch(
    model: NeuralSolver,
    envs: List[TilePlacementEnv],
    tile_embs_list: List[torch.Tensor],
    device,
    temperature: float,
    overlap_bonus_coef: float = 0.0,
) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, torch.Tensor, int, float]]:
    """
    Perform parallel rollouts for multiple episodes in a batch.
    
    This processes all environments in parallel where possible, batching model forward passes
    together for better GPU utilization.
    
    Returns:
        List of tuples, one per environment, each containing:
        (log_probs_per_step, rewards, values, final_m, entropy_sum, entropy_den, model_inference_time)
    """
    batch_size = len(envs)
    assert len(tile_embs_list) == batch_size
    
    # Initialize storage for each environment
    results = []
    for i in range(batch_size):
        envs[i].reset()
        results.append({
            'logps': [],
            'rewards': [],
            'values': [],
            'entropy_sum': torch.zeros((), device=device),
            'entropy_den': 0,
            'model_inference_time': 0.0,
        })
    
    # Track which environments are still active
    active_mask = [True] * batch_size
    
    # Main rollout loop - continue until all environments are done
    while any(active_mask):
        # Build batches for all active environments
        active_indices = [i for i in range(batch_size) if active_mask[i]]
        
        if not active_indices:
            break
        
        # Build caches for all active environments
        caches = []
        phase1_batches = []
        for idx in active_indices:
            cache = build_batch_cache(envs[idx], tile_embs_list[idx], device=device)
            caches.append(cache)
            batch1 = build_phase1_batch_from_cache(envs[idx], cache)
            phase1_batches.append(batch1)
        
        # ----- Phase 1: Select tiles (batched) -----
        # Combine all phase1 batches
        occ_list = [b.occ for b in phase1_batches]
        tiles_left_list = [b.tiles_left for b in phase1_batches]
        tiles_left_mask_list = [b.tiles_left_mask for b in phase1_batches]
        tiles_placed_list = [b.tiles_placed for b in phase1_batches]
        tiles_placed_mask_list = [b.tiles_placed_mask for b in phase1_batches]
        overlap_feats_list = [b.overlap_feats for b in phase1_batches]
        
        # Pad to same sequence lengths
        max_left = max(t.size(1) for t in tiles_left_list)
        max_placed = max(t.size(1) for t in tiles_placed_list)
        max_h = max(o.size(2) for o in occ_list)
        max_w = max(o.size(3) for o in occ_list)
        
        # Pad tiles_left
        tiles_left_padded = []
        tiles_left_mask_padded = []
        overlap_feats_padded = []
        for tiles, mask, ov_feats in zip(tiles_left_list, tiles_left_mask_list, overlap_feats_list):
            pad_len = max_left - tiles.size(1)
            if pad_len > 0:
                tiles_left_padded.append(F.pad(tiles, (0, 0, 0, pad_len)))
                tiles_left_mask_padded.append(F.pad(mask, (0, pad_len), value=False))
                overlap_feats_padded.append(F.pad(ov_feats, (0, 0, 0, pad_len)))
            else:
                tiles_left_padded.append(tiles)
                tiles_left_mask_padded.append(mask)
                overlap_feats_padded.append(ov_feats)
        
        # Pad tiles_placed
        tiles_placed_padded = []
        tiles_placed_mask_padded = []
        for tiles, mask in zip(tiles_placed_list, tiles_placed_mask_list):
            pad_len = max_placed - tiles.size(1)
            if pad_len > 0:
                tiles_placed_padded.append(F.pad(tiles, (0, 0, 0, pad_len)))
                tiles_placed_mask_padded.append(F.pad(mask, (0, pad_len), value=False))
            else:
                tiles_placed_padded.append(tiles)
                tiles_placed_mask_padded.append(mask)
        
        # Pad occupancy grids
        occ_padded = []
        for occ in occ_list:
            pad_h = max_h - occ.size(2)
            pad_w = max_w - occ.size(3)
            if pad_h > 0 or pad_w > 0:
                occ_padded.append(F.pad(occ, (0, pad_w, 0, pad_h)))
            else:
                occ_padded.append(occ)
        
        # Stack into batches
        occ_batch = torch.cat(occ_padded, dim=0)  # (B, C, H, W)
        tiles_left_batch = torch.cat(tiles_left_padded, dim=0)  # (B, M, d)
        tiles_left_mask_batch = torch.cat(tiles_left_mask_padded, dim=0)  # (B, M)
        tiles_placed_batch = torch.cat(tiles_placed_padded, dim=0)  # (B, P, d)
        tiles_placed_mask_batch = torch.cat(tiles_placed_mask_padded, dim=0)  # (B, P)
        overlap_feats_batch = torch.cat(overlap_feats_padded, dim=0)  # (B, M, 1)
        
        # Forward pass for phase 1 (batched)
        start_time = time.time()
        logits1_batch, v1_batch = model.forward_phase1(
            occ_batch, tiles_left_batch, tiles_left_mask_batch,
            tiles_placed_batch, tiles_placed_mask_batch,
            overlap_feats_batch
        )
        phase1_time = time.time() - start_time
        
        # Process phase 1 outputs per environment
        logits1_batch = logits1_batch / max(1e-6, temperature)
        logits1_batch = logits1_batch.masked_fill(~tiles_left_mask_batch, -1e9)
        logp1_batch = F.log_softmax(logits1_batch, dim=-1)
        p1_batch = logp1_batch.exp()
        
        # Sample tiles for each environment
        tile_idx_batch = torch.multinomial(p1_batch, num_samples=1)  # (B, 1)
        tile_indices = tile_idx_batch.squeeze(-1).cpu().tolist()
        
        # Compute log probs and entropy for each environment
        for local_idx, global_idx in enumerate(active_indices):
            tile_idx = tile_indices[local_idx]
            logp1 = logp1_batch[local_idx, tile_idx]
            
            # Store value baseline
            results[global_idx]['values'].append(v1_batch[local_idx].squeeze(-1))
            
            # Initialize step log prob
            results[global_idx]['step_logp'] = logp1
            
            # Entropy
            ent1 = -(p1_batch[local_idx] * logp1_batch[local_idx]).sum()
            results[global_idx]['entropy_sum'] = results[global_idx]['entropy_sum'] + ent1
            results[global_idx]['entropy_den'] += 1
            results[global_idx]['model_inference_time'] += phase1_time / len(active_indices)
        
        # ----- Phase 2: Select pivots (batched) -----
        # Build phase2 batches
        phase2_data = []
        for local_idx, global_idx in enumerate(active_indices):
            env = envs[global_idx]
            tile_idx = tile_indices[local_idx]
            tile_id = env.remaining[tile_idx]
            
            batch2 = build_phase2_batch_from_cache(env, caches[local_idx], tile_id)
            phase2_data.append((tile_idx, tile_id, batch2))
        
        # Pad phase2 batches
        max_pivots = max(b2.pivot_mask.size(1) for _, _, b2 in phase2_data)
        
        pivot_feats_padded = []
        pivot_mask_padded = []
        pivot_overlap_feats_padded = []
        tile_idx_list = []
        
        for tile_idx, tile_id, batch2 in phase2_data:
            pad_len = max_pivots - batch2.pivot_mask.size(1)
            if pad_len > 0:
                pivot_feats_padded.append(F.pad(batch2.pivot_feats, (0, 0, 0, pad_len)))
                pivot_mask_padded.append(F.pad(batch2.pivot_mask, (0, pad_len), value=False))
                pivot_overlap_feats_padded.append(F.pad(batch2.pivot_overlap_feats, (0, 0, 0, pad_len)))
            else:
                pivot_feats_padded.append(batch2.pivot_feats)
                pivot_mask_padded.append(batch2.pivot_mask)
                pivot_overlap_feats_padded.append(batch2.pivot_overlap_feats)
            tile_idx_list.append(tile_idx)
        
        pivot_feats_batch = torch.cat(pivot_feats_padded, dim=0)  # (B, P, d)
        pivot_mask_batch = torch.cat(pivot_mask_padded, dim=0)  # (B, P)
        pivot_overlap_feats_batch = torch.cat(pivot_overlap_feats_padded, dim=0)  # (B, P, 1)
        tile_idx_tensor = torch.tensor(tile_idx_list, device=device)  # (B,)
        
        # Forward pass for phase 2 (batched)
        start_time = time.time()
        logits2_batch = model.forward_phase2(
            occ_batch, tiles_left_batch, tiles_left_mask_batch,
            tiles_placed_batch, tiles_placed_mask_batch,
            tile_idx_tensor, pivot_feats_batch, pivot_mask_batch,
            pivot_overlap_feats_batch
        )
        phase2_time = time.time() - start_time
        
        # Process phase 2 outputs per environment
        logits2_batch = logits2_batch / max(1e-6, temperature)
        logits2_batch = logits2_batch.masked_fill(~pivot_mask_batch, -1e9)
        logp2_batch = F.log_softmax(logits2_batch, dim=-1)
        p2_batch = logp2_batch.exp()
        
        # Sample pivots for each environment
        pivot_idx_batch = torch.multinomial(p2_batch, num_samples=1)  # (B, 1)
        pivot_indices = pivot_idx_batch.squeeze(-1).cpu().tolist()
        
        # Update results
        for local_idx, global_idx in enumerate(active_indices):
            pivot_idx = pivot_indices[local_idx]
            logp2 = logp2_batch[local_idx, pivot_idx]
            
            results[global_idx]['step_logp'] = results[global_idx]['step_logp'] + logp2
            
            # Entropy
            ent2 = -(p2_batch[local_idx] * logp2_batch[local_idx]).sum()
            results[global_idx]['entropy_sum'] = results[global_idx]['entropy_sum'] + ent2
            results[global_idx]['entropy_den'] += 1
            results[global_idx]['model_inference_time'] += phase2_time / len(active_indices)
        
        # ----- Phase 3: Select offsets (batched) -----
        # Build phase3 batches
        phase3_data = []
        for local_idx, global_idx in enumerate(active_indices):
            env = envs[global_idx]
            _, tile_id, batch2 = phase2_data[local_idx]
            pivot_idx = pivot_indices[local_idx]
            pivot_id = batch2.pivot_tile_ids[pivot_idx]
            
            batch3 = build_phase3_batch_from_cache(env, caches[local_idx], tile_id, pivot_id)
            phase3_data.append((tile_idx_list[local_idx], tile_id, pivot_idx, pivot_id, batch3))
        
        # Pad phase3 batches
        max_offsets = max(b3.offset_mask.size(1) for _, _, _, _, b3 in phase3_data)
        
        offset_feats_padded = []
        offset_mask_padded = []
        pivot_idx_list = []
        
        for tile_idx, tile_id, pivot_idx, pivot_id, batch3 in phase3_data:
            pad_len = max_offsets - batch3.offset_mask.size(1)
            if pad_len > 0:
                offset_feats_padded.append(F.pad(batch3.offset_feats, (0, 0, 0, pad_len)))
                offset_mask_padded.append(F.pad(batch3.offset_mask, (0, pad_len), value=False))
            else:
                offset_feats_padded.append(batch3.offset_feats)
                offset_mask_padded.append(batch3.offset_mask)
            pivot_idx_list.append(pivot_idx)
        
        offset_feats_batch = torch.cat(offset_feats_padded, dim=0)  # (B, O, 2)
        offset_mask_batch = torch.cat(offset_mask_padded, dim=0)  # (B, O)
        pivot_idx_tensor = torch.tensor(pivot_idx_list, device=device)  # (B,)
        
        # Forward pass for phase 3 (batched)
        start_time = time.time()
        logits3_batch = model.forward_phase3(
            occ_batch, tiles_left_batch, tiles_left_mask_batch,
            tiles_placed_batch, tiles_placed_mask_batch,
            tile_idx_tensor, pivot_idx_tensor,
            offset_feats_batch, offset_mask_batch
        )
        phase3_time = time.time() - start_time
        
        # Process phase 3 outputs per environment
        logits3_batch = logits3_batch / max(1e-6, temperature)
        logits3_batch = logits3_batch.masked_fill(~offset_mask_batch, -1e9)
        logp3_batch = F.log_softmax(logits3_batch, dim=-1)
        p3_batch = logp3_batch.exp()
        
        # Sample offsets for each environment
        offset_idx_batch = torch.multinomial(p3_batch, num_samples=1)  # (B, 1)
        offset_indices = offset_idx_batch.squeeze(-1).cpu().tolist()
        
        # Update results and execute steps
        for local_idx, global_idx in enumerate(active_indices):
            offset_idx = offset_indices[local_idx]
            logp3 = logp3_batch[local_idx, offset_idx]
            
            results[global_idx]['step_logp'] = results[global_idx]['step_logp'] + logp3
            results[global_idx]['logps'].append(results[global_idx]['step_logp'])
            
            # Entropy
            ent3 = -(p3_batch[local_idx] * logp3_batch[local_idx]).sum()
            results[global_idx]['entropy_sum'] = results[global_idx]['entropy_sum'] + ent3
            results[global_idx]['entropy_den'] += 1
            results[global_idx]['model_inference_time'] += phase3_time / len(active_indices)
            
            # Get action details and compute reward
            _, tile_id, _, pivot_id, batch3 = phase3_data[local_idx]
            dx, dy, overlap_size = batch3.offsets[offset_idx]
            
            env = envs[global_idx]
            px, py = env.placements[pivot_id]
            x, y = px + dx, py + dy
            
            # Compute reward
            xmin, xmax, ymin, ymax = env.bbox
            nxmin = min(xmin, x)
            nymin = min(ymin, y)
            nxmax = max(xmax, x + env.n - 1)
            nymax = max(ymax, y + env.n - 1)
            old_max_dim = max(xmax - xmin + 1, ymax - ymin + 1)
            new_max_dim = max(nxmax - nxmin + 1, nymax - nymin + 1)
            delta_inc = max(0, new_max_dim - old_max_dim)
            
            delta_m = -float(delta_inc)
            H_sum = float(overlap_size)
            reward = delta_m + overlap_bonus_coef * H_sum
            results[global_idx]['rewards'].append(reward)
            
            # Execute action
            env.step_3phase(tile_id, pivot_id, dx, dy)
            
            # Check if done
            if env.done:
                active_mask[global_idx] = False
    
    # Convert results to expected format
    output = []
    for i, env in enumerate(envs):
        result = results[i]
        final_m, _ = layout_bbox(env.placements, env.n)
        
        output.append((
            torch.stack(result['logps']) if result['logps'] else torch.empty(0, device=device),
            torch.tensor(result['rewards'], dtype=torch.float32, device=device),
            torch.stack(result['values']) if result['values'] else torch.empty(0, device=device),
            float(final_m),
            result['entropy_sum'],
            result['entropy_den'],
            result['model_inference_time'],
        ))
    
    return output

