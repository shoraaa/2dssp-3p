"""
REINFORCE Training Loop

This module contains the core training logic for the REINFORCE algorithm.
"""

import os
import time
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import trange
import wandb

from net import NeuralSolver, TileCNN
from data import make_dataset, tiles_to_embs_train, tiles_to_embs_eval
from evaluation import rollout_episode, evaluate_instance
from utils import compute_returns, compute_gae

def train_reinforce(
    model: NeuralSolver,
    tile_cnn: nn.Module,
    batch_size: int,
    T: int,
    n: int,
    alphabet: int,
    epochs: int,
    gamma: float,
    lr: float,
    device,
    log_every: int,
    eval_every: int,
    save_dir: str,
    temperature: float,
    overlap_bonus_coef: float,
    train_data_size: int,
    val_data_size: int,
    baseline_ema_coef: float = 0.9,
    resume_ckpt: Optional[str] = None,
    entropy_coef: float = 0.01,
    use_wandb: bool = True,
    data_seed: int = 1234,
):
    """
    Train a neural solver using REINFORCE with a learned value baseline.
    """
    os.makedirs(save_dir, exist_ok=True)
    opt = torch.optim.Adam(list(model.parameters()) + list(tile_cnn.parameters()), lr=lr)

    if resume_ckpt and os.path.isfile(resume_ckpt):
        ckpt = torch.load(resume_ckpt, map_location=device)
        model.load_state_dict(ckpt["model"])
        tile_cnn.load_state_dict(ckpt["tile_cnn"])
        opt.load_state_dict(ckpt["opt"])
        print(f"Resumed from {resume_ckpt}")

    # Build datasets
    print(f"\n[Precompute] Generating datasets...")
    precompute_start = time.time()
    
    train_dataset_start = time.time()
    train_envs = make_dataset(train_data_size, T, n, alphabet, seed=data_seed)
    train_dataset_time = time.time() - train_dataset_start
    
    val_dataset_start = time.time()
    val_envs = make_dataset(val_data_size, T, n, alphabet, seed=data_seed + 10_000)
    val_dataset_time = time.time() - val_dataset_start
    
    precompute_total = time.time() - precompute_start
    
    print(f"[Precompute] Complete!")
    print(f"  Train dataset: {train_data_size} instances in {train_dataset_time:.2f}s ({train_dataset_time/train_data_size*1000:.1f}ms/instance)")
    print(f"  Val dataset:   {val_data_size} instances in {val_dataset_time:.2f}s ({val_dataset_time/val_data_size*1000:.1f}ms/instance)")
    print(f"  Total precompute time: {precompute_total:.2f}s\n")

    ema_return = None
    best_val_m = float('inf')  # Track best validation bounding box (lower is better)
    tbar = trange(1, epochs + 1, desc="train", ncols=100)

    for ep in tbar:
        model.train()
        opt.zero_grad(set_to_none=True)

        # Temperature annealing: start high (1.5) for exploration, decay to 0.7
        current_temp = max(0.7, 1.5 * (0.995 ** ep))

        # Sample exactly batch_size unique train episodes
        if batch_size <= train_data_size:
            idxs = np.random.choice(train_data_size, size=batch_size, replace=False)
        else:
            # If batch_size > train_data_size, sample with replacement
            idxs = np.random.choice(train_data_size, size=batch_size, replace=True)
        
        epi_data = []
        batch_returns, batch_m = [], []

        # entropy accumulators
        total_entropy_sum = torch.zeros((), device=device)
        total_entropy_den = 0

        # Timing aggregators - only track model inference and gradient
        total_model_inference_time = 0.0

        epoch_start_time = time.time()

        # OVERHEAD TIMING 1: Environment sampling and data preparation
        sampling_start_time = time.time()
        batch_envs = [train_envs[idx] for idx in idxs]
        sampling_time = time.time() - sampling_start_time
        
        # OVERHEAD TIMING 2: Tile embeddings computation
        tile_emb_start_time = time.time()
        tile_cnn.train()
        model.train()
        all_tile_embs = []
        for env in batch_envs:
            tile_embs = tiles_to_embs_train(env.tiles, env.alphabet, tile_cnn, device)
            all_tile_embs.append(tile_embs)
        tile_emb_time = time.time() - tile_emb_start_time

        # OVERHEAD TIMING 3: Batch rollout (excluding model inference which is tracked internally)
        rollout_start_time = time.time()
        from evaluation import rollout_episode_batch
        batch_results = rollout_episode_batch(
            model=model,
            envs=batch_envs,
            tile_embs_list=all_tile_embs,
            device=device,
            temperature=current_temp,
            overlap_bonus_coef=overlap_bonus_coef,
        )
        rollout_total_time = time.time() - rollout_start_time

        # OVERHEAD TIMING 4: Unpack results and accumulate metrics
        unpack_start_time = time.time()
        # Unpack results
        for result in batch_results:
            logps, rewards, values, final_m, ent_sum, ent_den, model_inference_time = result
            
            # Accumulate timing
            total_model_inference_time += model_inference_time

            # Entropy accumulators (keep as tensor + count)
            total_entropy_sum = total_entropy_sum + ent_sum
            total_entropy_den += int(ent_den)

            # Track metrics
            batch_m.append(final_m)

            # Keep episode tensors for GAE
            epi_data.append({
                "logps": logps,          # (T-1,)
                "rewards": rewards,      # (T-1,) tensor on device
                "V": values,             # (T-1,) tensor on device
            })
            batch_returns.append(rewards.sum().item())


        if len(epi_data) == 0:
            continue

        batch_avg_return = float(np.mean(batch_returns)) if batch_returns else 0.0
        ema_return = batch_avg_return if ema_return is None else (
            baseline_ema_coef * ema_return + (1 - baseline_ema_coef) * batch_avg_return
        )
        unpack_time = time.time() - unpack_start_time

        # OVERHEAD TIMING 5: GAE computation and advantage normalization
        gae_start_time = time.time()
        # ----- Gradient computation and update -----
        grad_start_time = time.time()
        policy_loss_total = torch.zeros((), device=device)
        value_loss_total  = torch.zeros((), device=device)

        # Collect all advantages to normalize across the full minibatch (all steps, all episodes)
        adv_all = []
        for ed in epi_data:
            adv, ret = compute_gae(ed["rewards"], ed["V"].detach(), gamma, lam=0.95)
            ed["adv"] = adv
            ed["ret"] = ret
            adv_all.append(adv)

        if len(adv_all):
            adv_cat = torch.cat(adv_all)                   # (sum_steps,)
            adv_mean = adv_cat.mean()
            adv_std  = adv_cat.std().clamp_min(1e-6)
        else:
            adv_mean = torch.tensor(0.0, device=device)
            adv_std  = torch.tensor(1.0, device=device)
        gae_time = time.time() - gae_start_time

        # OVERHEAD TIMING 6: Loss computation
        loss_comp_start_time = time.time()
        for ed in epi_data:
            # normalize per batch
            adv_norm = (ed["adv"] - adv_mean) / adv_std
            policy_loss_total = policy_loss_total + (ed["logps"] * adv_norm).sum()
            value_loss_total  = value_loss_total  + F.mse_loss(ed["V"], ed["ret"], reduction="sum")

        policy_loss = -policy_loss_total / batch_size
        critic_loss =  value_loss_total / batch_size


        # Entropy term normalized by true number of entropies added (~3 * steps)
        entropy_term = (total_entropy_sum / max(1, total_entropy_den))

        # Final objective
        value_coef = 0.5
        loss = policy_loss + value_coef * critic_loss - entropy_coef * entropy_term
        loss_comp_time = time.time() - loss_comp_start_time

        # Reset grad_start_time to just before backward pass
        grad_start_time = time.time()
        loss.backward()
        nn.utils.clip_grad_norm_(list(model.parameters()) + list(tile_cnn.parameters()), 1.0)
        opt.step()
        total_gradient_time = time.time() - grad_start_time

        epoch_total_time = time.time() - epoch_start_time

        mean_m = float(np.mean(batch_m)) if batch_m else 0.0
        mean_entropy = float((total_entropy_sum / max(1, total_entropy_den)).item())

        # Get advantage stats for diagnostics (recompute from epi_data)
        adv_diagnostic = torch.cat([ed["adv"] for ed in epi_data]) if epi_data else torch.tensor([0.0])

        # Calculate overhead components
        # Note: rollout_total_time includes model_inference_time, so rollout overhead is the difference
        rollout_overhead_time = rollout_total_time - total_model_inference_time
        total_overhead_time = sampling_time + tile_emb_time + rollout_overhead_time + unpack_time + gae_time + loss_comp_time
        overhead_time = epoch_total_time - (total_model_inference_time + total_gradient_time)

        # Diagnostics
        if ep % 10 == 0 or ep <= 3:
            print(f"\n[Epoch {ep} Diagnostics]")
            print(f"  Return: {batch_avg_return:.4f} (EMA: {0.0 if ema_return is None else ema_return:.4f})")
            print(f"  Temperature: {current_temp:.4f}")
            print(f"  Advantage: mean={adv_diagnostic.mean().item():.4f}, std={adv_diagnostic.std().item():.4f}")
            print(f"  Policy loss: {float(policy_loss.item()):.4f}")
            print(f"  Value loss:  {float(critic_loss.item()):.4f}")
            print(f"  Total loss:  {float(loss.item()):.4f}")
            print(f"  Entropy/term: {mean_entropy:.4f}")
            print(f"  m: {mean_m:.1f}")
            print(f"\n[Timing Breakdown @ epoch {ep}]")
            print(f"  Total epoch time:  {epoch_total_time:.3f}s")
            print(f"  Model inference:   {total_model_inference_time:.3f}s ({100*total_model_inference_time/epoch_total_time:.1f}%)")
            print(f"  Gradient update:   {total_gradient_time:.3f}s ({100*total_gradient_time/epoch_total_time:.1f}%)")
            print(f"  Overhead (rest):   {overhead_time:.3f}s ({100*overhead_time/epoch_total_time:.1f}%)")
            print(f"    → Sampling:         {sampling_time:.3f}s ({100*sampling_time/epoch_total_time:.1f}%)")
            print(f"    → Tile embeddings:  {tile_emb_time:.3f}s ({100*tile_emb_time/epoch_total_time:.1f}%)")
            print(f"    → Rollout overhead: {rollout_overhead_time:.3f}s ({100*rollout_overhead_time/epoch_total_time:.1f}%)")
            print(f"    → Unpack results:   {unpack_time:.3f}s ({100*unpack_time/epoch_total_time:.1f}%)")
            print(f"    → GAE computation:  {gae_time:.3f}s ({100*gae_time/epoch_total_time:.1f}%)")
            print(f"    → Loss computation: {loss_comp_time:.3f}s ({100*loss_comp_time/epoch_total_time:.1f}%)")
            print(f"  Per episode avg:   {epoch_total_time/batch_size:.3f}s")

        tbar.set_postfix_str(
            f"R0={batch_avg_return:.3f} m={mean_m:.0f} "
            f"loss={float(loss):.3f} H={mean_entropy:.3f}"
        )

        if use_wandb:
            wandb.log({
                "train/return": batch_avg_return,
                "train/m": mean_m,
                "train/temperature": current_temp,
                "train/policy_loss": float(policy_loss.item()),
                "train/value_loss": float(critic_loss.item()),
                "train/loss": float(loss.item()),
                "train/entropy_mean_term": mean_entropy,
                "train/advantage_mean": float(adv_diagnostic.mean().item()),
                "train/advantage_std": float(adv_diagnostic.std().item()),
                # Timing metrics - main categories
                "timing/epoch_total_time": epoch_total_time,
                "timing/model_inference_time": total_model_inference_time,
                "timing/gradient_time": total_gradient_time,
                "timing/overhead_time": overhead_time,
                # Timing metrics - overhead breakdown
                "timing/overhead/sampling_time": sampling_time,
                "timing/overhead/tile_emb_time": tile_emb_time,
                "timing/overhead/rollout_overhead_time": rollout_overhead_time,
                "timing/overhead/unpack_time": unpack_time,
                "timing/overhead/gae_time": gae_time,
                "timing/overhead/loss_comp_time": loss_comp_time,
                # Percentages - main categories
                "timing/model_inference_pct": 100 * total_model_inference_time / epoch_total_time,
                "timing/gradient_pct": 100 * total_gradient_time / epoch_total_time,
                "timing/overhead_pct": 100 * overhead_time / epoch_total_time,
                # Percentages - overhead breakdown
                "timing/overhead_pct/sampling": 100 * sampling_time / epoch_total_time,
                "timing/overhead_pct/tile_emb": 100 * tile_emb_time / epoch_total_time,
                "timing/overhead_pct/rollout_overhead": 100 * rollout_overhead_time / epoch_total_time,
                "timing/overhead_pct/unpack": 100 * unpack_time / epoch_total_time,
                "timing/overhead_pct/gae": 100 * gae_time / epoch_total_time,
                "timing/overhead_pct/loss_comp": 100 * loss_comp_time / epoch_total_time,
                "epoch": ep,
            })

        # Validation
        if ep % eval_every == 0:
            model.eval(); tile_cnn.eval()
            val_start_time = time.time()
            ms = []

            for venv in val_envs:
                vemb = tiles_to_embs_eval(venv.tiles, venv.alphabet, tile_cnn, device)
                m = evaluate_instance(model, venv, vemb, device, temperature=0.7, greedy=True)
                ms.append(m)

            val_total_time = time.time() - val_start_time
            val_m_mean = float(np.mean(ms)) if ms else 0.0
            print(f"\n[val @ epoch {ep}] m_mean={val_m_mean:.2f} (N={len(ms)}) time={val_total_time:.1f}s")

            if use_wandb:
                wandb.log({
                    "val/m": val_m_mean,
                    "timing/val_total_time": val_total_time,
                    "epoch": ep
                })

            # Save best model checkpoint
            if val_m_mean < best_val_m:
                best_val_m = val_m_mean
                best_path = os.path.join(save_dir, "best.pt")
                torch.save({
                    "model": model.state_dict(),
                    "tile_cnn": tile_cnn.state_dict(),
                    "opt": opt.state_dict(),
                    "epoch": ep,
                    "val_m": val_m_mean
                }, best_path)
                print(f"  ✓ New best model saved! val_m={val_m_mean:.2f} (previous best: {best_val_m:.2f})")
                if use_wandb:
                    wandb.log({"val/best_m": best_val_m, "epoch": ep})

        if ep % log_every == 0:
            ckpt_path = os.path.join(save_dir, f"ep{ep}.pt")
            torch.save({
                "model": model.state_dict(),
                "tile_cnn": tile_cnn.state_dict(),
                "opt": opt.state_dict(),
                "epoch": ep
            }, ckpt_path)

    final_path = os.path.join(save_dir, "final_reinforce.pt")
    torch.save({
        "model": model.state_dict(),
        "tile_cnn": tile_cnn.state_dict(),
        "opt": opt.state_dict(),
        "epoch": epochs
    }, final_path)
    print(f"Saved final REINFORCE checkpoint to {final_path}")
