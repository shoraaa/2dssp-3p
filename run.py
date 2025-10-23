#!/usr/bin/env python3
"""
Main Training Script for 2D Tile Placement Neural Solver

This script provides a command-line interface for training a neural solver
using the REINFORCE algorithm with batched episodes over fixed datasets.
"""

import argparse
import os

import torch
import wandb

from net import NeuralSolver, TileCNN
from training import train_reinforce


def parse_args():
    """Parse command line arguments."""
    p = argparse.ArgumentParser(
        description="Train neural tile solver (REINFORCE, batched over fixed datasets)"
    )
    
    # Problem configuration
    p.add_argument("--alphabet", type=int, default=2, help="Number of symbols")
    p.add_argument("--T", type=int, default=30, help="Number of tiles per instance")
    p.add_argument("--n", type=int, default=4, help="Tile size (n x n)")
    
    # Training configuration
    p.add_argument("--batch_size", type=int, default=16, help="Episodes sampled per epoch")
    p.add_argument("--lr", type=float, default=3e-4, help="Learning rate (lowered for stability)")
    p.add_argument("--epochs", type=int, default=200, help="Number of training epochs")
    p.add_argument("--gamma", type=float, default=0.99, help="Discount factor")
    p.add_argument("--entropy_coef", type=float, default=0.01, help="Entropy coefficient (increased for 3-phase)")
    
    # Model architecture
    p.add_argument("--d_tile", type=int, default=16, help="Tile embedding dimension")
    p.add_argument("--d_model", type=int, default=128, help="Model hidden dimension")
    p.add_argument("--offset_feat_dim", type=int, default=2, help="Offset feature dimension (overlap_size + bbox_increase)")
    
    # Dataset configuration
    p.add_argument("--train_data_size", type=int, default=1024, help="Number of training instances")
    p.add_argument("--val_data_size", type=int, default=32, help="Number of validation instances")
    p.add_argument("--data_seed", type=int, default=1234, help="Base seed for dataset generation")
    
    # Training dynamics
    p.add_argument("--temperature", type=float, default=1.5, help="Initial sampling temperature (will anneal)")
    p.add_argument("--overlap_bonus_coef", type=float, default=0.0, help="Overlap bonus coefficient")
    
    # Logging and checkpointing
    p.add_argument("--save_dir", type=str, default="./checkpoints", help="Checkpoint directory")
    p.add_argument("--eval_every", type=int, default=10, help="Evaluate every N epochs")
    p.add_argument("--log_every", type=int, default=20, help="Save checkpoint every N epochs")
    p.add_argument("--wandb", action="store_true", help="Enable wandb logging")
    
    # Environment
    p.add_argument("--seed", type=int, default=0, help="Random seed")
    p.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to use"
    )
    p.add_argument("--resume", type=str, default=None, help="Resume from checkpoint")
    
    return p.parse_args()


def main():
    """Main training entry point."""
    args = parse_args()

    # Set random seeds
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)
    print(f"Using device: {device}")

    # Initialize wandb if requested
    if args.wandb:
        run_name = (
            f"reinforce_T{args.T}_n{args.n}_a{args.alphabet}_bs{args.batch_size}"
            f"_train{args.train_data_size}_val{args.val_data_size}"
        )
        wandb.init(
            project="neural-2dssp",
            config=vars(args),
            name=run_name
        )

    # Set up checkpoint directory
    args.save_dir = os.path.join(
        args.save_dir,
        f"reinforce_T{args.T}_n{args.n}_a{args.alphabet}_bs{args.batch_size}"
        f"_train{args.train_data_size}_val{args.val_data_size}"
    )

    # Initialize models
    tile_cnn = TileCNN(in_ch=args.alphabet, d_tile=args.d_tile).to(device)
    model = NeuralSolver(
        c_occ=args.alphabet + 1,
        d_tile=args.d_tile,
        d_model=args.d_model,
        offset_feat_dim=args.offset_feat_dim
    ).to(device)

    # Train
    train_reinforce(
        model=model,
        tile_cnn=tile_cnn,
        batch_size=args.batch_size,
        T=args.T,
        n=args.n,
        alphabet=args.alphabet,
        epochs=args.epochs,
        gamma=args.gamma,
        lr=args.lr,
        device=device,
        log_every=args.log_every,
        eval_every=args.eval_every,
        save_dir=args.save_dir,
        temperature=args.temperature,
        overlap_bonus_coef=args.overlap_bonus_coef,
        train_data_size=args.train_data_size,
        val_data_size=args.val_data_size,
        resume_ckpt=args.resume,
        entropy_coef=args.entropy_coef,
        use_wandb=args.wandb,
        data_seed=args.data_seed,
    )

    if args.wandb:
        wandb.finish()


if __name__ == "__main__":
    main()
