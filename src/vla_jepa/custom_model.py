#!/usr/bin/env python3
"""A small, configurable PyTorch model: robot state -> continuous action.

Run a synthetic learning demonstration (no robot or dataset required):
    uv run --python 3.12 python train_custom_policy.py --device cuda

Change the architecture/training settings:
    uv run --python 3.12 python train_custom_policy.py --hidden-dim 256 --depth 3 --lr 0.0003 --epochs 30

Train on your own data, saved with torch.save as a dictionary of CPU tensors:
    {
        "x_train": FloatTensor[N_train, input_dim],
        "y_train": FloatTensor[N_train, output_dim],
        "x_val":   FloatTensor[N_val, input_dim],
        "y_val":   FloatTensor[N_val, output_dim],
    }
    uv run --python 3.12 python train_custom_policy.py --data demonstrations.pt --device cuda

Each x row is an observation and its matching y row is a demonstrated action.
Use consistent state/action units. Split robot trajectories by whole episodes
BEFORE creating these tensors; adjacent frames must not leak across the split.
This small example loads all data into host RAM. For large datasets, implement
a streaming/on-disk torch.utils.data.Dataset instead.

Without --data, this trains on an explicitly SYNTHETIC regression problem; the
saved checkpoint is for learning PyTorch, not a trained robot controller.
This is a state-to-action MLP. A full VLA also needs image and text encoders.
It does not connect to hardware. CUDA uses BF16 autocast where supported.

Load and predict from another Python file:
    from train_custom_policy import load_policy
    model = load_policy("runs/your_checkpoint.pt", device="cuda")
    actions = model.predict(states.to("cuda"))  # states: [batch, input_dim]

Dependencies: PyTorch 2.10.0 (already installed in the previous benchmark setup).
References:
https://docs.pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html
https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html
https://docs.pytorch.org/docs/2.10/amp.html
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import math
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


@dataclass
class Config:
    # Architecture: input_dim -> hidden_dim (repeated depth times) -> output_dim.
    input_dim: int = 8
    output_dim: int = 7
    hidden_dim: int = 128
    depth: int = 2
    dropout: float = 0.0
    # Training hyperparameters. Input/output dimensions are inferred from data.
    batch_size: int = 64
    epochs: int = 20
    lr: float = 1e-3
    weight_decay: float = 1e-4
    seed: int = 42


class ActionMLP(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        layers = []
        previous_dim = config.input_dim
        for _ in range(config.depth):
            layers.extend([nn.Linear(previous_dim, config.hidden_dim), nn.ReLU()])
            if config.dropout:
                layers.append(nn.Dropout(config.dropout))
            previous_dim = config.hidden_dim
        layers.append(nn.Linear(previous_dim, config.output_dim))
        self.network = nn.Sequential(*layers)

        # Buffers move with the model and are saved in its state_dict.
        self.register_buffer("state_mean", torch.zeros(config.input_dim))
        self.register_buffer("state_std", torch.ones(config.input_dim))
        self.register_buffer("action_mean", torch.zeros(config.output_dim))
        self.register_buffer("action_std", torch.ones(config.output_dim))

    @torch.no_grad()
    def fit_normalization(self, train_states, train_actions):
        # Only training data may determine normalization statistics.
        self.state_mean.copy_(train_states.mean(dim=0))
        self.state_std.copy_(train_states.std(dim=0, correction=0).clamp_min(1e-6))
        self.action_mean.copy_(train_actions.mean(dim=0))
        self.action_std.copy_(train_actions.std(dim=0, correction=0).clamp_min(1e-6))

    def forward(self, states):
        """Raw states in; standardized action predictions out (for training)."""
        return self.network((states - self.state_mean) / self.state_std)

    @torch.inference_mode()
    def predict(self, states):
        """Return actions in the original units used in the demonstrations."""
        self.eval()
        return self(states).float() * self.action_std + self.action_mean


def synthetic_data(seed):
    """Learnable fake data: targets depend on inputs through one shared mapping."""
    generator = torch.Generator().manual_seed(seed)
    states = torch.randn(2560, 8, generator=generator)
    weights = torch.randn(8, 7, generator=generator) / math.sqrt(8)
    actions = states @ weights + 0.1 * torch.sin(states[:, :7])
    actions += 0.02 * torch.randn(2560, 7, generator=generator)
    return {
        "x_train": states[:2048], "y_train": actions[:2048],
        "x_val": states[2048:], "y_val": actions[2048:],
    }


def validate_data(data):
    for key in ("x_train", "y_train", "x_val", "y_val"):
        tensor = data[key]
        if not isinstance(tensor, torch.Tensor) or tensor.ndim != 2 or 0 in tensor.shape:
            raise ValueError(f"{key} must be a nonempty 2-D tensor.")
        if not tensor.is_floating_point() or not torch.isfinite(tensor).all():
            raise ValueError(f"{key} must contain finite floating-point values.")
        data[key] = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous()
    for split in ("train", "val"):
        if len(data[f"x_{split}"]) != len(data[f"y_{split}"]):
            raise ValueError(f"Input/target row counts differ in {split}.")
    for prefix in ("x", "y"):
        if data[f"{prefix}_train"].shape[1] != data[f"{prefix}_val"].shape[1]:
            raise ValueError(f"Feature dimensions differ between train and val for {prefix}.")


def train(config, data, device, output, is_demo):
    validate_data(data)
    config.input_dim = data["x_train"].shape[1]
    config.output_dim = data["y_train"].shape[1]
    torch.manual_seed(config.seed)
    model = ActionMLP(config)
    model.fit_normalization(data["x_train"], data["y_train"])
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    criterion = nn.MSELoss()
    amp_enabled = device.type == "cuda" and torch.cuda.is_bf16_supported()
    loaders = {
        split: DataLoader(
            TensorDataset(data[f"x_{split}"], data[f"y_{split}"]),
            batch_size=config.batch_size,
            shuffle=split == "train",
            generator=torch.Generator().manual_seed(config.seed),
            num_workers=0,
            pin_memory=device.type == "cuda",
        )
        for split in ("train", "val")
    }

    print(model)
    print(f"Device: {device}; BF16 autocast: {amp_enabled}; parameters: {sum(p.numel() for p in model.parameters()):,}")
    print("Loss is mean squared error in standardized action units (lower is better).")
    best_val = float("inf")
    history = []
    for epoch in range(1, config.epochs + 1):
        losses = {}
        for split, loader in loaders.items():
            training = split == "train"
            model.train(training)
            total_loss = 0.0
            for states, actions in loader:
                states = states.to(device, non_blocking=True)
                actions = actions.to(device, non_blocking=True)
                targets = (actions - model.action_mean) / model.action_std
                if training:
                    optimizer.zero_grad(set_to_none=True)
                with torch.set_grad_enabled(training):
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                        predictions = model(states)
                        loss = criterion(predictions.float(), targets)
                    if not torch.isfinite(loss):
                        raise RuntimeError("Non-finite loss; check data scaling and learning rate.")
                    if training:
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
                        optimizer.step()
                total_loss += loss.item() * len(states)
            losses[split] = total_loss / len(loader.dataset)

        history.append({"epoch": epoch, **losses})
        print(f"Epoch {epoch:02d}/{config.epochs}  train={losses['train']:.6f}  val={losses['val']:.6f}")
        if losses["val"] < best_val:
            best_val = losses["val"]
            output.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "config": asdict(config),
                "model_state_dict": model.state_dict(),  # includes normalization buffers
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch,
                "validation_loss": best_val,
                "synthetic_demo": is_demo,
            }, output)
    print(f"Best validation loss: {best_val:.6f}; checkpoint: {output.resolve()}")
    return history


def load_policy(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = ActionMLP(Config(**checkpoint["config"]))
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.to(device).eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, help="Your presplit tensor dataset; omit for synthetic demo")
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    for name in ("hidden_dim", "depth", "batch_size", "epochs"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr must be finite and positive")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("--weight-decay must be finite and nonnegative")
    if not 0 <= args.dropout < 1:
        parser.error("--dropout must be in [0, 1)")
    device_name = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    if device_name == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; check your PyTorch CUDA installation or use --device cpu")
    device = torch.device(device_name)
    output = args.output or Path("runs") / ("policy_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f") + ".pt")
    if output.exists():
        parser.error(f"Output already exists: {output}; choose a new --output path")
    config = Config(**{name: getattr(args, name) for name in (
        "hidden_dim", "depth", "dropout", "batch_size", "epochs", "lr", "weight_decay", "seed"
    )})
    if args.data:
        data = torch.load(args.data, map_location="cpu", weights_only=True)
        print(f"Training on your dataset: {args.data}")
    else:
        data = synthetic_data(config.seed)
        print("SYNTHETIC DEMO: learning a fake input/action relationship; not robot demonstrations.")
    train(config, data, device, output, is_demo=args.data is None)


if __name__ == "__main__":
    main()
