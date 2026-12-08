"""Supervised ALIAS training with a fixed successful-update budget."""

from __future__ import annotations

import argparse
from pathlib import Path
import random

import torch

from .data import TrainingSampler
from .losses import objective
from .runtime import (
    create_model,
    load_checkpoint,
    read_json,
    save_checkpoint,
    seed_runtime,
    write_json,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--resume", help="Resume last.pt with the same configuration and data"
    )
    parser.add_argument("--save-every", type=int, default=1000)
    args = parser.parse_args(argv)
    config = read_json(args.config)
    training = config["training"]
    if training["batch_size"] != 1 or training["updates"] < 1 or args.save_every < 1:
        raise ValueError(
            "Positive update/save budgets and effective batch size one required"
        )
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but is unavailable; use --device cpu explicitly"
        )
    output = Path(args.output)
    if output.exists() and not args.resume:
        raise FileExistsError(
            "Output exists; select a new directory or explicitly resume"
        )
    seed_runtime(training["seed"])
    torch.set_num_threads(4)
    sampler = TrainingSampler(args.manifest, config)
    model = create_model(config, sampler.response, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=training["learning_rate"])
    completed = 0
    if args.resume:
        checkpoint = load_checkpoint(args.resume, device)
        if checkpoint["config"] != config:
            raise ValueError("Resume requires the original configuration")
        model.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        sampler.load_state_dict(checkpoint["sampler"])
        completed = checkpoint["successful_updates"]
        torch.set_rng_state(checkpoint["torch_rng"].cpu())
        random.setstate(checkpoint["python_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all([x.cpu() for x in checkpoint["cuda_rng"]])
    if completed > training["updates"]:
        raise ValueError("Checkpoint exceeds the configured update budget")
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "config.json", config)
    model.train()
    last_loss = None

    def save(name):
        save_checkpoint(
            output / name,
            {
                "format": "alias.checkpoint.v1",
                "config": config,
                "successful_updates": completed,
                "model": model.state_dict(),
                "response": model.obs.response.detach().cpu(),
                "optimizer": optimizer.state_dict(),
                "sampler": sampler.state_dict(),
                "torch_rng": torch.get_rng_state(),
                "python_rng": random.getstate(),
                "cuda_rng": torch.cuda.get_rng_state_all()
                if device.type == "cuda"
                else [],
            },
        )

    while completed < training["updates"]:
        raw = sampler.next_batch()
        batch = {}
        for key in ("target", "lr_hsi", "hr_msi"):
            batch[key] = torch.from_numpy(raw[key]).permute(0, 3, 1, 2).to(device)
        for key in ("region_mask", "lr_region_mask"):
            batch[key] = torch.from_numpy(raw[key]).to(device)
        optimizer.zero_grad(set_to_none=True)
        result = model(batch["lr_hsi"], batch["hr_msi"])
        value, _ = objective(model, result, batch, config["bands"], track="RR")
        if not torch.isfinite(value):
            raise FloatingPointError("Nonfinite loss; update was not counted")
        value.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), training["gradient_clip_norm"], error_if_nonfinite=True
        )
        optimizer.step()
        completed += 1
        last_loss = float(value.detach())
        if completed == 1 or completed % 100 == 0:
            print(
                f"update {completed}/{training['updates']}  loss={last_loss:.7g}",
                flush=True,
            )
        if completed % args.save_every == 0:
            save("last.pt")
    save("last.pt")
    write_json(
        output / "training.json",
        {
            "successful_updates": completed,
            "last_loss": last_loss,
            "checkpoint_selection": "last_successful_update",
        },
    )


if __name__ == "__main__":
    main()
