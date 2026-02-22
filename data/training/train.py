from __future__ import annotations

import argparse
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch


PLAN_VARIANTS = ("tumor_focused", "balanced", "oar_sparing")


def _import_training_modules():
    # Supports both:
    # 1) python -m data.training.train
    # 2) cd data/training && python train.py
    try:
        from data.training.data_loader import build_train_val_dataloaders
        from data.training.general_functions import infer_default_data_root
        from data.training.network_functions import ModelConfig, PredictionModel, TrainingConfig
        return build_train_val_dataloaders, infer_default_data_root, ModelConfig, PredictionModel, TrainingConfig
    except ModuleNotFoundError:
        import sys

        project_root = Path(__file__).resolve().parents[2]
        if str(project_root) not in sys.path:
            sys.path.insert(0, str(project_root))

        from data.training.data_loader import build_train_val_dataloaders
        from data.training.general_functions import infer_default_data_root
        from data.training.network_functions import ModelConfig, PredictionModel, TrainingConfig
        return build_train_val_dataloaders, infer_default_data_root, ModelConfig, PredictionModel, TrainingConfig


def set_global_seed(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass
    else:
        torch.backends.cudnn.benchmark = True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the PyTorch OpenKBP dose predictor.")
    parser.add_argument(
        "--data-root",
        type=str,
        default=None,
        help=(
            "Path to OpenKBP split folders. If omitted, defaults to "
            "data/provided_data then data/provided-data."
        ),
    )

    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--cache-in-memory", action="store_true")
    parser.add_argument("--no-random-tradeoff", action="store_true")

    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--scheduler", type=str, default="onecycle", choices=["onecycle", "cosine", "plateau", "none"])
    parser.add_argument("--warmup-pct", type=float, default=0.1)
    parser.add_argument("--plateau-patience", type=int, default=6)
    parser.add_argument("--plateau-factor", type=float, default=0.5)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=1, help="Update batch timing/progress stats every N steps.")
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--early-stopping-patience", type=int, default=16)
    parser.add_argument("--monitor-metric", type=str, default="auto")
    parser.add_argument("--plan-variant", type=str, default="balanced", choices=list(PLAN_VARIANTS))
    parser.add_argument("--oar-dose-threshold", type=float, default=30.0)

    parser.add_argument("--base-channels", type=int, default=28)
    parser.add_argument("--dropout", type=float, default=0.08)
    parser.add_argument("--decoder-dropout", type=float, default=0.15)

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--deterministic", dest="deterministic", action="store_true")
    parser.add_argument("--no-deterministic", dest="deterministic", action="store_false")
    parser.set_defaults(deterministic=True)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None, help="Path to a checkpoint to resume from.")

    parser.add_argument(
        "--run-dir",
        type=str,
        default=str(Path(__file__).resolve().parent / "runs"),
        help="Directory where checkpoints and history are saved.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Optional run subfolder name. Default: timestamp.",
    )
    return parser.parse_args()


def main() -> None:
    (
        build_train_val_dataloaders,
        infer_default_data_root,
        ModelConfig,
        PredictionModel,
        TrainingConfig,
    ) = _import_training_modules()

    args = parse_args()
    set_global_seed(args.seed, deterministic=args.deterministic)

    if args.data_root is None:
        data_root = infer_default_data_root(__file__)
    else:
        data_root = Path(args.data_root)

    run_name = args.run_name or datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run_dir = Path(args.run_dir) / run_name

    print(f"Using data root: {data_root}")
    print(f"Run directory: {run_dir}")
    print(f"Seed: {args.seed}")
    print(f"Deterministic: {args.deterministic}")
    print(f"Plan variant: {args.plan_variant}")

    train_loader, val_loader = build_train_val_dataloaders(
        data_root=data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        cache_in_memory=args.cache_in_memory,
        random_tradeoff_train=not args.no_random_tradeoff,
    )

    model_cfg = ModelConfig(
        base_channels=args.base_channels,
        dropout=args.dropout,
        decoder_dropout=args.decoder_dropout,
    )
    train_cfg = TrainingConfig(
        lr=args.lr,
        min_lr=args.min_lr,
        weight_decay=args.weight_decay,
        num_epochs=args.epochs,
        grad_clip_norm=args.grad_clip,
        grad_accum_steps=max(1, args.grad_accum_steps),
        log_every_n_steps=max(1, args.log_every),
        amp=not args.no_amp,
        scheduler=args.scheduler,
        warmup_pct=args.warmup_pct,
        plateau_patience=max(1, args.plateau_patience),
        plateau_factor=float(args.plateau_factor),
        ema_decay=args.ema_decay,
        early_stopping_patience=args.early_stopping_patience,
        monitor_metric=args.monitor_metric,
        plan_variant=args.plan_variant,
        oar_dose_threshold=args.oar_dose_threshold,
    )

    trainer = PredictionModel.build_default(
        model_config=model_cfg,
        training_config=train_cfg,
        device=args.device,
    )

    if args.resume:
        checkpoint_path = Path(args.resume)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {checkpoint_path}")
        trainer.load_checkpoint(checkpoint_path)
        print(f"Resumed from checkpoint: {checkpoint_path}")
        print(f"Start epoch: {trainer.start_epoch}, global_step: {trainer.global_step}")

    summary = trainer.fit(train_loader=train_loader, val_loader=val_loader, run_dir=run_dir)
    print("Training complete")
    print(f"Best validation loss: {summary['best_val_loss']:.6f}")
    print(f"Best {summary['monitor_metric']}: {summary['best_monitor']:.6f}")
    print(f"Saved to: {summary['run_dir']}")


if __name__ == "__main__":
    main()
