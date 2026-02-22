from __future__ import annotations

import json
import math
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, OneCycleLR, ReduceLROnPlateau
from tqdm.auto import tqdm

from .dose_evaluation_class import EvaluateDose
from .general_functions import ALL_ROIS, OAR_ROIS, ensure_dir
from .network_architectures import DosePredictorUNet3D


@dataclass
class TrainingConfig:
    lr: float = 2e-4
    min_lr: float = 1e-6
    weight_decay: float = 1e-4
    num_epochs: int = 80
    grad_clip_norm: float = 1.0
    grad_accum_steps: int = 1
    amp: bool = True
    scheduler: str = "onecycle"  # onecycle | cosine | plateau | none
    warmup_pct: float = 0.1
    plateau_patience: int = 6
    plateau_factor: float = 0.5
    ema_decay: float = 0.999
    early_stopping_patience: int = 16
    monitor_metric: str = "auto"  # auto -> dvh_score if available else val_loss
    maximize_monitor: bool = False
    log_every_n_steps: int = 1

    lambda_masked_l1: float = 1.0
    lambda_target_l1: float = 1.0
    lambda_oar_l1: float = 1.0
    plan_variant: str = "balanced"  # tumor_focused | balanced | oar_sparing
    oar_dose_threshold: float = 30.0

    save_every: int = 1


@dataclass
class ModelConfig:
    roi_channels: int = len(ALL_ROIS)
    base_channels: int = 28
    dropout: float = 0.08
    decoder_dropout: float = 0.15
    condition_dim: int = 2
    use_conditioning: bool = True


class ExponentialMovingAverage:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = float(decay)
        self.shadow: dict[str, torch.Tensor] = {
            name: param.detach().clone()
            for name, param in model.named_parameters()
            if param.requires_grad
        }
        self.backup: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        one_minus_decay = 1.0 - self.decay
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            self.shadow[name].mul_(self.decay).add_(param.detach(), alpha=one_minus_decay)

    @torch.no_grad()
    def apply_shadow(self, model: nn.Module) -> None:
        self.backup = {}
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            self.backup[name] = param.detach().clone()
            param.data.copy_(self.shadow[name])

    @torch.no_grad()
    def restore(self, model: nn.Module) -> None:
        if not self.backup:
            return
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            param.data.copy_(self.backup[name])
        self.backup = {}

    def state_dict(self) -> dict[str, Any]:
        return {
            "decay": self.decay,
            "shadow": {k: v.detach().cpu() for k, v in self.shadow.items()},
        }

    def load_state_dict(self, state: dict[str, Any], model: nn.Module) -> None:
        self.decay = float(state.get("decay", self.decay))
        shadow = state.get("shadow") or {}
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if name in shadow:
                self.shadow[name] = shadow[name].to(param.device, dtype=param.dtype)
            else:
                self.shadow[name] = param.detach().clone()


PLAN_VARIANT_WEIGHTS = {
    "tumor_focused": {"w_dose": 1.0, "w_ptv": 1.8, "w_oar": 0.25},
    "balanced": {"w_dose": 1.0, "w_ptv": 1.0, "w_oar": 0.8},
    "oar_sparing": {"w_dose": 1.0, "w_ptv": 0.9, "w_oar": 1.4},
}
PTV_RX_BY_NAME = {"PTV56": 56.0, "PTV63": 63.0, "PTV70": 70.0}
PTV_INDEX_RX = [(ALL_ROIS.index(name), rx) for name, rx in PTV_RX_BY_NAME.items() if name in ALL_ROIS]
OAR_INDICES = [ALL_ROIS.index(name) for name in OAR_ROIS if name in ALL_ROIS]


def _masked_l1(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    diff = torch.abs(pred - target) * mask
    return diff.sum() / (mask.sum() + 1e-6)


def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (x * mask).sum() / (mask.sum() + 1e-6)


def _plan_weights(config: TrainingConfig, tradeoff_weights: torch.Tensor | None) -> tuple[float, float, float]:
    variant = config.plan_variant.lower().strip()
    if variant not in PLAN_VARIANT_WEIGHTS:
        raise ValueError(
            f"Unknown plan_variant '{config.plan_variant}'. "
            f"Expected one of: {', '.join(PLAN_VARIANT_WEIGHTS)}"
        )

    base = PLAN_VARIANT_WEIGHTS[variant]
    target_mod = 1.0
    oar_mod = 1.0
    if tradeoff_weights is not None:
        # Preserve existing multi-plan behavior by modulating target/OAR emphasis per sampled tradeoff.
        target_alpha = float(tradeoff_weights[:, 0].mean().item())
        oar_alpha = float(tradeoff_weights[:, 1].mean().item())
        target_mod = 0.5 + float(np.clip(target_alpha, 0.0, 1.0))
        oar_mod = 0.5 + float(np.clip(oar_alpha, 0.0, 1.0))

    w_dose = float(config.lambda_masked_l1 * base["w_dose"])
    w_ptv = float(config.lambda_target_l1 * base["w_ptv"] * target_mod)
    w_oar = float(config.lambda_oar_l1 * base["w_oar"] * oar_mod)
    return w_dose, w_ptv, w_oar


def dose_loss(
    pred_dose: torch.Tensor,
    true_dose: torch.Tensor,
    possible_dose_mask: torch.Tensor,
    structure_masks: torch.Tensor,
    tradeoff_weights: torch.Tensor | None,
    config: TrainingConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    masked_l1 = _masked_l1(pred_dose, true_dose, possible_dose_mask)

    ptv_underdose = pred_dose.new_tensor(0.0)
    for ptv_index, rx in PTV_INDEX_RX:
        ptv_mask = structure_masks[:, ptv_index : ptv_index + 1]
        underdose = torch.relu(float(rx) - pred_dose)
        ptv_underdose = ptv_underdose + _masked_mean(underdose, ptv_mask)
    ptv_underdose = ptv_underdose / max(len(PTV_INDEX_RX), 1)

    oar_penalty = pred_dose.new_tensor(0.0)
    oar_excess_sq = torch.square(torch.relu(pred_dose - float(config.oar_dose_threshold)))
    for oar_index in OAR_INDICES:
        oar_mask = structure_masks[:, oar_index : oar_index + 1]
        oar_penalty = oar_penalty + _masked_mean(oar_excess_sq, oar_mask)
    oar_penalty = oar_penalty / max(len(OAR_INDICES), 1)

    w_dose, w_ptv, w_oar = _plan_weights(config, tradeoff_weights=tradeoff_weights)
    total = w_dose * masked_l1 + w_ptv * ptv_underdose + w_oar * oar_penalty

    stats = {
        "loss": float(total.item()),
        "masked_l1": float(masked_l1.item()),
        "ptv_underdose": float(ptv_underdose.item()),
        "oar_penalty": float(oar_penalty.item()),
        "w_dose": w_dose,
        "w_ptv": w_ptv,
        "w_oar": w_oar,
    }
    return total, stats


class PredictionModel:
    """Training/inference wrapper for the PyTorch dose predictor."""

    def __init__(
        self,
        model: nn.Module,
        config: TrainingConfig,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: Any | None = None,
        device: str | torch.device | None = None,
    ):
        self.model = model
        self.config = config
        self.scheduler = scheduler

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model.to(self.device)

        self.optimizer = optimizer or AdamW(
            self.model.parameters(),
            lr=config.lr,
            weight_decay=config.weight_decay,
        )

        self.amp_enabled = bool(config.amp and self.device.type == "cuda")
        self.scaler = GradScaler(device=self.device.type, enabled=self.amp_enabled)

        self.scheduler_mode = config.scheduler.lower().strip()
        if self.scheduler_mode not in {"none", "onecycle", "cosine", "plateau"}:
            raise ValueError("scheduler must be one of: none, onecycle, cosine, plateau")
        self._pending_scheduler_state: dict[str, Any] | None = None

        self.evaluator = EvaluateDose()
        self.grad_accum_steps = max(1, int(config.grad_accum_steps))

        self.ema: ExponentialMovingAverage | None = None
        if 0.0 < config.ema_decay < 1.0:
            self.ema = ExponentialMovingAverage(self.model, decay=config.ema_decay)

        self.start_epoch = 0
        self.global_step = 0
        self.best_val_loss = float("inf")
        self.best_monitor = -float("inf") if config.maximize_monitor else float("inf")
        self.active_monitor_metric = "val_loss"

    @classmethod
    def build_default(
        cls,
        model_config: ModelConfig | None = None,
        training_config: TrainingConfig | None = None,
        device: str | torch.device | None = None,
    ) -> "PredictionModel":
        model_cfg = model_config or ModelConfig()
        train_cfg = training_config or TrainingConfig()

        model = DosePredictorUNet3D(
            roi_channels=model_cfg.roi_channels,
            base_channels=model_cfg.base_channels,
            dropout=model_cfg.dropout,
            decoder_dropout=model_cfg.decoder_dropout,
            condition_dim=model_cfg.condition_dim,
            use_conditioning=model_cfg.use_conditioning,
        )
        return cls(model=model, config=train_cfg, device=device)

    def _move_batch_to_device(self, batch: dict[str, Any]) -> dict[str, Any]:
        moved: dict[str, Any] = {}
        for key, value in batch.items():
            if torch.is_tensor(value):
                moved[key] = value.to(self.device, non_blocking=True)
            else:
                moved[key] = value
        return moved

    def _predict_batch(self, batch: dict[str, Any]) -> torch.Tensor:
        condition = batch.get("tradeoff_weights")
        pred = self.model(batch["ct"], batch["structure_masks"], condition=condition)
        pred = pred * batch["possible_dose_mask"]
        return pred

    @contextmanager
    def _ema_scope(self, enabled: bool = True):
        use_ema = bool(enabled and self.ema is not None)
        if use_ema:
            assert self.ema is not None
            self.ema.apply_shadow(self.model)
        try:
            yield
        finally:
            if use_ema:
                assert self.ema is not None
                self.ema.restore(self.model)

    def _configure_scheduler(self, train_loader: torch.utils.data.DataLoader) -> None:
        if self.scheduler_mode == "none":
            self.scheduler = None
            return

        steps_per_epoch = max(1, math.ceil(len(train_loader) / self.grad_accum_steps))

        if self.scheduler_mode == "onecycle":
            total_steps = max(steps_per_epoch * self.config.num_epochs, 1)
            final_div = max(self.config.lr / max(self.config.min_lr, 1e-12), 1.0)
            self.scheduler = OneCycleLR(
                self.optimizer,
                max_lr=self.config.lr,
                total_steps=total_steps,
                pct_start=float(np.clip(self.config.warmup_pct, 0.01, 0.8)),
                anneal_strategy="cos",
                div_factor=10.0,
                final_div_factor=final_div,
                last_epoch=self.global_step - 1,
            )
        elif self.scheduler_mode == "cosine":
            # Epoch-level cosine schedule.
            self.scheduler = CosineAnnealingLR(
                self.optimizer,
                T_max=max(self.config.num_epochs, 1),
                eta_min=self.config.min_lr,
                last_epoch=self.start_epoch - 1,
            )
        else:
            self.scheduler = ReduceLROnPlateau(
                self.optimizer,
                mode="min",
                factor=float(self.config.plateau_factor),
                patience=max(1, int(self.config.plateau_patience)),
                min_lr=self.config.min_lr,
            )

        if self.scheduler is not None and self._pending_scheduler_state is not None:
            try:
                self.scheduler.load_state_dict(self._pending_scheduler_state)
            except Exception:
                # Fall back to fresh scheduler if state load is incompatible with a new config.
                pass
            self._pending_scheduler_state = None

    def _scheduler_step_batch(self) -> None:
        if self.scheduler is not None and self.scheduler_mode == "onecycle":
            self.scheduler.step()

    def _scheduler_step_epoch(self, metric: float | None = None) -> None:
        if self.scheduler is not None and self.scheduler_mode == "cosine":
            self.scheduler.step()
        elif self.scheduler is not None and self.scheduler_mode == "plateau":
            plateau_metric = metric if metric is not None else float("inf")
            self.scheduler.step(plateau_metric)

    def _current_lr(self) -> float:
        return float(self.optimizer.param_groups[0]["lr"])

    @contextmanager
    def _autocast_scope(self):
        if self.amp_enabled:
            with autocast("cuda", enabled=True):
                yield
        else:
            yield

    @staticmethod
    def _format_seconds(seconds: float) -> str:
        if not math.isfinite(seconds) or seconds < 0:
            return "--:--"
        total = int(round(seconds))
        hours, remainder = divmod(total, 3600)
        minutes, secs = divmod(remainder, 60)
        if hours > 0:
            return f"{hours:02d}:{minutes:02d}:{secs:02d}"
        return f"{minutes:02d}:{secs:02d}"

    def _improved(self, current: float) -> bool:
        if self.config.maximize_monitor:
            return current > self.best_monitor
        return current < self.best_monitor

    def _resolve_monitor_metric(self, epoch_log: dict[str, float]) -> str:
        requested = self.config.monitor_metric.lower().strip()
        if requested == "auto":
            dvh = epoch_log.get("dvh_score", np.nan)
            if np.isfinite(dvh):
                return "dvh_score"
            return "val_loss"
        return requested

    def train_one_epoch(
        self,
        train_loader: torch.utils.data.DataLoader,
        epoch: int | None = None,
        total_epochs: int | None = None,
    ) -> dict[str, float]:
        self.model.train()

        running = {
            "loss": 0.0,
            "masked_l1": 0.0,
            "ptv_underdose": 0.0,
            "oar_penalty": 0.0,
        }
        steps = 0

        epoch_start = time.perf_counter()
        cumulative_batch_time = 0.0
        total_batches = max(len(train_loader), 1)
        desc = "train"
        if epoch is not None and total_epochs is not None:
            desc = f"train {epoch}/{total_epochs}"

        self.optimizer.zero_grad(set_to_none=True)
        progress = tqdm(train_loader, desc=desc, leave=False, dynamic_ncols=True)
        for step_idx, batch in enumerate(progress, start=1):
            batch_start = time.perf_counter()
            batch = self._move_batch_to_device(batch)

            with self._autocast_scope():
                pred_dose = self._predict_batch(batch)
                total_loss, stats = dose_loss(
                    pred_dose=pred_dose,
                    true_dose=batch["dose"],
                    possible_dose_mask=batch["possible_dose_mask"],
                    structure_masks=batch["structure_masks"],
                    tradeoff_weights=batch.get("tradeoff_weights"),
                    config=self.config,
                )
                loss_for_backward = total_loss / self.grad_accum_steps

            if self.amp_enabled:
                self.scaler.scale(loss_for_backward).backward()
            else:
                loss_for_backward.backward()

            should_step = (step_idx % self.grad_accum_steps == 0) or (step_idx == len(train_loader))
            if should_step:
                if self.amp_enabled:
                    self.scaler.unscale_(self.optimizer)
                    if self.config.grad_clip_norm > 0:
                        nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip_norm)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    if self.config.grad_clip_norm > 0:
                        nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip_norm)
                    self.optimizer.step()

                if self.ema is not None:
                    self.ema.update(self.model)

                self.optimizer.zero_grad(set_to_none=True)
                self.global_step += 1
                self._scheduler_step_batch()

            steps += 1
            for k in running:
                running[k] += stats[k]

            batch_time = time.perf_counter() - batch_start
            cumulative_batch_time += batch_time
            avg_batch_time = cumulative_batch_time / steps
            remaining_batches = max(total_batches - step_idx, 0)
            epoch_eta = remaining_batches * avg_batch_time
            epoch_elapsed = time.perf_counter() - epoch_start

            if step_idx % max(1, self.config.log_every_n_steps) == 0 or step_idx == total_batches:
                progress.set_postfix(
                    step=f"{step_idx}/{total_batches}",
                    loss=f"{stats['loss']:.4f}",
                    lr=f"{self._current_lr():.2e}",
                    batch=f"{batch_time:.2f}s",
                    avg_batch=f"{avg_batch_time:.2f}s",
                    epoch_elapsed=self._format_seconds(epoch_elapsed),
                    epoch_eta=self._format_seconds(epoch_eta),
                )

        out = {k: v / max(steps, 1) for k, v in running.items()}
        out["train_epoch_time_sec"] = time.perf_counter() - epoch_start
        out["train_avg_batch_time_sec"] = cumulative_batch_time / max(steps, 1)
        return out

    @torch.no_grad()
    def validate(
        self,
        val_loader: torch.utils.data.DataLoader,
        compute_metrics: bool = True,
        use_ema: bool = True,
    ) -> dict[str, float]:
        self.model.eval()

        running_loss = 0.0
        running_steps = 0
        dose_scores: list[float] = []
        dvh_scores: list[float] = []
        total_batches = max(len(val_loader), 1)
        val_start = time.perf_counter()
        cumulative_batch_time = 0.0

        with self._ema_scope(enabled=use_ema):
            progress = tqdm(val_loader, desc="val", leave=False, dynamic_ncols=True)
            for step_idx, batch in enumerate(progress, start=1):
                batch_start = time.perf_counter()
                batch = self._move_batch_to_device(batch)

                pred_dose = self._predict_batch(batch)
                total_loss, _ = dose_loss(
                    pred_dose=pred_dose,
                    true_dose=batch["dose"],
                    possible_dose_mask=batch["possible_dose_mask"],
                    structure_masks=batch["structure_masks"],
                    tradeoff_weights=batch.get("tradeoff_weights"),
                    config=self.config,
                )

                running_loss += float(total_loss.item())
                running_steps += 1

                if compute_metrics:
                    eval_result = self.evaluator.evaluate_batch(
                        predicted_dose=pred_dose,
                        reference_dose=batch["dose"],
                        structure_masks=batch["structure_masks"],
                        possible_dose_mask=batch["possible_dose_mask"],
                        voxel_dimensions=batch["voxel_dimensions"],
                        patient_ids=batch.get("patient_id"),
                    )
                    dose_scores.append(eval_result["dose_score"])
                    dvh_scores.append(eval_result["dvh_score"])

                batch_time = time.perf_counter() - batch_start
                cumulative_batch_time += batch_time
                avg_batch_time = cumulative_batch_time / step_idx
                remaining_batches = max(total_batches - step_idx, 0)
                eta = remaining_batches * avg_batch_time
                progress.set_postfix(
                    step=f"{step_idx}/{total_batches}",
                    val_loss=f"{float(total_loss.item()):.4f}",
                    batch=f"{batch_time:.2f}s",
                    avg_batch=f"{avg_batch_time:.2f}s",
                    eta=self._format_seconds(eta),
                )

        out = {"val_loss": running_loss / max(running_steps, 1)}
        out["val_time_sec"] = time.perf_counter() - val_start
        out["val_avg_batch_time_sec"] = cumulative_batch_time / max(running_steps, 1)
        if compute_metrics and dose_scores:
            out["dose_score"] = float(np.nanmean(dose_scores))
            out["dvh_score"] = float(np.nanmean(dvh_scores))
        return out

    def save_checkpoint(
        self,
        checkpoint_path: str | Path,
        epoch: int,
        best_val_loss: float | None = None,
        extra_state: dict[str, Any] | None = None,
    ) -> Path:
        checkpoint_path = Path(checkpoint_path)
        ensure_dir(checkpoint_path.parent)

        state = {
            "epoch": epoch,
            "global_step": self.global_step,
            "best_val_loss": self.best_val_loss if best_val_loss is None else best_val_loss,
            "best_monitor": self.best_monitor,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scaler_state_dict": self.scaler.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler is not None else None,
            "ema_state_dict": self.ema.state_dict() if self.ema is not None else None,
            "config": asdict(self.config),
            "extra_state": extra_state or {},
        }
        torch.save(state, checkpoint_path)
        return checkpoint_path

    def load_checkpoint(self, checkpoint_path: str | Path) -> dict[str, Any]:
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        if checkpoint.get("scaler_state_dict"):
            self.scaler.load_state_dict(checkpoint["scaler_state_dict"])

        self.start_epoch = int(checkpoint.get("epoch", 0))
        self.global_step = int(checkpoint.get("global_step", 0))
        self.best_val_loss = float(checkpoint.get("best_val_loss", float("inf")))
        self.best_monitor = float(
            checkpoint.get(
                "best_monitor",
                -float("inf") if self.config.maximize_monitor else float("inf"),
            )
        )

        if self.ema is not None and checkpoint.get("ema_state_dict"):
            self.ema.load_state_dict(checkpoint["ema_state_dict"], model=self.model)

        if checkpoint.get("scheduler_state_dict"):
            if self.scheduler is not None:
                self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            else:
                self._pending_scheduler_state = checkpoint["scheduler_state_dict"]

        return checkpoint

    def fit(
        self,
        train_loader: torch.utils.data.DataLoader,
        val_loader: torch.utils.data.DataLoader | None,
        run_dir: str | Path,
    ) -> dict[str, Any]:
        run_dir = ensure_dir(run_dir)
        ckpt_dir = ensure_dir(run_dir / "checkpoints")

        with (run_dir / "training_config.json").open("w", encoding="utf-8") as f:
            json.dump(asdict(self.config), f, indent=2)

        self._configure_scheduler(train_loader)

        history: list[dict[str, Any]] = []
        start_epoch = self.start_epoch
        non_improve_epochs = 0
        fit_start = time.perf_counter()

        for epoch in range(start_epoch + 1, self.config.num_epochs + 1):
            epoch_start = time.perf_counter()
            train_stats = self.train_one_epoch(
                train_loader,
                epoch=epoch,
                total_epochs=self.config.num_epochs,
            )

            val_stats: dict[str, float] = {}
            if val_loader is not None:
                val_stats = self.validate(val_loader, compute_metrics=True, use_ema=True)
                current_val_loss = float(val_stats["val_loss"])
            else:
                current_val_loss = float(train_stats["loss"])

            self._scheduler_step_epoch(metric=current_val_loss)

            epoch_log = {
                "epoch": epoch,
                "lr": self._current_lr(),
                **train_stats,
                **val_stats,
            }
            history.append(epoch_log)

            if epoch % self.config.save_every == 0:
                self.save_checkpoint(ckpt_dir / f"epoch_{epoch}.pt", epoch=epoch)

            if current_val_loss < self.best_val_loss:
                self.best_val_loss = current_val_loss

            monitor_metric = self._resolve_monitor_metric(epoch_log)
            self.active_monitor_metric = monitor_metric
            monitor_value = float(epoch_log.get(monitor_metric, current_val_loss))
            if self._improved(monitor_value):
                self.best_monitor = monitor_value
                non_improve_epochs = 0
                self.save_checkpoint(
                    ckpt_dir / "best.pt",
                    epoch=epoch,
                    best_val_loss=self.best_val_loss,
                    extra_state={
                        "history_length": len(history),
                        "monitor_metric": monitor_metric,
                        "monitor_value": monitor_value,
                    },
                )
            else:
                non_improve_epochs += 1

            self.save_checkpoint(ckpt_dir / "latest.pt", epoch=epoch, best_val_loss=self.best_val_loss)

            epoch_time = time.perf_counter() - epoch_start
            elapsed = time.perf_counter() - fit_start
            epochs_done = epoch - start_epoch
            avg_epoch_time = elapsed / max(epochs_done, 1)
            epochs_remaining = max(self.config.num_epochs - epoch, 0)
            remaining_eta = epochs_remaining * avg_epoch_time

            train_msg = (
                f"[Epoch {epoch}/{self.config.num_epochs}]"
                f" lr={self._current_lr():.2e}"
                f" train_loss={train_stats['loss']:.4f}"
                f" train_epoch_time={self._format_seconds(train_stats.get('train_epoch_time_sec', epoch_time))}"
                f" train_batch_avg={train_stats.get('train_avg_batch_time_sec', 0.0):.2f}s"
            )
            if val_stats:
                val_msg = (
                    f" val_loss={val_stats['val_loss']:.4f}"
                    f" dose_score={val_stats.get('dose_score', np.nan):.4f}"
                    f" dvh_score={val_stats.get('dvh_score', np.nan):.4f}"
                    f" val_time={self._format_seconds(val_stats.get('val_time_sec', 0.0))}"
                    f" val_batch_avg={val_stats.get('val_avg_batch_time_sec', 0.0):.2f}s"
                )
                time_msg = (
                    f" total_elapsed={self._format_seconds(elapsed)}"
                    f" total_eta={self._format_seconds(remaining_eta)}"
                )
                print(train_msg + val_msg + time_msg)
            else:
                time_msg = (
                    f" total_elapsed={self._format_seconds(elapsed)}"
                    f" total_eta={self._format_seconds(remaining_eta)}"
                )
                print(train_msg + time_msg)

            if self.config.early_stopping_patience > 0 and non_improve_epochs >= self.config.early_stopping_patience:
                print(
                    "Early stopping triggered: "
                    f"no improvement in {monitor_metric} for "
                    f"{non_improve_epochs} epochs."
                )
                break

        with (run_dir / "history.json").open("w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        return {
            "best_val_loss": self.best_val_loss,
            "best_monitor": self.best_monitor,
            "monitor_metric": self.active_monitor_metric,
            "history": history,
            "run_dir": str(run_dir),
        }
