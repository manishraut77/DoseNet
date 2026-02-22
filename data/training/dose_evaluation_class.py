from __future__ import annotations

from typing import Any

import numpy as np

from .general_functions import ALL_ROIS, OAR_ROIS, TARGET_ROIS, voxel_volume_mm3


class EvaluateDose:
    """OpenKBP-style dose and DVH metric evaluator."""

    def __init__(self):
        self.oar_rois = OAR_ROIS
        self.target_rois = TARGET_ROIS
        self.all_rois = ALL_ROIS

        self.oar_metrics = ("D_0.1_cc", "mean")
        self.target_metrics = ("D_99", "D_95", "D_1")

    @staticmethod
    def _to_numpy(x: Any) -> np.ndarray:
        if hasattr(x, "detach") and hasattr(x, "cpu"):
            return x.detach().cpu().numpy()
        return np.asarray(x)

    @staticmethod
    def _squeeze_dose(dose: np.ndarray) -> np.ndarray:
        dose = np.asarray(dose)
        if dose.ndim == 4 and dose.shape[0] == 1:
            return dose[0]
        return dose

    @staticmethod
    def _squeeze_mask(mask: np.ndarray) -> np.ndarray:
        mask = np.asarray(mask)
        if mask.ndim == 4 and mask.shape[0] == 1:
            return mask[0]
        return mask

    def calculate_metrics(
        self,
        dose: np.ndarray,
        structure_masks: np.ndarray,
        voxel_dimensions: np.ndarray,
    ) -> dict[tuple[str, str], float]:
        dose = self._squeeze_dose(dose)
        masks = np.asarray(structure_masks)
        if masks.ndim != 4:
            raise ValueError("structure_masks must be [C, D, H, W].")

        vv_mm3 = voxel_volume_mm3(voxel_dimensions)
        voxels_in_tenth_cc = max(1, int(round(100.0 / vv_mm3)))

        metrics: dict[tuple[str, str], float] = {}
        for roi_idx, roi_name in enumerate(self.all_rois):
            roi_mask = masks[roi_idx].astype(bool)
            if not roi_mask.any():
                if roi_name in self.oar_rois:
                    metrics[("D_0.1_cc", roi_name)] = np.nan
                    metrics[("mean", roi_name)] = np.nan
                else:
                    metrics[("D_99", roi_name)] = np.nan
                    metrics[("D_95", roi_name)] = np.nan
                    metrics[("D_1", roi_name)] = np.nan
                continue

            roi_dose = dose[roi_mask]
            if roi_name in self.oar_rois:
                frac = max(0.0, 100.0 - (voxels_in_tenth_cc / roi_dose.size) * 100.0)
                metrics[("D_0.1_cc", roi_name)] = float(np.percentile(roi_dose, frac))
                metrics[("mean", roi_name)] = float(roi_dose.mean())
            else:
                metrics[("D_99", roi_name)] = float(np.percentile(roi_dose, 1))
                metrics[("D_95", roi_name)] = float(np.percentile(roi_dose, 5))
                metrics[("D_1", roi_name)] = float(np.percentile(roi_dose, 99))

        return metrics

    @staticmethod
    def calculate_dose_score(
        predicted_dose: np.ndarray,
        reference_dose: np.ndarray,
        possible_dose_mask: np.ndarray,
    ) -> float:
        pred = np.asarray(predicted_dose)
        ref = np.asarray(reference_dose)
        mask = np.asarray(possible_dose_mask) > 0

        pred = np.squeeze(pred)
        ref = np.squeeze(ref)
        mask = np.squeeze(mask)

        denom = mask.sum()
        if denom == 0:
            return np.nan
        return float(np.abs(pred - ref)[mask].mean())

    @staticmethod
    def calculate_dvh_score(
        predicted_metrics: dict[tuple[str, str], float],
        reference_metrics: dict[tuple[str, str], float],
    ) -> float:
        diffs: list[float] = []
        for key, ref_val in reference_metrics.items():
            pred_val = predicted_metrics.get(key, np.nan)
            if np.isnan(ref_val) or np.isnan(pred_val):
                continue
            diffs.append(abs(float(ref_val) - float(pred_val)))

        if not diffs:
            return np.nan
        return float(np.mean(diffs))

    def evaluate_patient(
        self,
        predicted_dose: np.ndarray,
        reference_dose: np.ndarray,
        structure_masks: np.ndarray,
        possible_dose_mask: np.ndarray,
        voxel_dimensions: np.ndarray,
        patient_id: str | None = None,
    ) -> dict[str, Any]:
        pred_metrics = self.calculate_metrics(predicted_dose, structure_masks, voxel_dimensions)
        ref_metrics = self.calculate_metrics(reference_dose, structure_masks, voxel_dimensions)

        dose_score = self.calculate_dose_score(predicted_dose, reference_dose, possible_dose_mask)
        dvh_score = self.calculate_dvh_score(pred_metrics, ref_metrics)

        return {
            "patient_id": patient_id,
            "dose_score": dose_score,
            "dvh_score": dvh_score,
            "predicted_metrics": pred_metrics,
            "reference_metrics": ref_metrics,
        }

    def evaluate_batch(
        self,
        predicted_dose: np.ndarray,
        reference_dose: np.ndarray,
        structure_masks: np.ndarray,
        possible_dose_mask: np.ndarray,
        voxel_dimensions: np.ndarray,
        patient_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        pred = self._to_numpy(predicted_dose)
        ref = self._to_numpy(reference_dose)
        masks = self._to_numpy(structure_masks)
        possible = self._to_numpy(possible_dose_mask)
        vox = self._to_numpy(voxel_dimensions)

        if pred.ndim != 5 or ref.ndim != 5:
            raise ValueError("predicted_dose and reference_dose must have shape [B, 1, D, H, W].")
        if masks.ndim != 5:
            raise ValueError("structure_masks must have shape [B, C, D, H, W].")
        if possible.ndim != 5:
            raise ValueError("possible_dose_mask must have shape [B, 1, D, H, W].")

        batch_size = pred.shape[0]
        if patient_ids is None:
            patient_ids = [None] * batch_size

        per_patient: list[dict[str, Any]] = []
        dose_scores: list[float] = []
        dvh_scores: list[float] = []

        for i in range(batch_size):
            result = self.evaluate_patient(
                predicted_dose=pred[i],
                reference_dose=ref[i],
                structure_masks=masks[i],
                possible_dose_mask=possible[i],
                voxel_dimensions=vox[i],
                patient_id=patient_ids[i],
            )
            per_patient.append(result)
            dose_scores.append(result["dose_score"])
            dvh_scores.append(result["dvh_score"])

        return {
            "dose_score": float(np.nanmean(dose_scores)) if dose_scores else np.nan,
            "dvh_score": float(np.nanmean(dvh_scores)) if dvh_scores else np.nan,
            "per_patient": per_patient,
        }
