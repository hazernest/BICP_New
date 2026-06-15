"""EfficientAD-style student-teacher anomaly detection engine.

Architecture
------------
* Teacher  — frozen pretrained ResNet-18 encoder (up to layer2).
             Output: (B, 128, H/8, W/8) — ImageNet-pretrained, never updated.
* Student  — small trainable CNN with the same output shape.
             Trained with MSE loss to mimic the teacher on *good* images only.

At inference the per-channel squared distance between normalised teacher
and student feature maps is upsampled to the original ROI crop size and
used as the per-pixel anomaly score.

Dependencies
------------
  torch, torchvision  (CPU-only is fine for this model size)
  Install:  pip install torch torchvision
"""

from __future__ import annotations

import os
import ssl
import certifi

# Fix macOS SSL certificate verification for model downloads
os.environ.setdefault("SSL_CERT_FILE", certifi.where())
os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())
ssl._create_default_https_context = ssl.create_default_context

from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np

# ── optional torch import ─────────────────────────────────────────────
_TORCH_OK = False
_TORCH_IMPORT_ERROR: Optional[BaseException] = None
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torchvision import models as _tv_models
    _TORCH_OK = True
except (ImportError, OSError) as exc:
    _TORCH_IMPORT_ERROR = exc


# ─────────────────────────────────────────────────────────────────────
# Network definitions  (only created when torch is available)
# ─────────────────────────────────────────────────────────────────────

if _TORCH_OK:

    class _Teacher(nn.Module):
        """Frozen ResNet-18 encoder up to layer2.

        Input : (B, 3, H, W) — ImageNet-normalised float32
        Output: (B, 128, H/8, W/8)
        """

        def __init__(self) -> None:
            super().__init__()
            base = _tv_models.resnet18(
                weights=_tv_models.ResNet18_Weights.DEFAULT
            )
            self.enc = nn.Sequential(
                base.conv1, base.bn1, base.relu, base.maxpool,
                base.layer1,   # → (B,  64, H/4, W/4)
                base.layer2,   # → (B, 128, H/8, W/8)
            )
            for p in self.parameters():
                p.requires_grad_(False)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            return self.enc(x)

    class _Student(nn.Module):
        """Small trainable CNN that mirrors the teacher's output shape.

        Input : (B, 3, H, W) — ImageNet-normalised float32
        Output: (B, 128, H/8, W/8)
        """

        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(
                # ── block 1 (stride 1) ────────────────────────────
                nn.Conv2d(3,   32,  3, padding=1),
                nn.BatchNorm2d(32),  nn.ReLU(inplace=True),
                nn.Conv2d(32,  64,  3, padding=1),
                nn.BatchNorm2d(64),  nn.ReLU(inplace=True),
                # ── block 2 (stride 2 → /2) ───────────────────────
                nn.Conv2d(64,  64,  3, stride=2, padding=1),
                nn.BatchNorm2d(64),  nn.ReLU(inplace=True),
                nn.Conv2d(64,  128, 3, padding=1),
                nn.BatchNorm2d(128), nn.ReLU(inplace=True),
                # ── block 3 (stride 2 → /4) ───────────────────────
                nn.Conv2d(128, 128, 3, stride=2, padding=1),
                nn.BatchNorm2d(128), nn.ReLU(inplace=True),
                nn.Conv2d(128, 128, 3, padding=1),
                nn.BatchNorm2d(128), nn.ReLU(inplace=True),
                # ── block 4 (stride 2 → /8) — linear output ───────
                nn.Conv2d(128, 128, 3, stride=2, padding=1),
            )

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            return self.net(x)


# ─────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────

def torch_available() -> bool:
    """Return True when torch/torchvision are importable."""
    return _TORCH_OK


def torch_import_error() -> Optional[str]:
    """Return the torch/torchvision import failure message if any."""
    if _TORCH_IMPORT_ERROR is None:
        return None
    return str(_TORCH_IMPORT_ERROR)


class EfficientADEngine:
    """Lightweight EfficientAD-style student-teacher anomaly detector.

    Typical workflow
    ----------------
    >>> engine = EfficientADEngine()
    >>> for crop in good_roi_crops:
    ...     engine.add_crop(crop)               # BGR ndarray
    >>> engine.train(n_epochs=50)               # fit student ≈ teacher
    >>> amap, score, fail = engine.predict(test_crop, threshold=0.5)
    >>> engine.save("model.pt")                 # persist between sessions

    Attributes (read-only)
    ----------------------
    trained      : bool   — True after train() succeeds
    n_crops      : int    — number of stored training crops
    device_name  : str    — 'cuda' or 'cpu'
    n_crops_trained : int — crops used in the last successful train()
    n_epochs_done   : int — epochs run in the last successful train()
    """

    INPUT_SIZE = 256     # all crops are resized to this square before processing
    MIN_IMAGES = 5       # minimum good crops required before training

    _MEAN = (0.485, 0.456, 0.406)   # ImageNet normalisation
    _STD  = (0.229, 0.224, 0.225)

    # ── construction ─────────────────────────────────────────────────

    def __init__(self) -> None:
        if not _TORCH_OK:
            detail = torch_import_error()
            if detail:
                detail = f"\nDetails: {detail}"
            else:
                detail = ""
            raise RuntimeError(
                "torch / torchvision not installed.\n"
                "Run:  pip install torch torchvision"
                f"{detail}"
            )
        if torch.cuda.is_available():
            self._device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self._device = torch.device("mps")
        else:
            self._device = torch.device("cpu")
        self._teacher:   Optional["_Teacher"]      = None
        self._student:   Optional["_Student"]      = None
        self._feat_mean: Optional["torch.Tensor"]  = None
        self._feat_std:  Optional["torch.Tensor"]  = None

        self._trained:         bool = False
        self._n_crops_trained: int  = 0
        self._n_epochs_done:   int  = 0
        self._crops: List[np.ndarray] = []   # BGR uint8, any size ≥ 32 px

        # Calibration stats (set after training, used in predict())
        self._ok_score_ref: Optional[float] = None   # mean raw OK MSE at best epoch
        self._ng_score_ref: Optional[float] = None   # mean raw NG MSE at best epoch (or None)

        # Global heatmap normalization bounds (pixel-level, set after training)
        self._amap_low:  Optional[float] = None   # 1st-pct of OK pixel MSE values
        self._amap_high: Optional[float] = None   # 99th-pct of NG (or 3× OK) pixel MSE values

    # ── read-only properties ─────────────────────────────────────────

    @property
    def trained(self) -> bool:
        return self._trained

    @property
    def n_crops(self) -> int:
        return len(self._crops)

    @property
    def n_crops_trained(self) -> int:
        return self._n_crops_trained

    @property
    def n_epochs_done(self) -> int:
        return self._n_epochs_done

    @property
    def device_name(self) -> str:
        return str(self._device)

    # ── data management ──────────────────────────────────────────────

    def add_crop(self, crop_bgr: np.ndarray) -> None:
        """Append one good-sample ROI crop (BGR ndarray, any size ≥ 32 px).

        Marks the engine as *untrained* so the next train() uses the
        updated dataset.
        """
        if crop_bgr is None or crop_bgr.size == 0:
            return
        self._crops.append(crop_bgr.copy())
        self._trained = False

    def clear_crops(self) -> None:
        """Remove all stored crops and reset the model to an untrained state."""
        self._crops.clear()
        self._trained      = False
        self._teacher      = None
        self._student      = None
        self._feat_mean    = None
        self._feat_std     = None
        self._ok_score_ref = None
        self._ng_score_ref = None

    # ── training ─────────────────────────────────────────────────────

    def train(
        self,
        n_epochs: int = 50,
        lr: float = 1e-3,
        progress_cb: Optional[Callable[[int, int], None]] = None,
    ) -> None:
        """Fit the student to mimic the teacher on all stored good crops.

        Parameters
        ----------
        n_epochs    : number of full-dataset passes
        lr          : Adam learning rate
        progress_cb : optional callable(epoch_done: int, total: int)
                      called after every epoch — use to update a progress bar
        """
        if len(self._crops) < self.MIN_IMAGES:
            raise ValueError(
                f"Need ≥ {self.MIN_IMAGES} good crops; "
                f"have {len(self._crops)}."
            )

        # Build / reset networks
        self._teacher = _Teacher().to(self._device).eval()
        self._student = _Student().to(self._device)

        tensors = [
            self._preprocess(c).to(self._device) for c in self._crops
        ]

        # ── compute teacher feature normalisation stats ───────────
        with torch.no_grad():
            all_feats = torch.cat(
                [self._teacher(t) for t in tensors], dim=0
            )   # (N, 128, H, W)
        self._feat_mean = all_feats.mean(dim=(0, 2, 3), keepdim=True).detach()
        self._feat_std  = (
            all_feats.std(dim=(0, 2, 3), keepdim=True) + 1e-6
        ).detach()

        # ── train student via MSE on normalised teacher features ──
        optimizer = optim.Adam(self._student.parameters(), lr=lr)
        criterion = nn.MSELoss()

        for epoch in range(n_epochs):
            self._student.train()
            for t in tensors:
                optimizer.zero_grad()
                with torch.no_grad():
                    t_feat = (
                        (self._teacher(t) - self._feat_mean) / self._feat_std
                    )
                s_feat = (
                    (self._student(t) - self._feat_mean) / self._feat_std
                )
                loss = criterion(s_feat, t_feat)
                loss.backward()
                optimizer.step()
            if progress_cb is not None:
                progress_cb(epoch + 1, n_epochs)

        self._student.eval()
        self._trained         = True
        self._n_crops_trained = len(self._crops)
        self._n_epochs_done   = n_epochs

        # Calibrate quality score on OK training crops (no NG available here)
        self._ok_score_ref, self._ng_score_ref = self._compute_calibration_refs(tensors)

    def train_continuous(
        self,
        lr: float = 1e-3,
        stop_flag: Callable[[], bool] = lambda: False,
        epoch_cb: Optional[Callable[
            [int, float, float, int, "Optional[np.ndarray]", float, float, int], None
        ]] = None,
        patience: int = 20,
        deviation_factor: float = 0.05,
        ng_crops: Optional[List[np.ndarray]] = None,
    ) -> Tuple[dict, float, int]:
        """Train indefinitely, evaluating accuracy after every epoch.

        Stops automatically when:
        - ``stop_flag()`` returns True  (user early stop)
        - No accuracy improvement for ``patience`` consecutive epochs
        - Current accuracy drops more than ``deviation_factor`` below the
          best accuracy seen so far

        When *ng_crops* are provided the training metric switches to an
        OK/NG **separation score**: the normalised raw MSE distance of NG
        images minus the normalised raw MSE distance of OK images, clipped
        to [0, 1].  A score of 1 means the model perfectly separates good
        from bad; 0 means it cannot tell them apart.  Higher is always better.

        Without NG crops the metric is ``1 − mean_anomaly_score`` on the
        good-image bank (higher = student more faithfully mimics teacher).

        Parameters
        ----------
        lr               : Adam learning rate
        stop_flag        : callable → bool; returns True to request stop
        epoch_cb         : called after every epoch with
                           (epoch, mean_quality, best_quality, best_epoch,
                            overlay_bgr, ok_quality, ng_quality)
                           where *overlay_bgr* is a heatmap of the first
                           reference crop (BGR ndarray) or None,
                           *ok_quality* is OK reconstruction quality [0,1],
                           *ng_quality* is NG anomaly level [0,1],
                           *ok_pass_count* is the number of OK crops whose
                           per-image reconstruction quality is ≥ 90%
        patience         : consecutive epochs without improvement before stop
        deviation_factor : fractional drop from best score that auto-stops
        ng_crops         : optional list of NG (defective) BGR ndarrays used
                           only for validation scoring, not for training

        Returns
        -------
        best_state_dict : CPU state dict of the student at the best epoch
        best_quality    : best separation (or ok-quality) score reached
        best_epoch      : epoch number of best_quality
        """
        if len(self._crops) < self.MIN_IMAGES:
            raise ValueError(
                f"Need ≥ {self.MIN_IMAGES} good crops; "
                f"have {len(self._crops)}."
            )

        # Build / reset networks
        self._teacher = _Teacher().to(self._device).eval()
        self._student = _Student().to(self._device)

        tensors = [
            self._preprocess(c).to(self._device) for c in self._crops
        ]

        # Pre-process NG validation tensors (not used for gradient updates)
        ng_tensors = []
        if ng_crops:
            ng_tensors = [
                self._preprocess(c).to(self._device) for c in ng_crops
            ]

        # Compute teacher feature normalisation stats once
        with torch.no_grad():
            all_feats = torch.cat(
                [self._teacher(t) for t in tensors], dim=0
            )
        self._feat_mean = all_feats.mean(dim=(0, 2, 3), keepdim=True).detach()
        self._feat_std  = (
            all_feats.std(dim=(0, 2, 3), keepdim=True) + 1e-6
        ).detach()

        optimizer = optim.Adam(self._student.parameters(), lr=lr)
        criterion = nn.MSELoss()

        best_quality:  float = 0.0        # higher is better
        best_epoch:    int   = 0
        best_state:    Optional[dict] = None
        best_ok_ref:   float = 0.0
        best_ng_ref:   Optional[float] = None
        no_improve:    int   = 0
        epoch:         int   = 0
        ng_raw:        List[float] = []   # kept in scope for both branches

        while not stop_flag():
            epoch += 1

            # ── train one epoch (OK crops only) ──────────────────────
            self._student.train()
            for t in tensors:
                optimizer.zero_grad()
                with torch.no_grad():
                    t_feat = (self._teacher(t) - self._feat_mean) / self._feat_std
                s_feat = (self._student(t) - self._feat_mean) / self._feat_std
                loss = criterion(s_feat, t_feat)
                loss.backward()
                optimizer.step()

            # ── evaluate ─────────────────────────────────────────────
            self._student.eval()
            amap_list: List[np.ndarray] = []
            ok_raw:    List[float]      = []
            with torch.no_grad():
                for t in tensors:
                    t_feat = (self._teacher(t) - self._feat_mean) / self._feat_std
                    s_feat = (self._student(t) - self._feat_mean) / self._feat_std
                    dist = (t_feat - s_feat).pow(2).mean(dim=1).squeeze(0)
                    d_np = dist.cpu().numpy()
                    ok_raw.append(float(d_np.mean()))
                    d_min, d_max = float(d_np.min()), float(d_np.max())
                    amap_list.append((d_np - d_min) / (d_max - d_min + 1e-8))

            overlay = self._build_eval_grid(amap_list)

            if ng_tensors:
                # ── separation score (OK vs NG, globally normalised) ──
                ng_raw = []
                with torch.no_grad():
                    for t in ng_tensors:
                        t_feat = (self._teacher(t) - self._feat_mean) / self._feat_std
                        s_feat = (self._student(t) - self._feat_mean) / self._feat_std
                        dist = (t_feat - s_feat).pow(2).mean(dim=1).squeeze(0)
                        ng_raw.append(float(dist.cpu().numpy().mean()))

                all_raw = ok_raw + ng_raw
                g_min   = float(np.min(all_raw))
                g_max   = float(np.max(all_raw))
                rng     = g_max - g_min + 1e-8
                ok_norm = (float(np.mean(ok_raw)) - g_min) / rng   # [0,1], low=good
                ng_norm = (float(np.mean(ng_raw)) - g_min) / rng   # [0,1], high=good
                ok_quality  = 1.0 - ok_norm
                ng_quality  = ng_norm
                mean_quality = float(np.clip(ng_norm - ok_norm, 0.0, 1.0))
            else:
                # ── quality on reference crops (no NG) ───────────────
                mean_quality = 1.0 - float(np.mean([a.mean() for a in amap_list]))
                ok_quality   = mean_quality
                ng_quality   = 0.0
                ng_raw       = []

            # ── per-image reconstruction quality for OK crops (90% rule) ──────
            # Each crop's per-image-normalised quality: approaches 1.0 as the
            # student learns to reconstruct that exact image faithfully.
            ok_per_crop   = [1.0 - float(a.mean()) for a in amap_list]
            ok_pass_count = int(sum(1 for q in ok_per_crop if q >= 0.9))
            ok_all_pass   = ok_pass_count == len(ok_per_crop)
            # ── track best ───────────────────────────────────────────
            if mean_quality > best_quality:
                best_quality = mean_quality
                best_epoch   = epoch
                best_state   = {
                    k: v.cpu().clone()
                    for k, v in self._student.state_dict().items()
                }
                best_ok_ref  = float(np.mean(ok_raw))
                best_ng_ref  = float(np.mean(ng_raw)) if ng_raw else None
                no_improve   = 0
            else:
                no_improve += 1

            if epoch_cb is not None:
                epoch_cb(epoch, mean_quality, best_quality, best_epoch,
                         overlay, ok_quality, ng_quality, ok_pass_count)

            # ── auto-stop checks ────────────────────────────────────────────
            # Patience and deviation stops are gated: they only fire once
            # ALL OK training crops score ≥ 90% reconstruction quality.
            # If any crop is below 90%, training continues unconditionally.
            if ok_all_pass:
                if no_improve >= patience:
                    break
                if (best_quality > 0
                        and (best_quality - mean_quality) / best_quality > deviation_factor):
                    break

        # Restore best student weights into the live model
        if best_state is not None:
            self._student.load_state_dict(
                {k: v.to(self._device) for k, v in best_state.items()}
            )
        self._student.eval()
        self._trained         = True
        self._n_crops_trained = len(self._crops)
        self._n_epochs_done   = best_epoch
        self._ok_score_ref    = best_ok_ref if best_ok_ref > 0.0 else None
        self._ng_score_ref    = best_ng_ref

        # ── Compute global heatmap normalization bounds ───────────────────
        ok_pixels_list: List[np.ndarray] = []
        with torch.no_grad():
            for t in tensors:
                t_feat = (self._teacher(t) - self._feat_mean) / self._feat_std
                s_feat = (self._student(t) - self._feat_mean) / self._feat_std
                dist = (t_feat - s_feat).pow(2).mean(dim=1).squeeze(0)
                ok_pixels_list.append(dist.cpu().numpy().flatten())
        ok_all = np.concatenate(ok_pixels_list)
        amap_low = float(np.percentile(ok_all, 1))
        if ng_tensors:
            ng_pixels_list: List[np.ndarray] = []
            with torch.no_grad():
                for t in ng_tensors:
                    t_feat = (self._teacher(t) - self._feat_mean) / self._feat_std
                    s_feat = (self._student(t) - self._feat_mean) / self._feat_std
                    dist = (t_feat - s_feat).pow(2).mean(dim=1).squeeze(0)
                    ng_pixels_list.append(dist.cpu().numpy().flatten())
            amap_high = float(np.percentile(np.concatenate(ng_pixels_list), 99))
        else:
            # No NG images: use p99.9 of OK pixels — captures genuine edge/texture
            # outliers in good images so they don't clip to red at inference
            amap_high = float(np.percentile(ok_all, 99.9))
        self._amap_low  = amap_low
        self._amap_high = max(amap_high, amap_low + 1e-6)

        return best_state or {}, best_quality, best_epoch

    def save_with_meta(
        self,
        path: str,
        state_dict: dict,
        best_accuracy: float,
        best_epoch: int,
    ) -> None:
        """Save a specific student *state_dict* (e.g. best-epoch weights).

        Unlike ``save()``, this method accepts an externally-supplied state
        dict so the caller can persist the best weights even after training
        has continued past that epoch.
        """
        if self._feat_mean is None or self._feat_std is None:
            raise RuntimeError(
                "Feature statistics not available — run train_continuous() first."
            )
        torch.save(
            {
                "student_state": state_dict,
                "feat_mean":     self._feat_mean.cpu(),
                "feat_std":      self._feat_std.cpu(),
                "n_crops":       self._n_crops_trained,
                "n_epochs":      best_epoch,
                "best_accuracy": best_accuracy,
                "ok_score_ref":  self._ok_score_ref,
                "ng_score_ref":  self._ng_score_ref,
                "amap_low":      self._amap_low,
                "amap_high":     self._amap_high,
            },
            path,
        )

    # ── inference ────────────────────────────────────────────────────

    def predict(
        self,
        crop_bgr: np.ndarray,
        threshold: float = 0.5,
    ) -> Tuple[np.ndarray, float, bool]:
        """Run anomaly detection on one ROI crop.

        Parameters
        ----------
        crop_bgr  : BGR ndarray (any size)
        threshold : quality score cutoff in [0, 1]; above → PASS, below → FAIL

        Returns
        -------
        anomaly_map : uint8 ndarray same (h, w) as crop_bgr
                      (0 = normal, 255 = maximally anomalous)
        quality     : float in [0, 1] — 1 minus mean anomaly score;
                      multiply by 100 for percent; higher = more similar to reference
        is_anomaly  : True when quality < threshold  (below threshold = FAIL)
        """
        if not self._trained:
            raise RuntimeError("Engine not trained — call train() first.")

        x = self._preprocess(crop_bgr).to(self._device)
        with torch.no_grad():
            t_feat = (self._teacher(x) - self._feat_mean) / self._feat_std
            s_feat = (self._student(x) - self._feat_mean) / self._feat_std
            # per-spatial L2²: (1, C, H_f, W_f) → (H_f, W_f)
            dist = (t_feat - s_feat).pow(2).mean(dim=1).squeeze(0)

        dist_np = dist.cpu().numpy()
        raw_score = float(dist_np.mean())   # mean per-pixel MSE

        # ── Anomaly map: global normalization (consistent scale across images) ──
        if self._amap_low is not None and self._amap_high is not None:
            norm = np.clip(
                (dist_np - self._amap_low) / (self._amap_high - self._amap_low + 1e-8),
                0.0, 1.0,
            )
        else:
            # Legacy fallback for models trained before global calibration
            d_min, d_max = float(dist_np.min()), float(dist_np.max())
            norm = (dist_np - d_min) / (d_max - d_min + 1e-8)

        # ── Quality score: calibrated against training distribution ──
        if self._ok_score_ref is not None:
            quality = self._raw_score_to_quality(raw_score)
        else:
            # Legacy fallback: per-image normalization (pre-calibration models)
            quality = 1.0 - float(norm.mean())

        h, w  = crop_bgr.shape[:2]
        amap_f = cv2.resize(
            norm.astype(np.float32), (w, h),
            interpolation=cv2.INTER_LINEAR,
        )
        amap_u8 = np.clip(amap_f * 255, 0, 255).astype(np.uint8)
        return amap_u8, quality, bool(quality < threshold)

    # ── persistence ──────────────────────────────────────────────────

    def save(self, path: str) -> None:
        """Serialise student weights and feature stats to *path* (.pt)."""
        if not self._trained:
            raise RuntimeError("Nothing to save — model not trained.")
        torch.save(
            {
                "student_state":  self._student.state_dict(),
                "feat_mean":      self._feat_mean,
                "feat_std":       self._feat_std,
                "n_crops":        self._n_crops_trained,
                "n_epochs":       self._n_epochs_done,
                "ok_score_ref":   self._ok_score_ref,
                "ng_score_ref":   self._ng_score_ref,
                "amap_low":       self._amap_low,
                "amap_high":      self._amap_high,
            },
            path,
        )

    def load(self, path: str) -> None:
        """Restore a model previously saved with save()."""
        ckpt = torch.load(path, map_location=self._device, weights_only=False)
        self._teacher = _Teacher().to(self._device).eval()
        self._student = _Student().to(self._device)
        self._student.load_state_dict(ckpt["student_state"])
        self._student.eval()
        self._feat_mean       = ckpt["feat_mean"].to(self._device)
        self._feat_std        = ckpt["feat_std"].to(self._device)
        self._trained         = True
        self._n_crops_trained = ckpt.get("n_crops", 0)
        self._n_epochs_done   = ckpt.get("n_epochs", 0)
        self._ok_score_ref    = ckpt.get("ok_score_ref", None)
        self._ng_score_ref    = ckpt.get("ng_score_ref", None)
        self._amap_low        = ckpt.get("amap_low",  None)
        self._amap_high       = ckpt.get("amap_high", None)

    # ── private helpers ──────────────────────────────────────────────

    def _compute_calibration_refs(
        self,
        ok_tensors: list,
        ng_tensors: Optional[list] = None,
    ) -> Tuple[Optional[float], Optional[float]]:
        """Compute mean raw MSE scores for OK (and optionally NG) tensors.

        Returns (ok_ref, ng_ref) — raw mean distances that calibrate predict().
        """
        ok_raw: List[float] = []
        self._student.eval()
        with torch.no_grad():
            for t in ok_tensors:
                t_feat = (self._teacher(t) - self._feat_mean) / self._feat_std
                s_feat = (self._student(t) - self._feat_mean) / self._feat_std
                ok_raw.append(float(
                    (t_feat - s_feat).pow(2).mean(dim=1).squeeze(0)
                    .cpu().numpy().mean()
                ))
        ok_ref = float(np.mean(ok_raw)) if ok_raw else None

        ng_ref = None
        if ng_tensors:
            ng_raw: List[float] = []
            with torch.no_grad():
                for t in ng_tensors:
                    t_feat = (self._teacher(t) - self._feat_mean) / self._feat_std
                    s_feat = (self._student(t) - self._feat_mean) / self._feat_std
                    ng_raw.append(float(
                        (t_feat - s_feat).pow(2).mean(dim=1).squeeze(0)
                        .cpu().numpy().mean()
                    ))
            ng_ref = float(np.mean(ng_raw)) if ng_raw else None
        return ok_ref, ng_ref

    def _raw_score_to_quality(self, raw_score: float) -> float:
        """Map a raw per-pixel MSE to a calibrated quality score in [0, 1].

        With NG calibration (preferred):
            quality = 1  when raw = ok_ref   → definitely OK
            quality = 0  when raw = ng_ref   → definitely NG
            Linear between; clipped outside.

        Without NG calibration (OK-only):
            quality decays exponentially from 1 at ok_ref toward 0 for
            images that are much harder to reconstruct.
            quality = exp(−max(0, (raw − ok_ref) / ok_ref))

        Without any calibration (fall-back for old models):
            Returns 0.5 (caller should use per-image normalization path).
        """
        if self._ok_score_ref is None:
            return 0.5   # uncalibrated — signal caller to use fallback

        ok_ref = self._ok_score_ref

        if self._ng_score_ref is not None and self._ng_score_ref > ok_ref:
            # Calibrated with both OK and NG
            q = 1.0 - (raw_score - ok_ref) / (self._ng_score_ref - ok_ref + 1e-9)
        else:
            # OK-only calibration: exponential decay from ok_ref
            z = max(0.0, (raw_score - ok_ref) / (ok_ref + 1e-9))
            q = float(np.exp(-z))

        return float(np.clip(q, 0.0, 1.0))

    def _build_eval_grid(
        self,
        amap_list: List[np.ndarray],
        thumb_w: int = 160,
        thumb_h: int = 120,
        max_cols: int = 4,
    ) -> Optional[np.ndarray]:
        """Build a grid image showing every reference crop's heatmap overlay.

        Each cell is a jet-coloured anomaly map blended over the original crop,
        resized to *thumb_w* × *thumb_h*.  Up to *max_cols* thumbnails per row.
        Returns None when *amap_list* is empty.
        """
        n = len(amap_list)
        if n == 0:
            return None
        cols = min(n, max_cols)
        rows = (n + cols - 1) // cols
        canvas = np.zeros((rows * thumb_h, cols * thumb_w, 3), dtype=np.uint8)
        for i, norm in enumerate(amap_list):
            r, c = divmod(i, cols)
            amap_f = cv2.resize(
                norm.astype(np.float32), (thumb_w, thumb_h),
                interpolation=cv2.INTER_LINEAR,
            )
            amap_u8 = np.clip(amap_f * 255, 0, 255).astype(np.uint8)
            colored = cv2.applyColorMap(amap_u8, cv2.COLORMAP_JET)
            crop_thumb = cv2.resize(
                self._crops[i], (thumb_w, thumb_h),
                interpolation=cv2.INTER_AREA,
            )
            blended = cv2.addWeighted(crop_thumb, 0.55, colored, 0.45, 0)
            canvas[
                r * thumb_h:(r + 1) * thumb_h,
                c * thumb_w:(c + 1) * thumb_w,
            ] = blended
        return canvas

    def _preprocess(self, bgr: np.ndarray) -> "torch.Tensor":
        """BGR ndarray → normalised float tensor (1, 3, INPUT_SIZE, INPUT_SIZE)."""
        s = self.INPUT_SIZE
        rgb = cv2.cvtColor(
            cv2.resize(bgr, (s, s), interpolation=cv2.INTER_LINEAR),
            cv2.COLOR_BGR2RGB,
        )
        t = torch.from_numpy(rgb.transpose(2, 0, 1)).float() / 255.0
        mean = torch.tensor(self._MEAN, dtype=torch.float32).view(3, 1, 1)
        std  = torch.tensor(self._STD,  dtype=torch.float32).view(3, 1, 1)
        return ((t - mean) / std).unsqueeze(0)
