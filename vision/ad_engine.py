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
        self._device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self._teacher:   Optional["_Teacher"]      = None
        self._student:   Optional["_Student"]      = None
        self._feat_mean: Optional["torch.Tensor"]  = None
        self._feat_std:  Optional["torch.Tensor"]  = None

        self._trained:         bool = False
        self._n_crops_trained: int  = 0
        self._n_epochs_done:   int  = 0
        self._crops: List[np.ndarray] = []   # BGR uint8, any size ≥ 32 px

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
        self._trained    = False
        self._teacher    = None
        self._student    = None
        self._feat_mean  = None
        self._feat_std   = None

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
        threshold : normalised score cutoff in [0, 1]; below → FAIL

        Returns
        -------
        anomaly_map : uint8 ndarray same (h, w) as crop_bgr
                      (0 = normal, 255 = maximally anomalous)
        score       : float in [0, 1] — mean normalised anomaly score
        is_anomaly  : True when score < threshold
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
        d_min, d_max = float(dist_np.min()), float(dist_np.max())
        norm = (dist_np - d_min) / (d_max - d_min + 1e-8)   # [0, 1]

        score = float(norm.mean())
        h, w = crop_bgr.shape[:2]
        amap_f = cv2.resize(
            norm.astype(np.float32), (w, h),
            interpolation=cv2.INTER_LINEAR,
        )
        amap_u8 = np.clip(amap_f * 255, 0, 255).astype(np.uint8)
        return amap_u8, score, bool(score < threshold)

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

    # ── private helpers ──────────────────────────────────────────────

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
