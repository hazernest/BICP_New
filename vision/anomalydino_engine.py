"""AnomalyDINO engine wrapper.

Uses DINOv2 patch features and a FAISS kNN memory bank built from
good (defect-free) images.  At inference, the nearest-neighbour distance
per patch is used as the per-pixel anomaly score.

No training loop required — building the memory bank is instant once
reference images are provided.
"""

from __future__ import annotations

import sys
from pathlib import Path
from vision.app_paths import get_base_dir
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

# ── optional dependency import ─────────────────────────────────────────
_DINO_ROOT = get_base_dir() / "AnomalyDINO"
_DINO_OK   = False
_DINO_ERR: str | None = None

_torch  = None
_faiss  = None
_get_model = None

try:
    if str(_DINO_ROOT) not in sys.path:
        sys.path.insert(0, str(_DINO_ROOT))

    import torch as _torch               # noqa: F401
    import faiss as _faiss               # noqa: F401
    from src.backbones import get_model as _get_model
    _DINO_OK = True
except (ImportError, OSError, RuntimeError) as _exc:
    _DINO_ERR = str(_exc)


def dino_available() -> bool:
    return _DINO_OK


def dino_import_error() -> str | None:
    return _DINO_ERR


# ── inline mean_top1p (no post_eval import needed) ────────────────────

def _mean_top1p(distances: np.ndarray) -> float:
    flat = distances.flatten()
    k = max(1, int(len(flat) * 0.01))
    return float(np.mean(sorted(flat, reverse=True)[:k]))


# ─────────────────────────────────────────────────────────────────────

class AnomalyDINOEngine:
    """DINOv2 feature-matching anomaly detection via FAISS kNN memory bank.

    Usage
    -----
    engine = AnomalyDINOEngine()
    engine.build_memory_bank([bgr_img1, bgr_img2, ...])
    amap, quality, is_fail = engine.predict(bgr_test_img, threshold=0.5)
    engine.save("path/to/bank_dir")
    engine.load("path/to/bank_dir")
    """

    MIN_IMAGES = 1

    BACKBONE_OPTIONS = [
        "dinov2_vits14",   # smallest / fastest
        "dinov2_vitb14",   # medium
        "dinov2_vitl14",   # large
    ]

    def __init__(
        self,
        model_name: str = "dinov2_vits14",
        resolution: int = 224,
    ) -> None:
        self._model_name   = model_name
        self._resolution   = resolution
        self._model        = None          # loaded lazily
        self._knn_features: np.ndarray | None = None  # (N, D) float32
        self._knn_index    = None          # faiss.IndexFlatL2
        self._normalizer   = 1.0
        self.trained       = False

    # ── private helpers ───────────────────────────────────────────────

    @property
    def _device(self) -> str:
        if _torch is not None:
            if _torch.cuda.is_available():
                return "cuda"
            if hasattr(_torch.backends, "mps") and _torch.backends.mps.is_available():
                return "mps"
        return "cpu"

    def _ensure_model(self) -> None:
        if self._model is not None:
            return
        if not _DINO_OK or _get_model is None:
            raise RuntimeError(
                f"AnomalyDINO dependencies not available: {_DINO_ERR}\n"
                "Install: pip install torch torchvision faiss-cpu scikit-learn"
            )
        self._model = _get_model(self._model_name, self._device, self._resolution)

    # ── public API ────────────────────────────────────────────────────

    def build_memory_bank(self, ok_samples: list) -> None:
        """Build the kNN memory bank from BGR ndarray images.

        Parameters
        ----------
        ok_samples : list of BGR uint8 ndarray
        """
        if not ok_samples:
            raise ValueError("ok_samples must be non-empty.")
        self._ensure_model()

        # ── Step 1: extract features per image ───────────────────────
        feats_per_image: list[np.ndarray] = []
        with _torch.inference_mode():
            for bgr in ok_samples:
                rgb   = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                tensor, _ = self._model.prepare_image(rgb)
                feats = self._model.extract_features(tensor).astype("float32")
                feats_per_image.append(feats)

        # ── Step 2: build main FAISS index (all images) ───────────────
        all_features = np.concatenate(feats_per_image, axis=0).astype("float32")
        _faiss.normalize_L2(all_features)

        self._knn_features = all_features.copy()
        self._knn_index    = _faiss.IndexFlatL2(all_features.shape[1])
        self._knn_index.add(all_features)

        # ── Step 3: calibrate normalizer via leave-one-out ────────────
        # Searching reference images against the index that CONTAINS them
        # always returns distance 0 (self-match), making normalizer ≈ 0.
        # Leave-one-out: each image is searched against all OTHER images.
        dim = all_features.shape[1]
        ref_scores: list[float] = []
        n = len(feats_per_image)

        if n == 1:
            # Single reference image — use a sensible fixed baseline
            ref_scores.append(0.05)
        else:
            cap = min(n, 8)          # limit LOO passes for speed
            for i in range(cap):
                other = np.concatenate(
                    [feats_per_image[j] for j in range(n) if j != i],
                    axis=0,
                ).astype("float32")
                _faiss.normalize_L2(other)
                tmp_idx = _faiss.IndexFlatL2(dim)
                tmp_idx.add(other)

                fi = feats_per_image[i].astype("float32").copy()
                _faiss.normalize_L2(fi)
                dists, _ = tmp_idx.search(fi, k=1)
                dists = dists / 2.0   # cosine distance
                ref_scores.append(_mean_top1p(dists))

        p95 = float(np.percentile(ref_scores, 95)) if ref_scores else 0.05
        # Guard: never let normalizer be so small that all images look anomalous
        self._normalizer = max(p95 * 4.0, 0.02)
        self.trained = True

    def predict(
        self,
        image: np.ndarray,
        threshold: float = 0.5,
    ) -> tuple[np.ndarray, float, bool]:
        """Inspect a single BGR image.

        Returns
        -------
        amap_u8   : uint8 ndarray, same H×W as *image*, anomaly heat map
        quality   : float in [0, 1] — 1 = perfectly normal
        is_fail   : bool — True when quality < threshold
        """
        if not self.trained or self._knn_index is None:
            raise RuntimeError(
                "Memory bank not built. Add good images and press 'Build Memory Bank'."
            )
        self._ensure_model()

        h, w = image.shape[:2]

        with _torch.inference_mode():
            rgb    = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            tensor, grid_size = self._model.prepare_image(rgb)
            feats  = self._model.extract_features(tensor).astype("float32")

        _faiss.normalize_L2(feats)
        dists, _ = self._knn_index.search(feats, k=1)
        dists     = dists / 2.0        # cosine distance [0, 1]

        # Patch distances → full-resolution anomaly map
        d_map      = dists.reshape(grid_size).astype("float32")
        amap_float = cv2.resize(d_map, (w, h), interpolation=cv2.INTER_LINEAR)
        amap_float = gaussian_filter(amap_float, sigma=4)

        # Image-level score
        raw_score = _mean_top1p(dists)
        quality   = float(max(0.0, 1.0 - raw_score / self._normalizer))
        is_fail   = quality < threshold

        # Scale to uint8 for colormap rendering
        # Use the full normalizer as ceiling so OK patches (at ~p95/normalizer)
        # stay cool/blue; only scores approaching the fail boundary turn red.
        vis_ceil  = self._normalizer
        amap_u8   = np.clip(amap_float / max(vis_ceil, 1e-9) * 255, 0, 255).astype(np.uint8)

        return amap_u8, quality, is_fail

    def save(self, path: str | Path) -> None:
        """Save memory bank to *path* directory."""
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        np.save(str(p / "features.npy"), self._knn_features)
        np.save(str(p / "meta.npy"),
                np.array([self._normalizer, float(self._resolution)]))
        (p / "model_name.txt").write_text(self._model_name, encoding="utf-8")

    def load(self, path: str | Path) -> None:
        """Load a memory bank previously saved with :meth:`save`."""
        if not _DINO_OK:
            raise RuntimeError(
                f"AnomalyDINO dependencies not available: {_DINO_ERR}"
            )
        p = Path(path)
        features   = np.load(str(p / "features.npy")).astype("float32")
        meta       = np.load(str(p / "meta.npy"))
        model_name = (p / "model_name.txt").read_text(encoding="utf-8").strip()

        self._normalizer   = float(meta[0])
        self._resolution   = int(meta[1])
        # reload model if backbone changed
        if self._model is not None and getattr(self._model, "model_name", None) != model_name:
            self._model = None
        self._model_name   = model_name
        self._knn_features = features
        self._knn_index    = _faiss.IndexFlatL2(features.shape[1])
        self._knn_index.add(features)
        self.trained = True
