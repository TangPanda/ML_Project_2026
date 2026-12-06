"""
KNN pixel-wise foreground/background (cell membrane) segmentation with group k-fold
cross-validation -- REVISED to reduce false positives on bright non-membrane pixels.

Pairing rule:  20250522-E3_SUM_slice_3.tif  <->  20250522-E3_slice_3.npy
Group rule:    20250522-E3_SUM  (everything before "_slice_<n>")

Pipeline (per outer fold):
  1. Outer GroupKFold (5 folds ~ 80% train / 20% test, no group shared between sets)
  2. Inner GroupKFold on the training groups only -> tune k (neighbors) and threshold
  3. Fit feature selection + StandardScaler + KNN on sampled training pixels,
     then hard-negative mining (bright interior false positives) and refit
  4. Predict every pixel of every test image -> post-process -> compute metrics

Main changes vs. the original:
  * Richer features: literal Sobel, ridge-vs-blob (Hessian) cues, structure-tensor
    coherence, DoG, local-context contrast, top-hat, oriented line-filter bank
  * Feature selection (ExtraTrees importance) inside each fold
  * Training negatives now include BRIGHT INTERIOR pixels (the source of the FPs)
  * Hard-negative mining on a held-out pool of bright interior pixels
  * Post-processing: remove small / compact (blob-like) components
  * Optional F-beta tuning objective (BETA < 1 favours precision)
"""

from __future__ import annotations

import json
import re
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage as ndi
from scipy.signal import fftconvolve
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from skimage.morphology import skeletonize
    HAVE_SKIMAGE = True
except ImportError:
    HAVE_SKIMAGE = False


# ======================================================================
# CONFIGURATION
# ======================================================================
DATA_DIR = Path(
    r"C:\Users\abreun01\OneDrive - NYU Langone Health\MSCI\FALL 2026"
    r"\Machine Learning\Project\gsdpp"
)
OUTPUT_DIR = Path(
    r"C:\Users\abreun01\OneDrive - NYU Langone Health\MSCI\FALL 2026"
    r"\Machine Learning\Project\gsdpp_output"
)

# Cross-validation
N_OUTER_FOLDS = 5             # 5 folds -> ~80% train / 20% test per fold
N_INNER_FOLDS = 3             # inner folds for hyperparameter tuning
SHARED_FOLDS_CSV = None       # path to an existing fold_assignments.csv to reuse

# KNN hyperparameters
K_GRID = [3, 5, 9, 15, 25, 41, 61, 81, 101]
THRESH_GRID = np.round(np.arange(0.05, 0.96, 0.05), 2)
DEFAULT_K = 15                # used only if too few groups for inner tuning
DEFAULT_THRESH = 0.5
WEIGHTS = "distance"          # "distance" or "uniform"
BETA = 1.0                    # F-beta used for tuning k/threshold (1.0 = Dice/F1).
                              # Use ~0.5-0.75 to weight precision more (fewer false positives).

# Features -----------------------------------------------------------
SIGMAS = (1.0, 2.0, 4.0)      # Gaussian scales (px). Match to membrane width (thin -> small).
CONTEXT_SIGMA = 8.0           # neighbourhood scale for local-context features (px)
TOPHAT_RADIUS = 5             # white top-hat footprint radius (px); > membrane half-width
USE_LINE_FILTERS = True       # oriented elongated line-filter bank (blob rejection)
LINE_N_ORIENT = 12
LINE_SIGMA_U = 5.0            # filter length scale along the line (px)
LINE_SIGMA_V = 1.5            # filter width scale across the line (px)

# Feature selection (fit inside each model on training pixels only). None = use all.
TOP_N_FEATURES = 24
FS_TREES = 100
FS_MAX_SAMPLES = 60_000

# Pixel sampling (KNN cannot use every training pixel; it would be far too slow)
FG_PER_IMAGE = 2000           # foreground pixels sampled per training image
BG_PER_IMAGE = 3000           # background pixels sampled per training image
BG_BAND_FRAC = 0.25           # fraction of BG from a band right next to the membrane
BG_BRIGHT_FRAC = 0.40         # fraction of BG from BRIGHT interior pixels (key FP fix)
                              # the remainder is random "far" background
HARD_NEG_BAND_PX = 5          # width of the near-membrane band
BRIGHT_PCT = 70               # a negative is "bright" if intensity OR local contrast is above
                              # this percentile of that image's negatives
MAX_TRAIN_PIXELS = 150_000    # cap on total training pixels per model
VAL_PIXELS_PER_IMAGE = 5000   # natural-prevalence pixels per image for inner tuning

# Hard-negative mining (held-out pool of bright interior negatives)
MINE_HARD_NEGATIVES = True
MINING_POOL_PER_IMAGE = 3000
MAX_MINING_PIXELS = 100_000   # cap on pool size scored per model (controls runtime)
MINING_K = 15
MINING_THRESH = 0.5           # pool pixels predicted >= this are false positives -> added
MAX_MINED = 40_000

# Post-processing (applied after thresholding; set POSTPROCESS=False to disable)
POSTPROCESS = True
MIN_OBJECT_PX = 30            # drop connected components with fewer pixels
MIN_EXTENT_PX = 10            # drop components whose bounding-box diagonal is shorter (blobs/spots)

# Evaluation
BOUNDARY_TOL_PX = 2           # tolerance (pixels) for boundary F1 / surface Dice
N_BOOTSTRAP = 2000
POOLED_PR_PIXELS_PER_IMAGE = 20_000
N_EXAMPLE_FIGURES_PER_FOLD = 2
SAVE_PREDICTIONS = True       # save probability maps + binary predictions (.npy)

# Compute
PREDICT_BATCH = 50_000
N_JOBS = -1
SEED = 42

METRICS = ["dice", "dice_raw", "iou", "precision", "recall", "accuracy", "specificity",
           "pr_auc", "boundary_f1", "surface_dice", "cldice", "hd95"]


# ======================================================================
# DATA DISCOVERY & LOADING
# ======================================================================
SLICE_RE = re.compile(r"^(?P<group>.+?)_slice_?(?P<idx>\d+)$", re.IGNORECASE)


def discover_pairs(data_dir: Path) -> tuple[pd.DataFrame, list[str]]:
    tifs = sorted(p for p in data_dir.rglob("*") if p.suffix.lower() in (".tif", ".tiff"))
    npys = {p.stem.lower(): p for p in data_dir.rglob("*.npy")}

    rows, unmatched = [], []
    for t in tifs:
        stem = t.stem
        m = SLICE_RE.match(stem)
        group = m.group("group") if m else stem.rsplit("_slice", 1)[0]
        mask_stem = re.sub(r"_SUM", "", stem, count=1, flags=re.IGNORECASE)
        mp = npys.get(mask_stem.lower()) or npys.get(stem.lower())
        if mp is None:
            unmatched.append(t.name)
            continue
        rows.append(dict(image_id=stem, group=group,
                         image_path=str(t), mask_path=str(mp)))

    df = pd.DataFrame(rows)
    if not df.empty and df.image_id.duplicated().any():
        raise ValueError("Duplicate image filenames found in different subfolders.")
    return df, unmatched


def load_image(path) -> np.ndarray:
    img = np.squeeze(tifffile.imread(path)).astype(np.float32)
    if img.ndim == 3:                       # collapse channels if present
        if img.shape[-1] <= 4:
            img = img.mean(axis=-1)
        elif img.shape[0] <= 4:
            img = img.mean(axis=0)
    if img.ndim != 2:
        raise ValueError(f"{Path(path).name}: expected a 2D image, got shape {img.shape}")
    return img


def load_mask(path) -> np.ndarray:
    m = np.squeeze(np.load(path, allow_pickle=False))
    if m.ndim != 2:
        raise ValueError(f"{Path(path).name}: expected a 2D mask, got shape {m.shape}")
    return m > 0


# ======================================================================
# FEATURES
# ======================================================================
def normalize(img: np.ndarray) -> np.ndarray:
    """Per-image robust normalization (uses only that image -> no leakage)."""
    lo, hi = np.percentile(img, (1, 99.8))
    return (img - lo) / max(hi - lo, 1e-6)


def _disk(r: int) -> np.ndarray:
    yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
    return (xx ** 2 + yy ** 2) <= r * r


@lru_cache(maxsize=1)
def _line_kernels() -> tuple:
    """Bank of elongated ridge kernels (zero-mean, bright centre line, dark flanks)."""
    r = int(np.ceil(3 * LINE_SIGMA_U))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32)
    kernels = []
    for i in range(LINE_N_ORIENT):
        th = np.pi * i / LINE_N_ORIENT
        u = xx * np.cos(th) + yy * np.sin(th)          # along the line
        v = -xx * np.sin(th) + yy * np.cos(th)         # across the line
        gu = np.exp(-u ** 2 / (2 * LINE_SIGMA_U ** 2))
        gv = (1 - v ** 2 / LINE_SIGMA_V ** 2) * np.exp(-v ** 2 / (2 * LINE_SIGMA_V ** 2))
        k = gu * gv
        k -= k.mean()
        k /= np.abs(k).sum() + 1e-12
        kernels.append(k.astype(np.float32))
    return r, tuple(kernels)


def _line_responses(x: np.ndarray) -> np.ndarray:
    r, kernels = _line_kernels()
    xp = np.pad(x, r, mode="reflect")
    resp = np.empty((len(kernels),) + x.shape, dtype=np.float32)
    for i, k in enumerate(kernels):
        resp[i] = fftconvolve(xp, k, mode="same")[r:-r, r:-r]
    return resp


def _feature_list(img: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """Single source of truth for features: returns [(name, 2D array), ...]."""
    x = normalize(img).astype(np.float32)
    out: list[tuple[str, np.ndarray]] = [("intensity", x)]

    for s in SIGMAS:
        g = ndi.gaussian_filter(x, s)
        g2 = ndi.gaussian_filter(x, 2 * s)
        gr = ndi.gaussian_filter(x, s, order=(1, 0))
        gc = ndi.gaussian_filter(x, s, order=(0, 1))
        gm = np.hypot(gr, gc)                                   # Gaussian gradient magnitude
        sob = np.hypot(ndi.sobel(g, axis=0), ndi.sobel(g, axis=1)) / 8.0   # literal Sobel

        # Scale-normalised Hessian eigenvalues (l2 strongly negative on bright ridges)
        hrr = ndi.gaussian_filter(x, s, order=(2, 0)) * s ** 2
        hcc = ndi.gaussian_filter(x, s, order=(0, 2)) * s ** 2
        hrc = ndi.gaussian_filter(x, s, order=(1, 1)) * s ** 2
        tmp = np.sqrt((hrr - hcc) ** 2 + 4 * hrc ** 2)
        l1 = 0.5 * (hrr + hcc + tmp)
        l2 = 0.5 * (hrr + hcc - tmp)

        ridge = np.maximum(-l2, 0)                               # bright ridge strength
        aniso = np.where(l2 < 0,
                         (np.abs(l2) - np.abs(l1)) / (np.abs(l2) + np.abs(l1) + 1e-6), 0)
        aniso = np.clip(aniso, 0, 1)                             # ~1 = line, ~0 = blob
        ridge_score = ridge * aniso                              # Frangi-like membrane score
        blob = np.maximum(-l1, 0)                                # both eigenvalues negative = blob

        lstd = np.sqrt(np.maximum(ndi.gaussian_filter(x * x, s) - g * g, 0))

        # Structure-tensor coherence: aligned gradients (line) vs. isotropic (blob/speckle)
        jrr = ndi.gaussian_filter(gr * gr, 2 * s)
        jcc = ndi.gaussian_filter(gc * gc, 2 * s)
        jrc = ndi.gaussian_filter(gr * gc, 2 * s)
        coh = np.sqrt((jrr - jcc) ** 2 + 4 * jrc ** 2) / (jrr + jcc + 1e-5)

        out += [(f"gauss_s{s}", g), (f"gradmag_s{s}", gm), (f"sobel_s{s}", sob),
                (f"hess_l1_s{s}", l1), (f"hess_l2_s{s}", l2),
                (f"ridge_s{s}", ridge), (f"ridge_aniso_s{s}", aniso),
                (f"ridge_score_s{s}", ridge_score), (f"blob_s{s}", blob),
                (f"localstd_s{s}", lstd), (f"coh_s{s}", coh), (f"dog_s{s}", g - g2)]

    # Wider-context features: is this pixel bright relative to its neighbourhood?
    bg = ndi.gaussian_filter(x, CONTEXT_SIGMA)
    var = ndi.gaussian_filter(x * x, CONTEXT_SIGMA) - bg * bg
    sd = np.sqrt(np.maximum(var, 0))
    out += [("ctx_mean", bg), ("ctx_contrast", x - bg), ("ctx_zscore", (x - bg) / (sd + 0.02))]

    # White top-hat: small bright structures over an uneven background
    out.append(("tophat", ndi.white_tophat(ndi.gaussian_filter(x, 1.0),
                                           footprint=_disk(TOPHAT_RADIUS))))

    # Oriented line-filter bank: high & orientation-selective for membranes, not for blobs
    if USE_LINE_FILTERS:
        resp = _line_responses(x)
        lmax, lmean = resp.max(axis=0), resp.mean(axis=0)
        out += [("line_max", lmax), ("line_mean", lmean), ("line_sel", lmax - lmean)]
    return out


@lru_cache(maxsize=1)
def _names_tuple() -> tuple:
    dummy = np.random.default_rng(0).random((96, 96)).astype(np.float32)
    return tuple(n for n, _ in _feature_list(dummy))


def feature_names() -> list[str]:
    return list(_names_tuple())


def fidx(name: str) -> int:
    return _names_tuple().index(name)


def compute_features(img: np.ndarray) -> np.ndarray:
    """Multi-scale per-pixel features -> (H, W, n_features) float32."""
    return np.stack([a for _, a in _feature_list(img)], axis=-1).astype(np.float32)


# ======================================================================
# PIXEL SAMPLING
# ======================================================================
def _choice(idx: np.ndarray, n: int, rng) -> np.ndarray:
    if n <= 0 or idx.size == 0:
        return np.empty(0, dtype=np.int64)
    return rng.choice(idx, size=min(n, idx.size), replace=False)


def sample_pixels(F: np.ndarray, mask: np.ndarray, rng):
    """
    Returns (X_train, y_train, X_val, y_val, X_pool).
      train : foreground + near-membrane negatives + BRIGHT INTERIOR negatives + random far negatives
      val   : natural-prevalence random pixels (for tuning k / threshold)
      pool  : extra bright interior negatives held out of training, used for hard-negative mining
    """
    nf = F.shape[-1]
    flatF = F.reshape(-1, nf)
    y = mask.ravel()
    neg = ~mask

    fg_idx = np.flatnonzero(y)
    band = (ndi.binary_dilation(mask, iterations=HARD_NEG_BAND_PX) & neg) if mask.any() \
        else np.zeros_like(mask)
    far = neg & ~band

    if neg.any():
        x = F[..., fidx("intensity")]
        con = F[..., fidx("ctx_contrast")]
        bright = neg & ((x >= np.percentile(x[neg], BRIGHT_PCT)) |
                        (con >= np.percentile(con[neg], BRIGHT_PCT)))
    else:
        bright = np.zeros_like(mask)
    bright_far = bright & far

    n_band = int(BG_PER_IMAGE * BG_BAND_FRAC)
    n_bright = int(BG_PER_IMAGE * BG_BRIGHT_FRAC)
    sel_fg = _choice(fg_idx, FG_PER_IMAGE, rng)
    sel_band = _choice(np.flatnonzero(band.ravel()), n_band, rng)
    sel_bright = _choice(np.flatnonzero(bright_far.ravel()), n_bright, rng)
    far_rest = np.setdiff1d(np.flatnonzero(far.ravel()), sel_bright)
    sel_far = _choice(far_rest, BG_PER_IMAGE - sel_band.size - sel_bright.size, rng)
    tr_idx = np.concatenate([sel_fg, sel_band, sel_bright, sel_far])

    val_idx = _choice(np.arange(y.size), VAL_PIXELS_PER_IMAGE, rng)

    pool_cand = np.setdiff1d(np.flatnonzero(bright_far.ravel()), tr_idx)
    pool_idx = _choice(pool_cand, MINING_POOL_PER_IMAGE, rng)

    return flatF[tr_idx], y[tr_idx], flatF[val_idx], y[val_idx], flatF[pool_idx]


def gather_train(ids, samples, rng):
    X = np.concatenate([samples[i][0] for i in ids])
    y = np.concatenate([samples[i][1] for i in ids])
    if len(X) > MAX_TRAIN_PIXELS:
        sel = rng.choice(len(X), MAX_TRAIN_PIXELS, replace=False)
        X, y = X[sel], y[sel]
    return X, y


def gather_val(ids, samples):
    X = np.concatenate([samples[i][2] for i in ids])
    y = np.concatenate([samples[i][3] for i in ids])
    return X, y


def gather_pool(ids, samples, rng):
    X = np.concatenate([samples[i][4] for i in ids])
    if len(X) > MAX_MINING_PIXELS:
        X = X[rng.choice(len(X), MAX_MINING_PIXELS, replace=False)]
    return X


# ======================================================================
# KNN (feature selection + scaler + neighbor index; probabilities for many k at once)
# ======================================================================
def select_features(X, y) -> np.ndarray:
    nf = X.shape[1]
    if TOP_N_FEATURES is None or TOP_N_FEATURES >= nf:
        return np.arange(nf)
    rs = np.random.default_rng(SEED)
    if len(X) > FS_MAX_SAMPLES:
        sub = rs.choice(len(X), FS_MAX_SAMPLES, replace=False)
        Xs, ys = X[sub], y[sub]
    else:
        Xs, ys = X, y
    et = ExtraTreesClassifier(n_estimators=FS_TREES, max_depth=14, min_samples_leaf=5,
                              class_weight="balanced", n_jobs=N_JOBS, random_state=SEED)
    et.fit(Xs, ys.astype(int))
    return np.sort(np.argsort(et.feature_importances_)[::-1][:TOP_N_FEATURES])


def knn_fit(X, y) -> dict:
    sel = select_features(X, y)
    scaler = StandardScaler().fit(X[:, sel])            # fit on TRAINING pixels only
    nn = NearestNeighbors(n_jobs=N_JOBS).fit(scaler.transform(X[:, sel]))
    return dict(sel=sel, scaler=scaler, nn=nn, y=y.astype(np.float32))


def knn_proba(model, X, ks) -> dict[int, np.ndarray]:
    """P(foreground) for every k in ks from a single neighbor query (neighbors are sorted)."""
    sel, scaler, nn, ytr = model["sel"], model["scaler"], model["nn"], model["y"]
    ks = [k for k in ks if k <= len(ytr)]
    kmax = max(ks)
    out = {k: np.empty(len(X), dtype=np.float32) for k in ks}
    for s in range(0, len(X), PREDICT_BATCH):
        Xb = scaler.transform(X[s:s + PREDICT_BATCH][:, sel])
        dist, idx = nn.kneighbors(Xb, n_neighbors=kmax)
        lab = ytr[idx]
        w = 1.0 / (dist + 1e-6) if WEIGHTS == "distance" else np.ones_like(dist)
        cw, cwl = np.cumsum(w, axis=1), np.cumsum(w * lab, axis=1)
        for k in ks:
            out[k][s:s + len(Xb)] = cwl[:, k - 1] / cw[:, k - 1]
    return out


def fit_model(ids, samples, rng) -> dict:
    """Fit KNN, then (optionally) mine false positives from the held-out bright-negative pool and refit."""
    X, y = gather_train(ids, samples, rng)
    model = knn_fit(X, y)
    if MINE_HARD_NEGATIVES:
        Xp = gather_pool(ids, samples, rng)
        if len(Xp):
            p = knn_proba(model, Xp, [MINING_K])[MINING_K]
            fp = Xp[p >= MINING_THRESH]
            if len(fp):
                if len(fp) > MAX_MINED:
                    fp = fp[rng.choice(len(fp), MAX_MINED, replace=False)]
                X = np.concatenate([X, fp])
                y = np.concatenate([y, np.zeros(len(fp), dtype=y.dtype)])
                model = knn_fit(X, y)
                print(f"    Mining: added {len(fp)} false-positive pixels "
                      f"({100 * len(fp) / len(Xp):.1f}% of pool) and refit.")
    return model


def fbeta_binary(y, pred, beta: float = BETA) -> float:
    tp = np.sum(y & pred); fp = np.sum(~y & pred); fn = np.sum(y & ~pred)
    b2 = beta ** 2
    d = (1 + b2) * tp + b2 * fn + fp
    return 1.0 if d == 0 else (1 + b2) * tp / d


def tune_hyperparameters(train_df, samples, rng):
    """Nested group CV on training groups only -> best (k, threshold) by pooled pixel F-beta."""
    groups = train_df.group.to_numpy()
    if len(np.unique(groups)) < N_INNER_FOLDS:
        print("    Too few groups for inner tuning; using defaults.")
        return DEFAULT_K, DEFAULT_THRESH, None

    ids = train_df.image_id.to_numpy()
    score = np.zeros((len(K_GRID), len(THRESH_GRID)))
    for tr, va in GroupKFold(N_INNER_FOLDS).split(ids, groups=groups):
        model = fit_model(ids[tr], samples, rng)
        Xva, yva = gather_val(ids[va], samples)
        probs = knn_proba(model, Xva, K_GRID)
        for i, k in enumerate(K_GRID):
            if k not in probs:
                score[i, :] -= np.inf
                continue
            for j, t in enumerate(THRESH_GRID):
                score[i, j] += fbeta_binary(yva, probs[k] >= t)
    score /= N_INNER_FOLDS
    i, j = np.unravel_index(np.argmax(score), score.shape)
    table = pd.DataFrame(score, index=[f"k={k}" for k in K_GRID],
                         columns=[f"t={t:.2f}" for t in THRESH_GRID])
    return K_GRID[i], float(THRESH_GRID[j]), table


def predict_proba_image(model, k, img) -> np.ndarray:
    F = compute_features(img)
    H, W, nf = F.shape
    return knn_proba(model, F.reshape(-1, nf), [k])[k].reshape(H, W)


def postprocess(pred: np.ndarray) -> np.ndarray:
    """Remove small and compact (blob/speckle-like) connected components."""
    if not POSTPROCESS or not pred.any():
        return pred
    lab, n = ndi.label(pred, structure=np.ones((3, 3)))
    sizes = ndi.sum(pred, lab, index=np.arange(1, n + 1))
    keep = np.zeros(n + 1, dtype=bool)
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        keep[i] = (sizes[i - 1] >= MIN_OBJECT_PX) and (np.hypot(h, w) >= MIN_EXTENT_PX)
    return keep[lab]


# ======================================================================
# METRICS
# ======================================================================
def boundary(mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return mask.copy()
    er = ndi.binary_erosion(mask, structure=np.ones((3, 3)), border_value=0)
    return mask & ~er          # for 1-3 px membranes this is essentially the whole membrane


def surface_metrics(gt, pred, tol):
    bg, bp = boundary(gt), boundary(pred)
    if not bg.any() and not bp.any():
        return dict(boundary_precision=1.0, boundary_recall=1.0, boundary_f1=1.0,
                    surface_dice=1.0, hd95=0.0)
    if not bg.any() or not bp.any():
        return dict(boundary_precision=np.nan if not bp.any() else 0.0,
                    boundary_recall=np.nan if not bg.any() else 0.0,
                    boundary_f1=0.0, surface_dice=0.0, hd95=np.nan)
    d_p2g = ndi.distance_transform_edt(~bg)[bp]   # pred boundary -> nearest GT boundary
    d_g2p = ndi.distance_transform_edt(~bp)[bg]   # GT boundary -> nearest pred boundary
    bprec, brec = np.mean(d_p2g <= tol), np.mean(d_g2p <= tol)
    bf1 = 0.0 if bprec + brec == 0 else 2 * bprec * brec / (bprec + brec)
    sdice = (np.sum(d_p2g <= tol) + np.sum(d_g2p <= tol)) / (d_p2g.size + d_g2p.size)
    hd95 = float(np.percentile(np.concatenate([d_p2g, d_g2p]), 95))
    return dict(boundary_precision=bprec, boundary_recall=brec, boundary_f1=bf1,
                surface_dice=sdice, hd95=hd95)


def cldice(gt, pred) -> float:
    """Centerline Dice (Shit et al., CVPR 2021) - topology-aware, suited to thin structures."""
    if not HAVE_SKIMAGE:
        return np.nan
    if not gt.any() and not pred.any():
        return 1.0
    if not gt.any() or not pred.any():
        return 0.0
    sp, sg = skeletonize(pred), skeletonize(gt)
    tprec = (sp & gt).sum() / max(sp.sum(), 1)
    tsens = (sg & pred).sum() / max(sg.sum(), 1)
    return 0.0 if tprec + tsens == 0 else 2 * tprec * tsens / (tprec + tsens)


def compute_all_metrics(gt, pred, prob) -> dict:
    tp = int(np.sum(gt & pred)); fp = int(np.sum(~gt & pred))
    fn = int(np.sum(gt & ~pred)); tn = int(gt.size - tp - fp - fn)
    d = 2 * tp + fp + fn
    m = dict(
        tp=tp, fp=fp, fn=fn, tn=tn,
        dice=1.0 if d == 0 else 2 * tp / d,
        iou=1.0 if (tp + fp + fn) == 0 else tp / (tp + fp + fn),
        precision=np.nan if (tp + fp) == 0 else tp / (tp + fp),
        recall=np.nan if (tp + fn) == 0 else tp / (tp + fn),
        specificity=np.nan if (tn + fp) == 0 else tn / (tn + fp),
        accuracy=(tp + tn) / gt.size,
        pr_auc=average_precision_score(gt.ravel(), prob.ravel()) if gt.any() else np.nan,
        cldice=cldice(gt, pred),
    )
    m.update(surface_metrics(gt, pred, BOUNDARY_TOL_PX))
    return m


def group_bootstrap_ci(df, col, n_boot=N_BOOTSTRAP, alpha=0.05, seed=SEED):
    """Cluster bootstrap: resample SUM-projection groups (not slices), since slices are correlated."""
    d = df[["group", col]].dropna()
    agg = d.groupby("group")[col].agg(["sum", "count"])
    if len(agg) < 2:
        return np.nan, np.nan
    sums, counts = agg["sum"].to_numpy(), agg["count"].to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(agg), size=(n_boot, len(agg)))
    means = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return lo, hi


# ======================================================================
# FIGURES
# ======================================================================
def save_example_figure(img, gt, prob, pred, title, path):
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.6))
    ax[0].imshow(np.clip(normalize(img), 0, 1), cmap="gray"); ax[0].set_title("Image")
    ax[1].imshow(gt, cmap="gray"); ax[1].set_title("Ground truth")
    im = ax[2].imshow(prob, cmap="magma", vmin=0, vmax=1); ax[2].set_title("KNN P(foreground)")
    fig.colorbar(im, ax=ax[2], fraction=0.046)
    err = np.zeros(gt.shape + (3,), dtype=np.float32)
    err[gt & pred] = (0, 1, 0); err[~gt & pred] = (1, 0, 0); err[gt & ~pred] = (0, 0.5, 1)
    ax[3].imshow(err); ax[3].set_title("TP green / FP red / FN blue")
    for a in ax:
        a.axis("off")
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def save_distribution_plot(df, path):
    cols = [c for c in ["dice", "dice_raw", "iou", "precision", "recall", "pr_auc",
                        "boundary_f1", "surface_dice", "cldice"] if df[c].notna().any()]
    data = [df[c].dropna().to_numpy() for c in cols]
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.boxplot(data, showfliers=False)
    rng = np.random.default_rng(0)
    for i, v in enumerate(data, start=1):
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=10, alpha=0.5)
    ax.set_xticks(range(1, len(cols) + 1)); ax.set_xticklabels(cols, rotation=30)
    ax.set_ylim(-0.02, 1.02); ax.set_ylabel("Per-image value")
    ax.set_title("KNN: per-image metric distributions (test folds)")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def save_pr_curve(y, p, path):
    prec, rec, _ = precision_recall_curve(y, p)
    ap = average_precision_score(y, p)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot(rec, prec, label=f"KNN (AP = {ap:.3f})")
    ax.axhline(y.mean(), ls="--", c="gray", label=f"Chance (prevalence = {y.mean():.3f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.set_title("Pooled precision-recall curve (test folds)"); ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
    return ap


# ======================================================================
# MAIN
# ======================================================================
def assign_folds(pairs: pd.DataFrame) -> np.ndarray:
    if SHARED_FOLDS_CSV and Path(SHARED_FOLDS_CSV).exists():
        shared = pd.read_csv(SHARED_FOLDS_CSV)
        mapping = dict(zip(shared.image_id, shared.fold))
        missing = set(pairs.image_id) - set(mapping)
        if missing:
            raise ValueError(f"{len(missing)} images missing from shared fold file.")
        print(f"Using shared folds from {SHARED_FOLDS_CSV}")
        return pairs.image_id.map(mapping).astype(int).to_numpy()
    folds = np.full(len(pairs), -1, dtype=int)
    for f, (_, te) in enumerate(GroupKFold(N_OUTER_FOLDS).split(pairs, groups=pairs.group)):
        folds[te] = f
    return folds


def main():
    t_start = time.time()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "figures").mkdir(exist_ok=True)
    if SAVE_PREDICTIONS:
        (OUTPUT_DIR / "predictions").mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    names = feature_names()
    print(f"Using {len(names)} candidate features; top {TOP_N_FEATURES} kept per model.")

    # ---------- Data ----------
    pairs, unmatched = discover_pairs(DATA_DIR)
    if unmatched:
        print(f"WARNING: {len(unmatched)} .tif files had no matching mask, e.g. {unmatched[:3]}")
    if pairs.empty:
        raise RuntimeError("No image/mask pairs found.")
    n_groups = pairs.group.nunique()
    print(f"Found {len(pairs)} image/mask pairs from {n_groups} SUM projections (groups).")
    if n_groups < N_OUTER_FOLDS:
        raise ValueError(f"Need >= {N_OUTER_FOLDS} groups for {N_OUTER_FOLDS}-fold group CV.")

    pairs["fold"] = assign_folds(pairs)
    assert pairs.groupby("group").fold.nunique().max() == 1, "A group spans multiple folds!"
    pairs[["image_id", "group", "fold", "image_path", "mask_path"]].to_csv(
        OUTPUT_DIR / "fold_assignments.csv", index=False)

    # ---------- Stage 1: features + pixel samples (once per image) ----------
    print("\nComputing features and sampling pixels...")
    samples, prevalence = {}, {}
    for i, row in enumerate(pairs.itertuples()):
        img, mask = load_image(row.image_path), load_mask(row.mask_path)
        if img.shape != mask.shape:
            raise ValueError(f"{row.image_id}: image {img.shape} vs mask {mask.shape}")
        samples[row.image_id] = sample_pixels(compute_features(img), mask,
                                              np.random.default_rng([SEED, i]))
        prevalence[row.image_id] = float(mask.mean())
    pairs["prevalence"] = pairs.image_id.map(prevalence)
    print(f"  Mean foreground prevalence: {pairs.prevalence.mean():.4f}")

    # ---------- Stage 2: outer cross-validation ----------
    per_image, fold_rows = [], []
    pr_y, pr_p = [], []
    for fold in range(N_OUTER_FOLDS):
        t_fold = time.time()
        tr_df, te_df = pairs[pairs.fold != fold], pairs[pairs.fold == fold]
        assert set(tr_df.group).isdisjoint(te_df.group)
        pct = 100 * len(te_df) / len(pairs)
        print(f"\n=== Fold {fold + 1}/{N_OUTER_FOLDS}: train {len(tr_df)} imgs "
              f"({tr_df.group.nunique()} groups) | test {len(te_df)} imgs "
              f"({te_df.group.nunique()} groups, {pct:.1f}%) ===")

        k, thr, table = tune_hyperparameters(tr_df, samples, rng)
        if table is not None:
            table.to_csv(OUTPUT_DIR / f"inner_tuning_fold{fold + 1}.csv")
        print(f"    Selected k={k}, threshold={thr:.2f}")

        model = fit_model(tr_df.image_id.to_numpy(), samples, rng)
        sel_names = [names[i] for i in model["sel"]]
        (OUTPUT_DIR / f"selected_features_fold{fold + 1}.txt").write_text("\n".join(sel_names))
        print(f"    Selected features: {', '.join(sel_names)}")

        for n, row in enumerate(te_df.itertuples()):
            img, gt = load_image(row.image_path), load_mask(row.mask_path)
            prob = predict_proba_image(model, k, img)
            pred_raw = prob >= thr
            pred = postprocess(pred_raw)
            m = compute_all_metrics(gt, pred, prob)
            m["dice_raw"] = fbeta_binary(gt, pred_raw, beta=1.0)   # before post-processing
            m.update(image_id=row.image_id, group=row.group, fold=fold + 1,
                     k=k, threshold=thr, prevalence=row.prevalence)
            per_image.append(m)

            sel = rng.choice(gt.size, min(POOLED_PR_PIXELS_PER_IMAGE, gt.size), replace=False)
            pr_y.append(gt.ravel()[sel]); pr_p.append(prob.ravel()[sel])

            if SAVE_PREDICTIONS:
                np.save(OUTPUT_DIR / "predictions" / f"{row.image_id}_prob.npy", prob.astype(np.float16))
                np.save(OUTPUT_DIR / "predictions" / f"{row.image_id}_pred.npy", pred.astype(np.uint8))
            if n < N_EXAMPLE_FIGURES_PER_FOLD:
                save_example_figure(img, gt, prob, pred,
                                    f"{row.image_id} | fold {fold + 1} | Dice={m['dice']:.3f}",
                                    OUTPUT_DIR / "figures" / f"example_fold{fold + 1}_{row.image_id}.png")
            print(f"    {row.image_id}: Dice={m['dice']:.3f} (raw {m['dice_raw']:.3f})  "
                  f"IoU={m['iou']:.3f}  Prec={m['precision']:.3f}  BF1={m['boundary_f1']:.3f}")

        fdf = pd.DataFrame([r for r in per_image if r["fold"] == fold + 1])
        tp, fp, fn = fdf.tp.sum(), fdf.fp.sum(), fdf.fn.sum()
        fold_rows.append(dict(fold=fold + 1, n_test_images=len(te_df),
                              n_test_groups=te_df.group.nunique(), pct_test_images=pct,
                              k=k, threshold=thr,
                              pooled_dice=2 * tp / max(2 * tp + fp + fn, 1),
                              **{f"mean_{c}": fdf[c].mean() for c in METRICS},
                              minutes=(time.time() - t_fold) / 60))

    # ---------- Stage 3: summaries ----------
    df = pd.DataFrame(per_image)
    front = ["image_id", "group", "fold", "k", "threshold", "prevalence"]
    df = df[front + [c for c in df.columns if c not in front]]
    df.to_csv(OUTPUT_DIR / "per_image_metrics.csv", index=False)
    folds_df = pd.DataFrame(fold_rows)
    folds_df.to_csv(OUTPUT_DIR / "per_fold_metrics.csv", index=False)

    rows = []
    for c in METRICS:
        v = df[c].dropna()
        lo, hi = group_bootstrap_ci(df, c)
        rows.append(dict(metric=c, n_images=len(v), mean=v.mean(), sd=v.std(ddof=1),
                         median=v.median(), q25=v.quantile(0.25), q75=v.quantile(0.75),
                         ci95_low=lo, ci95_high=hi,
                         fold_mean=folds_df[f"mean_{c}"].mean(),
                         fold_sd=folds_df[f"mean_{c}"].std(ddof=1)))
    summary = pd.DataFrame(rows)
    summary.to_csv(OUTPUT_DIR / "summary_metrics.csv", index=False)

    TP, FP, FN, TN = df.tp.sum(), df.fp.sum(), df.fn.sum(), df.tn.sum()
    pr_y, pr_p = np.concatenate(pr_y), np.concatenate(pr_p)
    pooled = dict(
        dice=2 * TP / (2 * TP + FP + FN), iou=TP / (TP + FP + FN),
        precision=TP / max(TP + FP, 1), recall=TP / max(TP + FN, 1),
        accuracy=(TP + TN) / (TP + FP + FN + TN),
        pr_auc=save_pr_curve(pr_y, pr_p, OUTPUT_DIR / "figures" / "pr_curve_pooled.png"),
        prevalence=pr_y.mean(),
    )
    save_distribution_plot(df, OUTPUT_DIR / "figures" / "metric_distributions.png")

    config = {k: (v.tolist() if isinstance(v, np.ndarray) else str(v) if isinstance(v, Path) else v)
              for k, v in globals().items() if k.isupper()}
    config["FEATURES"] = feature_names()
    (OUTPUT_DIR / "config.json").write_text(json.dumps(config, indent=2, default=str))

    with open(OUTPUT_DIR / "summary.txt", "w", encoding="utf-8") as f:
        f.write("KNN PIXEL-WISE SEGMENTATION (REVISED) - GROUP K-FOLD CROSS-VALIDATION SUMMARY\n")
        f.write("=" * 78 + "\n\n")
        f.write(f"Data folder      : {DATA_DIR}\n")
        f.write(f"Images / groups  : {len(pairs)} images from {n_groups} SUM projections\n")
        f.write(f"Outer CV         : {N_OUTER_FOLDS}-fold GroupKFold (~80/20 train/test)\n")
        f.write(f"Inner CV         : {N_INNER_FOLDS}-fold GroupKFold for k and threshold (F-beta, beta={BETA})\n")
        f.write(f"Candidate feats  : {len(feature_names())} -> top {TOP_N_FEATURES} kept per model\n")
        f.write(f"                   {', '.join(feature_names())}\n")
        f.write(f"KNN weights      : {WEIGHTS}\n")
        f.write(f"Hard-neg mining  : {MINE_HARD_NEGATIVES}\n")
        f.write(f"Post-processing  : {POSTPROCESS} (min {MIN_OBJECT_PX} px, min extent {MIN_EXTENT_PX} px)\n")
        f.write(f"Boundary tol.    : {BOUNDARY_TOL_PX} px  |  clDice available: {HAVE_SKIMAGE}\n")
        f.write(f"Mean prevalence  : {pairs.prevalence.mean():.4f} (fraction of foreground pixels)\n\n")
        f.write("PER-FOLD RESULTS\n" + "-" * 78 + "\n")
        f.write(folds_df[["fold", "n_test_images", "n_test_groups", "pct_test_images", "k",
                          "threshold", "pooled_dice", "mean_dice", "mean_dice_raw", "mean_iou",
                          "mean_precision", "mean_boundary_f1", "minutes"]].round(4).to_string(index=False))
        f.write("\n\nPER-IMAGE METRICS (test images across all folds)\n" + "-" * 78 + "\n")
        f.write("CI = 95% cluster-bootstrap CI of the mean, resampling SUM-projection groups.\n")
        f.write("hd95 is in pixels (lower is better); all others are 0-1 (higher is better).\n")
        f.write("dice_raw = Dice before post-processing; dice = after.\n\n")
        f.write(summary.round(4).to_string(index=False))
        f.write("\n\nPOOLED (MICRO) METRICS - all test pixels combined\n" + "-" * 78 + "\n")
        for k_, v in pooled.items():
            f.write(f"  {k_:<11}: {v:.4f}\n")
        f.write("\nINTERPRETATION NOTES\n" + "-" * 78 + "\n")
        f.write(f"* Accuracy predicting all-background would be ~{1 - pooled['prevalence']:.3f}; "
                "compare accuracy to this baseline.\n")
        f.write(f"* PR-AUC chance level equals prevalence (~{pooled['prevalence']:.3f}).\n")
        f.write("* Precision < recall -> over-segmentation; recall < precision -> under-segmentation.\n")
        f.write("* Boundary F1 / surface Dice / clDice tolerate small offsets and reward continuity,\n"
                "  which matters for thin membranes where 1-px shifts collapse Dice.\n")
        f.write(f"\nTotal runtime: {(time.time() - t_start) / 60:.1f} min\n")

    print("\n" + summary.round(4).to_string(index=False))
    print(f"\nPooled Dice = {pooled['dice']:.4f}, pooled PR-AUC = {pooled['pr_auc']:.4f}")
    print(f"Outputs written to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()