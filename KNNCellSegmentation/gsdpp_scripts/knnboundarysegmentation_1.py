"""
KNN pixel-wise foreground/background segmentation with group k-fold cross-validation.

Pairing rule:  20250522-E3_SUM_slice_3.tif  <->  20250522-E3_slice_3.npy
Group rule:    20250522-E3_SUM  (everything before "_slice_<n>")

Pipeline (per outer fold):
  1. Outer GroupKFold (5 folds ~ 80% train / 20% test, no group shared between sets)
  2. Inner GroupKFold on the training groups only -> tune k (neighbors) and threshold
  3. Fit StandardScaler + KNN on sampled training pixels
  4. Predict every pixel of every test image -> compute metrics
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage as ndi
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
SHARED_FOLDS_CSV = None       # path to an existing fold_assignments.csv to reuse (e.g. from a colleague)

# KNN hyperparameters
K_GRID = [3, 5, 9, 15, 25, 41]
THRESH_GRID = np.round(np.arange(0.05, 0.96, 0.05), 2)
DEFAULT_K = 15                # used only if too few groups for inner tuning
DEFAULT_THRESH = 0.5
WEIGHTS = "distance"          # "distance" or "uniform"

# Features
SIGMAS = (1.0, 2.0, 4.0)      # Gaussian scales (pixels); membranes are thin, keep scales small

# Pixel sampling (KNN cannot use every training pixel; it would be far too slow)
FG_PER_IMAGE = 2000           # foreground pixels sampled per training image
BG_PER_IMAGE = 2000           # background pixels sampled per training image
HARD_NEG_FRACTION = 0.5       # fraction of background drawn from a band next to the membrane
HARD_NEG_BAND_PX = 5          # width of that band
MAX_TRAIN_PIXELS = 150_000    # cap on total training pixels per model
VAL_PIXELS_PER_IMAGE = 5000   # natural-prevalence pixels per image for inner tuning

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

METRICS = ["dice", "iou", "precision", "recall", "accuracy", "specificity",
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


def feature_names() -> list[str]:
    names = ["intensity"]
    for s in SIGMAS:
        names += [f"gauss_s{s}", f"gradmag_s{s}", f"hess_l1_s{s}",
                  f"hess_l2_s{s}", f"localstd_s{s}"]
    return names


def compute_features(img: np.ndarray) -> np.ndarray:
    """Multi-scale per-pixel features -> (H, W, n_features) float32.
    Hessian eigenvalues act as ridge (membrane) detectors."""
    x = normalize(img)
    feats = [x]
    for s in SIGMAS:
        g = ndi.gaussian_filter(x, s)
        gm = ndi.gaussian_gradient_magnitude(x, s)
        hrr = ndi.gaussian_filter(x, s, order=(2, 0)) * s**2
        hcc = ndi.gaussian_filter(x, s, order=(0, 2)) * s**2
        hrc = ndi.gaussian_filter(x, s, order=(1, 1)) * s**2
        tmp = np.sqrt((hrr - hcc) ** 2 + 4 * hrc ** 2)
        l1 = 0.5 * (hrr + hcc + tmp)
        l2 = 0.5 * (hrr + hcc - tmp)        # strongly negative on bright ridges
        lstd = np.sqrt(np.maximum(ndi.gaussian_filter(x * x, s) - g * g, 0))
        feats += [g, gm, l1, l2, lstd]
    return np.stack(feats, axis=-1).astype(np.float32)


# ======================================================================
# PIXEL SAMPLING
# ======================================================================
def _choice(idx: np.ndarray, n: int, rng) -> np.ndarray:
    if n <= 0 or idx.size == 0:
        return np.empty(0, dtype=np.int64)
    return rng.choice(idx, size=min(n, idx.size), replace=False)


def sample_pixels(F: np.ndarray, mask: np.ndarray, rng):
    """Balanced training sample (with hard negatives) + natural-prevalence validation sample."""
    nf = F.shape[-1]
    flatF = F.reshape(-1, nf)
    y = mask.ravel()

    fg_idx = np.flatnonzero(y)
    if fg_idx.size and HARD_NEG_FRACTION > 0:
        band = ndi.binary_dilation(mask, iterations=HARD_NEG_BAND_PX) & ~mask
    else:
        band = np.zeros_like(mask)
    band_idx = np.flatnonzero(band.ravel())
    far_idx = np.flatnonzero((~mask & ~band).ravel())

    sel_fg = _choice(fg_idx, FG_PER_IMAGE, rng)
    sel_hard = _choice(band_idx, int(BG_PER_IMAGE * HARD_NEG_FRACTION), rng)
    sel_far = _choice(far_idx, BG_PER_IMAGE - sel_hard.size, rng)
    tr_idx = np.concatenate([sel_fg, sel_hard, sel_far])

    val_idx = _choice(np.arange(y.size), VAL_PIXELS_PER_IMAGE, rng)
    return flatF[tr_idx], y[tr_idx], flatF[val_idx], y[val_idx]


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


# ======================================================================
# KNN (scaler + neighbor index; probabilities for many k at once)
# ======================================================================
def knn_fit(X, y):
    scaler = StandardScaler().fit(X)            # fit on TRAINING pixels only
    nn = NearestNeighbors(n_jobs=N_JOBS).fit(scaler.transform(X))
    return scaler, nn, y.astype(np.float32)


def knn_proba(model, X, ks) -> dict[int, np.ndarray]:
    """P(foreground) for every k in ks from a single neighbor query (neighbors are sorted)."""
    scaler, nn, ytr = model
    ks = [k for k in ks if k <= len(ytr)]
    kmax = max(ks)
    out = {k: np.empty(len(X), dtype=np.float32) for k in ks}
    for s in range(0, len(X), PREDICT_BATCH):
        Xb = scaler.transform(X[s:s + PREDICT_BATCH])
        dist, idx = nn.kneighbors(Xb, n_neighbors=kmax)
        lab = ytr[idx]
        w = 1.0 / (dist + 1e-6) if WEIGHTS == "distance" else np.ones_like(dist)
        cw, cwl = np.cumsum(w, axis=1), np.cumsum(w * lab, axis=1)
        for k in ks:
            out[k][s:s + len(Xb)] = cwl[:, k - 1] / cw[:, k - 1]
    return out


def f1_score_binary(y, pred) -> float:
    tp = np.sum(y & pred); fp = np.sum(~y & pred); fn = np.sum(y & ~pred)
    d = 2 * tp + fp + fn
    return 1.0 if d == 0 else 2 * tp / d


def tune_hyperparameters(train_df, samples, rng):
    """Nested group CV on training groups only -> best (k, threshold) by pooled pixel F1 (= Dice)."""
    groups = train_df.group.to_numpy()
    if len(np.unique(groups)) < N_INNER_FOLDS:
        print("    Too few groups for inner tuning; using defaults.")
        return DEFAULT_K, DEFAULT_THRESH, None

    ids = train_df.image_id.to_numpy()
    score = np.zeros((len(K_GRID), len(THRESH_GRID)))
    for tr, va in GroupKFold(N_INNER_FOLDS).split(ids, groups=groups):
        model = knn_fit(*gather_train(ids[tr], samples, rng))
        Xva, yva = gather_val(ids[va], samples)
        probs = knn_proba(model, Xva, K_GRID)
        for i, k in enumerate(K_GRID):
            if k not in probs:
                score[i, :] -= np.inf
                continue
            for j, t in enumerate(THRESH_GRID):
                score[i, j] += f1_score_binary(yva, probs[k] >= t)
    score /= N_INNER_FOLDS
    i, j = np.unravel_index(np.argmax(score), score.shape)
    table = pd.DataFrame(score, index=[f"k={k}" for k in K_GRID],
                         columns=[f"t={t:.2f}" for t in THRESH_GRID])
    return K_GRID[i], float(THRESH_GRID[j]), table


def predict_proba_image(model, k, img) -> np.ndarray:
    F = compute_features(img)
    H, W, nf = F.shape
    return knn_proba(model, F.reshape(-1, nf), [k])[k].reshape(H, W)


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
    cols = [c for c in ["dice", "iou", "precision", "recall", "pr_auc",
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

        model = knn_fit(*gather_train(tr_df.image_id.to_numpy(), samples, rng))

        for n, row in enumerate(te_df.itertuples()):
            img, gt = load_image(row.image_path), load_mask(row.mask_path)
            prob = predict_proba_image(model, k, img)
            pred = prob >= thr
            m = compute_all_metrics(gt, pred, prob)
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
            print(f"    {row.image_id}: Dice={m['dice']:.3f}  IoU={m['iou']:.3f}  "
                  f"BF1={m['boundary_f1']:.3f}")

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
        f.write("KNN PIXEL-WISE SEGMENTATION - GROUP K-FOLD CROSS-VALIDATION SUMMARY\n")
        f.write("=" * 78 + "\n\n")
        f.write(f"Data folder      : {DATA_DIR}\n")
        f.write(f"Images / groups  : {len(pairs)} images from {n_groups} SUM projections\n")
        f.write(f"Outer CV         : {N_OUTER_FOLDS}-fold GroupKFold (~80/20 train/test)\n")
        f.write(f"Inner CV         : {N_INNER_FOLDS}-fold GroupKFold for k and threshold\n")
        f.write(f"Features ({len(feature_names())})    : {', '.join(feature_names())}\n")
        f.write(f"KNN weights      : {WEIGHTS}\n")
        f.write(f"Boundary tol.    : {BOUNDARY_TOL_PX} px  |  clDice available: {HAVE_SKIMAGE}\n")
        f.write(f"Mean prevalence  : {pairs.prevalence.mean():.4f} (fraction of foreground pixels)\n\n")
        f.write("PER-FOLD RESULTS\n" + "-" * 78 + "\n")
        f.write(folds_df[["fold", "n_test_images", "n_test_groups", "pct_test_images", "k",
                          "threshold", "pooled_dice", "mean_dice", "mean_iou",
                          "mean_boundary_f1", "minutes"]].round(4).to_string(index=False))
        f.write("\n\nPER-IMAGE METRICS (test images across all folds)\n" + "-" * 78 + "\n")
        f.write("CI = 95% cluster-bootstrap CI of the mean, resampling SUM-projection groups.\n")
        f.write("hd95 is in pixels (lower is better); all others are 0-1 (higher is better).\n\n")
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