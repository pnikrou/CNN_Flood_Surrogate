"""Training code for the CNN flood-inundation surrogate (FiLM U-Net).

Inputs per river reach: DEM, slope (computed from the DEM), distance to the
main channel, land cover (5 classes) and a 48-hour discharge window with ten
event-history features. Targets: LISFLOOD-FP hourly water depth, wet where
depth > 0.1 m.

Folder layout expected under TRAIN_ROOT (default: data/training):
    case01/ ... case20/
        dem.tif, lulc.tif, Distance_to_Flowline.tif, hydrograph.csv
        FIM01/ ... FIM10/   hourly depth maps fimNN-HHHH.tif (scenario NN)

Environment variables:
    TRAIN_ROOT       folder with the 20 training reaches
    CNN_OUTPUT_DIR   where models, history and patch manifests are written (default: runs)
    CNN_SMOKE=1      short test run

Validation reaches: case01, case09 and case11. The final model is the one
with the best validation F1 on the falling limb (best_falling_model.h5).
"""


import os, re, glob, json, random, warnings, threading
from pathlib import Path

import numpy as np
import pandas as pd

import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject
from rasterio.transform import Affine

import tensorflow as tf
from target_utils import load_cached_mask_valid
from tensorflow.keras import mixed_precision

warnings.filterwarnings("ignore", category=UserWarning)

import os as _os
ROOT = Path(_os.environ.get("TRAIN_ROOT", "data/training"))
OUTPUT_ROOT = Path(_os.environ.get("CNN_OUTPUT_DIR", "runs"))

CASES = []
for i in range(1, 21):
    cname = f"case{i:02d}"
    cpath = ROOT / cname
    if cpath.exists():
        CASES.append({
            "name": cname,
            "path": cpath,
            "hydrograph": "hydrograph.csv",
            "scenarios": [f"{j:02d}" for j in range(1, 11)],
        })

print(f"Detected {len(CASES)} cases:")
print([c["name"] for c in CASES])

PATCH_SIZE   = 128
PATCH_STRIDE = 128

WINDOW_W   = 48
BATCH_SIZE = 32

SMOKE = os.environ.get("CNN_SMOKE", "0") == "1"
EPOCHS    = 2 if SMOKE else 5
MIN_CYCLES = EPOCHS
VAL_SPLIT = 0.15
SEED      = 42

N_SCALAR = 10

SPATIAL_CHANNELS = 9

MODEL_ROOT = OUTPUT_ROOT
PROD_SAVE_ROOT = MODEL_ROOT / "cnn_training"
SAVE_ROOT = MODEL_ROOT / "cnn_training_smoke" if SMOKE else PROD_SAVE_ROOT
MANIFEST_SOURCE_ROOT = PROD_SAVE_ROOT
SAVE_ROOT.mkdir(parents=True, exist_ok=True)
PROD_SAVE_ROOT.mkdir(parents=True, exist_ok=True)

BACKUP_ROOT = MODEL_ROOT / ("backup_smoke" if SMOKE else "backup")
try:
    BACKUP_ROOT.mkdir(parents=True, exist_ok=True)
except Exception as _e:
    print(f"WARNING: could not create backup root {BACKUP_ROOT}: {_e}")

GLOBAL_STATS_PATH = PROD_SAVE_ROOT / "global_stats.json"

SMOKE_CHUNKS_PER_CYCLE = 6
SMOKE_TRAIN_STEPS = 25
if SMOKE:
    print("\n*** CNN_SMOKE=1: short test run ***\n")

print("Configuration loaded.")
print("ROOT:", ROOT)
print("MODEL_ROOT:", MODEL_ROOT)
print("SAVE_ROOT:", SAVE_ROOT)

rng = np.random.default_rng(SEED)
random.seed(SEED)
tf.random.set_seed(SEED)

mixed_precision.set_global_policy("float32")
tf.config.optimizer.set_jit(False)

strategy = tf.distribute.MirroredStrategy()
print("Using strategy:", type(strategy).__name__)
print("Replicas in sync:", strategy.num_replicas_in_sync)

VAL_CASE_LIST = ["case01", "case09", "case11"]
HYDROGRAPH_TWIN_GROUPS = [{"case04", "case16"}]

_all_case_names = {c["name"] for c in CASES}
_missing_val = sorted(set(VAL_CASE_LIST) - _all_case_names)
assert not _missing_val, f"VAL_CASE_LIST cases not found under {ROOT}: {_missing_val}"

VAL_CASES   = [c for c in CASES if c["name"] in set(VAL_CASE_LIST)]
TRAIN_CASES = [c for c in CASES if c["name"] not in set(VAL_CASE_LIST)]

TRAIN_CASE_NAMES = {c["name"] for c in TRAIN_CASES}
VAL_CASE_NAMES   = {c["name"] for c in VAL_CASES}

assert VAL_CASE_NAMES == set(VAL_CASE_LIST), (VAL_CASE_NAMES, VAL_CASE_LIST)
assert not (TRAIN_CASE_NAMES & VAL_CASE_NAMES), "a case is in both TRAIN and VAL"
assert len(TRAIN_CASES) >= 16, f"only {len(TRAIN_CASES)} training cases"
for _grp in HYDROGRAPH_TWIN_GROUPS:
    assert _grp <= TRAIN_CASE_NAMES or _grp <= VAL_CASE_NAMES, \
        f"hydrograph twins {sorted(_grp)} are split across TRAIN/VAL"

print("\nTrain/Val split (explicit VAL_CASE_LIST):")
print("  TRAIN_CASES:", sorted([c["name"] for c in TRAIN_CASES]))
print("  VAL_CASES:",   sorted([c["name"] for c in VAL_CASES]))


import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject
from rasterio.transform import Affine
from pathlib import Path
import json


DIST_PROX_SCALE_METERS = 300.0


def _cellsize_from_affine(A: Affine):
    return float(abs(A.a)), float(abs(A.e))


def read_raster(path):
    with rasterio.open(path) as ds:
        arr = ds.read(1).astype(np.float32)
        prof = ds.profile.copy()
        nd = ds.nodata

    bad = ~np.isfinite(arr)
    if nd is not None:
        bad |= (arr == nd)
    bad |= (np.abs(arr) > 1e20)

    arr[bad] = np.nan
    return arr, prof


def align_to_ref(src_arr, src_prof, ref_prof, method=Resampling.nearest):
    H, W = ref_prof["height"], ref_prof["width"]
    dst = np.zeros((H, W), dtype=np.float32)

    reproject(
        np.nan_to_num(src_arr, nan=0.0),
        dst,
        src_transform=src_prof["transform"],
        src_crs=src_prof["crs"],
        dst_transform=ref_prof["transform"],
        dst_crs=ref_prof["crs"],
        resampling=method
    )
    return dst


def slope_from_dem_physical(dem, transform):
    xres, yres = _cellsize_from_affine(transform)
    gy, gx = np.gradient(dem.astype(np.float32), yres, xres)
    return np.hypot(gx, gy)


def one_hot_lulc(lu, classes=(1, 2, 3, 4, 5)):
    return np.stack([(lu == c).astype(np.float32) for c in classes], axis=0)


def list_tifs(folder: Path):
    return sorted(folder.glob("*.tif"))


def build_windowed_discharge(vec, t, W):
    pad_val = np.float32(vec[0]) if len(vec) > 0 else np.float32(0.0)
    out = np.full((W,), pad_val, dtype=np.float32)
    s = max(0, t - (W - 1))
    seg = vec[s:t+1]
    out[-len(seg):] = seg
    return out


def classify_hydrograph(vec):
    vec = np.array(vec, dtype=np.float32)
    thr = np.nanpercentile(vec, 90)
    lab = np.zeros_like(vec, dtype=np.int32)

    peak_idx = np.where(vec >= thr)[0]
    if len(peak_idx) == 0:
        return lab

    last_peak = peak_idx[-1]
    lab[peak_idx] = 1
    lab[last_peak + 1:] = 2
    return lab


def extract_patch_coords(H, W, patch, stride):
    coords = []
    for y in range(0, max(1, H - patch + 1), stride):
        for x in range(0, max(1, W - patch + 1), stride):
            coords.append((y, x))
    return coords


def fim_to_mask_and_valid(path, dem_shape, is_val=False):
    mask, valid, npz_path = load_cached_mask_valid(path, is_val=is_val)

    if mask.shape != dem_shape:
        raise RuntimeError(f"Cached mask shape {mask.shape} != expected DEM shape {dem_shape}")
    if valid.shape != dem_shape:
        raise RuntimeError(f"Cached valid shape {valid.shape} != expected DEM shape {dem_shape}")

    return mask.astype(np.float32), valid.astype(np.float32)


def compute_clean_global_stats(cases, save_path):
    all_dem = []
    all_slope = []
    all_dist = []

    for cdef in cases:
        case_root = cdef["path"]

        dem_arr, dem_prof = read_raster(case_root / "dem.tif")
        dem_valid = dem_arr[np.isfinite(dem_arr)]
        if dem_valid.size == 0:
            print(f"Skipping {cdef['name']} (no valid DEM values)")
            continue

        dem_fill = np.array(dem_arr, copy=True)
        dem_med = np.nanmedian(dem_valid)
        dem_fill[~np.isfinite(dem_fill)] = dem_med

        slope_raw = slope_from_dem_physical(dem_fill, dem_prof["transform"])
        slope_valid = slope_raw[np.isfinite(slope_raw)]

        dist_arr, dist_prof = read_raster(case_root / "Distance_to_Flowline.tif")
        if dist_arr.shape != dem_arr.shape:
            dist_arr = align_to_ref(dist_arr, dist_prof, dem_prof)

        dist_arr = np.where(np.isfinite(dist_arr), np.maximum(dist_arr, 0.0), np.nan)
        dist_log = np.log1p(dist_arr)
        dist_valid = dist_log[np.isfinite(dist_log)]

        if slope_valid.size == 0:
            print(f"Skipping slope stats for {cdef['name']} (no valid slope values)")
            continue
        if dist_valid.size == 0:
            print(f"Skipping distance stats for {cdef['name']} (no valid distance values)")
            continue

        all_dem.append(dem_valid.astype(np.float64))
        all_slope.append(slope_valid.astype(np.float64))
        all_dist.append(dist_valid.astype(np.float64))

        print(
            f"{cdef['name']}: "
            f"DEM n={dem_valid.size}, min={dem_valid.min():.3f}, max={dem_valid.max():.3f} | "
            f"SLOPE n={slope_valid.size}, min={slope_valid.min():.6f}, max={slope_valid.max():.6f} | "
            f"DIST(log1p) n={dist_valid.size}, min={dist_valid.min():.6f}, max={dist_valid.max():.6f}"
        )

    if len(all_dem) == 0:
        raise RuntimeError("No valid DEM values found across cases.")
    if len(all_slope) == 0:
        raise RuntimeError("No valid slope values found across cases.")
    if len(all_dist) == 0:
        raise RuntimeError("No valid distance values found across cases.")

    all_dem = np.concatenate(all_dem)
    all_slope = np.concatenate(all_slope)
    all_dist = np.concatenate(all_dist)

    all_qlog, all_vlog = [], []
    for cdef in cases:
        df_h = pd.read_csv(cdef["path"] / cdef["hydrograph"])
        for j in range(1, 11):
            q = df_h[f"Dis{j:02d}"].values.astype(np.float64)
            q = np.where(np.isfinite(q) & (q > 0), q, 0.0)
            n_frames = len(list_tifs(cdef["path"] / f"FIM{j:02d}"))
            if n_frames > 0:
                q = q[:n_frames]
            all_qlog.append(np.log1p(q))
            all_vlog.append(np.log1p(np.cumsum(q)))
    all_qlog = np.concatenate(all_qlog)
    all_vlog = np.concatenate(all_vlog)

    stats = {
        "dem_mean": float(np.mean(all_dem)),
        "dem_std": float(np.std(all_dem)),
        "slope_mean": float(np.mean(all_slope)),
        "slope_std": float(np.std(all_slope)),
        "dist_mean": float(np.mean(all_dist)),
        "dist_std": float(np.std(all_dist)),
        "qlog_mean": float(np.mean(all_qlog)),
        "qlog_std": float(np.std(all_qlog)),
        "vlog_mean": float(np.mean(all_vlog)),
        "vlog_std": float(np.std(all_vlog)),
    }

    for k, v in stats.items():
        if not np.isfinite(v):
            raise ValueError(f"{k} is invalid: {v}")
        if k.endswith("_std") and v <= 0:
            raise ValueError(f"{k} must be > 0, got {v}")

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w") as f:
        json.dump(stats, f, indent=2)

    print("\nSaved clean global stats to:", save_path)
    print(json.dumps(stats, indent=2))
    return stats


def load_or_build_global_stats(cases, save_path):
    required = {"dem_mean", "dem_std", "slope_mean", "slope_std", "dist_mean", "dist_std",
                "qlog_mean", "qlog_std", "vlog_mean", "vlog_std"}

    rebuild = True
    if Path(save_path).exists():
        try:
            with open(save_path, "r") as f:
                stats = json.load(f)
            if required.issubset(set(stats.keys())):
                rebuild = False
            else:
                print("Existing global_stats.json is missing required keys. Rebuilding...")
        except Exception:
            print("Could not read existing global_stats.json. Rebuilding...")

    if rebuild:
        stats = compute_clean_global_stats(cases, save_path)

    return stats


GLOBAL_STATS = load_or_build_global_stats(CASES, GLOBAL_STATS_PATH)

dem_mean   = float(GLOBAL_STATS["dem_mean"])
dem_std    = float(GLOBAL_STATS["dem_std"])
slope_mean = float(GLOBAL_STATS["slope_mean"])
slope_std  = float(GLOBAL_STATS["slope_std"])
dist_mean  = float(GLOBAL_STATS["dist_mean"])
dist_std   = float(GLOBAL_STATS["dist_std"])
qlog_mean  = float(GLOBAL_STATS["qlog_mean"])
qlog_std   = float(GLOBAL_STATS["qlog_std"])
vlog_mean  = float(GLOBAL_STATS["vlog_mean"])
vlog_std   = float(GLOBAL_STATS["vlog_std"])


class CaseData:

    def __init__(self, case_dict):
        self.name = case_dict["name"]
        self.root = case_dict["path"]
        self.hydrograph = self.root / case_dict["hydrograph"]
        self.scenarios = case_dict["scenarios"]

        dem_arr, dem_prof = read_raster(self.root / "dem.tif")
        self.transform = dem_prof["transform"]
        self.H, self.W = dem_arr.shape

        dem_norm = (dem_arr - dem_mean) / dem_std
        dem_norm[~np.isfinite(dem_norm)] = 0.0
        self.valid_dem = np.isfinite(dem_arr).astype(np.float32)

        dem_fill = np.array(dem_arr, copy=True)
        dem_valid = dem_arr[np.isfinite(dem_arr)]
        dem_med = np.nanmedian(dem_valid) if dem_valid.size > 0 else 0.0
        dem_fill[~np.isfinite(dem_fill)] = dem_med

        slope_raw = slope_from_dem_physical(dem_fill, self.transform)
        slope_norm = (slope_raw - slope_mean) / slope_std
        slope_norm[~np.isfinite(slope_norm)] = 0.0

        dist_arr, dist_prof = read_raster(self.root / "Distance_to_Flowline.tif")
        if dist_arr.shape != dem_arr.shape:
            dist_arr = align_to_ref(dist_arr, dist_prof, dem_prof)

        dist_arr = np.where(np.isfinite(dist_arr), np.maximum(dist_arr, 0.0), np.nan)

        dist_log = np.log1p(dist_arr)
        dist_norm = (dist_log - dist_mean) / dist_std
        dist_norm[~np.isfinite(dist_norm)] = 0.0

        dist_prox = np.exp(-dist_arr / DIST_PROX_SCALE_METERS)
        dist_prox[~np.isfinite(dist_prox)] = 0.0

        lulc_arr, lulc_prof = read_raster(self.root / "lulc.tif")
        if lulc_arr.shape != dem_arr.shape:
            lulc_arr = align_to_ref(lulc_arr, lulc_prof, dem_prof)
        lulc_oh = one_hot_lulc(lulc_arr)

        self.spatial = np.stack([
            dem_norm,
            slope_norm,
            dist_norm,
            dist_prox,
            lulc_oh[0],
            lulc_oh[1],
            lulc_oh[2],
            lulc_oh[3],
            lulc_oh[4],
        ], axis=0).astype(np.float32)

        df = pd.read_csv(self.hydrograph)
        self.discharge = {}
        self.discharge_raw = {}
        self.qfeat = {}
        for j in range(1, 11):
            key = f"{j:02d}"
            col = f"Dis{key}"
            q_raw = df[col].values.astype(np.float64)
            q_raw = np.where(np.isfinite(q_raw) & (q_raw > 0), q_raw, 0.0)
            self.discharge_raw[key] = q_raw.astype(np.float32)
            T = len(q_raw)

            qlog = np.log1p(q_raw)
            qln = (qlog - qlog_mean) / qlog_std
            self.discharge[key] = qln.astype(np.float32)

            maxlog_sofar = np.maximum.accumulate(qlog)
            maxn = (maxlog_sofar - qlog_mean) / qlog_std
            vlog = np.log1p(np.cumsum(q_raw))
            vn = (vlog - vlog_mean) / vlog_std
            t_idx = np.arange(T, dtype=np.float64)
            tsn = t_idx / 168.0
            is_new_max = qlog >= maxlog_sofar - 1e-12
            last_peak_t = np.maximum.accumulate(np.where(is_new_max, t_idx, -1.0))
            tsp = (t_idx - last_peak_t) / 168.0
            maxq_sofar = np.expm1(maxlog_sofar)
            rise = q_raw / (maxq_sofar + 1e-6)

            hours_since_peak = np.maximum(t_idx - last_peak_t, 0.0)
            RECESSION_DECAY_TAU_H = 200.0
            recession_decay = np.exp(-hours_since_peak / RECESSION_DECAY_TAU_H)
            qlog_base = qlog[0]
            vlog_base = vlog[0]
            maxlog_decayed = qlog_base + (maxlog_sofar - qlog_base) * recession_decay
            vlog_decayed = vlog_base + (vlog - vlog_base) * recession_decay
            maxn = (maxlog_decayed - qlog_mean) / qlog_std
            vn = (vlog_decayed - vlog_mean) / vlog_std

            def _lag_diff(v, k):
                out = np.empty_like(v)
                out[k:] = v[k:] - v[:-k]
                out[:k] = v[:k] - v[0]
                return out

            dq3  = _lag_diff(qln, 3)
            dq6  = _lag_diff(qln, 6)
            dq24 = _lag_diff(qln, 24)
            qrel = qln - qln[0]

            feat = np.stack([qln, maxn, vn, tsn, tsp, rise,
                             dq3, dq6, dq24, qrel], axis=1)
            self.qfeat[key] = feat.astype(np.float32)

        self.fim_paths = {}
        for scen in self.scenarios:
            folder = self.root / f"FIM{scen}"
            tifs = list_tifs(folder)
            if not tifs:
                raise RuntimeError(f"No flood maps found in {folder}")
            self.fim_paths[scen] = tifs

    def get_series(self, scen):
        return self.discharge[scen]

    def get_scalar_features(self, scen, t):
        f = self.qfeat[scen]
        t = min(int(t), len(f) - 1)
        return f[t]

    def get_fim_paths(self, scen):
        return self.fim_paths[scen]


import math
import numpy as np
import pandas as pd
import tensorflow as tf
from pathlib import Path

print("Loading CaseData objects...")
ALL_CASEDATA = {}
for cdef in CASES:
    cd = CaseData(cdef)
    ALL_CASEDATA[cdef["name"]] = cd
print(f"Loaded {len(ALL_CASEDATA)} cases.")


PATCH_MANIFEST_DIR = MANIFEST_SOURCE_ROOT / "patch_manifests_staged"
PATCH_MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_MANIFEST_PATH = PATCH_MANIFEST_DIR / "train_patch_manifest.csv"
VAL_MANIFEST_PATH   = PATCH_MANIFEST_DIR / "val_patch_manifest.csv"


TRAIN_CHUNK_SIZE = 75_000

VAL_PATCH_BUDGET = 24_000
if SMOKE:
    VAL_PATCH_BUDGET = 960

FLOOD_FRAC_THRESHOLD = 0.01

TARGET_FLOOD_FRAC_PER_CHUNK = 0.30


def _atomic_to_csv(df, path):
    path = Path(path)
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def atomic_json_dump(obj, path):
    path = Path(path)
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def _manifest_meta():
    from target_utils import DEPTH_THRESHOLD
    return {
        "depth_threshold": float(DEPTH_THRESHOLD),
        "flood_frac_threshold": float(FLOOD_FRAC_THRESHOLD),
        "patch_size": int(PATCH_SIZE),
        "patch_stride": int(PATCH_STRIDE),
        "cases": sorted(c["name"] for c in CASES),
    }


def build_patch_manifest(case_list, manifest_path):
    rows = []

    for cdef in case_list:
        cname = cdef["name"]
        cd = ALL_CASEDATA[cname]

        H, W = cd.H, cd.W
        coords = extract_patch_coords(H, W, PATCH_SIZE, PATCH_STRIDE)

        for scen in cd.scenarios:
            fim_paths = cd.get_fim_paths(scen)
            T = len(fim_paths)

            stage_int = classify_hydrograph(cd.get_series(scen))
            stage_names = np.array(["rising", "peak", "falling"])[stage_int]

            for t in range(T):
                mask, valid_mask = fim_to_mask_and_valid(fim_paths[t], (H, W))
                stage_t = str(stage_names[t]) if t < len(stage_names) else "rising"

                for (y, x) in coords:
                    yp, xp = y + PATCH_SIZE, x + PATCH_SIZE

                    p_mask = mask[y:yp, x:xp]
                    p_valid = valid_mask[y:yp, x:xp]

                    if p_mask.shape != (PATCH_SIZE, PATCH_SIZE):
                        continue
                    if p_valid.shape != (PATCH_SIZE, PATCH_SIZE):
                        continue

                    valid_pixels = np.sum(p_valid)
                    if valid_pixels <= 0:
                        flood_frac = 0.0
                    else:
                        flood_frac = float(np.sum(p_mask * p_valid) / valid_pixels)

                    rows.append({
                        "case": cname,
                        "scenario": str(scen).zfill(2),
                        "t": int(t),
                        "y": int(y),
                        "x": int(x),
                        "flood_frac": flood_frac,
                        "is_flood_patch": int(flood_frac >= FLOOD_FRAC_THRESHOLD),
                        "stage": stage_t,
                        "has_next": int(t < T - 1),
                    })

    df = pd.DataFrame(rows)
    _atomic_to_csv(df, manifest_path)

    print(f"Saved patch manifest: {manifest_path}")
    print(f"Total patches in manifest: {len(df):,}")
    print(f"Flood patches: {(df['is_flood_patch'] == 1).sum():,}")
    print(f"Background patches: {(df['is_flood_patch'] == 0).sum():,}")
    return df


def load_or_build_patch_manifest(case_list, manifest_path):
    manifest_path = Path(manifest_path)

    if manifest_path.exists():
        df = pd.read_csv(
            manifest_path,
            dtype={
                "case": "string",
                "scenario": "string",
                "t": np.int32,
                "y": np.int32,
                "x": np.int32,
                "flood_frac": np.float32,
                "is_flood_patch": np.int8,
                "stage": "string",
                "has_next": np.int8,
            }
        )
        print(f"Loaded existing patch manifest: {manifest_path}")
        print(f"Total patches in manifest: {len(df):,}")
        print(f"Flood patches: {(df['is_flood_patch'] == 1).sum():,}")
        print(f"Background patches: {(df['is_flood_patch'] == 0).sum():,}")
        return df

    return build_patch_manifest(case_list, manifest_path)


ALL_CASE_NAMES = sorted(set(TRAIN_CASE_NAMES) | set(VAL_CASE_NAMES))
ALL_CASES = TRAIN_CASES + VAL_CASES
ALL_MANIFEST_PATH = PATCH_MANIFEST_DIR / "all_patch_manifest.csv"

MANIFEST_META_PATH = PATCH_MANIFEST_DIR / "manifest_meta.json"
_MANIFEST_FILES = (ALL_MANIFEST_PATH, TRAIN_MANIFEST_PATH, VAL_MANIFEST_PATH)
_want_meta = _manifest_meta()
try:
    _have_meta = json.load(open(MANIFEST_META_PATH)) if MANIFEST_META_PATH.exists() else None
except Exception:
    _have_meta = None
if _have_meta != _want_meta:
    if any(p.exists() for p in _MANIFEST_FILES):
        print(f"Patch manifest in {PATCH_MANIFEST_DIR} was built with different or unknown "
              f"settings ({_have_meta}) -> REBUILDING for {_want_meta}.")
    for _p in _MANIFEST_FILES:
        _p.unlink(missing_ok=True)

if TRAIN_MANIFEST_PATH.exists() and VAL_MANIFEST_PATH.exists():
    _all_manifest = pd.concat([
        pd.read_csv(TRAIN_MANIFEST_PATH),
        pd.read_csv(VAL_MANIFEST_PATH),
    ], ignore_index=True)
else:
    _all_manifest = load_or_build_patch_manifest(ALL_CASES, ALL_MANIFEST_PATH)
    _atomic_to_csv(_all_manifest, TRAIN_MANIFEST_PATH)
    _atomic_to_csv(_all_manifest, VAL_MANIFEST_PATH)
    atomic_json_dump(_want_meta, MANIFEST_META_PATH)
    print(f"Patch manifest metadata written: {_want_meta}")

_all_manifest = _all_manifest.drop_duplicates().reset_index(drop=True)


def fix_manifest_stages(mdf):
    maps = []
    for (cname, scen), t_max in mdf.groupby(["case", "scenario"], observed=True)["t"].max().items():
        T = int(t_max) + 1
        s = str(scen).zfill(2)
        stage_int = classify_hydrograph(ALL_CASEDATA[cname].discharge_raw[s][:T])
        names = np.array(["rising", "peak", "falling"])[stage_int]
        maps.append(pd.DataFrame({"case": cname, "scenario": scen,
                                  "t": np.arange(T, dtype=mdf["t"].dtype),
                                  "stage_fixed": names[:T]}))
    m = pd.concat(maps, ignore_index=True)
    out = mdf.merge(m, on=["case", "scenario", "t"], how="left")
    if out["stage_fixed"].isna().any():
        raise RuntimeError("Stage relabeling failed: unmatched (case, scenario, t) rows.")
    n_changed = int((out["stage_fixed"] != out["stage"]).sum())
    before = out["stage"].value_counts().to_dict()
    out["stage"] = out["stage_fixed"]
    out = out.drop(columns=["stage_fixed"])
    after = out["stage"].value_counts().to_dict()
    print(f"Stage relabeling: {n_changed:,} of {len(out):,} rows changed")
    print(f"  before: {before}\n  after:  {after}")
    return out


_all_manifest = fix_manifest_stages(_all_manifest)


THIN_REL_CHANGE = 0.01
THIN_MAX_GAP = 4


def thin_manifest_frames(manifest_df):
    fr = (manifest_df.groupby(["case", "scenario", "t"], observed=True)["flood_frac"]
          .sum().reset_index().sort_values(["case", "scenario", "t"]))

    keep_rows = []
    for (_, _), g in fr.groupby(["case", "scenario"], observed=True, sort=False):
        ext = g["flood_frac"].to_numpy()
        T = len(ext)
        mx = ext.max() if ext.max() > 0 else 1.0
        keep = np.zeros(T, dtype=bool)
        keep[0] = True
        last = 0
        for i in range(1, T):
            if (abs(ext[i] - ext[last]) >= THIN_REL_CHANGE * mx
                    or (i - last) >= THIN_MAX_GAP or i == T - 1):
                keep[i] = True
                last = i
        keep_rows.append(g[keep])

    kept = pd.concat(keep_rows, ignore_index=True)[["case", "scenario", "t"]]
    out = manifest_df.merge(kept, on=["case", "scenario", "t"], how="inner")
    print(f"Frame thinning: {fr.shape[0]:,} frames -> {kept.shape[0]:,} kept | "
          f"patches {len(manifest_df):,} -> {len(out):,}")
    return out.reset_index(drop=True)


_all_manifest = thin_manifest_frames(_all_manifest)

TRAIN_MANIFEST_DF = _all_manifest[_all_manifest["case"].isin(TRAIN_CASE_NAMES)].reset_index(drop=True)
VAL_MANIFEST_DF   = _all_manifest[_all_manifest["case"].isin(VAL_CASE_NAMES)].reset_index(drop=True)
del _all_manifest

print(f"Manifests re-split by randomized cases (after thinning):")
print(f"  TRAIN patches: {len(TRAIN_MANIFEST_DF):,}")
print(f"  VAL patches:   {len(VAL_MANIFEST_DF):,}")


DEEP_RECESSION_RISE_THRESH = 0.3


def _lookup_rise(df):
    df = df.reset_index(drop=True)
    rise_vals = np.empty(len(df), dtype=np.float32)
    for (case, scen), grp in df.groupby(["case", "scenario"], sort=False):
        scen_key = str(scen).zfill(2)
        qfeat = ALL_CASEDATA[case].qfeat[scen_key]
        t_arr = np.clip(grp["t"].to_numpy(), 0, len(qfeat) - 1)
        rise_vals[grp.index.to_numpy()] = qfeat[t_arr, 5]
    return df, rise_vals


def _split_falling_by_depth(falling_df):
    if len(falling_df) == 0:
        return falling_df, falling_df
    falling_df, rise_vals = _lookup_rise(falling_df)
    deep_mask = rise_vals < DEEP_RECESSION_RISE_THRESH
    return falling_df[~deep_mask], falling_df[deep_mask]


FLOOD_STRATUM_WEIGHTS = {"rising": 1 / 3, "peak": 1 / 3,
                         "falling_shallow": 1 / 6, "falling_deep": 1 / 6}
MAX_STRATUM_REPEAT = 4.0
_PLAN_LOGGED_SEEDS = set()


def _allocate_flood_budget(pool_sizes, flood_per_chunk, n_chunks):
    caps = {s: max(1, int(MAX_STRATUM_REPEAT * n / max(1, n_chunks)))
            for s, n in pool_sizes.items()}
    alloc = {s: 0 for s in pool_sizes}
    open_s = [s for s in pool_sizes if caps[s] > 0]
    remaining = float(flood_per_chunk)
    while remaining >= 1 and open_s:
        wsum = sum(FLOOD_STRATUM_WEIGHTS[s] for s in open_s)
        grant = {s: remaining * FLOOD_STRATUM_WEIGHTS[s] / wsum for s in open_s}
        remaining = 0.0
        still_open = []
        for s in open_s:
            room = caps[s] - alloc[s]
            if grant[s] >= room:
                alloc[s] += room
                remaining += grant[s] - room
            else:
                alloc[s] += grant[s]
                still_open.append(s)
        open_s = still_open
    out = {s: int(np.floor(v)) for s, v in alloc.items()}
    left = min(int(flood_per_chunk) - sum(out.values()),
               sum(max(0, caps[s] - out[s]) for s in out))
    for s in sorted(out, key=lambda k: alloc[k] - out[k], reverse=True):
        if left <= 0:
            break
        if out[s] < caps[s]:
            out[s] += 1
            left -= 1
    return out


def build_train_chunk_plan(train_manifest_df, chunk_size, seed,
                           target_flood_frac=TARGET_FLOOD_FRAC_PER_CHUNK):
    flood_df = train_manifest_df[train_manifest_df["is_flood_patch"] == 1].copy()
    back_df  = train_manifest_df[train_manifest_df["is_flood_patch"] == 0].copy()

    back_df = back_df.sample(frac=1.0, random_state=seed + 1).reset_index(drop=True)

    back_per_chunk  = max(1, int(chunk_size * (1.0 - target_flood_frac)))
    flood_per_chunk = max(1, int(chunk_size * target_flood_frac))

    n_chunks = int(math.ceil(len(back_df) / back_per_chunk))

    back_df["chunk_id"] = np.arange(len(back_df)) // back_per_chunk
    back_df["chunk_id"] = back_df["chunk_id"].clip(upper=n_chunks - 1)

    STAGES = ("rising", "peak", "falling")
    stage_dfs = {s: flood_df[flood_df["stage"] == s] for s in STAGES}
    for s in STAGES:
        if len(stage_dfs[s]) == 0:
            print(f"WARNING: no flood patches found for stage='{s}'; its share of "
                  f"the per-chunk flood budget is redistributed to the other stages.")

    falling_df = stage_dfs.pop("falling")
    stage_dfs["falling_shallow"], stage_dfs["falling_deep"] = _split_falling_by_depth(falling_df)
    if len(falling_df) > 0 and len(stage_dfs["falling_deep"]) == 0:
        print("WARNING: no falling_deep (rise < 0.3) flood patches found; its "
              "share of the per-chunk flood budget is redistributed.")

    SAMPLING_STAGES = ("rising", "peak", "falling_shallow", "falling_deep")
    available_stages = [s for s in SAMPLING_STAGES if len(stage_dfs[s]) > 0]
    if not available_stages:
        raise RuntimeError("No flood patches available in any stage: cannot build chunk plan.")

    per_chunk = _allocate_flood_budget(
        {s: len(stage_dfs[s]) for s in available_stages}, flood_per_chunk, n_chunks)
    if seed not in _PLAN_LOGGED_SEEDS:
        _PLAN_LOGGED_SEEDS.add(seed)
        print(f"Flood-stratum plan (seed {seed}, {n_chunks} chunks, "
              f"{flood_per_chunk:,} flood patches/chunk):")
        for s in available_stages:
            pool_n = len(stage_dfs[s])
            print(f"  {s:16s} pool {pool_n:>9,}  per chunk {per_chunk[s]:>6,} "
                  f"(target share {FLOOD_STRATUM_WEIGHTS[s]:.3f})  "
                  f"x{per_chunk[s] * n_chunks / pool_n:.2f} per cycle")

    flood_parts = []
    for i, s in enumerate(available_stages):
        n_this_stage = per_chunk[s]
        if n_this_stage <= 0:
            continue
        total_needed = n_this_stage * n_chunks
        pool = stage_dfs[s]
        replace = total_needed > len(pool)
        sampled = pool.sample(
            n=total_needed, replace=replace, random_state=seed + 10 + i
        ).reset_index(drop=True)
        sampled["chunk_id"] = np.arange(len(sampled)) // n_this_stage
        sampled["chunk_id"] = sampled["chunk_id"].clip(upper=n_chunks - 1)
        flood_parts.append(sampled)

    flood_sampled = pd.concat(flood_parts, axis=0, ignore_index=True)

    chunk_df = pd.concat([flood_sampled, back_df], axis=0, ignore_index=True)
    chunk_df = chunk_df.sample(frac=1.0, random_state=seed + 2).reset_index(drop=True)

    return chunk_df, n_chunks


def get_train_chunk_manifest(train_manifest_df, chunk_size, cycle_seed, chunk_id):
    chunk_df, n_chunks = build_train_chunk_plan(train_manifest_df, chunk_size, cycle_seed)

    if chunk_id < 0 or chunk_id >= n_chunks:
        raise ValueError(f"chunk_id must be between 0 and {n_chunks - 1}, got {chunk_id}")

    out = chunk_df[chunk_df["chunk_id"] == chunk_id].drop(columns=["chunk_id"]).reset_index(drop=True)
    return out, n_chunks


def build_train_chunk_plan_paired(train_manifest_df, chunk_size, seed,
                                  target_flood_frac=TARGET_FLOOD_FRAC_PER_CHUNK):
    return build_train_chunk_plan(train_manifest_df, chunk_size, seed, target_flood_frac)


def get_train_chunk_manifest_paired(train_manifest_df, chunk_size, cycle_seed, chunk_id):
    chunk_df, n_chunks = build_train_chunk_plan_paired(train_manifest_df, chunk_size, cycle_seed)

    if chunk_id < 0 or chunk_id >= n_chunks:
        raise ValueError(f"chunk_id must be between 0 and {n_chunks - 1}, got {chunk_id}")

    out = chunk_df[chunk_df["chunk_id"] == chunk_id].drop(columns=["chunk_id"]).reset_index(drop=True)
    return out, n_chunks


VAL_STRATA_STAGES = ("rising", "peak", "falling_shallow", "falling_deep")
VAL_FALLING_STRATA = ("falling_shallow", "falling_deep")


def _label_val_strata(manifest_df):
    df, rise_vals = _lookup_rise(manifest_df)
    df = df.copy()
    stage = df["stage"].astype(str).to_numpy()
    lab = stage.astype(object)
    fall = stage == "falling"
    deep = rise_vals < DEEP_RECESSION_RISE_THRESH
    lab[fall & deep] = "falling_deep"
    lab[fall & ~deep] = "falling_shallow"
    df["val_stratum"] = lab.astype(str)
    return df


def _stratified_sample(df, patch_budget, seed):
    strata = [(f, s) for f in (1, 0) for s in VAL_STRATA_STAGES]
    per = int(patch_budget) // len(strata)
    deficit = int(patch_budget) - per * len(strata)
    taken = []
    for i, (f, s) in enumerate(strata):
        pool = df[(df["is_flood_patch"] == f) & (df["val_stratum"] == s)]
        n = min(per, len(pool))
        deficit += per - n
        if n > 0:
            taken.append(pool.sample(n=n, replace=False, random_state=seed + i))
    if deficit > 0:
        used_idx = pd.concat(taken).index if taken else pd.Index([])
        rest = df.drop(index=used_idx)
        n_extra = min(deficit, len(rest))
        if n_extra > 0:
            taken.append(rest.sample(n=n_extra, replace=False, random_state=seed + 99))
    return pd.concat(taken) if taken else df.iloc[0:0]


def sample_validation_manifest(manifest_df, patch_budget, seed):
    if patch_budget <= 0:
        raise ValueError("VAL_PATCH_BUDGET must be > 0")

    df = _label_val_strata(manifest_df)
    cases = sorted(df["case"].astype(str).unique())
    if len(cases) == 0:
        raise RuntimeError("Validation manifest is empty.")
    base, rem = divmod(int(patch_budget), len(cases))

    parts = []
    for ci, cname in enumerate(cases):
        sub = df[df["case"].astype(str) == cname]
        budget_c = base + (1 if ci < rem else 0)
        part = _stratified_sample(sub, budget_c, seed + 1000 * ci)
        if len(part) < budget_c:
            print(f"WARNING: val case {cname} has only {len(part):,} patches for its "
                  f"{budget_c:,}-patch share; topping up from the other val cases.")
        parts.append(part)
    sampled = pd.concat(parts)

    short = int(patch_budget) - len(sampled)
    if short > 0:
        rest = df.drop(index=sampled.index)
        n_extra = min(short, len(rest))
        if n_extra > 0:
            sampled = pd.concat([sampled, rest.sample(n=n_extra, replace=False,
                                                      random_state=seed + 7777)])
    if not sampled.index.is_unique:
        raise RuntimeError("Validation sample contains duplicate manifest rows.")

    sampled = sampled.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    print("Validation sample (per case x flood x stratum):\n" +
          pd.crosstab(sampled["case"], [sampled["is_flood_patch"], sampled["val_stratum"]]).to_string())
    return sampled


_aug_rng = np.random.default_rng(SEED + 999)


def augment_patch(Xsp, Ym, Yv):
    if _aug_rng.random() > 0.5:
        Xsp = Xsp[:, :, ::-1].copy()
        Ym = Ym[:, ::-1].copy()
        Yv = Yv[:, ::-1].copy()
    if _aug_rng.random() > 0.5:
        Xsp = Xsp[:, ::-1, :].copy()
        Ym = Ym[::-1, :].copy()
        Yv = Yv[::-1, :].copy()
    k = int(_aug_rng.integers(0, 4))
    if k > 0:
        Xsp = np.rot90(Xsp, k, axes=(1, 2)).copy()
        Ym = np.rot90(Ym, k, axes=(0, 1)).copy()
        Yv = np.rot90(Yv, k, axes=(0, 1)).copy()
    return Xsp, Ym, Yv


def patch_iterator_from_manifest(manifest_df, window_W, augment=False):
    for row in manifest_df.itertuples(index=False):
        cname = row.case
        scen = str(row.scenario).zfill(2)
        t = int(row.t)
        y = int(row.y)
        x = int(row.x)

        cd = ALL_CASEDATA[cname]

        yp, xp = y + PATCH_SIZE, x + PATCH_SIZE

        Xsp = cd.spatial[:, y:yp, x:xp]
        if Xsp.shape != (SPATIAL_CHANNELS, PATCH_SIZE, PATCH_SIZE):
            continue

        series = cd.get_series(scen)
        Xt = build_windowed_discharge(series, t, WINDOW_W)
        Xs = cd.get_scalar_features(scen, t)

        fim_paths = cd.get_fim_paths(scen)
        mask, valid_mask = fim_to_mask_and_valid(fim_paths[t], (cd.H, cd.W))

        Ym = mask[y:yp, x:xp]
        Yv = valid_mask[y:yp, x:xp]

        if Ym.shape != (PATCH_SIZE, PATCH_SIZE):
            continue
        if Yv.shape != (PATCH_SIZE, PATCH_SIZE):
            continue

        if augment:
            Xsp, Ym, Yv = augment_patch(Xsp, Ym, Yv)

        yield (
            Xsp.astype(np.float32),
            Xt.astype(np.float32),
            Xs.astype(np.float32),
            Ym.astype(np.float32),
            Yv.astype(np.float32),
        )


def augment_patch_paired(Xsp, Ym_t, Yv_t, Ym_t1, Yv_t1):
    if _aug_rng.random() > 0.5:
        Xsp = Xsp[:, :, ::-1].copy()
        Ym_t = Ym_t[:, ::-1].copy();  Yv_t = Yv_t[:, ::-1].copy()
        Ym_t1 = Ym_t1[:, ::-1].copy(); Yv_t1 = Yv_t1[:, ::-1].copy()
    if _aug_rng.random() > 0.5:
        Xsp = Xsp[:, ::-1, :].copy()
        Ym_t = Ym_t[::-1, :].copy();  Yv_t = Yv_t[::-1, :].copy()
        Ym_t1 = Ym_t1[::-1, :].copy(); Yv_t1 = Yv_t1[::-1, :].copy()
    k = int(_aug_rng.integers(0, 4))
    if k > 0:
        Xsp = np.rot90(Xsp, k, axes=(1, 2)).copy()
        Ym_t = np.rot90(Ym_t, k, axes=(0, 1)).copy();   Yv_t = np.rot90(Yv_t, k, axes=(0, 1)).copy()
        Ym_t1 = np.rot90(Ym_t1, k, axes=(0, 1)).copy(); Yv_t1 = np.rot90(Yv_t1, k, axes=(0, 1)).copy()
    return Xsp, Ym_t, Yv_t, Ym_t1, Yv_t1


def paired_patch_iterator_from_manifest(manifest_df, window_W, augment=False):
    for row in manifest_df.itertuples(index=False):
        cname = row.case
        scen = str(row.scenario).zfill(2)
        t = int(row.t)
        y = int(row.y)
        x = int(row.x)

        cd = ALL_CASEDATA[cname]
        fim_paths = cd.get_fim_paths(scen)
        T = len(fim_paths)
        if t + 1 >= T:
            t = max(0, T - 2)

        yp, xp = y + PATCH_SIZE, x + PATCH_SIZE

        Xsp = cd.spatial[:, y:yp, x:xp]
        if Xsp.shape != (SPATIAL_CHANNELS, PATCH_SIZE, PATCH_SIZE):
            continue

        series = cd.get_series(scen)
        hydro_t  = build_windowed_discharge(series, t,     WINDOW_W)
        hydro_t1 = build_windowed_discharge(series, t + 1, WINDOW_W)
        scal_t   = cd.get_scalar_features(scen, t)
        scal_t1  = cd.get_scalar_features(scen, t + 1)

        mask_t,  valid_t  = fim_to_mask_and_valid(fim_paths[t],     (cd.H, cd.W))
        mask_t1, valid_t1 = fim_to_mask_and_valid(fim_paths[t + 1], (cd.H, cd.W))

        Ym_t,  Yv_t  = mask_t[y:yp, x:xp],  valid_t[y:yp, x:xp]
        Ym_t1, Yv_t1 = mask_t1[y:yp, x:xp], valid_t1[y:yp, x:xp]

        if Ym_t.shape != (PATCH_SIZE, PATCH_SIZE) or Ym_t1.shape != (PATCH_SIZE, PATCH_SIZE):
            continue
        if Yv_t.shape != (PATCH_SIZE, PATCH_SIZE) or Yv_t1.shape != (PATCH_SIZE, PATCH_SIZE):
            continue

        if augment:
            Xsp, Ym_t, Yv_t, Ym_t1, Yv_t1 = augment_patch_paired(Xsp, Ym_t, Yv_t, Ym_t1, Yv_t1)

        yield (
            Xsp.astype(np.float32),
            hydro_t.astype(np.float32),
            hydro_t1.astype(np.float32),
            scal_t.astype(np.float32),
            scal_t1.astype(np.float32),
            Ym_t.astype(np.float32),
            Yv_t.astype(np.float32),
            Ym_t1.astype(np.float32),
            Yv_t1.astype(np.float32),
        )


def make_train_chunk_dataset(batch_size, window_W, cycle_seed, chunk_id):
    sig = (
        tf.TensorSpec(shape=(SPATIAL_CHANNELS, PATCH_SIZE, PATCH_SIZE), dtype=tf.float32),
        tf.TensorSpec(shape=(WINDOW_W,), dtype=tf.float32),
        tf.TensorSpec(shape=(N_SCALAR,), dtype=tf.float32),
        tf.TensorSpec(shape=(PATCH_SIZE, PATCH_SIZE), dtype=tf.float32),
        tf.TensorSpec(shape=(PATCH_SIZE, PATCH_SIZE), dtype=tf.float32),
    )

    sampled_manifest_df, n_chunks = get_train_chunk_manifest(
        TRAIN_MANIFEST_DF,
        chunk_size=TRAIN_CHUNK_SIZE,
        cycle_seed=cycle_seed,
        chunk_id=chunk_id
    )

    gen = lambda: patch_iterator_from_manifest(sampled_manifest_df, window_W, augment=True)

    ds = tf.data.Dataset.from_generator(gen, output_signature=sig)
    ds = ds.batch(batch_size, drop_remainder=True)

    def pack_for_keras(Xsp, Xt, Xs, Ym, Yv):
        return (
            {"spatial_input": Xsp, "hydrograph_input": Xt, "scalar_input": Xs},
            Ym,
            Yv
        )

    ds = ds.map(pack_for_keras, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.prefetch(tf.data.AUTOTUNE)

    steps = len(sampled_manifest_df) // batch_size
    return ds, steps, n_chunks, len(sampled_manifest_df)


_aug_thread_local = threading.local()

def _thread_rng():
    if not hasattr(_aug_thread_local, "rng"):
        _aug_thread_local.rng = np.random.default_rng()
    return _aug_thread_local.rng


def _augment_pair_threadsafe(Xsp, Ym_t, Yv_t, Ym_t1, Yv_t1):
    rng = _thread_rng()
    if rng.random() > 0.5:
        Xsp = Xsp[:, :, ::-1].copy()
        Ym_t = Ym_t[:, ::-1].copy();  Yv_t = Yv_t[:, ::-1].copy()
        Ym_t1 = Ym_t1[:, ::-1].copy(); Yv_t1 = Yv_t1[:, ::-1].copy()
    if rng.random() > 0.5:
        Xsp = Xsp[:, ::-1, :].copy()
        Ym_t = Ym_t[::-1, :].copy();  Yv_t = Yv_t[::-1, :].copy()
        Ym_t1 = Ym_t1[::-1, :].copy(); Yv_t1 = Yv_t1[::-1, :].copy()
    k = int(rng.integers(0, 4))
    if k > 0:
        Xsp = np.rot90(Xsp, k, axes=(1, 2)).copy()
        Ym_t = np.rot90(Ym_t, k, axes=(0, 1)).copy();   Yv_t = np.rot90(Yv_t, k, axes=(0, 1)).copy()
        Ym_t1 = np.rot90(Ym_t1, k, axes=(0, 1)).copy(); Yv_t1 = np.rot90(Yv_t1, k, axes=(0, 1)).copy()
    return Xsp, Ym_t, Yv_t, Ym_t1, Yv_t1


def _load_pair_numpy(case_b, scen_b, t_np, y_np, x_np, augment):
    cname = case_b.decode("utf-8") if isinstance(case_b, bytes) else str(case_b)
    scen = (scen_b.decode("utf-8") if isinstance(scen_b, bytes) else str(scen_b)).zfill(2)
    t = int(t_np); y = int(y_np); x = int(x_np)

    cd = ALL_CASEDATA[cname]
    is_val = cname in VAL_CASE_NAMES
    yp, xp = y + PATCH_SIZE, x + PATCH_SIZE
    Xsp = cd.spatial[:, y:yp, x:xp]

    fim_paths = cd.get_fim_paths(scen)
    if t + 1 >= len(fim_paths):
        t = max(0, len(fim_paths) - 2)

    series = cd.get_series(scen)
    hydro_t = build_windowed_discharge(series, t, WINDOW_W)
    hydro_t1 = build_windowed_discharge(series, t + 1, WINDOW_W)
    scal_t = cd.get_scalar_features(scen, t)
    scal_t1 = cd.get_scalar_features(scen, t + 1)
    mask_t, valid_t = fim_to_mask_and_valid(fim_paths[t], (cd.H, cd.W), is_val=is_val)
    mask_t1, valid_t1 = fim_to_mask_and_valid(fim_paths[t + 1], (cd.H, cd.W), is_val=is_val)
    Ym_t, Yv_t = mask_t[y:yp, x:xp], valid_t[y:yp, x:xp]
    Ym_t1, Yv_t1 = mask_t1[y:yp, x:xp], valid_t1[y:yp, x:xp]

    if augment:
        Xsp, Ym_t, Yv_t, Ym_t1, Yv_t1 = _augment_pair_threadsafe(Xsp, Ym_t, Yv_t, Ym_t1, Yv_t1)

    return (Xsp.astype(np.float32), hydro_t.astype(np.float32), hydro_t1.astype(np.float32),
            scal_t.astype(np.float32), scal_t1.astype(np.float32),
            Ym_t.astype(np.float32), Yv_t.astype(np.float32),
            Ym_t1.astype(np.float32), Yv_t1.astype(np.float32))


def _tf_load_pair(case_t, scen_t, t_t, y_t, x_t, augment):
    outs = tf.py_function(
        func=lambda c, s, tt, yy, xx: _load_pair_numpy(
            c.numpy(), s.numpy(), tt.numpy(), yy.numpy(), xx.numpy(), augment),
        inp=[case_t, scen_t, t_t, y_t, x_t],
        Tout=[tf.float32] * 9,
    )
    Xsp, hydro_t, hydro_t1, scal_t, scal_t1, Ym_t, Yv_t, Ym_t1, Yv_t1 = outs
    Xsp.set_shape((SPATIAL_CHANNELS, PATCH_SIZE, PATCH_SIZE))
    hydro_t.set_shape((WINDOW_W,)); hydro_t1.set_shape((WINDOW_W,))
    scal_t.set_shape((N_SCALAR,)); scal_t1.set_shape((N_SCALAR,))
    Ym_t.set_shape((PATCH_SIZE, PATCH_SIZE)); Yv_t.set_shape((PATCH_SIZE, PATCH_SIZE))
    Ym_t1.set_shape((PATCH_SIZE, PATCH_SIZE)); Yv_t1.set_shape((PATCH_SIZE, PATCH_SIZE))
    return Xsp, hydro_t, hydro_t1, scal_t, scal_t1, Ym_t, Yv_t, Ym_t1, Yv_t1


def make_paired_train_chunk_dataset(batch_size, window_W, cycle_seed, chunk_id, augment=True):
    sampled_manifest_df, n_chunks = get_train_chunk_manifest_paired(
        TRAIN_MANIFEST_DF,
        chunk_size=TRAIN_CHUNK_SIZE,
        cycle_seed=cycle_seed,
        chunk_id=chunk_id,
    )

    cases = sampled_manifest_df["case"].to_numpy().astype(str)
    scens = sampled_manifest_df["scenario"].to_numpy().astype(str)
    ts = sampled_manifest_df["t"].to_numpy().astype(np.int32)
    ys = sampled_manifest_df["y"].to_numpy().astype(np.int32)
    xs = sampled_manifest_df["x"].to_numpy().astype(np.int32)

    ds = tf.data.Dataset.from_tensor_slices((cases, scens, ts, ys, xs))
    ds = ds.map(lambda c, s, t, y, x: _tf_load_pair(c, s, t, y, x, augment),
               num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size, drop_remainder=True)

    def pack_for_keras(spatial, hydro_t, hydro_t1, scal_t, scal_t1,
                       target_t, valid_t, target_t1, valid_t1):
        return {
            "spatial": spatial, "hydro_t": hydro_t, "hydro_t1": hydro_t1,
            "scal_t": scal_t, "scal_t1": scal_t1,
            "target_t": target_t, "valid_t": valid_t,
            "target_t1": target_t1, "valid_t1": valid_t1,
        }

    ds = ds.map(pack_for_keras, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.prefetch(tf.data.AUTOTUNE)

    steps = len(sampled_manifest_df) // batch_size
    return ds, steps, n_chunks, len(sampled_manifest_df)


def make_validation_dataset(batch_size, window_W, strata=None):
    sig = (
        tf.TensorSpec(shape=(SPATIAL_CHANNELS, PATCH_SIZE, PATCH_SIZE), dtype=tf.float32),
        tf.TensorSpec(shape=(WINDOW_W,), dtype=tf.float32),
        tf.TensorSpec(shape=(N_SCALAR,), dtype=tf.float32),
        tf.TensorSpec(shape=(PATCH_SIZE, PATCH_SIZE), dtype=tf.float32),
        tf.TensorSpec(shape=(PATCH_SIZE, PATCH_SIZE), dtype=tf.float32),
    )

    sampled_manifest_df = sample_validation_manifest(
        VAL_MANIFEST_DF,
        patch_budget=VAL_PATCH_BUDGET,
        seed=SEED
    )
    if strata is not None:
        sampled_manifest_df = sampled_manifest_df[
            sampled_manifest_df["val_stratum"].isin(list(strata))].reset_index(drop=True)
        print(f"Validation subset {tuple(strata)}: {len(sampled_manifest_df):,} patches")

    gen = lambda: patch_iterator_from_manifest(sampled_manifest_df, window_W, augment=False)

    ds = tf.data.Dataset.from_generator(gen, output_signature=sig)
    ds = ds.batch(batch_size, drop_remainder=True)

    def pack_for_keras(Xsp, Xt, Xs, Ym, Yv):
        return (
            {"spatial_input": Xsp, "hydrograph_input": Xt, "scalar_input": Xs},
            Ym,
            Yv
        )

    ds = ds.map(pack_for_keras, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.prefetch(tf.data.AUTOTUNE)

    steps = len(sampled_manifest_df) // batch_size
    return ds, steps, len(sampled_manifest_df)


import tensorflow as tf
from tensorflow.keras import layers, models


def _flatten_y(y_true, y_pred, sample_weight=None, threshold=None):
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)

    if threshold is not None:
        y_pred = tf.cast(y_pred > threshold, tf.float32)

    y_true = tf.reshape(y_true, [-1])
    y_pred = tf.reshape(y_pred, [-1])

    if sample_weight is None:
        sample_weight = tf.ones_like(y_true, dtype=tf.float32)
    else:
        sample_weight = tf.cast(sample_weight, tf.float32)
        sample_weight = tf.reshape(sample_weight, [-1])

    return y_true, y_pred, sample_weight


def focal_loss(alpha=0.50, gamma=2.0):

    def loss(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)

        eps = tf.constant(1e-6, tf.float32)
        y_pred = tf.clip_by_value(y_pred, eps, 1.0 - eps)

        pt = tf.where(tf.equal(y_true, 1.0), y_pred, 1.0 - y_pred)
        w  = tf.where(tf.equal(y_true, 1.0), alpha, 1.0 - alpha)

        loss_val = -w * tf.pow(1.0 - pt, gamma) * tf.math.log(pt)

        loss_val = tf.where(tf.math.is_finite(loss_val), loss_val, tf.zeros_like(loss_val))
        return loss_val

    return loss


def focal_plus_tversky(alpha_focal=0.50, gamma_focal=2.0,
                       tversky_alpha=0.7, tversky_beta=0.3,
                       tversky_weight=0.3):
    fl = focal_loss(alpha=alpha_focal, gamma=gamma_focal)

    def loss(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)

        fl_val = fl(y_true, y_pred)

        eps = tf.constant(1e-6, tf.float32)
        y_pred_c = tf.clip_by_value(y_pred, eps, 1.0 - eps)

        b = tf.shape(y_pred_c)[0]
        yp = tf.reshape(y_pred_c, [b, -1])
        yt = tf.reshape(y_true,   [b, -1])
        tp = tf.reduce_sum(yt * yp,          axis=1)
        fp = tf.reduce_sum((1.0 - yt) * yp,  axis=1)
        fn = tf.reduce_sum(yt * (1.0 - yp),  axis=1)
        tversky_idx = tp / (tp + tversky_alpha * fp + tversky_beta * fn + eps)
        tv_loss_b = 1.0 - tversky_idx
        tv_loss_b = tf.where(tf.math.is_finite(tv_loss_b),
                             tv_loss_b, tf.zeros_like(tv_loss_b))

        tv_loss = tv_loss_b[:, tf.newaxis, tf.newaxis] * tf.ones_like(fl_val)

        return fl_val + tversky_weight * tv_loss

    return loss


class WeightedPrecision(tf.keras.metrics.Metric):
    def __init__(self, name="precision_m", threshold=0.5, **kwargs):
        super().__init__(name=name, **kwargs)
        self.threshold = threshold
        self.tp = self.add_weight(name="tp", initializer="zeros")
        self.fp = self.add_weight(name="fp", initializer="zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_true, y_pred, sample_weight = _flatten_y(
            y_true, y_pred, sample_weight=sample_weight, threshold=self.threshold
        )
        tp = tf.reduce_sum(sample_weight * y_true * y_pred)
        fp = tf.reduce_sum(sample_weight * (1.0 - y_true) * y_pred)
        self.tp.assign_add(tp)
        self.fp.assign_add(fp)

    def result(self):
        return self.tp / (self.tp + self.fp + 1e-7)

    def reset_state(self):
        self.tp.assign(0.0)
        self.fp.assign(0.0)


class WeightedRecall(tf.keras.metrics.Metric):
    def __init__(self, name="recall_m", threshold=0.5, **kwargs):
        super().__init__(name=name, **kwargs)
        self.threshold = threshold
        self.tp = self.add_weight(name="tp", initializer="zeros")
        self.fn = self.add_weight(name="fn", initializer="zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_true, y_pred, sample_weight = _flatten_y(
            y_true, y_pred, sample_weight=sample_weight, threshold=self.threshold
        )
        tp = tf.reduce_sum(sample_weight * y_true * y_pred)
        fn = tf.reduce_sum(sample_weight * y_true * (1.0 - y_pred))
        self.tp.assign_add(tp)
        self.fn.assign_add(fn)

    def result(self):
        return self.tp / (self.tp + self.fn + 1e-7)

    def reset_state(self):
        self.tp.assign(0.0)
        self.fn.assign(0.0)


class WeightedF1(tf.keras.metrics.Metric):
    def __init__(self, name="f1_m", threshold=0.5, **kwargs):
        super().__init__(name=name, **kwargs)
        self.threshold = threshold
        self.tp = self.add_weight(name="tp", initializer="zeros")
        self.fp = self.add_weight(name="fp", initializer="zeros")
        self.fn = self.add_weight(name="fn", initializer="zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_true, y_pred, sample_weight = _flatten_y(
            y_true, y_pred, sample_weight=sample_weight, threshold=self.threshold
        )
        tp = tf.reduce_sum(sample_weight * y_true * y_pred)
        fp = tf.reduce_sum(sample_weight * (1.0 - y_true) * y_pred)
        fn = tf.reduce_sum(sample_weight * y_true * (1.0 - y_pred))
        self.tp.assign_add(tp)
        self.fp.assign_add(fp)
        self.fn.assign_add(fn)

    def result(self):
        p = self.tp / (self.tp + self.fp + 1e-7)
        r = self.tp / (self.tp + self.fn + 1e-7)
        return 2.0 * p * r / (p + r + 1e-7)

    def reset_state(self):
        self.tp.assign(0.0)
        self.fp.assign(0.0)
        self.fn.assign(0.0)


class WeightedDice(tf.keras.metrics.Metric):
    def __init__(self, name="dice_m", threshold=0.5, **kwargs):
        super().__init__(name=name, **kwargs)
        self.threshold = threshold
        self.inter = self.add_weight(name="inter", initializer="zeros")
        self.sum_true = self.add_weight(name="sum_true", initializer="zeros")
        self.sum_pred = self.add_weight(name="sum_pred", initializer="zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_true, y_pred, sample_weight = _flatten_y(
            y_true, y_pred, sample_weight=sample_weight, threshold=self.threshold
        )
        inter = tf.reduce_sum(sample_weight * y_true * y_pred)
        sum_true = tf.reduce_sum(sample_weight * y_true)
        sum_pred = tf.reduce_sum(sample_weight * y_pred)
        self.inter.assign_add(inter)
        self.sum_true.assign_add(sum_true)
        self.sum_pred.assign_add(sum_pred)

    def result(self):
        return 2.0 * self.inter / (self.sum_true + self.sum_pred + 1e-7)

    def reset_state(self):
        self.inter.assign(0.0)
        self.sum_true.assign(0.0)
        self.sum_pred.assign(0.0)


class WeightedIoU(tf.keras.metrics.Metric):
    def __init__(self, name="iou_m", threshold=0.5, **kwargs):
        super().__init__(name=name, **kwargs)
        self.threshold = threshold
        self.tp = self.add_weight(name="tp", initializer="zeros")
        self.fp = self.add_weight(name="fp", initializer="zeros")
        self.fn = self.add_weight(name="fn", initializer="zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_true, y_pred, sample_weight = _flatten_y(
            y_true, y_pred, sample_weight=sample_weight, threshold=self.threshold
        )
        tp = tf.reduce_sum(sample_weight * y_true * y_pred)
        fp = tf.reduce_sum(sample_weight * (1.0 - y_true) * y_pred)
        fn = tf.reduce_sum(sample_weight * y_true * (1.0 - y_pred))
        self.tp.assign_add(tp)
        self.fp.assign_add(fp)
        self.fn.assign_add(fn)

    def result(self):
        return self.tp / (self.tp + self.fp + self.fn + 1e-7)

    def reset_state(self):
        self.tp.assign(0.0)
        self.fp.assign(0.0)
        self.fn.assign(0.0)


class WeightedMCC(tf.keras.metrics.Metric):
    def __init__(self, name="mcc_m", threshold=0.5, **kwargs):
        super().__init__(name=name, **kwargs)
        self.threshold = threshold
        self.tp = self.add_weight(name="tp", initializer="zeros")
        self.tn = self.add_weight(name="tn", initializer="zeros")
        self.fp = self.add_weight(name="fp", initializer="zeros")
        self.fn = self.add_weight(name="fn", initializer="zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_true, y_pred, sample_weight = _flatten_y(
            y_true, y_pred, sample_weight=sample_weight, threshold=self.threshold
        )
        tp = tf.reduce_sum(sample_weight * y_true * y_pred)
        tn = tf.reduce_sum(sample_weight * (1.0 - y_true) * (1.0 - y_pred))
        fp = tf.reduce_sum(sample_weight * (1.0 - y_true) * y_pred)
        fn = tf.reduce_sum(sample_weight * y_true * (1.0 - y_pred))
        self.tp.assign_add(tp)
        self.tn.assign_add(tn)
        self.fp.assign_add(fp)
        self.fn.assign_add(fn)

    def result(self):
        num = self.tp * self.tn - self.fp * self.fn
        den = tf.sqrt(
            tf.maximum((self.tp + self.fp) * (self.tp + self.fn) * (self.tn + self.fp) * (self.tn + self.fn), 0.0)
        ) + 1e-7
        return num / den

    def reset_state(self):
        self.tp.assign(0.0)
        self.tn.assign(0.0)
        self.fp.assign(0.0)
        self.fn.assign(0.0)


class DeltaQ(layers.Layer):
    def call(self, x):
        return tf.concat([tf.zeros_like(x[:, :1, :]), x[:, 1:, :] - x[:, :-1, :]], axis=1)

    def get_config(self):
        return super().get_config()


class CumMeanQ(layers.Layer):
    def call(self, x):
        cs = tf.math.cumsum(x, axis=1)
        seq_len = x.shape[1]
        denom = tf.cast(tf.range(1, seq_len + 1), x.dtype)[None, :, None]
        return cs / denom

    def get_config(self):
        return super().get_config()


class FiLM(layers.Layer):
    def __init__(self, channels, **kwargs):
        super().__init__(**kwargs)
        self.channels = channels
        self.gamma_dense = layers.Dense(channels)
        self.beta_dense = layers.Dense(channels)

    def call(self, x, h):
        gamma = tf.reshape(self.gamma_dense(h), (-1, 1, 1, x.shape[-1]))
        beta  = tf.reshape(self.beta_dense(h),  (-1, 1, 1, x.shape[-1]))
        gamma = tf.cast(gamma, x.dtype)
        beta = tf.cast(beta, x.dtype)
        return x * gamma + beta

    def get_config(self):
        config = super().get_config()
        config.update({"channels": self.channels})
        return config


def build_film_model(spatial_channels, window_W):

    spatial_in = layers.Input((spatial_channels, PATCH_SIZE, PATCH_SIZE), name="spatial_input")
    hydro_in   = layers.Input((window_W,), name="hydrograph_input")
    scalar_in  = layers.Input((N_SCALAR,), name="scalar_input")

    h_raw = layers.Reshape((window_W, 1))(hydro_in)

    h_dq   = DeltaQ(name="dq_dt")(h_raw)
    h_cumq = CumMeanQ(name="cum_q")(h_raw)

    h = layers.Concatenate(axis=-1, name="hydro_3ch")([h_raw, h_dq, h_cumq])
    h = layers.Conv1D(32, 5, activation="relu", padding="same")(h)
    h = layers.Conv1D(32, 5, activation="relu", padding="same")(h)
    h = layers.MaxPooling1D(2)(h)
    h = layers.GRU(64)(h)

    s = layers.Dense(32, activation="relu", name="scalar_embed")(scalar_in)
    h = layers.Concatenate(name="hydro_plus_history")([h, s])
    hydro_embed = layers.Dense(128, activation="relu")(h)

    x = layers.Permute((2, 3, 1))(spatial_in)

    film64  = FiLM(64)
    film128 = FiLM(128)
    film256 = FiLM(256)
    film128_dec = FiLM(128)
    film64_dec  = FiLM(64)
    film_bott   = FiLM(256, name="film_bottleneck")
    film256_dec = FiLM(256, name="film256_dec")

    c1 = layers.Conv2D(64, 3, activation="relu", padding="same")(x)
    c1 = layers.Conv2D(64, 3, activation="relu", padding="same")(c1)
    c1 = film64(c1, hydro_embed)
    c1 = layers.Dropout(0.30)(c1)
    p1 = layers.MaxPooling2D(2)(c1)

    c2 = layers.Conv2D(128, 3, activation="relu", padding="same")(p1)
    c2 = layers.Conv2D(128, 3, activation="relu", padding="same")(c2)
    c2 = film128(c2, hydro_embed)
    c2 = layers.Dropout(0.30)(c2)
    p2 = layers.MaxPooling2D(2)(c2)

    c3 = layers.Conv2D(256, 3, activation="relu", padding="same")(p2)
    c3 = layers.Conv2D(256, 3, activation="relu", padding="same")(c3)
    c3 = film256(c3, hydro_embed)
    c3 = layers.Dropout(0.30)(c3)
    p3 = layers.MaxPooling2D(2)(c3)

    c4 = layers.Conv2D(256, 3, activation="relu", padding="same")(p3)
    c4 = layers.Conv2D(256, 3, activation="relu", padding="same")(c4)
    c4 = film_bott(c4, hydro_embed)
    c4 = layers.Dropout(0.40)(c4)

    u3 = layers.UpSampling2D(2)(c4)
    u3 = layers.Concatenate()([u3, c3])
    u3 = layers.Conv2D(256, 3, activation="relu", padding="same")(u3)
    u3 = layers.Conv2D(256, 3, activation="relu", padding="same")(u3)
    u3 = film256_dec(u3, hydro_embed)
    u3 = layers.Dropout(0.30)(u3)

    u2 = layers.UpSampling2D(2)(u3)
    u2 = layers.Concatenate()([u2, c2])
    u2 = layers.Conv2D(128, 3, activation="relu", padding="same")(u2)
    u2 = layers.Conv2D(128, 3, activation="relu", padding="same")(u2)
    u2 = film128_dec(u2, hydro_embed)
    u2 = layers.Dropout(0.30)(u2)

    u1 = layers.UpSampling2D(2)(u2)
    u1 = layers.Concatenate()([u1, c1])
    u1 = layers.Conv2D(64, 3, activation="relu", padding="same")(u1)
    u1 = layers.Conv2D(64, 3, activation="relu", padding="same")(u1)
    u1 = film64_dec(u1, hydro_embed)
    u1 = layers.Dropout(0.30)(u1)

    out = layers.Conv2D(1, 1, activation="sigmoid", dtype="float32")(u1)
    out = layers.Reshape((PATCH_SIZE, PATCH_SIZE), name="flood_map")(out)

    model = models.Model(
        inputs={"spatial_input": spatial_in, "hydrograph_input": hydro_in,
                "scalar_input": scalar_in},
        outputs=out
    )

    model = _compile_model(model)
    print(f"FiLM U-Net built (3-level U-Net, bottleneck 16x16, RF 96 px; "
          f"log-Q window + event-history scalars): {model.count_params():,} params "
          f"(expected 5,171,201).")
    return model


def _weighted_metrics():
    return [
        WeightedIoU(name="iou_m", threshold=0.5),
        WeightedPrecision(name="precision_m", threshold=0.5),
        WeightedRecall(name="recall_m", threshold=0.5),
        WeightedF1(name="f1_m", threshold=0.5),
        WeightedF1(name="f1_t15", threshold=0.15),
        WeightedF1(name="f1_t20", threshold=0.2),
        WeightedF1(name="f1_t25", threshold=0.25),
        WeightedF1(name="f1_t30", threshold=0.3),
        WeightedF1(name="f1_t35", threshold=0.35),
        WeightedF1(name="f1_t40", threshold=0.4),
        WeightedF1(name="f1_t45", threshold=0.45),
        WeightedF1(name="f1_t60", threshold=0.6),
        WeightedF1(name="f1_t70", threshold=0.7),
        WeightedDice(name="dice_m", threshold=0.5),
        WeightedMCC(name="mcc_m", threshold=0.5),
        tf.keras.metrics.BinaryAccuracy(name="accuracy", threshold=0.5),
    ]


def _compile_model(model):
    optimizer = tf.keras.optimizers.Adam(
        learning_rate=INITIAL_LR,
        clipnorm=1.0
    )
    model.compile(
        optimizer=optimizer,
        loss=focal_loss(alpha=0.50, gamma=2.0),
        metrics=[],
        weighted_metrics=_weighted_metrics(),
    )
    return model


import tensorflow as tf
import json
import os
import math
import numpy as np
import pandas as pd
from pathlib import Path

SAVE_DIR = str(SAVE_ROOT)

CYCLE_CKPT_DIR = SAVE_ROOT / "cycle_checkpoints"
CYCLE_CKPT_DIR.mkdir(parents=True, exist_ok=True)

VAL_EVERY_N_CHUNKS = 2
if SMOKE:
    VAL_EVERY_N_CHUNKS = 1

MONITOR_METRIC = "val_f1_best"

MIN_DELTA = 0.002

INITIAL_LR = 1.2e-4
BASE_LR = 1.2e-4
MIN_LR = 5e-6
WARMUP_CHUNKS = 4


SWA_START_FRAC = 0.5

STATE_PATH = Path(SAVE_DIR) / "training_state.json"
HIST_JSON_PATH = Path(SAVE_DIR) / "training_history.json"
HIST_CSV_PATH = Path(SAVE_DIR) / "training_history.csv"
LAST_MODEL_PATH = Path(SAVE_DIR) / "last_model.h5"
BEST_MODEL_PATH = Path(SAVE_DIR) / "best_model.h5"
BEST_FALLING_MODEL_PATH = Path(SAVE_DIR) / "best_falling_model.h5"
FALLING_VAL_ENABLED = True
FINAL_METRICS_PATH = Path(SAVE_DIR) / "final_metrics.json"
FINAL_INFO_PATH = Path(SAVE_DIR) / "final_model_info.json"
MODEL_JSON_PATH = Path(SAVE_DIR) / "model.json"
SWA_ACCUM_PATH = Path(SAVE_DIR) / "swa_accum.npz"


SEGMENT_BUDGET_HOURS = float(os.environ.get("CNN_SEGMENT_HOURS", "10.0"))


def backup_artifacts(*paths):
    import shutil
    for p in paths:
        try:
            p = Path(p)
            if p.exists():
                shutil.copy2(str(p), str(BACKUP_ROOT / p.name))
        except Exception as e:
            print(f"WARNING: backup of {p} failed: {e}")


def atomic_save_model(model, path):
    path = Path(path)
    tmp = path.with_name(path.stem + ".tmp.h5")
    model.save(str(tmp))
    os.replace(str(tmp), str(path))


def atomic_write_json(obj, path):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(str(tmp), str(path))


def lr_for_global_chunk(global_chunk, total_chunks):
    if global_chunk <= WARMUP_CHUNKS:
        return BASE_LR * global_chunk / max(1, WARMUP_CHUNKS)
    p = (global_chunk - WARMUP_CHUNKS) / max(1, total_chunks - WARMUP_CHUNKS)
    p = min(1.0, max(0.0, p))
    return MIN_LR + 0.5 * (BASE_LR - MIN_LR) * (1.0 + math.cos(math.pi * p))


REWARM_STEPS = 1000


class FreshAdamRewarm(tf.keras.callbacks.Callback):
    def __init__(self, target_lr, n_steps):
        super().__init__()
        self.target_lr = float(target_lr)
        self.n_steps = max(1, int(n_steps))

    def on_train_batch_begin(self, batch, logs=None):
        if batch < self.n_steps:
            self.model.optimizer.learning_rate.assign(
                self.target_lr * float(batch + 1) / float(self.n_steps))
        elif batch == self.n_steps:
            self.model.optimizer.learning_rate.assign(self.target_lr)

    def on_train_end(self, logs=None):
        self.model.optimizer.learning_rate.assign(self.target_lr)


def monitor_from_val_metrics(val_metrics):
    keys = ("f1_t15", "f1_t20", "f1_t25", "f1_t30", "f1_t35", "f1_t40", "f1_t45",
            "f1_m", "f1_t60", "f1_t70")
    thr = {"f1_t15": 0.15, "f1_t20": 0.2, "f1_t25": 0.25, "f1_t30": 0.3, "f1_t35": 0.35,
           "f1_t40": 0.4, "f1_t45": 0.45, "f1_m": 0.5, "f1_t60": 0.6, "f1_t70": 0.7}
    vals = {k: float(val_metrics.get(k, np.nan)) for k in keys}
    best_key = max(vals, key=lambda k: (vals[k] if np.isfinite(vals[k]) else -1.0))
    return vals[best_key], thr[best_key]


class SWAAccumulator:

    def __init__(self):
        self.weights = None
        self.n = 0
        self.cycle = None
        self.last_global_chunk = -1

    def add(self, model, cycle, global_chunk):
        if global_chunk == self.last_global_chunk and self.cycle == cycle:
            print(f"SWA: global chunk {global_chunk} already accumulated: skipping (replay).")
            return
        w = model.get_weights()
        if self.weights is None or self.cycle != cycle:
            self.weights, self.n, self.cycle = [np.array(x, dtype=np.float64) for x in w], 1, cycle
        else:
            self.n += 1
            for acc, x in zip(self.weights, w):
                acc += (x - acc) / self.n
        self.last_global_chunk = int(global_chunk)

    def get(self):
        return [x.astype(np.float32) for x in self.weights] if self.weights else None

    def save(self):
        if self.weights is None:
            return
        arrs = {f"w{i}": x for i, x in enumerate(self.weights)}
        tmp = SWA_ACCUM_PATH.with_name("swa_accum.tmp.npz")
        np.savez(tmp, n=self.n, cycle=self.cycle,
                 last_global_chunk=self.last_global_chunk, **arrs)
        os.replace(str(tmp), str(SWA_ACCUM_PATH))

    def load(self):
        if not SWA_ACCUM_PATH.exists():
            return
        try:
            z = np.load(SWA_ACCUM_PATH)
            self.n = int(z["n"]); self.cycle = int(z["cycle"])
            self.last_global_chunk = int(z["last_global_chunk"]) if "last_global_chunk" in z.files else -1
            n_meta = sum(1 for k in ("n", "cycle", "last_global_chunk") if k in z.files)
            self.weights = [z[f"w{i}"] for i in range(len(z.files) - n_meta)]
            print(f"Restored SWA accumulator: cycle {self.cycle}, n={self.n}, "
                  f"last_global_chunk={self.last_global_chunk}")
        except Exception as e:
            print(f"WARNING: could not restore SWA accumulator ({e}): starting fresh.")
            self.weights, self.n, self.cycle, self.last_global_chunk = None, 0, None, -1


TEMPORAL_CONSISTENCY_WEIGHT = 0.2


def _paired_train_step(self, data):
    spatial   = data["spatial"]
    hydro_t   = data["hydro_t"]
    hydro_t1  = data["hydro_t1"]
    scal_t    = data["scal_t"]
    scal_t1   = data["scal_t1"]
    target_t  = data["target_t"]
    valid_t   = data["valid_t"]
    target_t1 = data["target_t1"]
    valid_t1  = data["valid_t1"]

    with tf.GradientTape() as tape:
        pred_t  = self({"spatial_input": spatial, "hydrograph_input": hydro_t,
                        "scalar_input": scal_t},  training=True)
        pred_t1 = self({"spatial_input": spatial, "hydrograph_input": hydro_t1,
                        "scalar_input": scal_t1}, training=True)

        loss_t  = self.compute_loss(x=None, y=target_t,  y_pred=pred_t,  sample_weight=valid_t)
        loss_t1 = self.compute_loss(x=None, y=target_t1, y_pred=pred_t1, sample_weight=valid_t1)
        frame_loss = 0.5 * (loss_t + loss_t1)

        pair_valid = valid_t * valid_t1
        pred_delta = pred_t1 - pred_t
        target_delta = target_t1 - target_t
        temporal_loss = (
            tf.reduce_sum(tf.square(pred_delta - target_delta) * pair_valid)
            / (tf.reduce_sum(pair_valid) + 1e-6)
        )

        num_replicas = tf.distribute.get_strategy().num_replicas_in_sync
        total_loss = frame_loss + TEMPORAL_CONSISTENCY_WEIGHT * (temporal_loss / num_replicas)

    grads = tape.gradient(total_loss, self.trainable_variables)
    self.optimizer.apply_gradients(zip(grads, self.trainable_variables))

    report_loss = (frame_loss * tf.cast(num_replicas, frame_loss.dtype)
                   + TEMPORAL_CONSISTENCY_WEIGHT * temporal_loss)

    for metric in self.metrics:
        if metric.name == "loss":
            metric.update_state(report_loss)
        else:
            metric.update_state(target_t,  pred_t,  sample_weight=valid_t)
            metric.update_state(target_t1, pred_t1, sample_weight=valid_t1)

    results = {}
    for metric in self.metrics:
        r = metric.result()
        if isinstance(r, dict):
            results.update(r)
        else:
            results[metric.name] = r
    return results


def apply_temporal_train_step(model):
    import types
    dummy_spatial = tf.zeros((1, SPATIAL_CHANNELS, PATCH_SIZE, PATCH_SIZE), dtype=tf.float32)
    dummy_hydro = tf.zeros((1, WINDOW_W), dtype=tf.float32)
    dummy_scalar = tf.zeros((1, N_SCALAR), dtype=tf.float32)
    dummy_target = tf.zeros((1, PATCH_SIZE, PATCH_SIZE), dtype=tf.float32)
    dummy_valid = tf.ones((1, PATCH_SIZE, PATCH_SIZE), dtype=tf.float32)

    dummy_pred = model({"spatial_input": dummy_spatial, "hydrograph_input": dummy_hydro,
                        "scalar_input": dummy_scalar}, training=False)
    _ = model.compute_loss(x=None, y=dummy_target, y_pred=dummy_pred, sample_weight=dummy_valid)
    for metric in model.metrics:
        if metric.name != "loss":
            metric.update_state(dummy_target, dummy_pred, sample_weight=dummy_valid)
            metric.reset_state()

    model.train_step = types.MethodType(_paired_train_step, model)
    return model


WARM_START_WEIGHTS = MODEL_ROOT / "warm_start" / "best_model.h5"

WARM_START = False


def warm_start_from_weights(model, src_path=WARM_START_WEIGHTS):
    if not Path(src_path).exists():
        print(f"WARM START: {src_path} not found: continuing from random init.", flush=True)
        return 0
    try:
        src = tf.keras.models.load_model(
            str(src_path),
            custom_objects={"FiLM": FiLM, "DeltaQ": DeltaQ, "CumMeanQ": CumMeanQ},
            compile=False)
    except Exception as e:
        print(f"WARM START: could not load weights ({e}): continuing from random init.", flush=True)
        return 0

    by_name = {l.name: l for l in src.layers}
    copied, skipped = 0, []
    for l in model.layers:
        s = by_name.get(l.name)
        if s is None:
            continue
        sw, dw = s.get_weights(), l.get_weights()
        if len(sw) == len(dw) and all(a.shape == b.shape for a, b in zip(sw, dw)):
            if sw:
                l.set_weights(sw)
                copied += 1
        elif dw:
            skipped.append(l.name)

    print(f"WARM START: copied weights for {copied} layers; "
          f"freshly initialized: {skipped if skipped else 'none'}", flush=True)
    del src
    return copied


def build_compiled_model():
    model = build_film_model(SPATIAL_CHANNELS, WINDOW_W)
    model = apply_temporal_train_step(model)
    return model


def compile_loaded_model(model):
    return _compile_model(model)


def default_training_state(n_chunks):
    return {
        "completed_cycle": 0,
        "completed_chunk_in_cycle": 0,
        "n_chunks_per_cycle": int(n_chunks),
        "global_chunks_completed": 0,
        "best_monitor_value": -1.0,
        "best_cycle": None,
        "best_chunk": None,
        "best_source": None,
        "best_threshold": None,
        "improved_this_cycle": False,
        "cycle_end_pending": None,
        "cycles_done": False,
        "last_lr": INITIAL_LR,
    }


def load_training_state(n_chunks):
    if STATE_PATH.exists():
        with open(STATE_PATH, "r") as f:
            state = json.load(f)
        state["n_chunks_per_cycle"] = int(n_chunks)
        print(f"Loaded existing training state from {STATE_PATH}")
        return state
    else:
        return default_training_state(n_chunks)


def save_training_state(state):
    atomic_write_json(state, STATE_PATH)


def load_history_rows():
    if HIST_JSON_PATH.exists():
        with open(HIST_JSON_PATH, "r") as f:
            rows = json.load(f)
        print(f"Loaded existing history with {len(rows)} records.")
        return rows
    return []


def save_history_rows(rows):
    atomic_write_json(rows, HIST_JSON_PATH)

    if len(rows) > 0:
        tmp = HIST_CSV_PATH.with_name(HIST_CSV_PATH.name + ".tmp")
        pd.DataFrame(rows).to_csv(tmp, index=False)
        os.replace(str(tmp), str(HIST_CSV_PATH))


def run_training(resume=True):

    print("=== Starting training ===")
    print("Training cases:", [c["name"] for c in TRAIN_CASES])
    print("Validation cases:", [c["name"] for c in VAL_CASES])
    print(f"\nEPOCHS={EPOCHS} full-coverage cycles (hard cap), MIN_CYCLES={MIN_CYCLES}.")
    print(f"Each cycle covers all {len(TRAIN_MANIFEST_DF):,} (thinned) training patches once, via chunks.")

    _probe_df, n_chunks = build_train_chunk_plan_paired(
        TRAIN_MANIFEST_DF,
        chunk_size=TRAIN_CHUNK_SIZE,
        seed=SEED,
    )
    del _probe_df
    if SMOKE:
        print(f"SMOKE: capping chunks per cycle {n_chunks} -> {SMOKE_CHUNKS_PER_CYCLE}")
        n_chunks = min(n_chunks, SMOKE_CHUNKS_PER_CYCLE)

    n_flood_patches = int((TRAIN_MANIFEST_DF["is_flood_patch"] == 1).sum())
    n_back_patches  = int((TRAIN_MANIFEST_DF["is_flood_patch"] == 0).sum())

    print("\nChunk summary:")
    print(f"  Full train manifest patches: {len(TRAIN_MANIFEST_DF):,}")
    print(f"    flood patches:             {n_flood_patches:,}")
    print(f"    background patches:        {n_back_patches:,}")
    print(f"  Full val manifest patches:   {len(VAL_MANIFEST_DF):,}")
    print(f"  Train chunk size:            {TRAIN_CHUNK_SIZE:,}")
    print(f"  Target flood frac / chunk:   {TARGET_FLOOD_FRAC_PER_CHUNK:.2f}")
    print(f"  Chunks per full cycle:       {n_chunks}")
    print(f"  Validation patch budget:     {VAL_PATCH_BUDGET:,}")
    print(f"  Batch size:                  {BATCH_SIZE}")
    print(f"  Validate every N chunks:     {VAL_EVERY_N_CHUNKS}")
    print(f"  Monitor metric:              {MONITOR_METRIC} (max F1 over thr 0.15-0.7, min_delta {MIN_DELTA})")
    print(f"  LR schedule:                 cosine {BASE_LR} -> {MIN_LR} over {EPOCHS}x{n_chunks} chunks, "
          f"{WARMUP_CHUNKS}-chunk warmup")

    val_ds, validation_steps, n_val_samples = make_validation_dataset(BATCH_SIZE, WINDOW_W)

    if validation_steps == 0:
        raise ValueError("validation_steps is 0. Increase VAL_PATCH_BUDGET or reduce BATCH_SIZE.")

    print(f"  Validation samples used:     {n_val_samples:,}")
    print(f"  Validation steps:            {validation_steps:,}")

    val_fall_ds, validation_steps_fall, n_val_fall = None, 0, 0
    if FALLING_VAL_ENABLED:
        try:
            val_fall_ds, validation_steps_fall, n_val_fall = make_validation_dataset(
                BATCH_SIZE, WINDOW_W, strata=VAL_FALLING_STRATA)
            if validation_steps_fall == 0:
                val_fall_ds = None
        except Exception as e:
            print(f"WARNING: falling-limb validation set could not be built ({e!r}); "
                  f"continuing without it.")
            val_fall_ds = None
    print(f"  Falling-limb val samples:    {n_val_fall:,} "
          f"({'enabled' if val_fall_ds is not None else 'DISABLED'})")

    custom_objects = {
        "FiLM": FiLM,
        "DeltaQ": DeltaQ,
        "CumMeanQ": CumMeanQ,
        "WeightedIoU": WeightedIoU,
        "WeightedPrecision": WeightedPrecision,
        "WeightedRecall": WeightedRecall,
        "WeightedF1": WeightedF1,
        "WeightedDice": WeightedDice,
        "WeightedMCC": WeightedMCC,
    }

    state = load_training_state(n_chunks)
    history_rows = load_history_rows()

    if state.get("training_complete", False):
        print("Training already completed (early stopping in a previous run). Exiting.")
        import sys; sys.exit(0)

    start_cycle = 1
    start_chunk = 1
    resumed = False


    if resume and not LAST_MODEL_PATH.exists() and int(state.get("global_chunks_completed", 0)) > 0:
        backup_last = BACKUP_ROOT / LAST_MODEL_PATH.name
        if backup_last.exists():
            import shutil
            print(f"last_model.h5 missing but state shows progress: restoring from {backup_last}")
            shutil.copy2(str(backup_last), str(LAST_MODEL_PATH))
        else:
            raise RuntimeError(
                f"training_state.json shows {state['global_chunks_completed']} chunks completed "
                f"but {LAST_MODEL_PATH} is missing and no backup exists. Refusing to "
                f"silently restart from scratch: restore the checkpoint or clear the state.")

    with strategy.scope():
        if resume and LAST_MODEL_PATH.exists():
            print(f"\nResuming from: {LAST_MODEL_PATH}")
            try:
                model = tf.keras.models.load_model(
                    LAST_MODEL_PATH,
                    custom_objects=custom_objects,
                    compile=False
                )
            except Exception as e:
                backup_last = BACKUP_ROOT / LAST_MODEL_PATH.name
                print(f"WARNING: could not load {LAST_MODEL_PATH} ({e}); trying the backup copy...")
                model = tf.keras.models.load_model(
                    str(backup_last),
                    custom_objects=custom_objects,
                    compile=False
                )
            model = compile_loaded_model(model)
            model = apply_temporal_train_step(model)
            resumed = True

            try:
                model.optimizer.learning_rate.assign(float(state.get("last_lr", INITIAL_LR)))
            except Exception:
                pass

            completed_cycle = int(state.get("completed_cycle", 0))
            completed_chunk = int(state.get("completed_chunk_in_cycle", 0))

            if completed_cycle >= EPOCHS:
                print("Training already completed all requested full-coverage cycles.")
                start_cycle = EPOCHS + 1
            else:
                start_cycle = completed_cycle + 1
                start_chunk = 1

                if completed_chunk > 0 and completed_chunk < n_chunks:
                    start_cycle = completed_cycle + 1
                    start_chunk = completed_chunk + 1
                elif completed_chunk == n_chunks:
                    start_cycle = completed_cycle + 1
                    start_chunk = 1
                elif completed_cycle == 0 and completed_chunk > 0:
                    start_cycle = 1
                    start_chunk = completed_chunk + 1

            print(f"Resume position -> cycle {start_cycle}, chunk {start_chunk}")

        else:
            print("\nNo chunk-resume model found. Starting a fresh model.")
            model = build_compiled_model()
            if WARM_START:
                warm_start_from_weights(model)
            else:
                print("COLD START: training from random initialization.",
                      flush=True)
            state = default_training_state(n_chunks)
            history_rows = []
            if SWA_ACCUM_PATH.exists():
                print(f"Deleting stale {SWA_ACCUM_PATH.name} (fresh start).")
                SWA_ACCUM_PATH.unlink()

    with open(MODEL_JSON_PATH, "w") as f:
        f.write(model.to_json())

    swa = SWAAccumulator()
    if resumed:
        swa.load()

    total_planned_chunks = EPOCHS * n_chunks
    swa_start_chunk = int(math.ceil(n_chunks * SWA_START_FRAC))
    import time as _time
    segment_start = _time.time()
    fresh_optimizer_pending = True

    def register_best(monitor_value, best_thr, cycle, chunk, source):
        print(f"NEW BEST ({source}): {MONITOR_METRIC} "
              f"{float(state.get('best_monitor_value', -1.0)):.6f} -> {monitor_value:.6f} "
              f"(thr={best_thr}). Saving best_model.h5")
        atomic_save_model(model, BEST_MODEL_PATH)
        state["best_monitor_value"] = float(monitor_value)
        state["best_cycle"] = int(cycle)
        state["best_chunk"] = int(chunk)
        state["best_source"] = source
        state["best_threshold"] = float(best_thr)
        state["improved_this_cycle"] = True
        save_training_state(state)
        backup_artifacts(BEST_MODEL_PATH, STATE_PATH)

    def eval_falling(tag):
        if val_fall_ds is None:
            return {}
        try:
            m = model.evaluate(val_fall_ds, steps=validation_steps_fall, verbose=0,
                               return_dict=True)
            m = {k: float(v) for k, v in m.items()}
            fb, fthr = monitor_from_val_metrics(m)
            out = {f"valfall_{k}": v for k, v in m.items()}
            out["valfall_f1_best"] = float(fb)
            out["valfall_f1_best_thr"] = float(fthr)
            print(f"[{tag}] falling-limb val_f1_best = {fb:.6f} @ thr {fthr} "
                  f"(n={n_val_fall:,} patches)")
            return out
        except Exception as e:
            print(f"WARNING: falling-limb validation failed at {tag} ({e!r}); skipped.")
            return {}

    def maybe_register_best_falling(fall_rec, overall_thr, cycle, chunk, source, eligible):
        v = fall_rec.get("valfall_f1_best") if fall_rec else None
        if v is None or not np.isfinite(v) or not eligible:
            return
        prev = float(state.get("best_falling_value", -1.0))
        if v <= prev + MIN_DELTA:
            return
        try:
            atomic_save_model(model, BEST_FALLING_MODEL_PATH)
            state["best_falling_value"] = float(v)
            state["best_falling_cycle"] = int(cycle)
            state["best_falling_chunk"] = int(chunk)
            state["best_falling_source"] = source
            state["best_falling_thr"] = float(fall_rec.get("valfall_f1_best_thr", float("nan")))
            state["best_falling_overall_thr"] = float(overall_thr)
            save_training_state(state)
            backup_artifacts(BEST_FALLING_MODEL_PATH, STATE_PATH)
            print(f"NEW BEST FALLING-LIMB ({source}): valfall_f1_best {prev:.6f} -> {v:.6f}; "
                  f"saved {BEST_FALLING_MODEL_PATH.name} (best_model.h5 selection unchanged).")
        except Exception as e:
            print(f"WARNING: could not save {BEST_FALLING_MODEL_PATH.name} ({e!r}); continuing.")

    def do_cycle_end(cycle):
        cycle_end_path = CYCLE_CKPT_DIR / f"cycle_{cycle:02d}_end_model.h5"
        atomic_save_model(model, cycle_end_path)
        backup_artifacts(cycle_end_path)
        print(f"Cycle {cycle} end-of-cycle checkpoint saved: {cycle_end_path.name}")

        if swa.get() is not None and swa.cycle == cycle and swa.n >= 3:
            print(f"\nEvaluating SWA candidate (avg of {swa.n} checkpoints, cycle {cycle}) ...")
            current_weights = model.get_weights()
            model.set_weights(swa.get())

            swa_metrics = model.evaluate(val_ds, steps=validation_steps, verbose=1, return_dict=True)
            swa_metrics = {k: float(v) for k, v in swa_metrics.items()}
            swa_monitor, swa_thr = monitor_from_val_metrics(swa_metrics)
            print(f"SWA val_f1_best = {swa_monitor:.6f} @ thr {swa_thr}")

            swa_path = CYCLE_CKPT_DIR / f"cycle_{cycle:02d}_swa_model.h5"
            atomic_save_model(model, swa_path)
            backup_artifacts(swa_path)

            swa_record = {"event": "swa", "cycle": int(cycle), "chunk": int(n_chunks),
                          "global_chunk": int(cycle * n_chunks), "swa_n": int(swa.n),
                          "val_f1_best": float(swa_monitor), "val_f1_best_thr": float(swa_thr)}
            for k, v in swa_metrics.items():
                swa_record[f"val_{k}"] = float(v)
            swa_fall = eval_falling(f"SWA cycle {cycle}")
            swa_record.update(swa_fall)
            history_rows.append(swa_record)
            save_history_rows(history_rows)

            if np.isfinite(swa_monitor) and \
                    (swa_monitor > float(state.get("best_monitor_value", -1.0)) + MIN_DELTA):
                register_best(swa_monitor, swa_thr, cycle, n_chunks, "swa")
            maybe_register_best_falling(swa_fall, swa_thr, cycle, n_chunks, "swa", True)

            model.set_weights(current_weights)
        else:
            print(f"Cycle {cycle}: no SWA candidate to evaluate "
                  f"(accumulated n={swa.n}, cycle={swa.cycle}).")

        should_stop = (cycle >= MIN_CYCLES and not state.get("improved_this_cycle", False))
        if should_stop:
            print(f"\nSTOPPING: cycle {cycle} produced no eligible improvement "
                  f">= {MIN_DELTA} in {MONITOR_METRIC} (from val, cycle-end, or SWA).")
            state["cycles_done"] = True
            state["stopped_after_cycle"] = int(cycle)
        return should_stop

    stopped_early = bool(state.get("cycles_done", False))

    pending = state.get("cycle_end_pending")
    if pending is not None and not stopped_early:
        print(f"\nResuming PENDING end-of-cycle block for cycle {pending} ...")
        stopped_early = do_cycle_end(int(pending))
        state["cycle_end_pending"] = None
        save_training_state(state)
        backup_artifacts(STATE_PATH)
        start_cycle = int(pending) + 1
        start_chunk = 1

    if stopped_early:
        print("Cycle budget already decided: skipping the training loop.")
        start_cycle = EPOCHS + 1

    for cycle in range(start_cycle, EPOCHS + 1):
        cycle_seed = SEED + 1000 * cycle
        chunk_start = start_chunk if cycle == start_cycle else 1

        if chunk_start == 1:
            state["improved_this_cycle"] = False

        print(f"\n================ FULL-COVERAGE CYCLE {cycle}/{EPOCHS} ================")

        for chunk in range(chunk_start, n_chunks + 1):
            global_chunk = (cycle - 1) * n_chunks + chunk
            print(f"\n----- Cycle {cycle}/{EPOCHS} | Chunk {chunk}/{n_chunks} "
                  f"(global {global_chunk}/{total_planned_chunks}) -----")

            lr_now = lr_for_global_chunk(global_chunk, total_planned_chunks)
            model.optimizer.learning_rate.assign(lr_now)

            train_ds, train_steps, n_chunks_check, n_train_samples = make_paired_train_chunk_dataset(
                batch_size=BATCH_SIZE,
                window_W=WINDOW_W,
                cycle_seed=cycle_seed,
                chunk_id=chunk - 1
            )

            if train_steps == 0:
                raise ValueError(
                    f"train_steps is 0 for chunk {chunk}. "
                    "Reduce BATCH_SIZE or increase TRAIN_CHUNK_SIZE."
                )
            if SMOKE:
                train_steps = min(train_steps, SMOKE_TRAIN_STEPS)

            print(f"Chunk samples: {n_train_samples:,}")
            print(f"Chunk steps:   {train_steps:,}")
            print(f"Current LR:    {lr_now:.8f}")

            fit_callbacks = []
            if fresh_optimizer_pending:
                n_rewarm = min(REWARM_STEPS, max(1, train_steps // 2))
                print(f"Fresh optimizer (new process): LR re-warmup "
                      f"{lr_now / n_rewarm:.2e} -> {lr_now:.8f} over the first {n_rewarm} steps.")
                fit_callbacks.append(FreshAdamRewarm(lr_now, n_rewarm))

            _t0 = _time.time()
            hist = model.fit(
                train_ds,
                epochs=1,
                steps_per_epoch=train_steps,
                verbose=1,
                callbacks=fit_callbacks
            )
            fresh_optimizer_pending = False
            chunk_seconds = _time.time() - _t0

            atomic_save_model(model, LAST_MODEL_PATH)

            if chunk == n_chunks:
                state["completed_cycle"] = int(cycle)
                state["completed_chunk_in_cycle"] = int(n_chunks)
                state["cycle_end_pending"] = int(cycle)
            else:
                state["completed_cycle"] = int(cycle - 1)
                state["completed_chunk_in_cycle"] = int(chunk)
            state["global_chunks_completed"] = int(global_chunk)
            state["last_lr"] = float(lr_now)
            save_training_state(state)
            backup_artifacts(LAST_MODEL_PATH, STATE_PATH, SWA_ACCUM_PATH)

            train_record = {
                "event": "train",
                "cycle": int(cycle),
                "chunk": int(chunk),
                "global_chunk": int(global_chunk),
                "train_samples": int(n_train_samples),
                "train_steps": int(train_steps),
                "lr": float(lr_now),
                "chunk_seconds": float(chunk_seconds),
            }
            for k, vals in hist.history.items():
                if len(vals) > 0:
                    train_record[k] = float(vals[-1])

            did_validate = ((chunk % VAL_EVERY_N_CHUNKS) == 0) or (chunk == n_chunks)

            if did_validate:
                print(f"\nRunning validation at cycle {cycle}, chunk {chunk} ...")
                val_metrics = model.evaluate(val_ds, steps=validation_steps, verbose=1, return_dict=True)
                val_metrics = {k: float(v) for k, v in val_metrics.items()}

                for k, v in val_metrics.items():
                    train_record[f"val_{k}"] = float(v)

                monitor_value, best_thr = monitor_from_val_metrics(val_metrics)
                train_record["val_f1_best"] = float(monitor_value)
                train_record["val_f1_best_thr"] = float(best_thr)
                print(f"val_f1_best = {monitor_value:.6f} @ thr {best_thr} "
                      f"(f1@0.5 = {val_metrics.get('f1_m', float('nan')):.6f})")
                fall_rec = eval_falling(f"cycle {cycle} chunk {chunk}")
                train_record.update(fall_rec)

                if chunk >= swa_start_chunk:
                    swa.add(model, cycle, global_chunk)
                    swa.save()
                    backup_artifacts(SWA_ACCUM_PATH)

                eligible = (cycle >= 2) or (chunk == n_chunks)
                best_so_far = float(state.get("best_monitor_value", -1.0))

                if np.isfinite(monitor_value) and eligible and \
                        (monitor_value > best_so_far + MIN_DELTA):
                    register_best(monitor_value, best_thr, cycle, chunk, "val")
                elif np.isfinite(monitor_value) and not eligible:
                    print(f"(not eligible for best-model yet: cycle 1, chunk {chunk}/{n_chunks}; "
                          f"logged only)")
                else:
                    print(f"No new best ({MONITOR_METRIC} best={best_so_far:.6f}, "
                          f"now={monitor_value:.6f}, min_delta={MIN_DELTA}).")
                maybe_register_best_falling(fall_rec, best_thr, cycle, chunk, "val", eligible)

            history_rows.append(train_record)
            save_history_rows(history_rows)
            backup_artifacts(HIST_CSV_PATH, HIST_JSON_PATH)

            elapsed_h = (_time.time() - segment_start) / 3600.0
            if elapsed_h > SEGMENT_BUDGET_HOURS and chunk != n_chunks:
                print(f"\nSEGMENT TIME BUDGET reached ({elapsed_h:.2f}h > "
                      f"{SEGMENT_BUDGET_HOURS}h): exiting cleanly for resubmission.")
                return model, history_rows, None

        stopped_early = do_cycle_end(cycle)
        state["cycle_end_pending"] = None
        save_training_state(state)
        backup_artifacts(STATE_PATH)
        if stopped_early:
            break

        start_chunk = 1

        elapsed_h = (_time.time() - segment_start) / 3600.0
        if elapsed_h > SEGMENT_BUDGET_HOURS:
            print(f"\nSEGMENT TIME BUDGET reached at cycle boundary ({elapsed_h:.2f}h) "
                  f"- exiting cleanly for resubmission.")
            return model, history_rows, None

    if not stopped_early:
        print(f"\nAll {EPOCHS} planned full-coverage cycles completed.")
        state["cycles_done"] = True
        state["stopped_after_cycle"] = int(EPOCHS)
        save_training_state(state)
        backup_artifacts(STATE_PATH)

    if not BEST_MODEL_PATH.exists():
        raise RuntimeError("cycles_done but best_model.h5 does not exist: "
                           "cannot finalize. Inspect training_state.json.")

    print("\nLoading best_model.h5 for final validation evaluation...")
    best_loaded = tf.keras.models.load_model(BEST_MODEL_PATH, custom_objects=custom_objects, compile=False)
    model.set_weights(best_loaded.get_weights())
    del best_loaded

    final_metrics = model.evaluate(val_ds, steps=validation_steps, verbose=1, return_dict=True)
    final_metrics = {k: float(v) for k, v in final_metrics.items()}
    final_monitor, final_thr = monitor_from_val_metrics(final_metrics)
    final_metrics["f1_best"] = float(final_monitor)
    final_metrics["f1_best_thr"] = float(final_thr)
    final_metrics.update(eval_falling("final best_model"))

    atomic_write_json(final_metrics, FINAL_METRICS_PATH)

    final_info = {
        "final_model": str(BEST_MODEL_PATH),
        "selected_from_cycle": state.get("best_cycle"),
        "selected_from_chunk": state.get("best_chunk"),
        "selection_source": state.get("best_source"),
        "monitor_metric": MONITOR_METRIC,
        "monitor_value": state.get("best_monitor_value"),
        "monitor_threshold": state.get("best_threshold"),
        "cycles_run": state.get("stopped_after_cycle"),
        "stopped_early": bool(state.get("stopped_after_cycle", EPOCHS) < EPOCHS),
        "min_delta": MIN_DELTA,
        "val_cases": sorted(VAL_CASE_NAMES),
        "best_falling_model": (str(BEST_FALLING_MODEL_PATH)
                               if BEST_FALLING_MODEL_PATH.exists() else None),
        "best_falling_value": state.get("best_falling_value"),
        "best_falling_cycle": state.get("best_falling_cycle"),
        "best_falling_chunk": state.get("best_falling_chunk"),
        "best_falling_source": state.get("best_falling_source"),
        "best_falling_overall_thr": state.get("best_falling_overall_thr"),
        "note": "Best-model selection was gated on full-training-set coverage "
                "(cycle>=2 evals, cycle-1 end, or cycle SWA).",
    }
    atomic_write_json(final_info, FINAL_INFO_PATH)

    state["training_complete"] = True
    save_training_state(state)
    backup_artifacts(FINAL_METRICS_PATH, FINAL_INFO_PATH, HIST_CSV_PATH, HIST_JSON_PATH,
                      STATE_PATH, BEST_MODEL_PATH)

    print("\nFinal (best-model) validation metrics:")
    print(final_metrics)
    print("\nFinal model provenance:")
    print(json.dumps(final_info, indent=2))

    return model, history_rows, final_metrics


print("Best model saved as: best_model.h5")
print("Latest resumable model saved as: last_model.h5")
print("Training state saved as: training_state.json")
print("Training history saved as: training_history.json and training_history.csv")
print("Validation metrics saved as: final_metrics.json")
print("Model architecture saved as: model.json")
