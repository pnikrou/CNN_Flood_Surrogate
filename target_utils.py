"""Reads LISFLOOD-FP depth GeoTIFFs and returns the wet mask (depth > 0.1 m)
and the valid-data mask, with an optional on-disk .npz cache and an
in-memory cache. Integer GeoTIFFs with a scale factor (for example depths
stored in millimetres with scale 0.001) are converted to metres first."""


import os
import threading
from collections import OrderedDict
from pathlib import Path
from threading import Lock

import numpy as np
import rasterio

__all__ = ["load_cached_mask_valid", "cache_path_for", "build_cache"]


class _BoundedCache:

    def __init__(self, maxsize):
        self.maxsize = maxsize
        self._d = OrderedDict()
        self._lock = Lock()

    def get(self, key):
        with self._lock:
            v = self._d.get(key)
            if v is not None:
                self._d.move_to_end(key)
            return v

    def put(self, key, value):
        with self._lock:
            self._d[key] = value
            self._d.move_to_end(key)
            while len(self._d) > self.maxsize:
                self._d.popitem(last=False)


TRAIN_MEM_CACHE_MAXSIZE = 2000
VAL_MEM_CACHE_MAXSIZE = 9000
_train_mem_cache = _BoundedCache(TRAIN_MEM_CACHE_MAXSIZE)
_val_mem_cache = _BoundedCache(VAL_MEM_CACHE_MAXSIZE)

DEPTH_THRESHOLD = 0.1

USE_NPZ_CACHE = True


CACHE_DIRNAME = f"_cache_d{DEPTH_THRESHOLD:.2f}"


def cache_path_for(tif_path):
    tif_path = Path(tif_path)
    return tif_path.parent / CACHE_DIRNAME / (tif_path.stem + ".npz")


def _read_tif(tif_path):
    with rasterio.open(tif_path) as ds:
        raw = ds.read(1)
        nodata = ds.nodata
        scale, offset = ds.scales[0], ds.offsets[0]

    if np.issubdtype(raw.dtype, np.integer) and (scale, offset) != (1.0, 0.0):
        valid = np.ones(raw.shape, dtype=bool) if nodata is None else raw != nodata
        mask = valid & (raw > round((DEPTH_THRESHOLD - offset) / scale))
        return mask, valid

    depth = raw.astype(np.float32)
    valid = np.isfinite(depth)
    if nodata is not None:
        valid &= depth != nodata

    mask = valid & (depth > DEPTH_THRESHOLD)
    return mask, valid


def _load_npz(npz_path):
    try:
        with np.load(npz_path) as z:
            return z["mask"].astype(bool), z["valid"].astype(bool)
    except Exception:
        return None


def _save_npz(npz_path, mask, valid):
    tmp = npz_path.with_name(f"{npz_path.stem}.{os.getpid()}.{threading.get_ident()}.tmp.npz")
    try:
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(tmp, mask=mask, valid=valid)
        os.replace(tmp, npz_path)
    except Exception:
        pass
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def load_cached_mask_valid(path, is_val=False):
    tif_path = Path(path)
    key = str(tif_path)
    pool = _val_mem_cache if is_val else _train_mem_cache

    hit = pool.get(key)
    if hit is not None:
        return hit[0], hit[1], hit[2]

    if not tif_path.exists():
        raise FileNotFoundError(f"FIM raster not found: {tif_path}")

    if not USE_NPZ_CACHE:
        mask, valid = _read_tif(tif_path)
        pool.put(key, (mask, valid, None))
        return mask, valid, None

    npz_path = cache_path_for(tif_path)

    if npz_path.exists():
        cached = _load_npz(npz_path)
        if cached is not None:
            pool.put(key, (cached[0], cached[1], npz_path))
            return cached[0], cached[1], npz_path

    mask, valid = _read_tif(tif_path)
    _save_npz(npz_path, mask, valid)
    pool.put(key, (mask, valid, npz_path))
    return mask, valid, npz_path


def build_cache(tif_paths, verbose=True):
    n = 0
    for p in tif_paths:
        try:
            load_cached_mask_valid(p)
            n += 1
        except Exception as e:
            if verbose:
                print(f"  cache build failed for {p}: {e}", flush=True)
    if verbose:
        print(f"build_cache: cached {n}/{len(tif_paths)} rasters", flush=True)
    return n
