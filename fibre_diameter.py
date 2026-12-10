"""Fibre diameters from SEM images: Ridge Detection (Steger 1998) plus rule-based filtering.

Pipeline for one image
  1. Read the pixel size from the Hitachi TM4000 sidecar (.txt) and crop the info banner.
  2. Ridge Detection (Fiji plugin, run unmodified through java/RDDriver.java) traces the centre
     line of every fibre and gives the bias-corrected left and right width at each point.
     Local diameter D = width_left + width_right.
  3. Each centre-line point is kept only if it passes four rules:
       junction/end   farther than junc_k * D (+2 px) from a fibre crossing or line end
       focus          edge steepness >= focus_frac * the image's 90th percentile
                      (gradient-based focus measure, Pertuz et al. 2013)
       consistency    |D - running median of D| <= consistency * running median
       width          a width was found (width_left > 0.5 px)
  4. Consecutive kept points form a run. A run of >= min_run_um and >= min_run_pts points is one
     fibre measurement; its diameter is the median D of its points.
  5. The image value is the median of its fibre diameters (the image is the statistical replicate).

References
  C. Steger (1998) An unbiased detector of curvilinear structures. IEEE TPAMI 20(2):113-125.
  T. Wagner, M. Hiner, X. Raynaud. thorstenwagner/ij-ridgedetection: Ridge Detection.
      Zenodo, doi:10.5281/zenodo.845874
  S. Pertuz, D. Puig, M.A. Garcia (2013) Analysis of focus measure operators for
      shape-from-focus. Pattern Recognition 46(5):1415-1432.
"""
from __future__ import annotations

import math
import os
import subprocess
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
CLASSPATH = os.pathsep.join([
    os.path.join(HERE, "build", "classes"),          # RDDriver + patched Link.class (must be first)
    os.path.join(HERE, "lib", "ij_ridge_detect-1.4.1.jar"),
    os.path.join(HERE, "lib", "ij-1.54p.jar"),
    os.path.join(HERE, "lib", "commons-lang3-3.17.0.jar"),
])


@dataclass(frozen=True)
class Params:
    """Settings used for all results. Change them only for a sensitivity analysis."""
    line_width_px: float = 30.0     # Ridge Detection "line width"; sets sigma and the thresholds
    contrast_low: float = 60.0      # Ridge Detection "low contrast" (grey levels)
    contrast_high: float = 200.0    # Ridge Detection "high contrast" (grey levels)
    min_len_px: float = 20.0        # Ridge Detection "minimum line length"
    junc_k: float = 1.0             # exclusion radius around crossings and ends = junc_k * D (+2 px)
    branch_um: float = 1.5          # a junction is a crossing if >= 3 branches are at least this long
    focus_frac: float = 0.6         # edge steepness must reach focus_frac * image P90
    edge_sigma_px: float = 1.5      # Gaussian derivative scale for the edge steepness
    smooth_um: float = 1.0          # running-median window along a line (steepness and D)
    consistency: float = 0.2        # allowed relative deviation of D from its running median
    min_run_um: float = 2.0         # minimum run length
    min_run_pts: int = 5            # minimum number of points in a run


# --------------------------------------------------------------------------------------------
# Input
# --------------------------------------------------------------------------------------------

def read_sem_metadata(img_path: str) -> dict:
    """Key=value pairs of the Hitachi TM4000 sidecar (same name, .txt), plus pixel_size_um."""
    txt_path = os.path.splitext(img_path)[0] + ".txt"
    raw = open(txt_path, "rb").read()
    for enc in ("utf-16", "latin-1"):
        try:
            text = raw.decode(enc)
        except UnicodeDecodeError:
            continue
        if "PixelSize" in text:
            break
    else:
        raise ValueError(f"No PixelSize in {txt_path}")
    meta = {k.strip(): v.strip() for k, _, v in
            (line.partition("=") for line in text.splitlines() if "=" in line)}
    meta["pixel_size_um"] = float(meta["PixelSize"]) / 1000.0     # sidecar gives nm/px
    return meta


def detect_banner_row(img: np.ndarray) -> int:
    """First row of the TM4000 info banner at the bottom of the image.

    The banner is a flat band of one grey value with sparse text. Its top edge is the row in the
    bottom quarter where the share of pixels with that value jumps the most. Returns 1802 on all
    2560 x 1920 images of this work.
    """
    vals, counts = np.unique(img[-20:], return_counts=True)
    banner_value = vals[np.argmax(counts)]
    share = (img == banner_value).mean(axis=1)
    lo = int(img.shape[0] * 0.75)
    return int(lo + 1 + np.argmax(np.diff(share[lo:])))


# --------------------------------------------------------------------------------------------
# Ridge Detection
# --------------------------------------------------------------------------------------------

def ridge_params(line_width: float, contrast_low: float, contrast_high: float):
    """Sigma and lower/upper thresholds, by the plugin's own estimator (Lines_.java).

    The plugin floors the second derivative before multiplying by 0.17, which gives a threshold
    of 0 for line widths above about 20 px. The unfloored value is used here.
    """
    sigma = line_width / (2 * math.sqrt(3)) + 0.5

    def threshold(contrast):
        half = line_width / 2.0
        second_derivative = (-2 * contrast * half / (math.sqrt(2 * math.pi) * sigma ** 3)
                             * math.exp(-half ** 2 / (2 * sigma ** 2)))
        return 0.17 * abs(second_derivative)

    return sigma, threshold(contrast_low), threshold(contrast_high)


def run_ridge_detection(img_path: str, out_prefix: str, p: Params, crop_rows: int):
    """Run RDDriver on the image (rows 0..crop_rows-1). Returns points, junctions, (sigma, lo, hi).

    The Java output (<prefix>_points.csv, <prefix>_junctions.csv) is reused if it already exists.
    """
    sigma, lower, upper = ridge_params(p.line_width_px, p.contrast_low, p.contrast_high)
    if not os.path.exists(out_prefix + "_points.csv"):
        # The rounding of these arguments is part of the published settings; keep it.
        cmd = ["java", "-Djava.awt.headless=true", "-Xmx4g", "-cp", CLASSPATH,
               "de.biomedical_imaging.ij.steger.RDDriver", img_path, out_prefix,
               f"{sigma:.4f}", f"{lower:.5f}", f"{upper:.5f}", f"{p.min_len_px}", str(crop_rows)]
        subprocess.run(cmd, check=True, capture_output=True)
    points = pd.read_csv(out_prefix + "_points.csv")
    junctions = pd.read_csv(out_prefix + "_junctions.csv")
    return points, junctions, (sigma, lower, upper)


# --------------------------------------------------------------------------------------------
# Filtering and fibre runs
# --------------------------------------------------------------------------------------------

def edge_steepness(img: np.ndarray, pts: pd.DataFrame, sigma: float) -> np.ndarray:
    """Gaussian gradient magnitude at the two detected edges of each point; the smaller one."""
    grad = ndi.gaussian_gradient_magnitude(img.astype(np.float32), sigma)
    nx, ny = np.sin(pts.angle.values), np.cos(pts.angle.values)   # normal to the line
    w = pts.width_l.values
    left = ndi.map_coordinates(grad, [pts.y.values - w * ny, pts.x.values - w * nx], order=1)
    right = ndi.map_coordinates(grad, [pts.y.values + w * ny, pts.x.values + w * nx], order=1)
    return np.minimum(left, right)


def _running_median(values: pd.Series, by: pd.Series, window: int) -> pd.Series:
    """Centred running median along each line (points are in order along the line)."""
    return values.groupby(by).transform(
        lambda v: v.rolling(window, center=True, min_periods=1).median())


def measure(img: np.ndarray, pts: pd.DataFrame, junctions: pd.DataFrame, px_um: float, p: Params):
    """Apply the four rules and build the fibre runs.

    img: the banner-cropped 8-bit image the detector saw. pts, junctions: Ridge Detection output.
    Returns (points with rule columns and run id, runs table, info dict).
    """
    pts = pts.copy()
    pts["D_px"] = pts.width_l + pts.width_r
    pts["D_um"] = pts.D_px * px_um
    # Window of ~smooth_um along the line; the detector places a point every ~0.7 px.
    window = max(3, int(round(p.smooth_um / px_um / 0.7)) | 1)

    # Rule: a width was found.
    pts["nowidth"] = ~(pts.width_l > 0.5)

    # Rule: focus. Edge steepness relative to the image's own sharpest fibres.
    dyn_range = float(np.percentile(img[:, ::4], 99.5) - np.percentile(img[:, ::4], 0.5))
    raw = pd.Series(edge_steepness(img, pts, p.edge_sigma_px) / dyn_range, index=pts.index)
    pts["steep"] = _running_median(raw, pts.contour, window)
    steep_ref = float(np.percentile(pts.steep[~pts.nowidth], 90))
    pts["blurred"] = pts.steep < p.focus_frac * steep_ref

    # Rule: crossings and ends.
    #  - A junction is a crossing when >= 3 branches of at least branch_um meet there; a junction
    #    that only joins two branches (or a short spur) is a continuation of one fibre.
    #  - The end of an in-focus line also marks a crossing (a gap the detector did not bridge),
    #    unless it sits on a continuation junction. Ends of blurred lines are ignored.
    #  - Every line also loses junc_k * D at both of its own ends.
    length_um = pts.groupby("contour").length.first() * px_um
    crossings, continuations = [], []
    if len(junctions):
        j = junctions.assign(key=list(zip(junctions.x.round(1), junctions.y.round(1))))
        for key, g in j.groupby("key"):
            branches = set(g.c1) | set(g.c2)
            n_long = sum(length_um.get(c, 0) >= p.branch_um for c in branches)
            (crossings if n_long >= 3 else continuations).append(key)
    by_line = pts.groupby("contour")
    ends = pd.concat([by_line.head(1), by_line.tail(1)])
    ends_xy = ends.loc[~ends.blurred, ["x", "y"]].values
    if continuations and len(ends_xy):
        d, _ = cKDTree(np.array(continuations)).query(ends_xy)
        ends_xy = ends_xy[d > 1.5]
    special = np.vstack([np.array(crossings).reshape(-1, 2), ends_xy.reshape(-1, 2)])
    dist = (cKDTree(special).query(pts[["x", "y"]].values)[0] if len(special)
            else np.full(len(pts), np.inf))
    step = np.hypot(by_line.x.diff().fillna(0), by_line.y.diff().fillna(0))
    from_start = step.groupby(pts.contour).cumsum()
    to_end = from_start.groupby(pts.contour).transform("max") - from_start
    near_own_end = np.minimum(from_start, to_end) < p.junc_k * pts.D_px
    pts["junction"] = (dist < p.junc_k * pts.D_px + 2) | near_own_end

    # Rule: width consistency (rejects spots where an edge jumps to a touching fibre).
    D_med = _running_median(pts.D_px, pts.contour, window)
    pts["inconsistent"] = (pts.D_px - D_med).abs() > p.consistency * D_med

    pts["valid"] = ~(pts.junction | pts.nowidth | pts.blurred | pts.inconsistent)

    # Runs of consecutive valid points along each line.
    runs, run_id = [], np.full(len(pts), -1)
    for line_id, g in pts.groupby("contour", sort=False):
        valid, idx, xs, ys = g.valid.values, g.index.values, g.x.values, g.y.values
        start = None
        for i in range(len(valid) + 1):
            if i < len(valid) and valid[i]:
                if start is None:
                    start = i
                continue
            if start is None:
                continue
            sl = slice(start, i)
            run_len_um = np.sum(np.hypot(np.diff(xs[sl]), np.diff(ys[sl]))) * px_um
            if i - start >= p.min_run_pts and run_len_um >= p.min_run_um:
                run_pts = pts.loc[idx[sl]]
                run_id[pts.index.get_indexer(idx[sl])] = len(runs)
                runs.append(dict(
                    run=len(runs), contour=line_id, n_pts=i - start, length_um=run_len_um,
                    D_um=float(run_pts.D_um.median()),
                    D_iqr_um=float(run_pts.D_um.quantile(.75) - run_pts.D_um.quantile(.25)),
                    steep=float(run_pts.steep.median()), response=float(run_pts.response.median()),
                    x=float(run_pts.x.median()), y=float(run_pts.y.median())))
            start = None
    pts["run"] = run_id
    return pts, pd.DataFrame(runs), dict(steep_ref=steep_ref, dyn_range=dyn_range)


def reason(pts: pd.DataFrame) -> np.ndarray:
    """Why each centre-line point was kept or rejected (first failing rule wins)."""
    return np.select(
        [pts.nowidth, pts.junction, pts.blurred, pts.inconsistent, pts.run >= 0],
        ["no width", "junction/end", "blurred", "inconsistent", "measured"],
        default="short run")
