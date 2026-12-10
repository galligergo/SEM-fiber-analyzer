"""Fibre orientation from SEM images with the structure tensor (as in OrientationJ).

Usage
  python orientation.py IMAGE_DIR [OUT_DIR] [--pattern "*red_[0-9]*(x400).tif"]

IMAGE_DIR holds one subfolder per sample, as for run_analysis.py. Works on grey levels, so no
threshold or segmentation is needed.

Method, per pixel (Rezakhaniha et al. 2012):
  Ix, Iy   derivative-of-Gaussian at scale SIGMA_UM
  J        Gaussian average (scale RHO_UM) of [[Ix^2, IxIy], [IxIy, Iy^2]]
  theta    local fibre direction (perpendicular to the dominant gradient), counter-clockwise
           from the +x axis, 0-180 deg
  C        coherency (l1 - l2) / (l1 + l2), 0-1
  E        energy, trace of J
Per image, with weights w = C * E (a border of 3 * RHO_UM is dropped):
  S             order parameter |sum w exp(2i theta)| / sum w   (0 = random, 1 = all parallel)
  dominant_deg  0.5 * arg(sum w exp(2i theta))
  histogram     weighted share of fibre directions in 36 bins of 5 deg (data of the rose plots)

Output (OUT_DIR, default ./output)
  orientation_per_image.csv    S, dominant direction, mean coherency per image
  orientation_histograms.csv   one row per image, 36 direction bins summing to 1

Reference: R. Rezakhaniha et al. (2012) Experimental investigation of collagen waviness and
orientation in the arterial adventitia using confocal laser scanning microscopy.
Biomech. Model. Mechanobiol. 11:461-473.
"""
import argparse
import glob
import os

import imageio.v3 as iio
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from fibre_diameter import detect_banner_row, read_sem_metadata

SIGMA_UM = 0.4      # gradient scale
RHO_UM = 2.0        # averaging window of the tensor


def structure_tensor(img: np.ndarray, px_um: float):
    """Per-pixel fibre direction theta (rad, 0..pi), coherency C and energy E."""
    im = img.astype(np.float64)
    s, r = SIGMA_UM / px_um, RHO_UM / px_um
    ix = gaussian_filter(im, s, order=(0, 1))
    iy = gaussian_filter(im, s, order=(1, 0))
    jxx, jyy, jxy = gaussian_filter(ix * ix, r), gaussian_filter(iy * iy, r), gaussian_filter(ix * iy, r)
    energy = jxx + jyy
    coherency = np.where(energy > 1e-9,
                         np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / np.maximum(energy, 1e-9), 0)
    # 0.5*atan2(...) is the gradient direction; the fibre runs perpendicular to it (+pi/2).
    # Image rows point down, so the sign is flipped to measure angles counter-clockwise.
    theta = np.mod(-(0.5 * np.arctan2(2 * jxy, jxx - jyy) + np.pi / 2), np.pi)
    return theta, coherency, energy


def analyse_image(path: str):
    """Orientation summary and 36-bin direction histogram of one image."""
    px_um = read_sem_metadata(path)["pixel_size_um"]
    img = iio.imread(path)
    if img.ndim == 3:
        img = img[..., 0]
    img = img[:detect_banner_row(img)]
    theta, coh, energy = structure_tensor(img, px_um)
    m = int(3 * RHO_UM / px_um)                         # border affected by the filters
    theta, coh, energy = theta[m:-m, m:-m], coh[m:-m, m:-m], energy[m:-m, m:-m]
    w = coh * energy
    z = (w * np.exp(2j * theta)).sum() / w.sum()
    hist, edges = np.histogram(np.degrees(theta), bins=36, range=(0, 180), weights=w)
    summary = dict(pixel_size_um=px_um, S=float(abs(z)),
                   dominant_deg=float(np.degrees(0.5 * np.angle(z)) % 180),
                   mean_coherency=float(w.sum() / energy.sum()))
    bins = {f"{int(edges[i])}-{int(edges[i + 1])}": h for i, h in enumerate(hist / hist.sum())}
    return summary, bins


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image_dir")
    ap.add_argument("out_dir", nargs="?", default="output")
    # Numbered fields only (..._1(x400).tif to ..._10(x400).tif); side views (..._side(x400)) are not used.
    ap.add_argument("--pattern", default="*red_[0-9]*(x400).tif", help="image file pattern inside each sample folder")
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(a.image_dir, "*", a.pattern)))
    if not files:
        raise SystemExit(f"No images matching {a.pattern} in the subfolders of {a.image_dir}")
    os.makedirs(a.out_dir, exist_ok=True)
    rows, hist_rows = [], []
    for i, f in enumerate(files, 1):
        ids = dict(sample=os.path.basename(os.path.dirname(f)), image=os.path.splitext(os.path.basename(f))[0])
        summary, bins = analyse_image(f)
        rows.append({**ids, **summary})
        hist_rows.append({**ids, **bins})
        print(f"[{i}/{len(files)}] {ids['image']}: S = {summary['S']:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(a.out_dir, "orientation_per_image.csv"), index=False)
    pd.DataFrame(hist_rows).to_csv(os.path.join(a.out_dir, "orientation_histograms.csv"), index=False)
    print(f"Wrote {a.out_dir}/orientation_per_image.csv and orientation_histograms.csv")


if __name__ == "__main__":
    main()
