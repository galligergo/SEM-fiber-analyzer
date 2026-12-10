"""Measure fibre diameters on every SEM image in a folder and write the results as CSV.

Usage
  python run_analysis.py IMAGE_DIR [OUT_DIR] [--pattern "*x1.5k*.tif"]

IMAGE_DIR holds one subfolder per sample (e.g. M1/, M2/, ...), each with the .tif images and their
Hitachi .txt sidecars. The subfolder name is used as the sample name.

Output (OUT_DIR, default ./output)
  per_fibre.csv          one row per measured fibre run
  per_image.csv          one row per image: point counts per rule, fibre count, image median
  parameters.json        the settings used
  ridge_detection/       raw Ridge Detection output per image (reused on the next run)
"""
import argparse
import glob
import json
import os
from dataclasses import asdict

import imageio.v3 as iio
import numpy as np
import pandas as pd

from fibre_diameter import (Params, detect_banner_row, measure, read_sem_metadata, reason,
                            ridge_params, run_ridge_detection)


def analyse_image(path: str, rd_dir: str, p: Params):
    name = os.path.splitext(os.path.basename(path))[0]
    sample = os.path.basename(os.path.dirname(path))
    meta = read_sem_metadata(path)
    px_um = meta["pixel_size_um"]
    img = iio.imread(path)
    if img.ndim == 3:
        img = img[..., 0]
    banner_row = detect_banner_row(img)
    img = img[:banner_row]
    pts, junctions, _ = run_ridge_detection(path, os.path.join(rd_dir, name), p, banner_row)
    pts, runs, _ = measure(img, pts, junctions, px_um, p)

    fibres = pd.DataFrame(dict(
        sample=sample, image=name, fibre_id=runs.run.astype(int),
        diameter_um=runs.D_um.round(4), length_um=runs.length_um.round(3),
        n_points=runs.n_pts.astype(int), width_iqr_um=runs.D_iqr_um.round(4),
        edge_steepness=runs.steep.round(5), ridge_response=runs.response.round(4),
        x_px=runs.x.round(1), y_px=runs.y.round(1))) if len(runs) else pd.DataFrame()

    why = pd.Series(reason(pts)).value_counts()
    d = runs.D_um.values if len(runs) else np.zeros(0)
    image = dict(
        sample=sample, image=name, pixel_size_um=px_um,
        working_distance_mm=float(meta["WorkingDistance"].split()[0]) / 1000,
        banner_row=banner_row, ridge_lines=int(pts.contour.nunique()), junctions=len(junctions),
        centreline_points=len(pts),
        **{f"pts_{k.replace('/', '_').replace(' ', '_')}": int(why.get(k, 0)) for k in
           ("measured", "junction/end", "blurred", "inconsistent", "short run", "no width")},
        measured_length_um=float(runs.length_um.sum()) if len(runs) else 0.0,
        n_fibres=len(d),
        median_um=np.median(d) if len(d) else np.nan,
        mean_um=d.mean() if len(d) else np.nan,
        sd_um=d.std(ddof=1) if len(d) > 1 else np.nan,
        p25_um=np.percentile(d, 25) if len(d) else np.nan,
        p75_um=np.percentile(d, 75) if len(d) else np.nan)
    return fibres, image


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image_dir")
    ap.add_argument("out_dir", nargs="?", default="output")
    ap.add_argument("--pattern", default="*x1.5k*.tif", help="image file pattern inside each sample folder")
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(a.image_dir, "*", a.pattern)))
    if not files:
        raise SystemExit(f"No images matching {a.pattern} in the subfolders of {a.image_dir}")
    rd_dir = os.path.join(a.out_dir, "ridge_detection")
    os.makedirs(rd_dir, exist_ok=True)
    p = Params()

    fibres, images = [], []
    for i, f in enumerate(files, 1):
        fib, img = analyse_image(f, rd_dir, p)
        fibres.append(fib)
        images.append(img)
        print(f"[{i}/{len(files)}] {img['image']}: {img['n_fibres']} fibres, "
              f"median {img['median_um']:.3f} um", flush=True)

    pd.concat(fibres, ignore_index=True).to_csv(os.path.join(a.out_dir, "per_fibre.csv"), index=False)
    pd.DataFrame(images).to_csv(os.path.join(a.out_dir, "per_image.csv"), index=False)
    sigma, lower, upper = ridge_params(p.line_width_px, p.contrast_low, p.contrast_high)
    with open(os.path.join(a.out_dir, "parameters.json"), "w") as fh:
        json.dump(dict(params=asdict(p), ridge_sigma_px=sigma, ridge_lower=lower, ridge_upper=upper),
                  fh, indent=1)
    print(f"Wrote {a.out_dir}/per_fibre.csv and per_image.csv")


if __name__ == "__main__":
    main()
