# SEM fiber analyzer

Measures fiber diameter and fiber orientation on SEM images of electrospun nanofiber mats.

- **Diameter** (`run_analysis.py`): the Fiji plugin [Ridge Detection](https://imagej.net/plugins/ridge-detection) (Steger's detector) traces the fiber center lines and widths. Points near crossings or line ends, out-of-focus fibers and points with an unstable width are removed. Each continuous run of at least 2 µm counts as one fiber, and its diameter is the median width of the run. All settings are in `Params` in `fibre_diameter.py`.
- **Orientation** (`orientation.py`): structure tensor (as in OrientationJ). Gives the order parameter S (0 = random, 1 = parallel) and a direction histogram per image.

Written with Claude Code (Anthropic).

## Usage

Needs Python ≥ 3.10 and a Java JDK.

```
pip install -r requirements.txt
python build_ridge_detection.py      # downloads Ridge Detection 1.4.1 + ImageJ, compiles the driver
python run_analysis.py images output
python orientation.py images output
```

`images/` has one subfolder per sample, each with Hitachi TM4000 `.tif` images and their `.txt` sidecars (the pixel size is read from these). Results are written as CSV files to `output/`.

## References

- C. Steger, *IEEE TPAMI* 20(2), 113–125, 1998. doi:10.1109/34.659930
- T. Wagner, M. Hiner, X. Raynaud, Ridge Detection, Zenodo. doi:10.5281/zenodo.845874
- S. Pertuz et al., *Pattern Recognition* 46(5), 1415–1432, 2013. doi:10.1016/j.patcog.2012.11.011
- R. Rezakhaniha et al., *Biomech. Model. Mechanobiol.* 11, 461–473, 2012. doi:10.1007/s10237-011-0325-z
