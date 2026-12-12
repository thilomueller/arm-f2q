# Depth-calibration figures

Install the plotting extra with `python -m pip install '.[visualization]'` and run from the repository root:

```sh
python reproduction/plot_depth_calibration.py
```

The script redraws the two depth-calibration heatmaps from the rounded median improvements reported in the paper. It does not repeat the optimization runs. The figures are written to `reproduction/output/`. See the [data documentation](../data/README.md) for the numerical data conventions.
