# LiDAR reflection filter

**GhostFix · Mingyue Deng** · How can a robot distinguish a reflected point behind glass from a real object hidden by an obstacle?

![Same synthetic scan before and after filtering. Red reflections disappear, but the real point marked with a cross is also lost.](comparison.png)

The red arc represents 13 reflections. The cross marks the location of a real point removed by mistake. From the other viewpoints, a nearer surface hides it. The sensor sees the same evidence for occlusion and reflection.

## Run the example

Use Python with NumPy and SciPy. The full PLY reader loads Open3D only when needed.

```sh
python demo.py
```

The [example](demo.py) builds a synthetic scan and four reference scans. It checks the exact indices removed by the [visibility classifier](src/noise_filter/removal/visibility.py). Expect **13/13 reflections removed and one false positive** across 80 candidate points. Precision is 13/14 and recall is 13/13. These figures cover one constructed example with known candidates. They do not measure end-to-end performance on 3DRef.

## How the filter decides

1. Project a scan into a spherical range image and identify candidates.
2. Transform each candidate into neighboring sensor frames. Each observed ray supports the point, passes through its location or hits a closer surface.
3. Remove a candidate when at least four frames observe it and at least 20% of those observations are blocked. The [configuration](src/noise_filter/removal/removal.yaml) sets the range tolerance to 30 cm.

## Evaluate real scans

Use the [Linux Pixi environment](pyproject.toml) with a separately obtained dataset, sensor poses and point labels. See the [loader](src/noise_filter/data/load_frame.py) and [batch driver](scripts/run_batch_pipeline.py) for layout and frame selection. Run `pixi run python scripts/run_batch_pipeline.py --help` for options.

For evaluation, hold out entire sequences from parameter tuning. Count each removed labeled reflection as a true positive. Precision divides true positives by all removed points and recall divides them by all labeled reflections. No independently verified held-out split or real scan is bundled here.
