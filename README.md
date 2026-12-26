# LiDAR reflection filter

**GhostFix · Mingyue Deng** · How can a robot distinguish a reflected point behind glass from a real object hidden by an obstacle?

## 3DRef result

On **3DRef sequence 1, Hesai frame 485**, the filter removed 2,151 of 2,746 labeled reflection points. Smoothing eliminated 21 false positives without losing any correct removals.

![The same Hesai scan before and after filtering, with a false positive circled](hesai-485.png)

Orange points are labeled reflections. The green circle marks a point the filter removed even though its label was outside the reflection class. Both views show the same top-down crop. The counts cover the full scan.

| Method | Correct removals | False positives | Missed reflections | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| Visibility votes | 2,151 | 311 | 595 | 87.37% | 78.33% |
| Votes with region smoothing | 2,151 | 290 | 595 | 88.12% | 78.33% |

This is a development example from one frame with 32,865 first returns and 16 reference scans. It was used during parameter selection and cannot establish generalization to held-out sequences. Label 5 defines the positive class. Precision divides correct removals by all removals. Recall divides them by all labeled reflections.

To reproduce the figure, install NumPy, SciPy, OpenCV, PyYAML and Matplotlib. Supply the extracted 3DRef sequence directory containing `hesai_pose.txt` and `raycast/hesai/`. The [evaluation script](evaluate_scan.py) uses zero-based frame numbers in timestamp order. Raw scans are excluded.

```sh
python evaluate_scan.py /path/to/raw/seq1 --frame 485 --plot hesai-485.png
```

## Synthetic example without the dataset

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
