# Track the World

SYDE 671 Assignment 5 — Part A: single-scale Lucas–Kanade; Part B: Horn–Schunck optical flow.

The local website follows the black, Waterloo-gold, white editorial style of the previous Photo of World project. Part A and Part B appear on one continuous page, with six result plots and four concise explanations for each part. Part A compares window sizes; Part B compares smoothness weights. The navigation scrolls to either part on the same page, without JavaScript.

## Run

Python 3.10+ is recommended. Install the two dependencies:

```sh
python -m pip install -r requirements.txt
python experiments.py
python part_b_experiments.py
python server.py
```

Open **http://127.0.0.1:8765**. Keep the server terminal open while viewing the local website. Use `--port 8766` if the default port is already occupied. The page is static HTML and also works when `website/index.html` is opened directly.

Use **http://127.0.0.1:8765/#part-a** or **http://127.0.0.1:8765/#part-b** to open either part on the combined page.

On this Windows computer, `./start.ps1` automatically finds a Python runtime that already has NumPy and Pillow (including the bundled Codex runtime). Use `./start.ps1 -Port 8766` for another port.

The three original archives (`synth.zip`, `sphere.zip`, `corridor.zip`) are expected in the parent directory, beside `Track_the_World`. They are read directly; no extraction or conversion of original data is required. Both scripts also accept `--data-dir PATH`.

`python experiments.py` regenerates the six LK experiments. `python part_b_experiments.py` regenerates the six HS experiments (three image pairs × lambda=0.01 and 150). Both export SVG/PNG quiver plots, dense NumPy data, sampled vectors, CSV statistics, a report, and a download package. The website works on an ordinary static HTTP server too.

Each HS plot also has a linked local inset. The source box and line identify the same region shown at 6× (SYNTH) or 12× (SPHERE/CORRIDOR) spatial zoom; the background and arrows are enlarged together. Both lambda settings use the same crop for each dataset. Run `python plot_insets.py` to rebuild these SVG views from the existing plots without recomputing optical flow.

## Files

- `optical_flow.py`: PNM loading, normalization, derivatives, window sums, minimum-eigenvalue validity, 2D least-squares flow.
- `experiments.py`: reproducible first-two-frame experiments, plots, statistics, report, download package.
- `horn_schunck.py`: literal four-neighbor Horn–Schunck energy, dense flow, and a matrix-free PCG solver with convergence diagnostics.
- `part_b_experiments.py`: HS comparisons, six plots, statistics, report and download package.
- `plot_insets.py`: source-linked local zooms of the existing HS plots and crop metadata in `website/assets/flow_insets.json`.
- `server.py`: local-only HTTP server with `/api/flow`.
- `website/`: one combined Part A / Part B page, twelve results and downloads.
- `PART_A_REPORT.md`: parameters, measured results, rank-two explanation, and window-size discussion.
- `PART_B_REPORT.md`: HS parameters, measured results, global smoothness explanation and lambda tradeoffs.
- `tests/test_optical_flow.py`: numerical validation and data-format checks.
- `tests/test_horn_schunck.py`: independent energy, dense-system and numerical validation for HS.

## Algorithm conventions

Input arrays are grayscale floats in [0,1]. `windowSize=(width,height)` uses odd dimensions. The default threshold is 0.01 on the **sum** structure tensor; sigma=1.0 Gaussian prefiltering is disclosed in the report. Motion is from the first frame to the second, in image pixels: +u right, +v down. Invalid output entries are NaN, and full windows plus the derivative margin are required. The algorithm uses a single scale, with no pyramid or iterative warping.

```python
from optical_flow import optical_flow, read_pnm

first = read_pnm("synth_000.pgm")
second = read_pnm("synth_001.pgm")
u, v = optical_flow(first, second, (9, 9), threshold=0.01)
```

Part B minimizes `sum((Ix*u + Iy*v + It)**2) + lambda*sum_edges(delta_u**2 + delta_v**2)`. Lambda is used directly, not squared, with intensities still in [0,1]. Each horizontal/vertical edge is counted once, giving natural no-flux boundaries. The matrix-free PCG solve starts from zero and uses a cosine-transform preconditioner; its stopping test is the true relative linear residual, not a fixed iteration count. The experiments use tolerance=1e-6 and at most 4000 iterations, and all six converge in 3–252 iterations. There is no LK window/eigenvalue rejection, pyramid or iterative warping in this method.

```python
from horn_schunck import horn_schunck

u, v = horn_schunck(first, second, smoothness=150)
```

Each results package contains the implementation, experiment runner, requirements, tests, reports, standalone SVG/PNG plots, dense NPZ arrays, sampled JSON, CSV statistics and runnable website source. The supplied input archives are not duplicated; keep them in the parent directory when rerunning the experiments.

## Validate

```sh
python -m unittest discover -s tests -v
```

The Part B comparison uses the assignment's lambda=150 baseline and lambda=0.01 to show the effect of weaker smoothing. These are global smoothness weights, not LK window sizes or texture thresholds. Dense output and solver convergence do not establish ground-truth flow accuracy.
