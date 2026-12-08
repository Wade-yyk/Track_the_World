# SYDE 671 Assignment 5 — Part B: Horn–Schunck

Ke Yang

## Implementation settings

I use the same first two frames and grayscale normalization as Part A. I keep the intensities in [0,1] and use Gaussian smoothing with sigma=1.0. I calculate spatial gradients on the average of the two smoothed frames, using centered differences inside the image and one-sided differences at the outermost pixels. It is the second smoothed frame minus the first.

I minimize E = sum((Ix*u + Iy*v + It)^2) + lambda*sum((neighbor differences of u and v)^2). I count each horizontal and vertical edge once. Lambda multiplies this term directly, without being squared. I start with the suggested lambda=150 and also use lambda=0.01 to compare weaker smoothing.

I solve the resulting linear system with a matrix-free preconditioned conjugate-gradient method, starting from zero flow. The preconditioner uses the mean gradient tensor and a cosine transform for the four-neighbor Laplacian. This makes the linear solve faster without changing the energy. I stop when the relative linear residual is at most 1e-6, with a limit of 4000 iterations. At the image edges I only use neighbors inside the image, which gives a natural no-flux boundary. Every pixel receives an estimate; there is no local window or LK eigenvalue threshold. Arrows are displayed at 4 times their estimated length, with +u right and +v down.

I also add a local zoom beside each HS plot so the short arrows are easier to see. The box and connecting line show the selected region. The inset enlarges the image and its arrows together: 6 times for SYNTH and 12 times for SPHERE and CORRIDOR. Both lambda settings use the same region and zoom for each dataset. The saved flow values are unchanged.

## Results and observations

| Dataset | Lambda | Iterations | Relative residual | Median u (px) | Median v (px) | Neighbor difference RMS | Brightness RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| synth | 0.01 | 15 | 6.68e-07 | -0.35971 | 0.84877 | 0.00692 | 0.01378 |
| synth | 150 | 3 | 2.03e-07 | -0.34312 | 0.83486 | 0.00001 | 0.01852 |
| sphere | 0.01 | 252 | 7.95e-07 | 0.48956 | 0.25032 | 0.01677 | 0.00655 |
| sphere | 150 | 5 | 1.34e-07 | 0.20180 | 0.08125 | 0.00002 | 0.01295 |
| corridor | 0.01 | 116 | 9.08e-07 | 0.46804 | 0.78226 | 0.15110 | 0.07102 |
| corridor | 150 | 5 | 3.26e-07 | -0.58767 | 0.29685 | 0.00042 | 0.13993 |

All six runs reach the stopping tolerance. The largest iteration count is 252, and the largest relative residual is 9.08e-07.

Neighbor difference RMS measures how much the estimated components change between adjacent pixels. Brightness RMSE compares I1(x,y) with bilinearly sampled I2(x+u,y+v) at positions inside the second image. I do not use ground-truth flow, so these values do not measure endpoint accuracy.

### Synthetic texture

I observed that the arrows mostly point down and to the left with both settings. With lambda=0.01, their directions and lengths still change across the image. With lambda=150, they become almost the same everywhere. This is because the stronger smoothness term removes more of the local differences in motion.

### Rotating sphere

With lambda=0.01, the rightward motion on the sphere is easier to see. There are also arrows in the background because HS uses information from neighboring pixels. With lambda=150, the arrows are much shorter and nearly the same across the sphere and background, so the local differences from rotation are mostly lost.

### Oxford corridor

With lambda=0.01, the arrows spread out from the corridor center, although some near the floor and walls are still irregular. With lambda=150, the arrows become nearly uniform and no longer show this pattern clearly. The stronger smoothing combines regions at different depths. The larger displacement also makes the small-motion assumption less suitable here.

## How the smoothness term helps

With LK, a flat region or a straight edge may not provide enough information for a local estimate. HS also uses the surrounding motion, so information can spread into these regions. We solve both flow components over the whole image. However, a smooth estimate can still be wrong, especially where two objects move differently.

## Smoothness tradeoffs

With a smaller lambda, the flow can follow more local changes, but noisy or weak image gradients can also affect it more easily. A larger lambda makes neighboring estimates more similar. This gives a smoother result, although it can blur the boundary between different motions. Since I normalize the images to [0,1], lambda=150 is a very strong smoothing choice. I keep it as the suggested baseline and show lambda=0.01 alongside it.

## Reproduce

```sh
python -m pip install -r requirements.txt
python part_b_experiments.py --data-dir ..
python -m unittest discover -s tests -v
python server.py
```

Open http://127.0.0.1:8765/#part-b. Part A and Part B are shown together on one continuous page. The six HS plots, dense flow arrays, statistics, implementation and report are included in the Part B download package.
