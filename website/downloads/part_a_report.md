# SYDE 671 Assignment 5 — Part A: Single-scale Lucas–Kanade

Ke Yang

## Implementation

I first convert the images to float64 grayscale and scale them to [0,1] using the maximum in the file header. For RGB, I use 0.299R + 0.587G + 0.114B. The corridor images are 16-bit, so I divide by 65535. I keep the same intensity scale between the two frames.

I use Gaussian smoothing with sigma=1.0 before calculating the gradients to reduce the influence of noise. Then I calculate centered spatial differences on the average of the two smoothed frames, and subtract the first smoothed frame from the second for It. In each window, I solve A.T A [u,v] = -A.T It using sums of the gradient products. I use NumPy integral images to calculate these sums, then solve the 2x2 system directly.

I set the smallest-eigenvalue threshold to 0.01. If a position fails this check or the matrix is numerically singular, I save its flow as NaN and leave it out of the plot. I also leave out positions where the full window and one extra derivative pixel do not fit inside the image. Positive u points right and positive v points down. I calculate the flow at the original image size, without a pyramid or iterative warping.

## Required experiments

I use the first two frames of each dataset, with threshold=0.01 and sigma=1.0. I enlarge the arrows 4 times so the small movements are easier to see. The saved NPZ files keep the original displacement values. In the table, valid pixels are counted as a percentage of the whole image, including the excluded borders.

| Dataset | Window | Valid image pixels | Median u (px) | Median v (px) | Brightness RMSE |
|---|---|---:|---:|---:|---:|
| synth | 9x9 | 49.0% | -0.3310 | 0.8472 | 0.0138 |
| synth | 15x15 | 76.6% | -0.3543 | 0.8393 | 0.0137 |
| sphere | 15x15 | 30.1% | 0.6514 | 0.0593 | 0.0136 |
| sphere | 21x21 | 42.0% | 0.7087 | 0.0650 | 0.0126 |
| corridor | 15x15 | 42.1% | 0.3686 | 0.5959 | 0.0929 |
| corridor | 21x21 | 57.3% | 0.4390 | 0.7363 | 0.0925 |

I also compare the brightness at I1(x,y) with I2(x+u,y+v), using bilinear interpolation and only valid positions that remain inside the second image. A smaller RMSE means the brightness matches better after applying the flow. I do not use ground-truth flow here, so this does not directly tell us how accurate the motion is. Different windows can also select different valid pixels.

For SYNTH 9x9, the brightness RMSE drops from 0.0330 to 0.0138 after applying the flow. For SPHERE 15x15 it drops from 0.0210 to 0.0136, and for CORRIDOR 15x15 it drops from 0.1650 to 0.0929. The brightness match improves in all three examples, although the remaining difference is much larger for the corridor.

## Results and limitations

### Synthetic texture

I observed that most arrows point down and to the left. With the 15x15 window, more arrows appear in areas with weak texture, and the valid pixels increase from 49.0% to 76.6%. This may be because the larger window includes more gradient information. The movement is small, so LK works reasonably well here.

### Rotating sphere

The arrows on the sphere mainly point to the right, while many positions in the background have no arrows. This is because the stripes mostly change in one direction, so they give little information about motion along the stripes. The 21x21 window gives more valid points, but near the sphere's edge it may include both the sphere and the background.

### Oxford corridor

The arrows spread out from the corridor center, but some near the walls and floor edges are long and irregular. The movement is larger here (median speed about 3.2 px), and objects at different depths move differently in the image. This may explain the less stable result. A larger window can also combine these different motions.

## Why must A.T A have rank two?

We need two independent constraints to solve for u and v. A flat region has almost no gradient, while a straight edge only gives information about motion across it. The motion along the edge is still unclear, which is the aperture problem. Therefore, A.T A needs rank 2. I use the smallest eigenvalue to check whether the weaker constraint is strong enough.

## Small versus large windows

A small window keeps local differences in motion, but noise and weak texture affect it more easily. A larger window uses more pixels and usually gives a more stable result, although it can include two objects moving differently. Also, I use sums in A.T A, so more pixels can pass the same threshold with a larger window. This does not necessarily mean the motion is more accurate.

LK assumes that a point keeps roughly the same brightness and moves only a small distance between frames. Larger movement, objects covering each other, or changing reflections can break these assumptions. Therefore, passing the eigenvalue check alone cannot tell us whether the estimated motion is correct.

## Reproduce

```sh
python -m pip install -r requirements.txt
python experiments.py --data-dir ..
python -m unittest discover -s tests -v
python server.py
```

Open http://127.0.0.1:8765/#part-a. The combined page shows the six LK plots and concise explanations of implementation settings, dataset results, the rank-two requirement, and window-size tradeoffs. Part B follows below at http://127.0.0.1:8765/#part-b.
