# Making the choice of the operation depend on the picture

Every layer has three branches (erosion, dilation, convolution) and a choice, which gives them weights. In the task
`mixed` one network has to open pictures with white noise and close pictures with black noise. The network with Squeeze
and Excitation (SE) from the original paper found one compromise for both. These are five ideas from the literature.

**Result.** Showing the choice also the maximum, minimum and standard deviation of every branch made it switch in 4 of 5
seeds, with smooth morphology or with noise and temperature in 5 of 5. The error fell from 0.041 to 0.020. A clean opening
and closing (error below 0.015 for both) was not reached by any run, because the elements are not exact.
With both kinds of noise in one picture only the choice for every pixel works (0.019, a CNN of the same size 0.035).

![errors](ideas.png)

## Tasks

- `mixed`: a picture has only white or only black noise (4 lines, 48 dots). White: opening, black: closing.
- `both`: a random straight line divides the picture, white noise on one side, black on the other. Answer: opening of the
  white side, closing of the black one. Opening followed by closing of the whole picture was not used, it needs four
  operations and the network has two layers. A strip of 3 pixels on each side of the line has no noise and is not evaluated:
  the second operation reaches there across the line, where the first one was different.
- Training 2048 pictures, 4000 steps, batch 8, Adam 0.01 with cosine decay, as in `train.py`. Test: 64 other pictures.

**The right solution exists in the network (measured).** With the elements and the choice set by hand the error is 0.0000 in
both tasks, 0.0004 with smooth morphology. What is missing is therefore a matter of training. The best choice for the
whole picture in `both` is much worse: opening everywhere 0.097, closing everywhere 0.144, the better one per picture 0.093
(trained networks get below it with imprecise elements and convolutions, 0.051 to 0.054).

## Ideas

All are in `ideas.py`. The reference `softmax` is the network with `--se softmax`: averages of the branches -> batch
normalization without weights -> 8 hidden units -> softmax (270 parameters, here 0.041 as before). Every idea below is added
to it. Settings were chosen on training seeds 100 to 102 and 64 pictures from another seed (20000), never on the test pictures.

### 1. temperature - did not help (0.042)
- Idea: with an even choice at the beginning all branches learn before one wins. Source: Chen et al. 2020,
  [Dynamic Convolution](https://arxiv.org/pdf/1912.03458).
- Implementation: `Choice.forward`, softmax(scores / T), `ChoiceNetwork.progress` lowers T linearly to 1 in the first
  half of the training. 270 parameters.
- Setting: T = 5 (tuning error 0.041). T = 10: 0.043, T = 30 as in the paper: 0.046, T = 30 for a quarter of the training: 0.043.
- Even the best T was not better than the reference in tuning (softmax 0.040).
- Why: black noise always got the right choice, for white the first layer stayed a mixture (measured). Likely: all branches learned,
  but the average still says too little about the picture, and an even choice prefers a mixture.

### 2. gumbel - did not help alone (0.042)
- Idea: random noise in the choice prevents the same choice for all pictures. Source: Veit and Belongie 2018,
  [ConvNet-AIG](https://arxiv.org/pdf/1711.11503).
- Implementation: `Choice.forward`, softmax(scores + Gumbel noise), only in training, soft (the paper uses hard decisions
  with a straight-through gradient). 270 parameters. Noise with T = 3 at the start was the same in tuning (0.041 and 0.040).
- Why: choices became sharp (weights 0 or 1), but wrong: convolution for white noise in 3 seeds, opening for both kinds
  in 1 (measured). Noise makes the choice decisive, it does not add information (likely).
- `gumbel_balance`: a penalty 0.1 * (average weight in the batch - 1/3)^2, fading out in the first half. Worse (0.047), the
  weights stayed mixtures. The right solution does not use the convolution, so a third for each branch pushes away from it.

### 3. smooth - helps a little alone (0.039), more in combinations
- Idea: with the hard maximum only the winning pixel of the element gets a gradient, others never return. Source:
  Kirszenberg et al. 2021, [SMorph](https://arxiv.org/pdf/2102.10038), the reason also in
  [Blusseau 2024](https://arxiv.org/pdf/2403.12975).
- Implementation: `smooth_dilate`, sum of v * softmax(a * v) over the window, v = x(p - q) + w(q), erosion = -dilation(-x).
  The sharpness a is not learned (in SMorph it is, and its sign chooses the operation), it grows geometrically 10 -> 50 and
  stays 50 in the evaluation. 270 parameters.
- Setting: tuning errors alone / with statistics: 10 -> 50 0.032 / 0.016, constant 20 0.031 / 0.020, 20 -> 50 0.032 / 0.021,
  20 -> 100 0.032 / 0.019, 10 -> 100 0.033 / 0.020, 5 -> 100 0.038 / 0.019. Apart from 5 -> 100 alone the differences are noise.
- Why: one of the two kinds of noise is nearly exact in every seed, for the other the choice takes the convolution
  (measured). It repairs the elements, not the choice.

### 4. statistics - the decisive one (0.026)
- Idea: a few white dots hardly change the average, but the maximum immediately. Sources: maximum Woo et al. 2018,
  [CBAM](https://arxiv.org/pdf/1807.06521), standard deviation Lee et al. 2019, [SRM](https://arxiv.org/pdf/1903.10829), the
  minimum is added here because of black dots.
- Implementation: `Choice.pool`, 4 numbers for each of 3 branches, normalized as before. 414 parameters. A bigger network is
  not the reason: a plain CNN with 1378 parameters has 0.036.
- Why: the choice switches completely in 4 of 5 seeds (measured). Seed 1 opens both kinds of noise (0.040).
- What is left are the elements, not the choice: in the four good seeds replacing the learned choice by the ideal one changes
  the error by at most 0.002 (measured, `residual.py`). Pixels are missing or extra, mostly in the elements for closing.
- Combinations: with temperature and gumbel 0.022, with smooth 0.020, both switch in 5 of 5 seeds. The difference between
  them is small and may be noise.

### 5. choice for every pixel - the only one for both kinds of noise in a picture
- `pixel`: `Choice(where="pixel")`, two 5x5 convolutions (3 -> 4 -> 3 channels) on the branches, softmax in every pixel. 1366
  parameters, so it has its own comparison `plain_wide` (1378). `both`: 0.022, with smooth 0.019, plain_wide 0.035. In
  every seed it is better than the best seed of plain_wide.
- `local`: the choice of `softmax` with averages from 17x17 pixels instead of the whole picture, 270 parameters. The window was
  not tuned. `both`: 0.037, with smooth and statistics 0.032 (414 parameters), a plain CNN with 256 parameters 0.051.
- Choices for the whole picture stay at 0.051 to 0.054, statistics do not help there, as expected.
- **It found another solution than ours (measured, in 9 of 10 runs):** the second layer does the same everywhere (only
  dilation or only erosion) and the first one chooses pixel by pixel. For example it erodes everywhere except around black dots, which it fills
  by dilation, and then dilates everywhere, see the maps. So it does not open one side and close the other. This also means
  that it is not proven that this trick would work without strong isolated noise.
- Source: choosing by weights of branches is Selective Kernel ([Li et al. 2019](https://arxiv.org/pdf/1903.06586)), but for the
  whole picture. A choice between morphological operations in every pixel was not found in a short search, which
  is not a proof that it does not exist.

![both](both.png)

## Failed, repeated and changed on the way

- The first version of `both` had an answer also at the dividing line. The solution set by hand had an error of 0.029 there, so
  the strip is not evaluated. No final run used the first version.
- The planned settings T = 30 and sharpness 5 -> 100 were replaced after tuning, before the final runs.
- Tuning also tried statistics + gumbel (0.026) and statistics + gumbel + smooth (0.019), not repeated in the final runs.
- `ideas_plots.py` crashed on nested quotes in an f-string (Python 3.10), fixed. No training crashed, all 115 were finished.
- Plain CNN has 0.055 here and 0.062 in the first round: the same data, but another random order, because now it is trained
  in its own process. Its seeds vary a lot (0.038 to 0.075).

## Uncertain

- 5 seeds and one kind of artificial pictures. Differences up to about 0.003 mean nothing.
- "Clean" (0.015) is a limit set before the experiment. The best seed has 0.017.
- Everything has one channel per branch. Whether more channels, a longer training or real vessels change the order is not known.

<!-- tables made by ideas_plots.py, do not edit below -->

Error (RMSE) on 64 new pictures, average of the seeds. Weights are erosion / dilation / convolution. *Constant* = error when the choice is replaced by its average weights. *Clean* = seeds with an error below 0.015 for both kinds of noise.

## mixed: white or black noise in the picture

| variant | parameters | error | seeds 0 to 4 | white | black | constant | clean |
|---|---|---|---|---|---|---|---|
| plain | 256 | 0.055 | 0.049, 0.038, 0.075, 0.070, 0.040 | 0.057 | 0.051 | - | 0 of 5 |
| plain_wide | 1378 | 0.036 | 0.033, 0.034, 0.031, 0.036, 0.047 | 0.037 | 0.035 | - | 0 of 5 |
| softmax | 270 | 0.041 | 0.041, 0.044, 0.038, 0.043, 0.040 | 0.051 | 0.025 | 0.080 | 0 of 5 |
| temperature | 270 | 0.042 | 0.044, 0.040, 0.037, 0.044, 0.043 | 0.052 | 0.026 | 0.080 | 0 of 5 |
| gumbel | 270 | 0.042 | 0.041, 0.042, 0.041, 0.045, 0.041 | 0.050 | 0.029 | 0.081 | 0 of 5 |
| gumbel_balance | 270 | 0.047 | 0.045, 0.046, 0.047, 0.048, 0.049 | 0.047 | 0.046 | 0.104 | 0 of 5 |
| smooth | 270 | 0.039 | 0.039, 0.039, 0.039, 0.039, 0.038 | 0.036 | 0.029 | 0.090 | 0 of 5 |
| statistics | 414 | 0.026 | 0.024, 0.040, 0.028, 0.018, 0.022 | 0.025 | 0.028 | 0.117 | 0 of 5 |
| temperature_gumbel_statistics | 414 | 0.022 | 0.018, 0.022, 0.025, 0.022, 0.024 | 0.018 | 0.024 | 0.129 | 0 of 5 |
| smooth_statistics | 414 | 0.020 | 0.021, 0.019, 0.021, 0.021, 0.017 | 0.016 | 0.022 | 0.134 | 0 of 5 |
| local | 270 | 0.040 | 0.041, 0.039, 0.041, 0.041, 0.039 | 0.037 | 0.042 | 0.064 | 0 of 5 |
| pixel | 1366 | 0.025 | 0.025, 0.027, 0.025, 0.025, 0.025 | 0.027 | 0.022 | 0.105 | 0 of 5 |
| smooth_statistics_local | 414 | 0.033 | 0.033, 0.034, 0.032, 0.033, 0.032 | 0.025 | 0.035 | 0.106 | 0 of 5 |
| smooth_pixel | 1366 | 0.023 | 0.021, 0.023, 0.023, 0.022, 0.024 | 0.023 | 0.019 | 0.112 | 0 of 5 |
| only_original | 184 | 0.044 | 0.044, 0.044, 0.042, 0.044, 0.047 | 0.038 | 0.050 | 0.047 | 0 of 5 |
| only_softmax | 184 | 0.044 | 0.045, 0.044, 0.045, 0.044, 0.044 | 0.041 | 0.048 | 0.049 | 0 of 5 |
| only_statistics | 280 | 0.028 | 0.032, 0.024, 0.021, 0.020, 0.043 | 0.022 | 0.033 | 0.118 | 0 of 5 |
| only_smooth_statistics | 280 | 0.021 | 0.025, 0.021, 0.020, 0.023, 0.018 | 0.014 | 0.026 | 0.135 | 0 of 5 |
| gated_conv | 1470 | 0.028 | 0.027, 0.028, 0.028, 0.031, 0.028 | 0.029 | 0.028 | 0.085 | 0 of 5 |

Picture without a change: 0.148.

| variant, seed | white: layer 1 | layer 2 | black: layer 1 | layer 2 |
|---|---|---|---|---|
| softmax, 0 | 0.28 / 0.24 / 0.49 | 0.98 / 0.01 / 0.01 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| softmax, 1 | 0.99 / 0.00 / 0.01 | 0.00 / 0.72 / 0.28 | 0.80 / 0.02 / 0.18 | 0.00 / 0.97 / 0.03 |
| softmax, 2 | 0.32 / 0.01 / 0.67 | 0.86 / 0.06 / 0.07 | 0.00 / 1.00 / 0.00 | 0.97 / 0.02 / 0.01 |
| softmax, 3 | 0.06 / 0.31 / 0.63 | 0.95 / 0.00 / 0.05 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| softmax, 4 | 0.45 / 0.00 / 0.55 | 0.61 / 0.14 / 0.25 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| temperature, 0 | 0.20 / 0.34 / 0.46 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| temperature, 1 | 0.73 / 0.00 / 0.27 | 0.63 / 0.21 / 0.16 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| temperature, 2 | 0.76 / 0.00 / 0.24 | 0.48 / 0.19 / 0.32 | 0.00 / 1.00 / 0.00 | 0.99 / 0.00 / 0.01 |
| temperature, 3 | 0.07 / 0.18 / 0.75 | 0.91 / 0.03 / 0.06 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| temperature, 4 | 0.01 / 0.60 / 0.39 | 0.99 / 0.00 / 0.01 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| gumbel, 0 | 1.00 / 0.00 / 0.00 | 0.51 / 0.00 / 0.49 | 0.00 / 1.00 / 0.00 | 0.99 / 0.00 / 0.01 |
| gumbel, 1 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 |
| gumbel, 2 | 0.00 / 0.00 / 1.00 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| gumbel, 3 | 0.00 / 0.00 / 1.00 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| gumbel, 4 | 0.00 / 0.00 / 1.00 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| gumbel_balance, 0 | 0.99 / 0.00 / 0.01 | 0.04 / 0.66 / 0.30 | 0.00 / 0.31 / 0.69 | 0.03 / 0.70 / 0.26 |
| gumbel_balance, 1 | 0.42 / 0.00 / 0.58 | 0.61 / 0.36 / 0.04 | 0.41 / 0.57 / 0.03 | 0.52 / 0.44 / 0.04 |
| gumbel_balance, 2 | 0.52 / 0.00 / 0.48 | 0.55 / 0.37 / 0.08 | 0.04 / 0.73 / 0.23 | 0.55 / 0.33 / 0.12 |
| gumbel_balance, 3 | 0.63 / 0.00 / 0.37 | 0.44 / 0.45 / 0.11 | 0.00 / 0.54 / 0.46 | 0.46 / 0.46 / 0.08 |
| gumbel_balance, 4 | 0.49 / 0.00 / 0.51 | 0.58 / 0.04 / 0.39 | 0.00 / 0.95 / 0.04 | 0.50 / 0.04 / 0.46 |
| smooth, 0 | 0.43 / 0.03 / 0.54 | 0.86 / 0.07 / 0.07 | 0.00 / 1.00 / 0.00 | 0.99 / 0.01 / 0.00 |
| smooth, 1 | 1.00 / 0.00 / 0.00 | 0.00 / 0.99 / 0.01 | 0.05 / 0.00 / 0.95 | 0.03 / 0.78 / 0.18 |
| smooth, 2 | 1.00 / 0.00 / 0.00 | 0.01 / 0.95 / 0.04 | 0.02 / 0.00 / 0.98 | 0.01 / 0.94 / 0.05 |
| smooth, 3 | 0.25 / 0.01 / 0.75 | 0.82 / 0.07 / 0.11 | 0.00 / 1.00 / 0.00 | 0.99 / 0.00 / 0.01 |
| smooth, 4 | 0.37 / 0.01 / 0.61 | 0.68 / 0.09 / 0.23 | 0.00 / 1.00 / 0.00 | 0.99 / 0.00 / 0.00 |
| statistics, 0 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| statistics, 1 | 1.00 / 0.00 / 0.00 | 0.04 / 0.94 / 0.02 | 0.49 / 0.01 / 0.50 | 0.00 / 1.00 / 0.00 |
| statistics, 2 | 0.96 / 0.00 / 0.04 | 0.05 / 0.81 / 0.13 | 0.00 / 1.00 / 0.00 | 0.97 / 0.03 / 0.01 |
| statistics, 3 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 | 0.00 / 1.00 / 0.00 | 0.99 / 0.00 / 0.00 |
| statistics, 4 | 0.98 / 0.00 / 0.02 | 0.02 / 0.96 / 0.02 | 0.00 / 1.00 / 0.00 | 0.99 / 0.01 / 0.00 |
| temperature_gumbel_statistics, 0 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| temperature_gumbel_statistics, 1 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| temperature_gumbel_statistics, 2 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| temperature_gumbel_statistics, 3 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 | 0.00 / 1.00 / 0.00 | 0.97 / 0.03 / 0.00 |
| temperature_gumbel_statistics, 4 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| smooth_statistics, 0 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 | 0.00 / 1.00 / 0.00 | 0.99 / 0.01 / 0.00 |
| smooth_statistics, 1 | 1.00 / 0.00 / 0.00 | 0.04 / 0.96 / 0.00 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| smooth_statistics, 2 | 1.00 / 0.00 / 0.00 | 0.00 / 0.99 / 0.00 | 0.00 / 1.00 / 0.00 | 0.97 / 0.03 / 0.00 |
| smooth_statistics, 3 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| smooth_statistics, 4 | 1.00 / 0.00 / 0.00 | 0.01 / 0.99 / 0.00 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| local, 0 | 0.41 / 0.13 / 0.46 | 0.68 / 0.23 / 0.09 | 0.03 / 0.78 / 0.19 | 0.81 / 0.16 / 0.02 |
| local, 1 | 1.00 / 0.00 / 0.00 | 0.05 / 0.87 / 0.07 | 0.64 / 0.06 / 0.29 | 0.00 / 0.93 / 0.07 |
| local, 2 | 1.00 / 0.00 / 0.00 | 0.01 / 0.93 / 0.07 | 0.67 / 0.00 / 0.32 | 0.00 / 0.95 / 0.05 |
| local, 3 | 0.99 / 0.00 / 0.00 | 0.01 / 0.80 / 0.19 | 0.50 / 0.04 / 0.46 | 0.00 / 0.99 / 0.01 |
| local, 4 | 0.07 / 0.44 / 0.49 | 0.96 / 0.01 / 0.03 | 0.00 / 0.99 / 0.00 | 0.95 / 0.01 / 0.04 |
| pixel, 0 | 0.25 / 0.61 / 0.14 | 1.00 / 0.00 / 0.00 | 0.00 / 0.99 / 0.01 | 1.00 / 0.00 / 0.00 |
| pixel, 1 | 0.99 / 0.00 / 0.01 | 0.16 / 0.66 / 0.18 | 0.65 / 0.00 / 0.35 | 0.01 / 0.97 / 0.01 |
| pixel, 2 | 0.33 / 0.50 / 0.16 | 0.99 / 0.00 / 0.01 | 0.01 / 0.96 / 0.02 | 1.00 / 0.00 / 0.00 |
| pixel, 3 | 0.32 / 0.64 / 0.04 | 0.99 / 0.00 / 0.01 | 0.01 / 0.99 / 0.00 | 1.00 / 0.00 / 0.00 |
| pixel, 4 | 0.32 / 0.60 / 0.08 | 0.99 / 0.00 / 0.01 | 0.01 / 0.97 / 0.02 | 1.00 / 0.00 / 0.00 |
| smooth_statistics_local, 0 | 1.00 / 0.00 / 0.00 | 0.03 / 0.93 / 0.05 | 0.15 / 0.53 / 0.31 | 0.02 / 0.95 / 0.03 |
| smooth_statistics_local, 1 | 1.00 / 0.00 / 0.00 | 0.00 / 0.99 / 0.01 | 0.16 / 0.46 / 0.38 | 0.00 / 0.95 / 0.04 |
| smooth_statistics_local, 2 | 0.51 / 0.16 / 0.33 | 0.98 / 0.01 / 0.01 | 0.00 / 0.99 / 0.00 | 0.97 / 0.01 / 0.01 |
| smooth_statistics_local, 3 | 1.00 / 0.00 / 0.00 | 0.01 / 0.99 / 0.01 | 0.16 / 0.49 / 0.35 | 0.00 / 0.99 / 0.01 |
| smooth_statistics_local, 4 | 0.52 / 0.17 / 0.32 | 0.99 / 0.00 / 0.01 | 0.00 / 0.99 / 0.01 | 0.99 / 0.00 / 0.00 |
| smooth_pixel, 0 | 0.41 / 0.50 / 0.09 | 1.00 / 0.00 / 0.00 | 0.01 / 0.98 / 0.01 | 1.00 / 0.00 / 0.00 |
| smooth_pixel, 1 | 0.99 / 0.00 / 0.01 | 0.00 / 1.00 / 0.00 | 0.55 / 0.28 / 0.17 | 0.00 / 1.00 / 0.00 |
| smooth_pixel, 2 | 0.02 / 0.44 / 0.54 | 0.99 / 0.00 / 0.01 | 0.00 / 0.96 / 0.04 | 1.00 / 0.00 / 0.00 |
| smooth_pixel, 3 | 0.40 / 0.56 / 0.04 | 1.00 / 0.00 / 0.00 | 0.02 / 0.98 / 0.00 | 1.00 / 0.00 / 0.00 |
| smooth_pixel, 4 | 0.34 / 0.56 / 0.10 | 1.00 / 0.00 / 0.00 | 0.01 / 0.97 / 0.02 | 1.00 / 0.00 / 0.00 |
| only_original, 0 | 1.00 / 0.02 / 0.00 | 0.05 / 0.92 / 0.00 | 1.00 / 0.07 / 0.00 | 0.06 / 0.91 / 0.00 |
| only_original, 1 | 0.96 / 0.02 / 0.00 | 0.06 / 0.92 / 0.00 | 0.99 / 0.05 / 0.00 | 0.07 / 0.92 / 0.00 |
| only_original, 2 | 0.99 / 0.02 / 0.00 | 0.04 / 0.94 / 0.00 | 0.98 / 0.05 / 0.00 | 0.05 / 0.93 / 0.00 |
| only_original, 3 | 1.00 / 0.02 / 0.00 | 0.03 / 0.93 / 0.00 | 1.00 / 0.06 / 0.00 | 0.04 / 0.93 / 0.00 |
| only_original, 4 | 1.00 / 0.03 / 0.00 | 0.08 / 0.88 / 0.00 | 1.00 / 0.06 / 0.00 | 0.08 / 0.87 / 0.00 |
| only_softmax, 0 | 1.00 / 0.00 / 0.00 | 0.11 / 0.89 / 0.00 | 0.88 / 0.12 / 0.00 | 0.03 / 0.97 / 0.00 |
| only_softmax, 1 | 1.00 / 0.00 / 0.00 | 0.09 / 0.91 / 0.00 | 0.92 / 0.08 / 0.00 | 0.02 / 0.98 / 0.00 |
| only_softmax, 2 | 1.00 / 0.00 / 0.00 | 0.07 / 0.93 / 0.00 | 0.88 / 0.12 / 0.00 | 0.02 / 0.98 / 0.00 |
| only_softmax, 3 | 1.00 / 0.00 / 0.00 | 0.07 / 0.93 / 0.00 | 0.85 / 0.15 / 0.00 | 0.02 / 0.98 / 0.00 |
| only_softmax, 4 | 1.00 / 0.00 / 0.00 | 0.09 / 0.91 / 0.00 | 0.89 / 0.11 / 0.00 | 0.02 / 0.98 / 0.00 |
| only_statistics, 0 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 | 0.00 / 1.00 / 0.00 | 0.97 / 0.03 / 0.00 |
| only_statistics, 1 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 | 0.00 / 1.00 / 0.00 | 0.99 / 0.01 / 0.00 |
| only_statistics, 2 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 | 0.00 / 1.00 / 0.00 | 0.99 / 0.01 / 0.00 |
| only_statistics, 3 | 1.00 / 0.00 / 0.00 | 0.01 / 0.99 / 0.00 | 0.00 / 1.00 / 0.00 | 0.99 / 0.01 / 0.00 |
| only_statistics, 4 | 1.00 / 0.00 / 0.00 | 0.08 / 0.92 / 0.00 | 0.69 / 0.31 / 0.00 | 0.00 / 1.00 / 0.00 |
| only_smooth_statistics, 0 | 1.00 / 0.00 / 0.00 | 0.05 / 0.95 / 0.00 | 0.00 / 1.00 / 0.00 | 0.96 / 0.04 / 0.00 |
| only_smooth_statistics, 1 | 1.00 / 0.00 / 0.00 | 0.01 / 0.99 / 0.00 | 0.00 / 1.00 / 0.00 | 0.97 / 0.03 / 0.00 |
| only_smooth_statistics, 2 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 | 0.00 / 1.00 / 0.00 | 1.00 / 0.00 / 0.00 |
| only_smooth_statistics, 3 | 1.00 / 0.00 / 0.00 | 0.02 / 0.98 / 0.00 | 0.00 / 1.00 / 0.00 | 0.99 / 0.01 / 0.00 |
| only_smooth_statistics, 4 | 1.00 / 0.00 / 0.00 | 0.00 / 1.00 / 0.00 | 0.00 / 1.00 / 0.00 | 0.98 / 0.02 / 0.00 |
| gated_conv, 0 | 0.72 / 0.20 / 0.08 | 0.01 / 0.01 / 0.98 | 0.78 / 0.17 / 0.05 | 0.01 / 0.01 / 0.98 |
| gated_conv, 1 | 0.00 / 0.92 / 0.08 | 0.48 / 0.00 / 0.52 | 0.00 / 0.98 / 0.02 | 0.47 / 0.00 / 0.52 |
| gated_conv, 2 | 0.11 / 0.88 / 0.01 | 0.28 / 0.34 / 0.38 | 0.08 / 0.91 / 0.01 | 0.28 / 0.34 / 0.37 |
| gated_conv, 3 | 0.38 / 0.28 / 0.34 | 0.02 / 0.02 / 0.96 | 0.31 / 0.38 / 0.30 | 0.01 / 0.02 / 0.97 |
| gated_conv, 4 | 0.10 / 0.11 / 0.78 | 0.43 / 0.24 / 0.33 | 0.09 / 0.08 / 0.83 | 0.43 / 0.25 / 0.32 |

## both: white and black noise in the same picture

| variant | parameters | error | seeds 0 to 4 | white | black | constant | clean |
|---|---|---|---|---|---|---|---|
| plain | 256 | 0.051 | 0.038, 0.037, 0.075, 0.065, 0.040 | 0.056 | 0.046 | - | 0 of 5 |
| plain_wide | 1378 | 0.035 | 0.032, 0.035, 0.030, 0.033, 0.045 | 0.037 | 0.033 | - | 0 of 5 |
| plain_large | 11425 | 0.065 | 0.064, 0.065, 0.065, 0.061, 0.068 | 0.072 | 0.056 | - | 0 of 5 |
| softmax | 270 | 0.054 | 0.064, 0.042, 0.070, 0.045, 0.047 | 0.050 | 0.056 | 0.054 | 0 of 5 |
| statistics | 414 | 0.051 | 0.044, 0.046, 0.068, 0.051, 0.045 | 0.048 | 0.053 | 0.051 | 0 of 5 |
| smooth_statistics | 414 | 0.054 | 0.043, 0.068, 0.066, 0.046, 0.046 | 0.049 | 0.057 | 0.055 | 0 of 5 |
| local | 270 | 0.037 | 0.037, 0.037, 0.039, 0.037, 0.037 | 0.037 | 0.036 | 0.064 | 0 of 5 |
| pixel | 1366 | 0.022 | 0.020, 0.024, 0.022, 0.022, 0.022 | 0.024 | 0.019 | 0.109 | 0 of 5 |
| smooth_statistics_local | 414 | 0.032 | 0.033, 0.032, 0.030, 0.031, 0.031 | 0.033 | 0.026 | 0.097 | 0 of 5 |
| smooth_pixel | 1366 | 0.019 | 0.020, 0.018, 0.017, 0.019, 0.018 | 0.018 | 0.016 | 0.115 | 0 of 5 |
| gated_conv | 1470 | 0.051 | 0.144, 0.029, 0.027, 0.029, 0.027 | 0.053 | 0.050 | 0.095 | 0 of 5 |

Picture without a change: 0.146.

| variant, seed | white: layer 1 | layer 2 | black: layer 1 | layer 2 |
|---|---|---|---|---|
| softmax, 0 | 0.20 / 0.56 / 0.25 | 0.86 / 0.01 / 0.13 | 0.20 / 0.56 / 0.25 | 0.86 / 0.01 / 0.13 |
| softmax, 1 | 0.98 / 0.00 / 0.02 | 0.02 / 0.95 / 0.03 | 0.98 / 0.00 / 0.02 | 0.02 / 0.95 / 0.03 |
| softmax, 2 | 0.20 / 0.16 / 0.63 | 0.50 / 0.16 / 0.33 | 0.21 / 0.16 / 0.63 | 0.50 / 0.17 / 0.33 |
| softmax, 3 | 0.93 / 0.01 / 0.05 | 0.01 / 0.95 / 0.04 | 0.93 / 0.02 / 0.06 | 0.01 / 0.95 / 0.04 |
| softmax, 4 | 0.01 / 0.95 / 0.04 | 0.95 / 0.01 / 0.04 | 0.01 / 0.95 / 0.04 | 0.95 / 0.01 / 0.04 |
| statistics, 0 | 0.98 / 0.00 / 0.02 | 0.01 / 0.96 / 0.04 | 0.98 / 0.00 / 0.02 | 0.01 / 0.96 / 0.04 |
| statistics, 1 | 0.98 / 0.00 / 0.02 | 0.02 / 0.88 / 0.10 | 0.97 / 0.00 / 0.03 | 0.02 / 0.89 / 0.10 |
| statistics, 2 | 0.39 / 0.05 / 0.56 | 0.51 / 0.15 / 0.34 | 0.39 / 0.05 / 0.55 | 0.51 / 0.15 / 0.34 |
| statistics, 3 | 0.07 / 0.86 / 0.07 | 0.96 / 0.01 / 0.03 | 0.06 / 0.86 / 0.07 | 0.96 / 0.01 / 0.03 |
| statistics, 4 | 0.02 / 0.92 / 0.07 | 0.96 / 0.01 / 0.03 | 0.02 / 0.92 / 0.06 | 0.96 / 0.01 / 0.03 |
| smooth_statistics, 0 | 0.97 / 0.00 / 0.03 | 0.00 / 0.98 / 0.02 | 0.97 / 0.00 / 0.03 | 0.00 / 0.98 / 0.02 |
| smooth_statistics, 1 | 0.02 / 0.00 / 0.98 | 0.47 / 0.20 / 0.32 | 0.02 / 0.00 / 0.98 | 0.47 / 0.20 / 0.33 |
| smooth_statistics, 2 | 0.45 / 0.00 / 0.55 | 0.50 / 0.16 / 0.33 | 0.45 / 0.00 / 0.55 | 0.50 / 0.16 / 0.34 |
| smooth_statistics, 3 | 0.95 / 0.00 / 0.05 | 0.00 / 0.96 / 0.04 | 0.95 / 0.00 / 0.05 | 0.00 / 0.96 / 0.04 |
| smooth_statistics, 4 | 0.09 / 0.82 / 0.09 | 0.98 / 0.01 / 0.02 | 0.09 / 0.82 / 0.09 | 0.98 / 0.01 / 0.02 |
| local, 0 | 0.02 / 0.46 / 0.52 | 0.93 / 0.01 / 0.06 | 0.00 / 0.97 / 0.02 | 0.95 / 0.01 / 0.04 |
| local, 1 | 0.99 / 0.00 / 0.01 | 0.07 / 0.76 / 0.17 | 0.64 / 0.02 / 0.34 | 0.01 / 0.96 / 0.03 |
| local, 2 | 0.95 / 0.00 / 0.05 | 0.02 / 0.88 / 0.10 | 0.26 / 0.05 / 0.69 | 0.02 / 0.86 / 0.12 |
| local, 3 | 0.97 / 0.00 / 0.02 | 0.01 / 0.80 / 0.19 | 0.54 / 0.00 / 0.46 | 0.00 / 0.98 / 0.02 |
| local, 4 | 0.05 / 0.43 / 0.52 | 0.97 / 0.00 / 0.02 | 0.00 / 0.97 / 0.03 | 0.98 / 0.01 / 0.02 |
| pixel, 0 | 0.30 / 0.58 / 0.12 | 1.00 / 0.00 / 0.00 | 0.01 / 0.98 / 0.01 | 1.00 / 0.00 / 0.00 |
| pixel, 1 | 0.96 / 0.00 / 0.03 | 0.22 / 0.60 / 0.18 | 0.56 / 0.02 / 0.42 | 0.04 / 0.93 / 0.04 |
| pixel, 2 | 0.28 / 0.68 / 0.04 | 1.00 / 0.00 / 0.00 | 0.00 / 0.99 / 0.01 | 1.00 / 0.00 / 0.00 |
| pixel, 3 | 0.26 / 0.68 / 0.06 | 1.00 / 0.00 / 0.00 | 0.00 / 0.99 / 0.00 | 1.00 / 0.00 / 0.00 |
| pixel, 4 | 0.31 / 0.68 / 0.02 | 1.00 / 0.00 / 0.00 | 0.00 / 0.99 / 0.00 | 1.00 / 0.00 / 0.00 |
| smooth_statistics_local, 0 | 0.98 / 0.01 / 0.01 | 0.02 / 0.92 / 0.06 | 0.27 / 0.37 / 0.36 | 0.01 / 0.97 / 0.02 |
| smooth_statistics_local, 1 | 0.98 / 0.01 / 0.01 | 0.00 / 0.99 / 0.01 | 0.31 / 0.37 / 0.32 | 0.00 / 0.98 / 0.02 |
| smooth_statistics_local, 2 | 0.46 / 0.18 / 0.36 | 0.98 / 0.01 / 0.01 | 0.01 / 0.98 / 0.02 | 0.98 / 0.01 / 0.01 |
| smooth_statistics_local, 3 | 0.45 / 0.20 / 0.34 | 0.97 / 0.01 / 0.02 | 0.01 / 0.98 / 0.02 | 0.97 / 0.01 / 0.02 |
| smooth_statistics_local, 4 | 0.41 / 0.23 / 0.35 | 0.99 / 0.00 / 0.01 | 0.00 / 0.98 / 0.02 | 0.99 / 0.00 / 0.00 |
| smooth_pixel, 0 | 0.94 / 0.05 / 0.00 | 0.04 / 0.95 / 0.01 | 0.51 / 0.43 / 0.06 | 0.03 / 0.96 / 0.01 |
| smooth_pixel, 1 | 0.91 / 0.08 / 0.01 | 0.03 / 0.97 / 0.00 | 0.53 / 0.45 / 0.03 | 0.03 / 0.97 / 0.00 |
| smooth_pixel, 2 | 0.33 / 0.57 / 0.10 | 0.99 / 0.00 / 0.00 | 0.02 / 0.97 / 0.02 | 1.00 / 0.00 / 0.00 |
| smooth_pixel, 3 | 0.31 / 0.56 / 0.12 | 1.00 / 0.00 / 0.00 | 0.01 / 0.98 / 0.02 | 1.00 / 0.00 / 0.00 |
| smooth_pixel, 4 | 0.32 / 0.55 / 0.13 | 1.00 / 0.00 / 0.00 | 0.00 / 0.98 / 0.01 | 1.00 / 0.00 / 0.00 |
| gated_conv, 0 | 0.00 / 0.00 / 1.00 | 0.01 / 0.03 / 0.96 | 0.00 / 0.00 / 1.00 | 0.01 / 0.03 / 0.96 |
| gated_conv, 1 | 0.00 / 0.91 / 0.09 | 0.58 / 0.00 / 0.42 | 0.00 / 0.94 / 0.06 | 0.61 / 0.00 / 0.39 |
| gated_conv, 2 | 0.22 / 0.39 / 0.39 | 0.14 / 0.48 / 0.37 | 0.28 / 0.38 / 0.35 | 0.13 / 0.49 / 0.39 |
| gated_conv, 3 | 0.60 / 0.22 / 0.19 | 0.19 / 0.10 / 0.71 | 0.60 / 0.18 / 0.22 | 0.19 / 0.10 / 0.70 |
| gated_conv, 4 | 0.03 / 0.09 / 0.88 | 0.43 / 0.27 / 0.30 | 0.04 / 0.06 / 0.90 | 0.43 / 0.27 / 0.30 |
