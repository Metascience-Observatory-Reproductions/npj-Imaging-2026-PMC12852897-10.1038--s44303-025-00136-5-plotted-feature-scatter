# Reproducing data in "Variability Regularized Feature Selection (VaRFS) for optimal identification of robust and discriminable features from medical imaging" with a random number generator

**Summary**

- All 1,010 points plotted in Figure 2a and 2b (505 per panel, five coloured feature families) have a y value (Discriminability, AUC) equal to `lo + (hi - lo) * u`, where `u` are consecutive draws of the Mersenne Twister with seed 5489 (MATLAB's default `rand` stream, NumPy `RandomState(5489).random_sample`). The largest difference to the plotted position is 0.001 pt.
- The x values (Variability) of every family are equally spaced (`linspace`), so they are not random draws either way. The constants (`lo`, `hi`) are round numbers such as 0.45 and 0.95.
- The paper introduces Figure 2 with "To illustrate this relationship..." and says "each point corresponds to a computerized image feature". It does not say that the points were simulated, generated or drawn at random.
- The five families have the same size in both panels (20, 152, 13, 160, 160), yet their AUC values differ between the panels (check 8).

## Paper

Amir Reza Sadri, Sepideh Azarianpour, Prathyush Chirra, Sneha Singh, Thomas DeSilvio, Anant Madabhushi, Satish E. Viswanath. "Variability Regularized Feature Selection (VaRFS) for optimal identification of robust and discriminable features from medical imaging". *npj Imaging* 4, article 5 (2026). DOI: [10.1038/s44303-025-00136-5](https://doi.org/10.1038/s44303-025-00136-5). Europe PMC: [PMC12852897](https://europepmc.org/article/PMC/PMC12852897).

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## Dataset

The values are the positions of the 1,010 markers of Figure 2 (page 3 of the open-access PDF, vector graphics): circles in panel (a), Variability (IS) on the x axis, and triangles in panel (b), Variability (CV). The y axis of both is Discriminability (AUC). The paper's Introduction says:

> "To illustrate this relationship between discriminability and variability, Fig. 2 presents 2D scatter plots of feature discriminability (Y-axis) vs two different measures of feature variability (X-axes), where each point corresponds to a computerized image feature."

The caption: "2D scatterplots illustrating the relationship between variability (in terms of instability score (IS) and coefficient of variation (CV)) and discriminability (via Area Under the ROC Curve (AUC))." and "Each point represents a computerized image feature and colors represent different feature families." The Data availability statement reads "The imaging datasets analyzed during the current study are available from the corresponding author upon reasonable request." and the Code availability statement "The source code for VaRFS, along with documentation and sample data, is openly available at: https://github.com/viswanath-lab/VaRFS". In the article text (Europe PMC XML) the words simulated, synthetic, seed and hypothetical do not occur, and "random" occurs only in reference titles. Figure 2 is not tied to the cohorts C1-C5 of Table 1.

## Finding

The program below generates every plotted point (it is `replay.m` without the comparison, and runs in MATLAB and in GNU Octave).

```matlab
if exist('OCTAVE_VERSION', 'builtin')       % GNU Octave: build MATLAB's default state, init_genrand(5489)
  s = zeros(1, 624, 'uint64'); s(1) = 5489;
  for i = 2:624
    p = s(i-1);
    s(i) = mod(1812433253 * bitxor(p, bitshift(p, -30)) + (i - 1), 4294967296);
  end
  rand('state', [double(s) 1]);
else
  rng('default');                           % MATLAB: Mersenne Twister, seed 5489
end
r = rand(14000, 1);                         % the stream; the figure uses 10 runs of it

% x_lo x_hi auc_lo auc_hi  draws skipped  n      panel / feature family
spec = [ ...
  0.20 0.40 0.45 0.95   7575  20;   % a, F1
  0.30 1.00 0.50 0.80   7595 152;   % a, F2
  0.60 0.90 0.45 0.60   7747  13;   % a, F3
  0.05 1.00 0.48 0.92   7760 160;   % a, F4
  0.01 0.60 0.70 0.94   7920 160;   % a, F5
  0.00 0.50 0.55 0.65  12120  20;   % b, F1
  0.20 1.00 0.50 0.87  13655 152;   % b, F2
  0.60 0.95 0.45 0.60  13807  13;   % b, F3
  0.00 0.40 0.70 0.93  12305 160;   % b, F4
  0.10 0.80 0.50 0.88  12465 160];  % b, F5

for f = 1:10
  n = spec(f, 6);
  variability{f}     = linspace(spec(f, 1), spec(f, 2), n)';
  discriminability{f} = spec(f, 3) + (spec(f, 4) - spec(f, 3)) * r(spec(f, 5) + (1:n));
end
fprintf('%d points generated\n', sum(cellfun(@numel, discriminability)));
```

- **Distribution.** Uniform draws `u` in (0, 1): `AUC = auc_lo + (auc_hi - auc_lo) * u`. A least-squares fit without assumed constants returns these `auc_lo`, `auc_hi` (two decimals) with residuals under 7e-6 AUC (check 5).
- **x axis.** `linspace(x_lo, x_hi, n)` per family, for example F1 of panel a: 20 points from 0.20 to 0.40. All 1,010 x values equal this grid within 5e-5 (`replay.py`).
- **Stream positions** (0-based draw numbers). Panel (a) is one run of 505 consecutive draws, 7575-8079, in the order F1, F2, F3, F4, F5. Panel (b) uses 12120-12139 (F1), 12305-12464 (F4), 12465-12624 (F5), 13655-13806 (F2), 13807-13819 (F3). Draws 0-7574, 8080-12119, 12140-12304 and 12625-13654 are not used by any plotted point (see "Not explained").
- **Uniqueness.** For every family the correlation between the published AUC values and the stream is +1.000000 at exactly one offset; the best alternative offset of the first 30,000 draws has |r| of 0.93 or less (check 4).
- **Triangles.** A triangle is placed at its centroid (bounding-box centre + height/6). With this rule the panel (b) constants are as round as those of panel (a); a bounding-box centre would be about 0.6 pt (0.0036 AUC) off (check 6).
- **No derived columns.** AUC and Variability are the two plotted values. The paper does not say the points were simulated.

Run `python replay.py`; the last line is

`1010 of 1010 AUC values (Figure 2a and 2b) within 2e-05 of seed-5489 uniform draws`

and `octave --no-gui --quiet replay.m` prints `1010 of 1010 AUC values (Figure 2a and 2b) within 2e-05 of the MATLAB default-stream rand draws`. A position in a PDF has no printed digits (coordinates are stored to 0.001 pt), so the tolerance is 2e-5 AUC = 0.0033 pt; the markers are 2.8-4.2 pt wide.

**Note on "Generator details" below.** The automatic kit lists 18 blocks (301 values, the screen's subset of these points in PDF page coordinates) and counts "0 of N reproduced" for most. It tests page coordinates at 1e-8 pt, finer than the 0.001 pt at which a PDF stores a position, so that count says nothing about the match; the kit's blocks lie inside the 10 runs above.

## Published vs generated values

First and last point of each family, built from `compare.csv` (1,010 rows). "Published" is the plotted position converted to axis units by `extract_figure_points.py`.

<table>
<tr><th rowspan="2">Panel</th><th rowspan="2">Family</th><th rowspan="2">Point</th><th rowspan="2">Stream position</th><th colspan="2">Variability (x)</th><th colspan="2">Discriminability (AUC)</th></tr>
<tr><th>published</th><th>generated</th><th>published</th><th>generated</th></tr>
<tr><td>a</td><td>F1</td><td>1</td><td>7575</td><td>0.2000</td><td>0.2000</td><td>0.5653</td><td>0.5653</td></tr>
<tr><td>a</td><td>F1</td><td>20</td><td>7594</td><td>0.4000</td><td>0.4000</td><td>0.8554</td><td>0.8554</td></tr>
<tr><td>a</td><td>F2</td><td>1</td><td>7595</td><td>0.3000</td><td>0.3000</td><td>0.6494</td><td>0.6494</td></tr>
<tr><td>a</td><td>F2</td><td>152</td><td>7746</td><td>1.0000</td><td>1.0000</td><td>0.7082</td><td>0.7082</td></tr>
<tr><td>a</td><td>F3</td><td>1</td><td>7747</td><td>0.6000</td><td>0.6000</td><td>0.4898</td><td>0.4898</td></tr>
<tr><td>a</td><td>F3</td><td>13</td><td>7759</td><td>0.9000</td><td>0.9000</td><td>0.4845</td><td>0.4845</td></tr>
<tr><td>a</td><td>F4</td><td>1</td><td>7760</td><td>0.0500</td><td>0.0500</td><td>0.8342</td><td>0.8342</td></tr>
<tr><td>a</td><td>F4</td><td>160</td><td>7919</td><td>1.0000</td><td>1.0000</td><td>0.6184</td><td>0.6184</td></tr>
<tr><td>a</td><td>F5</td><td>1</td><td>7920</td><td>0.0100</td><td>0.0100</td><td>0.7542</td><td>0.7542</td></tr>
<tr><td>a</td><td>F5</td><td>160</td><td>8079</td><td>0.6000</td><td>0.6000</td><td>0.8762</td><td>0.8762</td></tr>
<tr><td>b</td><td>F1</td><td>1</td><td>12120</td><td>-0.0000</td><td>0.0000</td><td>0.5975</td><td>0.5975</td></tr>
<tr><td>b</td><td>F1</td><td>20</td><td>12139</td><td>0.5000</td><td>0.5000</td><td>0.5669</td><td>0.5669</td></tr>
<tr><td>b</td><td>F2</td><td>1</td><td>13655</td><td>0.2000</td><td>0.2000</td><td>0.7471</td><td>0.7471</td></tr>
<tr><td>b</td><td>F2</td><td>152</td><td>13806</td><td>1.0000</td><td>1.0000</td><td>0.7397</td><td>0.7397</td></tr>
<tr><td>b</td><td>F3</td><td>1</td><td>13807</td><td>0.6000</td><td>0.6000</td><td>0.5824</td><td>0.5824</td></tr>
<tr><td>b</td><td>F3</td><td>13</td><td>13819</td><td>0.9500</td><td>0.9500</td><td>0.4799</td><td>0.4799</td></tr>
<tr><td>b</td><td>F4</td><td>1</td><td>12305</td><td>-0.0000</td><td>0.0000</td><td>0.8706</td><td>0.8706</td></tr>
<tr><td>b</td><td>F4</td><td>160</td><td>12464</td><td>0.4000</td><td>0.4000</td><td>0.9274</td><td>0.9274</td></tr>
<tr><td>b</td><td>F5</td><td>1</td><td>12465</td><td>0.1000</td><td>0.1000</td><td>0.6844</td><td>0.6844</td></tr>
<tr><td>b</td><td>F5</td><td>160</td><td>12624</td><td>0.8000</td><td>0.8000</td><td>0.6163</td><td>0.6163</td></tr>
</table>

## Figure overlays

Red ring: published point the generator reproduces; black `+`: the generated value; grey ring: a published point that is not reproduced (none).

![Figure 2: 1010 of 1010 points reproduced](overlays/figure_2_overlay.png)

Figure 2 of Sadri et al. 2026 (CC BY-NC-ND 4.0), with markers added.

![Figure 2b, family F1: 20 of 20 points reproduced](overlays/figure_2_zoom_panel_b_F1.png)

Figure 2 of Sadri et al. 2026 (CC BY-NC-ND 4.0), with markers added.

## Supporting observations

`python checks.py` prints these with their numbers.

1. 1,010 points; both panels have the families 20, 152, 13, 160, 160 (505 points per panel).
2. In each of the 10 families the x values are equally spaced (for example 20 points from 0.2000 to 0.4000, step 0.01052-0.01053).
3. Stream layout: panel (a) is one contiguous run; panel (b) is five runs with gaps of 4,040, 165 and 1,030 unused draws.
4. At the best offset every family correlates +1.000000 with the stream; the next best |r| is 0.31-0.92 (the largest for the small families of 13 and 20 points).
5. Round constants: all ten (`lo`, `hi`) pairs are two-decimal numbers, residual at most 0.0011 pt.
6. Triangle centroid rule: mean (published - generated) is below 2e-6 AUC in every family of panel (b).
7. The paper's boxes. Introduction: the blue boxes (optimal features) are "primarily F5 in Fig. 2(a) but primarily F4 in Fig. 2(b)". Counting the plotted points inside the boxes of the figure: blue box (a) 56 points, 43 of them F5; blue box (b) 30 points, 29 of them F4. The red boxes hold F2, F3 and F4 in (a) (20, 9, 15) and F2, F3 in (b) (8, 6).
8. The same five families appear in both panels, with the same sizes, and the text plots one discriminability against two variability measures. The AUC ranges per family differ between the panels (for example F1: 0.475-0.947 in (a), 0.550-0.644 in (b)), and the sorted AUC lists differ by up to 0.302.

## Not explained

- Why the first 7,575 draws, the 4,040 draws between the panels and the gaps of 165 and 1,030 draws within panel (b) are not plotted. They could be earlier runs of the same session, other families that are not drawn, or other uses of the stream; none was tested.
- Where the x grids come from (for example 0.05 to 1.00 for F4 in panel a) and what the equal spacing represents; the paper states no x values.
- The panel (b) order of the runs (F1, F4, F5, F2, F3) differs from that of panel (a).
- Whether the plot shows values drawn on purpose for illustration: the text neither says so nor names the features or cohort.
- Other figures and tables of the paper were not examined here.

## Open checks

- Compare with the code and sample data of https://github.com/viswanath-lab/VaRFS (not downloaded), and with any preprint or thesis version of the work.
- Check Supplementary Information and Supplementary Data 1, which were not available here, for the Figure 2 values.

## Status

- Found with `rngdetect` version 0.1.0 (PMC Open Access PDF screen of plotted figure points, 2026-11-20).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.
- The repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## About this reproduction

This repository documents one paper. A short script reproduces values that the paper presents as data or results exactly from a standard random-number generator with a well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the authors probably used that language), so you do not need to trust any detection tool: run them and compare the output with the published values.

The match was replayed independently and reviewed against the paper's text. The scripts and this write-up were prepared with AI assistance (Claude Sonnet 5.5); `replay.py` fails unless every cell it reports as reproduced equals the published value, and any published cell that does not reproduce is listed under "Not explained".

**Reading it.** A reproduced column shows that the published numbers equal a generator's output. It does not show how they got there. There can be innocent explanations, such as a placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed anonymisation. The sections above state what the paper says about the values and what is still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12852897.1/PMC12852897.1.pdf [page 3], y 'p3-fam14' | `np.random.seed(5489)`, then `137.63877555210067 + -37.83768723689001 * np.random.random_sample(12421)` | `rng('default')`, then `137.63877555210067 + -37.83768723689001 * rand(12421, 1)` | 12365–12420 | 0 of 55 |
| F1B2 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12852897.1/PMC12852897.1.pdf [page 3], y 'p3-fam14' | `np.random.seed(5489)`, then `170.54073831051159 + -60.86916067181645 * np.random.random_sample(13709)` | `rng('default')`, then `170.54073831051159 + -60.86916067181645 * rand(13709, 1)` | 13659–13708 | 0 of 50 |
| F1B3 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12852897.1/PMC12852897.1.pdf [page 3], y 'p3-fam14' | `np.random.seed(5489)`, then `137.63921355317035 + -37.83841978380614 * np.random.random_sample(12364)` | `rng('default')`, then `137.63921355317035 + -37.83841978380614 * rand(12364, 1)` | 12339–12363 | 0 of 23 |
| F1B4 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12852897.1/PMC12852897.1.pdf [page 3], y 'p3-fam14' | `np.random.seed(5489)`, then `137.63868966345947 + -37.8374690099433 * np.random.random_sample(12452)` | `rng('default')`, then `137.63868966345947 + -37.8374690099433 * rand(12452, 1)` | 12427–12451 | 0 of 23 |
| F1B5 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12852897.1/PMC12852897.1.pdf [page 3], y 'p3-fam3' | `np.random.seed(5489)`, then `171.14484182933276 + -49.35299576318222 * np.random.random_sample(7658)` | `rng('default')`, then `171.14484182933276 + -49.35299576318222 * rand(7658, 1)` | 7641–7657 | 0 of 16 |
| F1B6 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12852897.1/PMC12852897.1.pdf [page 3], y 'p3-fam14' | `np.random.seed(5489)`, then `162.31521220723144 + -16.450835151643368 * np.random.random_sample(12140)` | `rng('default')`, then `162.31521220723144 + -16.450835151643368 * rand(12140, 1)` | 12123–12139 | 0 of 16 |
| F1B7 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12852897.1/PMC12852897.1.pdf [page 3], y 'p3-fam14' | `np.random.seed(5489)`, then `170.54157340251146 + -60.87013132771756 * np.random.random_sample(13756)` | `rng('default')`, then `170.54157340251146 + -60.87013132771756 * rand(13756, 1)` | 13741–13755 | 0 of 13 |
| F1B8 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12852897.1/PMC12852897.1.pdf [page 3], y 'p3-fam3' | `np.random.seed(5489)`, then `171.14514911146318 + -49.353327881467486 * np.random.random_sample(7724)` | `rng('default')`, then `171.14514911146318 + -49.353327881467486 * rand(7724, 1)` | 7710–7723 | 0 of 13 |
| F1B9 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12852897.1/PMC12852897.1.pdf [page 3], y 'p3-fam14' | `np.random.seed(5489)`, then `137.63861489769187 + -37.8372061446067 * np.random.random_sample(12323)` | `rng('default')`, then `137.63861489769187 + -37.8372061446067 * rand(12323, 1)` | 12310–12322 | 0 of 11 |
| F1B10 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12852897.1/PMC12852897.1.pdf [page 3], y 'p3-fam3' | `np.random.seed(5489)`, then `171.14513398366782 + -49.35322864549063 * np.random.random_sample(7689)` | `rng('default')`, then `171.14513398366782 + -49.35322864549063 * rand(7689, 1)` | 7677–7688 | 0 of 11 |
| F1B11 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12852897.1/PMC12852897.1.pdf [page 3], y 'p3-fam3' | `np.random.seed(5489)`, then `179.37003601419968 + -82.25458316223562 * np.random.random_sample(7595)` | `rng('default')`, then `179.37003601419968 + -82.25458316223562 * rand(7595, 1)` | 7584–7594 | 1 of 10 |
| F1B12 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12852897.1/PMC12852897.1.pdf [page 3], y 'p3-fam3' | `np.random.seed(5489)`, then `138.24314066969063 + -39.48315704872572 * np.random.random_sample(8009)` | `rng('default')`, then `138.24314066969063 + -39.48315704872572 * rand(8009, 1)` | 7998–8008 | 0 of 10 |
| F1B13 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12852897.1/PMC12852897.1.pdf [page 3], y 'p3-fam3' | `np.random.seed(5489)`, then `138.24294943252568 + -39.482851763408966 * np.random.random_sample(8048)` | `rng('default')`, then `138.24294943252568 + -39.482851763408966 * rand(8048, 1)` | 8037–8047 | 0 of 11 |
| F1B14 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12852897.1/PMC12852897.1.pdf [page 3], y 'p3-fam14' | `np.random.seed(5489)`, then `137.63878715868748 + -37.83836596158221 * np.random.random_sample(12464)` | `rng('default')`, then `137.63878715868748 + -37.83836596158221 * rand(12464, 1)` | 12453–12463 | 0 of 9 |
| F1B15 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12852897.1/PMC12852897.1.pdf [page 3], y 'p3-fam14' | `np.random.seed(5489)`, then `170.5411230286001 + -60.86944077699691 * np.random.random_sample(13719)` | `rng('default')`, then `170.5411230286001 + -60.86944077699691 * rand(13719, 1)` | 13710–13718 | 0 of 8 |
| F1B16 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12852897.1/PMC12852897.1.pdf [page 3], y 'p3-fam14' | `np.random.seed(5489)`, then `170.54053304993548 + -60.86805382107038 * np.random.random_sample(13740)` | `rng('default')`, then `170.54053304993548 + -60.86805382107038 * rand(13740, 1)` | 13731–13739 | 0 of 9 |
| F1B17 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12852897.1/PMC12852897.1.pdf [page 3], y 'p3-fam3' | `np.random.seed(5489)`, then `171.1449707310222 + -49.35318488551901 * np.random.random_sample(7603)` | `rng('default')`, then `171.1449707310222 + -49.35318488551901 * rand(7603, 1)` | 7595–7602 | 0 of 7 |
| F1B18 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12852897.1/PMC12852897.1.pdf [page 3], y 'p3-fam5' | `np.random.seed(5489)`, then `174.4350726274432 + -72.38475750964415 * np.random.random_sample(7896)` | `rng('default')`, then `174.4350726274432 + -72.38475750964415 * rand(7896, 1)` | 7888–7895 | 0 of 6 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **MATLAB.** `rng(seed); rand` gives the same stream as NumPy's `RandomState(seed).random_sample`;
  `rng('default')` is seed 5489. `replay.m` runs in MATLAB and in GNU Octave (Octave loads the
  MT19937 state file).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `README.md` | this write-up |
| `npj-Imaging-2026-PMC12852897-10.1038--s44303-025-00136-5-plotted-feature-scatter.csv` | the plotted points of Figure 2 (PDF coordinates and axis units) |
| `extract_figure_points.py`, `axes.csv` | reads the points and axis ticks from `sources/` (the article PDF, not committed) |
| `replay.py`, `compare.csv` | NumPy regeneration; published, generated and diff of every point |
| `replay.m`, `mt19937_seed5489_state.txt` | the same in MATLAB / GNU Octave |
| `checks.py` | supporting observations |
| `make_overlays.py`, `overlays/` | overlay figures |
| `requirements.txt` | Python packages |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, `replay.m` (MATLAB/Octave), and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python replay.py
python checks.py
octave --no-gui --quiet replay.m
python extract_figure_points.py   # needs sources/10.1038--s44303-025-00136-5.pdf
python make_overlays.py
cd rngdetect_replay_kit && python replay.py && octave --no-gui --quiet replay.m
```

**Funding stated** (Acknowledgements). "This work was supported in part by the National Cancer Institute (1R01CA280981-01A1, 1U01CA294415-01A1, 1F31CA291057-01A1, 1U01CA248226-01, T32CA094186), the National Heart, Lung and Blood Institute (1R01HL165218-01A1), the National Institute of Nursing Research (1R01NR019585-01A1), the National Institute of Biomedical Imaging and Bioengineering (1R01EB037526-01), National Institute of Diabetes and Digestive and Kidney Diseases (1F31DK130587-01A1), the National Science Foundation (Award # 2320952), the NIH AIM-AHEAD program (1OT2OD032581-01), the VA Merit Review Award from the United States Department of Veterans Affairs Biomedical Laboratory Research and Development Service (1I01BX006439-01), the CWRU Interdisciplinary Biomedical Imaging Training Program Fellowship (2T32EB007509-16), the DOD Peer Reviewed Cancer Research Program (W81XWH-21-1-0725, W81XWH-21-1-0345, W81XWH 19-1-0668), the CWRU Translational Fellows Program, the JobsOhio program, the Ohio Third Frontier Technology Validation Fund, and the Wallace H. Coulter Foundation Program in the Department of Biomedical Engineering at Case Western Reserve University."
