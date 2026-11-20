% Regenerate the 1010 plotted points of Figure 2a and 2b of "Variability Regularized Feature
% Selection (VaRFS) ..." (npj Imaging 2026, doi 10.1038/s44303-025-00136-5) from MATLAB's default
% random stream (Mersenne Twister, seed 5489). Runs in MATLAB and in GNU Octave.
%
%   octave --no-gui --quiet replay.m
%
% The published values are read from the CSV written by extract_figure_points.py (positions of the dots
% in the article PDF, converted to axis units). Rows are ordered panel a (F1..F5), then panel b (F1..F5),
% each family by increasing x. Column 8 = Variability, column 9 = Discriminability (AUC).
% Tolerance: dot positions in a PDF are stored to 0.001 pt: tolY = 2e-5 AUC (0.0033 pt), tolX = 5e-5.

if exist('OCTAVE_VERSION', 'builtin')
  rand('state', load('mt19937_seed5489_state.txt'));
else
  rng('default');
end
r = rand(14000, 1);

% x_lo, x_hi, auc_lo, auc_hi, first draw (0-based), n   (panel a: F1..F5, then panel b: F1..F5)
recipe = [ ...
  0.20 0.40 0.45 0.95  7575  20;
  0.30 1.00 0.50 0.80  7595 152;
  0.60 0.90 0.45 0.60  7747  13;
  0.05 1.00 0.48 0.92  7760 160;
  0.01 0.60 0.70 0.94  7920 160;
  0.00 0.50 0.55 0.65 12120  20;
  0.20 1.00 0.50 0.87 13655 152;
  0.60 0.95 0.45 0.60 13807  13;
  0.00 0.40 0.70 0.93 12305 160;
  0.10 0.80 0.50 0.88 12465 160];

M = dlmread('npj-Imaging-2026-PMC12852897-10.1038--s44303-025-00136-5-plotted-feature-scatter.csv', ',', 1, 0);
tolY = 2e-5; tolX = 5e-5;
row = 0; okY = 0; okX = 0; worstY = 0;
for f = 1:size(recipe, 1)
  n = recipe(f, 6);
  x = linspace(recipe(f, 1), recipe(f, 2), n)';
  y = recipe(f, 3) + (recipe(f, 4) - recipe(f, 3)) * r(recipe(f, 5) + (1:n));
  pub = M(row + (1:n), :);
  okY = okY + sum(abs(pub(:, 9) - y) <= tolY);
  okX = okX + sum(abs(pub(:, 8) - x) <= tolX);
  worstY = max(worstY, max(abs(pub(:, 9) - y)));
  row = row + n;
end
fprintf('x axis (linspace): %d of %d within %g; largest |published - generated| AUC = %.6f\n', okX, row, tolX, worstY);
fprintf('%d of %d AUC values (Figure 2a and 2b) within %g of the MATLAB default-stream rand draws\n', okY, row, tolY);
