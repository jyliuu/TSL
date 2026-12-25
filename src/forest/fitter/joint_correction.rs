//! Joint correction of the curves of all fitted stages.
//!
//! The scaled branch columns of the stages (`w₊f₊` and `−w₋f₋`, two per stage) sum to the
//! prediction. The correction multiplies every column by one positive step function per
//! feature, constant on the feature's quantile bins. It visits the features in turn. Within
//! bin `b` of a feature with `K` bins, it solves for all columns at once
//!
//! `min_u  Σ_{i∈b} (rᵢ − Σₖ cᵢₖ uₖ)² / n + (λ/K) Σₖ uₖ²`,
//!
//! where `r` is the current residual in units of the target's standard deviation, and
//! multiplies column `k` on that bin by `1 + uₖ`, clamped to `[0.05, 20]`. The penalty `λ`
//! and the number of sweeps over the features come from cross-validation on the training
//! rows, with the uncorrected model as one of the candidates.

use ndarray::{ArrayView1, ArrayView2, ArrayViewMut2, Axis};
use rand::{rngs::StdRng, seq::SliceRandom, SeedableRng};
#[cfg(feature = "use-rayon")]
use rayon::prelude::*;

use crate::{
    forest::params::JointCorrectionParams,
    grid_tensor::{
        histogram_binning::quantile_bin_edge_positions,
        identification::l2_identify,
        prepared_input::{sort_column, PreparedInput},
        GridTensor,
    },
    stage_predictor::StagePredictor,
};

const MULTIPLIER_RANGE: (f64, f64) = (0.05, 20.0);
/// Largest share of the other branch's weight, and largest tilt, of an empty branch.
const EMPTY_BRANCH: f64 = 1e-9;

/// Correct the stages in place. `columns` holds the unscaled `f₊` and `−f₋` of every stage
/// on the training rows and is updated with them; `coefficients` belong to them.
///
/// Returns whether cross-validation chose a correction.
#[allow(clippy::too_many_arguments)]
pub(super) fn apply(
    x: ArrayView2<f64>,
    y: ArrayView1<f64>,
    sample_weight: Option<ArrayView1<f64>>,
    params: &JointCorrectionParams,
    seed: u64,
    prepared: Option<&PreparedInput<'_>>,
    coefficients: ArrayView1<f64>,
    mut columns: ArrayViewMut2<f64>,
    stages: &mut [StagePredictor],
) -> bool {
    let axes = quantile_axes(x, params.bins, prepared);
    let Some(rows) = Rows::new(y, sample_weight, coefficients, columns.view(), &axes) else {
        return false;
    };
    let Some((penalty, sweeps)) = cross_validate(&rows, params, seed) else {
        log::info!("Joint correction: cross-validation keeps the fitted stages");
        return false;
    };
    log::info!("Joint correction: penalty={penalty}, sweeps={sweeps}");
    let mut system = Products::new(&rows);
    let mut cells = rows.cells.clone();
    let mut multipliers = rows.sweep(&mut cells, penalty, &mut system);
    for _ in 1..sweeps {
        for (total, factors) in
            multipliers
                .iter_mut()
                .zip(rows.sweep(&mut cells, penalty, &mut system))
        {
            multiply_row(total, &factors);
        }
    }

    for (i, mut row) in columns.axis_iter_mut(Axis(0)).enumerate() {
        for (axis, factors) in rows.axes.iter().zip(&multipliers) {
            let factors = factors[axis.of_row[i] as usize * rows.stride..].as_flattened();
            for (cell, factor) in row.iter_mut().zip(factors) {
                *cell *= factor;
            }
        }
    }
    let n = x.nrows() as f64;
    for (s, stage) in stages.iter_mut().enumerate() {
        let grid = &mut stage.primary_grid_tensor;
        let positive_only = is_positive_only(grid, coefficients[2 * s], coefficients[2 * s + 1]);
        for (axis, factors) in axes.iter().zip(&multipliers) {
            let branch_factors: Vec<(f64, f64)> = factors
                .chunks_exact(rows.stride)
                .map(<[Lane]>::as_flattened)
                .map(|bin| (bin[2 * s], bin[2 * s + usize::from(!positive_only)]))
                .collect();
            multiply_axis(grid, axis, &branch_factors);
        }
        identify(grid);
        grid.coalesce_equal_bins();
        let energy = |k: usize| columns.column(k).iter().map(|v| v * v).sum::<f64>() / n;
        stage.energy = Some(energy(2 * s) + energy(2 * s + 1));
    }
    true
}

/// Whether the stage is a single positive product: zero tilts and no weight on `f₋`. Its
/// backbone takes the whole correction, so the tilts stay zero.
fn is_positive_only(grid: &GridTensor, scaling_plus: f64, scaling_minus: f64) -> bool {
    let plus = (grid.lambda_plus * scaling_plus).abs();
    let minus = (grid.lambda_minus * scaling_minus).abs();
    let mut tilts = grid.tilt_values.iter().flatten();
    minus <= EMPTY_BRANCH * plus && tilts.all(|tilt| tilt.abs() <= EMPTY_BRANCH)
}

/// Quantile bins of one feature.
struct QuantileAxis {
    feature: usize,
    /// Feature values in ascending order.
    sorted_values: Vec<f64>,
    /// Ascending split values; a row on a split falls in the bin to its right.
    cuts: Vec<f64>,
    /// Bin of every row.
    row_bins: Vec<u8>,
}

/// The bins of every feature that takes more than one value.
fn quantile_axes(
    x: ArrayView2<f64>,
    bins: usize,
    prepared: Option<&PreparedInput<'_>>,
) -> Vec<QuantileAxis> {
    let axis = |feature: usize| {
        let sorted;
        let order = match prepared {
            Some(prepared) => &prepared.sorted_indices[feature],
            None => {
                sorted = sort_column(x, feature).0;
                &sorted
            }
        };
        let values: Vec<f64> = x.column(feature).to_vec();
        let edges = quantile_bin_edge_positions(order, &values, bins);
        if edges.is_empty() {
            return None;
        }
        let sorted_values: Vec<f64> = order.iter().map(|&row| values[row]).collect();
        let mut row_bins = vec![0; values.len()];
        for (bin, &edge) in edges.iter().enumerate() {
            let end = edges.get(bin + 1).copied().unwrap_or(values.len());
            for &row in &order[edge..end] {
                row_bins[row] = (bin + 1) as u8;
            }
        }
        Some(QuantileAxis {
            feature,
            cuts: edges.iter().map(|&edge| sorted_values[edge]).collect(),
            sorted_values,
            row_bins,
        })
    };
    #[cfg(feature = "use-rayon")]
    let axes: Vec<_> = (0..x.ncols()).into_par_iter().map(axis).collect();
    #[cfg(not(feature = "use-rayon"))]
    let axes: Vec<_> = (0..x.ncols()).map(axis).collect();
    axes.into_iter().flatten().collect()
}

/// Consecutive cells updated together.
const LANES: usize = 4;
type Lane = [f64; LANES];

/// Partition of the rows by their bin on one axis.
struct RowBins {
    /// Bin of every row.
    of_row: Vec<u8>,
    /// Ascending rows of each bin.
    rows: Vec<Vec<u32>>,
}

impl RowBins {
    fn new(of_row: Vec<u8>, bins: usize) -> Self {
        let mut rows = vec![Vec::new(); bins];
        for (row, &bin) in of_row.iter().enumerate() {
            rows[bin as usize].push(row as u32);
        }
        Self { of_row, rows }
    }
}

/// Rows of the correction problem and their bins.
struct Rows {
    /// Number of columns `q`.
    width: usize,
    /// Number of lanes of a row's cells `[c₁ … c_q  z  0 …]`: its columns, its target and
    /// padding.
    stride: usize,
    cells: Vec<Lane>,
    axes: Vec<RowBins>,
    /// Loss weight of every row; the columns and the target carry its root.
    weights: Vec<f64>,
}

impl Rows {
    /// The problem in units of the target's standard deviation, with every row scaled by
    /// the root of its sample weight; `None` for a constant target or without axes.
    fn new(
        y: ArrayView1<f64>,
        sample_weight: Option<ArrayView1<f64>>,
        coefficients: ArrayView1<f64>,
        columns: ArrayView2<f64>,
        axes: &[QuantileAxis],
    ) -> Option<Self> {
        let weights = sample_weight.map_or_else(|| vec![1.0; y.len()], |weight| weight.to_vec());
        let total: f64 = weights.iter().sum();
        let mean = y.iter().zip(&weights).map(|(y, s)| s * y).sum::<f64>() / total;
        let deviation = (y.iter().zip(&weights))
            .map(|(y, s)| s * (y - mean).powi(2))
            .sum::<f64>()
            / total;
        let deviation = deviation.sqrt();
        if axes.is_empty() || !(deviation > 0.0 && deviation.is_finite()) {
            return None;
        }
        let width = coefficients.len();
        let stride = (width + 1).div_ceil(LANES);
        let mut cells = vec![[0.0; LANES]; y.len() * stride];
        for (i, row) in cells.chunks_exact_mut(stride).enumerate() {
            let cells = row.as_flattened_mut();
            let scale = weights[i].sqrt() / deviation;
            for ((cell, column), w) in cells.iter_mut().zip(columns.row(i)).zip(coefficients) {
                *cell = column * w * scale;
            }
            cells[width] = y[i] * scale;
        }
        Some(Self {
            width,
            stride,
            cells,
            axes: axes
                .iter()
                .map(|axis| RowBins::new(axis.row_bins.clone(), axis.cuts.len() + 1))
                .collect(),
            weights,
        })
    }

    /// The rows whose index satisfies `keep`.
    fn select(&self, keep: impl Fn(usize) -> bool) -> Self {
        let n = self.weights.len();
        let rows: Vec<usize> = (0..n).filter(|&row| keep(row)).collect();
        Self {
            cells: rows
                .iter()
                .flat_map(|&row| &self.cells[row * self.stride..][..self.stride])
                .copied()
                .collect(),
            axes: self
                .axes
                .iter()
                .map(|axis| {
                    let of_row = rows.iter().map(|&row| axis.of_row[row]).collect();
                    RowBins::new(of_row, axis.rows.len())
                })
                .collect(),
            weights: rows.iter().map(|&row| self.weights[row]).collect(),
            ..*self
        }
    }

    /// Sum of squared residuals of `cells`.
    fn squared_error(&self, cells: &[Lane]) -> f64 {
        cells
            .chunks_exact(self.stride)
            .map(<[Lane]>::as_flattened)
            .map(|row| (row[self.width] - row[..self.width].iter().sum::<f64>()).powi(2))
            .sum()
    }

    /// Multiply the columns in `cells` by the factors of each row's bin on `axis`.
    fn multiply(&self, cells: &mut [Lane], axis: usize, factors: &[Lane]) {
        for (row, &bin) in cells
            .chunks_exact_mut(self.stride)
            .zip(&self.axes[axis].of_row)
        {
            multiply_row(row, &factors[bin as usize * self.stride..][..self.stride]);
        }
    }

    /// Correct the columns in `cells` on every axis once. Returns the factors of each axis:
    /// one per cell of a row for each bin, equal to one beyond the columns.
    fn sweep(&self, cells: &mut [Lane], penalty: f64, system: &mut Products) -> Vec<Vec<Lane>> {
        let total_weight = self.weights.iter().sum();
        let mut factors: Vec<Vec<Lane>> = Vec::with_capacity(self.axes.len());
        for (j, axis) in self.axes.iter().enumerate() {
            // The factors of the previous axis reach the rows in the pass that accumulates
            // this axis.
            let pending = j
                .checked_sub(1)
                .map(|previous| (&self.axes[previous].of_row[..], &factors[previous][..]));
            system.accumulate(cells, pending, &axis.rows);
            factors.push(system.solve(axis.rows.len(), total_weight, penalty));
        }
        let last = self.axes.len() - 1;
        self.multiply(cells, last, &factors[last]);
        factors
    }
}

fn multiply_row(row: &mut [Lane], factors: &[Lane]) {
    for (cells, factors) in row.iter_mut().zip(factors) {
        *cells = std::array::from_fn(|lane| cells[lane] * factors[lane]);
    }
}

/// Products of two lanes, by cell of the first.
type Tile = [Lane; LANES];
/// Rows of one bin added to its products in one update.
const BLOCK: usize = 4;

/// Per-bin products `[C z]ᵀ[C z]` of the current columns and the target.
struct Products {
    /// Number of columns `q`.
    width: usize,
    /// Number of lanes of a row's cells.
    stride: usize,
    /// `stride × stride` tiles of each bin. Tiles below the diagonal are unset.
    tiles: Vec<Tile>,
}

impl Products {
    /// Room for the products of `rows` on any of its axes.
    fn new(rows: &Rows) -> Self {
        let bins = rows.axes.iter().map(|axis| axis.rows.len()).max();
        Self {
            width: rows.width,
            stride: rows.stride,
            tiles: vec![[[0.0; LANES]; LANES]; bins.unwrap_or(0) * rows.stride * rows.stride],
        }
    }

    /// Multiply every row by the factors of its bin in `pending`, then set the products of
    /// each bin to those of its `rows`.
    fn accumulate(
        &mut self,
        cells: &mut [Lane],
        pending: Option<(&[u8], &[Lane])>,
        rows: &[Vec<u32>],
    ) {
        let stride = self.stride;
        let mut block = vec![[[0.0; LANES]; BLOCK]; stride];
        for (rows, tiles) in rows
            .iter()
            .zip(self.tiles.chunks_exact_mut(stride * stride))
        {
            tiles.fill([[0.0; LANES]; LANES]);
            for rows in rows.chunks(BLOCK) {
                if rows.len() < BLOCK {
                    block.fill([[0.0; LANES]; BLOCK]);
                }
                for (r, &row) in rows.iter().enumerate() {
                    let row = row as usize;
                    let cells = &mut cells[row * stride..][..stride];
                    if let Some((bins, factors)) = pending {
                        multiply_row(cells, &factors[bins[row] as usize * stride..][..stride]);
                    }
                    for (block, cells) in block.iter_mut().zip(cells) {
                        block[r] = *cells;
                    }
                }
                for (left, tiles) in tiles.chunks_exact_mut(stride).enumerate() {
                    for (tile, right) in tiles[left..].iter_mut().zip(&block[left..]) {
                        add_products(tile, &block[left], right);
                    }
                }
            }
        }
    }

    /// Factors `1 + u`, clamped, of the first `bins` bins, where `u` solves
    /// `(CᵀC/n + λ/K·I) u = Cᵀr/n` for `r = z − C·1`, `K = bins` and total loss weight `n`.
    fn solve(&mut self, bins: usize, n: f64, penalty: f64) -> Vec<Lane> {
        let (q, stride) = (self.width, self.stride);
        let ridge = penalty / bins as f64 * n;
        let mut factors = vec![[1.0; LANES]; bins * stride];
        let mut u = vec![0.0; q];
        // Upper triangle of the system, with its right-hand side in column `q`.
        let width = q + 1;
        let mut a = vec![0.0; q * width];
        for (tiles, factors) in self
            .tiles
            .chunks_exact(stride * stride)
            .zip(factors.chunks_exact_mut(stride))
        {
            for (k, row) in a.chunks_exact_mut(width).enumerate() {
                let tiles = &tiles[k / LANES * stride..][..stride];
                for (cell, value) in row.iter_mut().enumerate().skip(k) {
                    *value = tiles[cell / LANES][k % LANES][cell % LANES];
                }
            }
            for (k, u) in u.iter_mut().enumerate() {
                let above: f64 = (0..k).map(|i| a[i * width + k]).sum();
                let from_diagonal: f64 = a[k * width + k..k * width + q].iter().sum();
                *u = a[k * width + q] - above - from_diagonal;
            }
            for (k, u) in u.iter().enumerate() {
                a[k * width + q] = *u;
                a[k * width + k] += ridge;
            }
            // Elimination on the upper triangle and the right-hand side in cell `q`. Every
            // exact pivot is at least `ridge`, so the floor only replaces pivots lost to
            // rounding.
            for k in 0..q {
                let (upper, lower) = a.split_at_mut((k + 1) * width);
                let pivot_row = &mut upper[k * width..];
                let inverse = 1.0 / pivot_row[k].max(ridge);
                pivot_row[k] = inverse;
                for (i, row) in (k + 1..q).zip(lower.chunks_exact_mut(width)) {
                    let scale = -pivot_row[i] * inverse;
                    for (value, above) in row[i..].iter_mut().zip(&pivot_row[i..]) {
                        *value += scale * above;
                    }
                }
            }
            for (k, row) in a.chunks_exact(width).enumerate().rev() {
                let known: f64 = (k + 1..q).map(|i| row[i] * u[i]).sum();
                u[k] = (row[q] - known) * row[k];
            }
            for (factor, u) in factors.as_flattened_mut().iter_mut().zip(&u) {
                *factor = (1.0 + u).clamp(MULTIPLIER_RANGE.0, MULTIPLIER_RANGE.1);
            }
        }
        factors
    }
}

/// Add `Σᵣ left[r]ᵀ right[r]` to `tile`.
#[inline(always)]
fn add_products(tile: &mut Tile, left: &[Lane; BLOCK], right: &[Lane; BLOCK]) {
    let mut sum = *tile;
    for (left, right) in left.iter().zip(right) {
        for (sum, left) in sum.iter_mut().zip(left) {
            for lane in 0..LANES {
                sum[lane] = add_product(sum[lane], *left, right[lane]);
            }
        }
    }
    *tile = sum;
}

/// `sum + a·b`, fused where the target has the instruction.
#[inline(always)]
fn add_product(sum: f64, a: f64, b: f64) -> f64 {
    if cfg!(any(target_arch = "aarch64", target_feature = "fma")) {
        a.mul_add(b, sum)
    } else {
        sum + a * b
    }
}

/// One cross-validation fold: the rows it fits, the rows it scores, and the cells of both
/// along the current path.
struct Fold {
    kept: Rows,
    held_out: Rows,
    kept_cells: Vec<Lane>,
    held_out_cells: Vec<Lane>,
    system: Products,
}

impl Fold {
    /// Return to the uncorrected columns.
    fn restart(&mut self) {
        self.kept_cells.copy_from_slice(&self.kept.cells);
        self.held_out_cells.copy_from_slice(&self.held_out.cells);
    }

    /// Sweep once more and return the squared error of the held-out rows.
    fn advance(&mut self, penalty: f64) -> f64 {
        let factors = self
            .kept
            .sweep(&mut self.kept_cells, penalty, &mut self.system);
        for (axis, factors) in factors.iter().enumerate() {
            self.held_out
                .multiply(&mut self.held_out_cells, axis, factors);
        }
        self.held_out.squared_error(&self.held_out_cells)
    }
}

/// The penalty and sweep count with the lowest cross-validated squared error, or `None`
/// when no candidate beats the uncorrected columns.
///
/// Under each penalty the folds sweep together until their held-out error rises.
fn cross_validate(rows: &Rows, params: &JointCorrectionParams, seed: u64) -> Option<(f64, usize)> {
    const FOLD_STREAM: u64 = 0x6A09_E667_F3BC_C909;
    let n = rows.weights.len();
    let mut fold_of: Vec<usize> = (0..n).map(|i| i % params.folds).collect();
    fold_of.shuffle(&mut StdRng::seed_from_u64(seed ^ FOLD_STREAM));
    let mut folds: Vec<Fold> = (0..params.folds)
        .map(|fold| {
            let kept = rows.select(|row| fold_of[row] != fold);
            let held_out = rows.select(|row| fold_of[row] == fold);
            Fold {
                kept_cells: kept.cells.clone(),
                held_out_cells: held_out.cells.clone(),
                system: Products::new(&kept),
                kept,
                held_out,
            }
        })
        .collect();

    let uncorrected = rows.squared_error(&rows.cells);
    let mut best = (uncorrected, None);
    for &penalty in &params.penalties {
        folds.iter_mut().for_each(Fold::restart);
        let mut previous = uncorrected;
        for sweeps in 1..=params.max_sweeps {
            #[cfg(feature = "use-rayon")]
            let folds = folds.par_iter_mut();
            #[cfg(not(feature = "use-rayon"))]
            let folds = folds.iter_mut();
            let errors: Vec<f64> = folds.map(|fold| fold.advance(penalty)).collect();
            let error: f64 = errors.iter().sum();
            if error < best.0 {
                best = (error, Some((penalty, sweeps)));
            }
            if error >= previous {
                break;
            }
            previous = error;
        }
    }
    best.1
}

/// Multiply the branch factors of `grid` on the axis's feature by `factors`, one
/// `(plus, minus)` pair per quantile bin, splitting the grid at the axis's cuts.
fn multiply_axis(grid: &mut GridTensor, axis: &QuantileAxis, factors: &[(f64, f64)]) {
    let j = axis.feature;
    let mut splits: Vec<f64> = grid.splits[j].iter().chain(&axis.cuts).copied().collect();
    splits.sort_by(f64::total_cmp);
    splits.dedup();
    let (backbone, tilt) = std::iter::once(f64::NEG_INFINITY)
        .chain(splits.iter().copied())
        .map(|left| {
            let bin = grid.bin_index(j, left);
            let (plus, minus) = factors[axis.cuts.partition_point(|&cut| cut <= left)];
            (
                grid.backbone_values[j][bin] * (plus * minus).sqrt(),
                grid.tilt_values[j][bin] + 0.5 * (plus / minus).ln(),
            )
        })
        .unzip();
    let positions: Vec<usize> = std::iter::once(0)
        .chain(
            splits
                .iter()
                .map(|&split| axis.sorted_values.partition_point(|&value| value < split)),
        )
        .chain(std::iter::once(axis.sorted_values.len()))
        .collect();
    let limits: Vec<f64> = std::iter::once(f64::NEG_INFINITY)
        .chain(splits.iter().copied())
        .chain(std::iter::once(f64::INFINITY))
        .collect();
    grid.observation_counts[j] = positions.windows(2).map(|pair| pair[1] - pair[0]).collect();
    grid.intervals[j] = limits.windows(2).map(|pair| (pair[0], pair[1])).collect();
    grid.splits[j] = splits;
    grid.backbone_values[j] = backbone;
    grid.tilt_values[j] = tilt;
}

/// Normalize the backbones and center the tilts, moving their scales into `λ±`.
fn identify(grid: &mut GridTensor) {
    let (mut plus, mut minus) = (1.0, 1.0);
    l2_identify(
        &mut grid.backbone_values,
        &mut grid.tilt_values,
        &grid.observation_counts,
        &mut plus,
        &mut minus,
    );
    grid.lambda_plus *= plus;
    grid.lambda_minus *= minus;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::forest::{fit_boosted, fit_boosted_weighted, params::TSLBoostedParamsBuilder, TSL};
    use crate::FitResult;
    use ndarray::{Array1, Array2};

    /// A smooth interaction that two stages underfit, and a constant feature.
    fn data(n: usize) -> (Array2<f64>, Array1<f64>) {
        let x = Array2::from_shape_fn((n, 4), |(i, j)| match j {
            3 => 1.0,
            _ => ((i * (37 + 24 * j) + j) % 211) as f64 / 211.0,
        });
        let y = Array1::from_shape_fn(n, |i| {
            (6.0 * x[(i, 0)]).sin() * x[(i, 1)] + 2.0 * (x[(i, 2)] - 0.5).powi(2) + 3.0
        });
        (x, y)
    }

    fn params(max_bins: Option<u16>) -> TSLBoostedParamsBuilder {
        TSLBoostedParamsBuilder::new()
            .epochs(2)
            .n_trees(4)
            .n_iter(10)
            .max_bins(max_bins)
            .log_level("off")
    }

    fn assert_consistent(x: ArrayView2<f64>, fit: &FitResult, model: &TSL) {
        let gap = &model.predict(x) - &fit.y_hat;
        assert!(gap.iter().all(|v| v.abs() < 1e-9));
        for stage in model.get_stage_predictors() {
            let grid = &stage.primary_grid_tensor;
            assert!(grid.lambda_plus >= 0.0 && grid.lambda_minus >= 0.0);
            assert!(grid.backbone_values.iter().flatten().all(|&b| b >= 0.0));
            for (axis, counts) in grid.observation_counts.iter().enumerate() {
                let mut expected = vec![0; grid.splits[axis].len() + 1];
                for &value in x.column(axis) {
                    expected[grid.bin_index(axis, value)] += 1;
                }
                assert_eq!(counts, &expected);
            }
        }
    }

    #[test]
    fn corrected_stages_reproduce_the_fit() {
        let (x, y) = data(400);
        let weight = Array1::from_shape_fn(y.len(), |i| (i % 3) as f64);
        for max_bins in [None, Some(16), Some(4095)] {
            let corrected = params(max_bins)
                .joint_correction(Some(JointCorrectionParams::default()))
                .build();
            let (fit, model) = fit_boosted(x.view(), y.view(), &corrected);
            assert_consistent(x.view(), &fit, &model);
            // The targets are positive, so the first stage is a single positive product.
            let first = &model.get_stage_predictors()[0].primary_grid_tensor;
            assert!(first.tilt_values.iter().flatten().all(|&tilt| tilt == 0.0));
            let (fit, model) = fit_boosted_weighted(x.view(), y.view(), weight.view(), &corrected);
            assert_consistent(x.view(), &fit, &model);
        }
    }

    #[test]
    fn the_correction_lowers_the_error_of_underfitted_stages() {
        let (x, y) = data(400);
        let (plain, _) = fit_boosted(x.view(), y.view(), &params(Some(4095)).build());
        let corrected = params(Some(4095))
            .joint_correction(Some(JointCorrectionParams::default()))
            .build();
        let (fit, _) = fit_boosted(x.view(), y.view(), &corrected);
        assert!(fit.err < 0.5 * plain.err);
    }

    #[test]
    fn a_target_without_signal_keeps_the_fitted_stages() {
        let (x, _) = data(300);
        let mut noise = StdRng::seed_from_u64(5);
        let y = Array1::from_shape_fn(300, |_| rand::Rng::gen_range(&mut noise, -1.0..1.0));
        let (plain, _) = fit_boosted(x.view(), y.view(), &params(Some(4095)).build());
        let corrected = params(Some(4095))
            .joint_correction(Some(JointCorrectionParams::default()))
            .build();
        let (fit, _) = fit_boosted(x.view(), y.view(), &corrected);
        assert_eq!(fit.y_hat, plain.y_hat);
    }

    #[test]
    fn sample_weights_count_as_repeated_rows() {
        let (x, y) = data(60);
        let columns = Array2::from_shape_fn((60, 6), |(i, k)| {
            0.3 + ((i * (k + 5)) % 17) as f64 / 17.0 * if k % 2 == 0 { 1.0 } else { -1.0 }
        });
        let coefficients = Array1::from_elem(6, 0.7);
        let weight = Array1::from_shape_fn(60, |i| (i % 3) as f64);
        let repeated: Vec<usize> = (0..60).flat_map(|i| vec![i; i % 3]).collect();

        let axes = quantile_axes(x.view(), 5, None);
        let mut repeated_axes = quantile_axes(x.view(), 5, None);
        for axis in &mut repeated_axes {
            axis.row_bins = repeated.iter().map(|&i| axis.row_bins[i]).collect();
        }
        let sweep = |rows: Rows| {
            let mut cells = rows.cells.clone();
            rows.sweep(&mut cells, 0.1, &mut Products::new(&rows))
        };
        let weighted = sweep(
            Rows::new(
                y.view(),
                Some(weight.view()),
                coefficients.view(),
                columns.view(),
                &axes,
            )
            .unwrap(),
        );
        let expanded = sweep(
            Rows::new(
                y.select(Axis(0), &repeated).view(),
                None,
                coefficients.view(),
                columns.select(Axis(0), &repeated).view(),
                &repeated_axes,
            )
            .unwrap(),
        );
        for (a, b) in weighted.iter().flatten().zip(expanded.iter().flatten()) {
            for (a, b) in a.iter().zip(b) {
                assert!((a - b).abs() < 1e-9 * b.abs(), "{a} != {b}");
            }
        }
    }
}
