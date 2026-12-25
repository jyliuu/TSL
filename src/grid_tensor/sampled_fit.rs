//! Grid fitting for randomly sampled splits over binned columns.
//!
//! [`super::fit`] keeps a score for every candidate position. A random split strategy reads
//! a few of them per step, so this fitter keeps only per-bin sufficient statistics and
//! evaluates the sampled positions on demand. Rows of zero weight, about a third of a
//! bootstrap resample, are dropped before fitting. The structural actions, their objective
//! and the random draws are those of [`super::fit`].
//!
//! Each bin holds `(Σw f₊², Σw f₋², Σw f₊f₋, Σw y f₊, Σw y f₋)`. An action multiplies the
//! branches of its left rows by one pair of constants and of its right rows by another, so
//! with squared loss every statistic of a row group scales by a known factor. The largest of
//! the left, right and untouched groups is updated by rescaling whole histograms, and only
//! the rows of the other two are scattered. Factors too far apart for that rebuild the
//! histograms from every row.

use ndarray::{Array1, ArrayView1, ArrayView2};
use rand::Rng;

use super::{
    axis_factors,
    fit::max_iterations,
    identification::l2_identify,
    params::{GridTensorParams, SplitStrategyParams},
    prepared_input::PreparedInput,
    reducer::scaled_parameters,
    refinement::{RefinementStrategy, SplitEvaluator},
    splitting::ACTION_SCORE_RELATIVE_TOLERANCE,
    state::{PrefixStats, MAX_CONSECUTIVE_RESPLIT},
    two_tensor_solver::convert_multipliers_to_backbone_tilt,
    GridTensor,
};

/// Rows whose statistics change in one pass before they are scattered into the columns.
const BLOCK: usize = 512;
/// Branch scales at or below this value count as absent.
const EPS_LAMBDA: f64 = 1e-10;
/// Largest ratio between the statistics' factors of two row groups for which one group's
/// histograms are corrected by the difference; beyond it the difference loses the digits of
/// the smaller factor.
const MAX_SCALE_RATIO: f64 = 1e6;

/// Candidate boundaries of every column and each row's bin, shared by the grids of a fit.
#[derive(Debug)]
pub(crate) struct BinnedColumns {
    n: usize,
    columns: Vec<BinnedColumn>,
}

#[derive(Debug)]
struct BinnedColumn {
    /// Ascending sorted positions that start a new bin; empty for a constant column.
    edges: Vec<usize>,
    /// Feature value at each edge.
    values: Vec<f64>,
    /// Bin of each row.
    bins: std::sync::Arc<[u16]>,
}

impl BinnedColumns {
    pub(crate) fn new(
        x: ArrayView2<f64>,
        sorted_indices: &[Vec<usize>],
        bin_edges: &[Vec<usize>],
        bin_indices: &[std::sync::Arc<[u16]>],
    ) -> Self {
        let columns = (0..x.ncols())
            .map(|col| BinnedColumn {
                edges: bin_edges[col].clone(),
                values: bin_edges[col]
                    .iter()
                    .map(|&edge| x[[sorted_indices[col][edge], col]])
                    .collect(),
                bins: bin_indices[col].clone(),
            })
            .collect();
        Self {
            n: x.nrows(),
            columns,
        }
    }

    /// Bin of `splits` that holds each of the column's own bins. Every split is one of the
    /// column's edge values.
    fn grid_bins<'s>(&'s self, col: usize, splits: &'s [f64]) -> impl Iterator<Item = usize> + 's {
        let values = &self.columns[col].values;
        std::iter::once(0).chain(
            values
                .iter()
                .map(move |&value| splits.partition_point(|&split| split <= value)),
        )
    }

    /// Rows in each bin of `splits` on column `col`.
    pub(crate) fn observation_counts(&self, col: usize, splits: &[f64]) -> Vec<usize> {
        let edges = &self.columns[col].edges;
        let mut counts = vec![0; splits.len() + 1];
        for (bin, grid_bin) in self.grid_bins(col, splits).enumerate() {
            let start = bin.checked_sub(1).map_or(0, |edge| edges[edge]);
            counts[grid_bin] += edges.get(bin).copied().unwrap_or(self.n) - start;
        }
        counts
    }

    /// Branch predictions `(f₊, f₋)` of every row for a grid split at the columns' edges.
    pub(crate) fn branches(&self, grid: &GridTensor) -> (Array1<f64>, Array1<f64>) {
        let mut plus = Array1::from_elem(self.n, grid.lambda_plus);
        let mut minus = Array1::from_elem(self.n, grid.lambda_minus);
        for (col, (column, factors)) in self
            .columns
            .iter()
            .zip(grid.two_tensor_factors())
            .enumerate()
        {
            if column.edges.is_empty() {
                plus *= factors[0].0;
                minus *= factors[0].1;
                continue;
            }
            let by_bin: Vec<(f64, f64)> = self
                .grid_bins(col, &grid.splits[col])
                .map(|bin| factors[bin])
                .collect();
            for ((plus, minus), &bin) in plus.iter_mut().zip(&mut minus).zip(column.bins.iter()) {
                let (factor_plus, factor_minus) = by_bin[bin as usize];
                *plus *= factor_plus;
                *minus *= factor_minus;
            }
        }
        (plus, minus)
    }
}

/// Whether [`fit`] covers the configuration: random splits, no merges, binned columns.
pub(crate) fn supports(params: &GridTensorParams) -> bool {
    let SplitStrategyParams::RandomSplit {
        complexity_penalty, ..
    } = params.split_strategy_params
    else {
        return false;
    };
    let merges = complexity_penalty.is_finite() && complexity_penalty > 0.0;
    !merges && params.max_bins.is_some_and(|bins| bins >= 2)
}

/// Fit one grid to the rows of `y` weighted by `weights`.
///
/// # Panics
/// If `params` is not covered, as reported by [`supports`].
pub(crate) fn fit<R: Rng + ?Sized>(
    prepared: &PreparedInput<'_>,
    y: ArrayView1<f64>,
    weights: Option<ArrayView1<f64>>,
    params: &GridTensorParams,
    rng: &mut R,
) -> GridTensor {
    assert!(
        supports(params),
        "sampled fits need random, merge-free, binned splits"
    );
    let refinement = params.refinement_strategy_params.get_refinement_strategy();
    refinement.assert_valid_update_clamp();
    let mut grid = SampledGrid::new(prepared.binned_columns(), y, weights, &refinement, params);
    for _ in 0..max_iterations(params.n_iter) {
        if grid.splits_made >= params.n_iter {
            break;
        }
        let evaluator = SplitEvaluator::new(&refinement, grid.is_positive_only());
        let split = grid.sample_split(&evaluator, rng);
        let resplit = grid.best_resplit(&evaluator);
        let threshold = grid
            .min_split_loss
            .max(ACTION_SCORE_RELATIVE_TOLERANCE * grid.error.abs().max(1.0));
        // A resplit wins ties, as the later of the two actions.
        let action = match (split, resplit) {
            (Some(split), Some(resplit)) if split.gain > resplit.gain => Some(split),
            (split, resplit) => resplit.or(split),
        };
        let Some(action) = action.filter(|a| a.gain.is_finite() && a.gain > threshold) else {
            break;
        };
        grid.apply(action, &refinement);
    }
    grid.finish()
}

/// A split at a new boundary or a refit around an existing one.
#[derive(Clone, Copy)]
struct Action {
    gain: f64,
    col: usize,
    /// Left interval of the pair the action rescales; a split divides this interval.
    interval: usize,
    /// Last bin of the left side.
    left_end: usize,
    /// `Some(index)` into the column's open edges for a split, `None` for a resplit.
    open_index: Option<usize>,
    updates: [(f64, f64); 2],
}

/// One column's partition, factors and sufficient statistics.
struct Column {
    /// Edge indices of the grid's boundaries, ascending. Boundary `k` ends its left interval
    /// with bin `k`.
    boundaries: Vec<usize>,
    backbone: Vec<f64>,
    tilt: Vec<f64>,
    /// Edge indices that may still be split.
    open: Vec<u16>,
    /// Weighted statistics of the rows in each bin.
    bins: Vec<Statistics>,
    /// Running sums of `bins`.
    cumulative: Vec<Statistics>,
}

/// `(Σw f₊², Σw f₋², Σw f₊f₋, Σw y f₊, Σw y f₋)`.
type Statistics = [f64; 5];

/// Factors on the statistics of rows whose branches scale by `plus` and `minus`.
fn statistics_scale((plus, minus): (f64, f64)) -> Statistics {
    [plus * plus, minus * minus, plus * minus, plus, minus]
}

#[inline(always)]
fn add(total: &mut Statistics, value: &Statistics) {
    for (total, value) in total.iter_mut().zip(value) {
        *total += value;
    }
}

/// Solver statistics of bins `first..=last`: the residual `y − f₊ + f₋` turns the target
/// moments into `t1` and `t2`, and `s12` and `t2` enter the solver negated.
#[inline]
fn between(cumulative: &[Statistics], first: usize, last: usize) -> PrefixStats {
    let end = &cumulative[last];
    let start = if first == 0 {
        &[0.0; 5]
    } else {
        &cumulative[first - 1]
    };
    let [s11, s22, s12, target_plus, target_minus]: Statistics =
        std::array::from_fn(|k| end[k] - start[k]);
    PrefixStats {
        s11,
        s22,
        s12: -s12,
        t1: target_plus - s11 + s12,
        t2: -(target_minus - s12 + s22),
    }
}

impl Column {
    /// First and last bin of interval `interval`.
    fn bin_range(&self, interval: usize) -> (usize, usize) {
        let first = match interval {
            0 => 0,
            k => self.boundaries[k - 1] + 1,
        };
        let last = self
            .boundaries
            .get(interval)
            .copied()
            .unwrap_or(self.bins.len() - 1);
        (first, last)
    }

    fn accumulate(&mut self) {
        let mut total = [0.0; 5];
        for (cumulative, bin) in self.cumulative.iter_mut().zip(&self.bins) {
            add(&mut total, bin);
            *cumulative = total;
        }
    }
}

/// Splits the bins of the acted-on column into the action's left, right and outside rows.
struct RowGroups {
    first: u16,
    /// Last left bin and last right bin, relative to `first`.
    left: u16,
    width: u16,
}

impl RowGroups {
    #[inline(always)]
    fn of(&self, bin: u16) -> usize {
        let distance = bin.wrapping_sub(self.first);
        usize::from(distance > self.left) + usize::from(distance > self.width)
    }
}

/// Add `deltas[k]` to the bin of row `rows[k]`.
#[inline]
fn scatter(statistics: &mut [Statistics], bins: &[u16], rows: &[u16], deltas: &[Statistics]) {
    for (&row, delta) in rows.iter().zip(deltas) {
        add(&mut statistics[bins[row as usize] as usize], delta);
    }
}

struct SampledGrid<'a> {
    input: &'a BinnedColumns,
    /// Columns' bins of the retained rows.
    row_bins: Vec<Vec<u16>>,
    target: Vec<f64>,
    weight: Vec<f64>,
    plus: Vec<f64>,
    minus: Vec<f64>,
    columns: Vec<Column>,
    lambda: (f64, f64),
    /// Retained rows before each bin of every column, then the total.
    rows_before: Vec<Vec<u32>>,
    error: f64,
    splits_made: usize,
    consecutive_resplits: usize,
    split_try: usize,
    colsample_bysplit: f64,
    min_interval_samples: usize,
    min_split_loss: f64,
}

/// Statistics of one row at loss weight `weight`.
#[inline(always)]
fn row_statistics(weight: f64, target: f64, plus: f64, minus: f64) -> Statistics {
    let (weighted_plus, weighted_minus) = (weight * plus, weight * minus);
    [
        weighted_plus * plus,
        weighted_minus * minus,
        weighted_plus * minus,
        weighted_plus * target,
        weighted_minus * target,
    ]
}

impl<'a> SampledGrid<'a> {
    fn new(
        input: &'a BinnedColumns,
        y: ArrayView1<f64>,
        weights: Option<ArrayView1<f64>>,
        refinement: &RefinementStrategy,
        params: &GridTensorParams,
    ) -> Self {
        let SplitStrategyParams::RandomSplit {
            split_try,
            colsample_bysplit,
            min_interval_samples,
            min_split_loss,
            ..
        } = params.split_strategy_params
        else {
            unreachable!("checked by `supports`");
        };
        let rows: Vec<u32> = (0..input.n as u32)
            .filter(|&row| weights.is_none_or(|weights| weights[row as usize] != 0.0))
            .collect();
        let target: Vec<f64> = rows.iter().map(|&row| y[row as usize]).collect();
        let weight: Vec<f64> = rows
            .iter()
            .map(|&row| weights.map_or(1.0, |weights| weights[row as usize]))
            .collect();
        let row_bins: Vec<Vec<u16>> = input
            .columns
            .iter()
            .map(|column| {
                if column.edges.is_empty() {
                    Vec::new()
                } else {
                    rows.iter().map(|&row| column.bins[row as usize]).collect()
                }
            })
            .collect();

        let rows_before = row_bins
            .iter()
            .zip(&input.columns)
            .map(|(bins, column)| {
                let mut before = vec![0u32; column.edges.len() + 2];
                for &bin in bins {
                    before[bin as usize + 1] += 1;
                }
                for bin in 1..before.len() {
                    before[bin] += before[bin - 1];
                }
                before
            })
            .collect();

        let lambda = initial_lambda(&target, &weight, refinement);
        let mut grid = Self {
            input,
            row_bins,
            plus: vec![lambda.0; target.len()],
            minus: vec![lambda.1; target.len()],
            target,
            weight,
            columns: input
                .columns
                .iter()
                .map(|column| Column {
                    boundaries: Vec::new(),
                    backbone: vec![1.0],
                    tilt: vec![0.0],
                    open: open_edges(&column.edges, input.n, min_interval_samples),
                    bins: vec![[0.0; 5]; column.edges.len() + 1],
                    cumulative: vec![[0.0; 5]; column.edges.len() + 1],
                })
                .collect(),
            lambda,
            rows_before,
            error: 0.0,
            splits_made: 0,
            consecutive_resplits: 0,
            split_try,
            colsample_bysplit,
            min_interval_samples,
            min_split_loss,
        };
        grid.initialize_statistics(refinement);
        grid
    }

    fn initialize_statistics(&mut self, refinement: &RefinementStrategy) {
        let (plus, minus) = self.lambda;
        let mut block = [[0.0; 5]; BLOCK];
        for start in (0..self.target.len()).step_by(BLOCK) {
            let end = (start + BLOCK).min(self.target.len());
            for (slot, row) in block.iter_mut().zip(start..end) {
                let residual = self.target[row] - (plus - minus);
                let weight = self.weight[row] * refinement.weight(residual);
                *slot = row_statistics(weight, self.target[row], plus, minus);
                self.error += weight * residual * residual;
            }
            for (column, bins) in self.columns.iter_mut().zip(&self.row_bins) {
                if !bins.is_empty() {
                    for (&bin, statistics) in bins[start..end].iter().zip(&block) {
                        add(&mut column.bins[bin as usize], statistics);
                    }
                }
            }
        }
        self.columns.iter_mut().for_each(Column::accumulate);
    }

    /// Whether the grid holds a single positive branch: `λ₋ = 0` and every tilt is zero.
    fn is_positive_only(&self) -> bool {
        self.lambda.1 <= EPS_LAMBDA
            && self
                .columns
                .iter()
                .all(|column| column.tilt.iter().all(|tilt| tilt.abs() < EPS_LAMBDA))
    }

    /// The best of `split_try` random open edges on each sampled column.
    fn sample_split<R: Rng + ?Sized>(
        &self,
        evaluator: &SplitEvaluator,
        rng: &mut R,
    ) -> Option<Action> {
        let open: Vec<usize> = (0..self.columns.len())
            .filter(|&col| !self.columns[col].open.is_empty())
            .collect();
        let sampled = ((self.colsample_bysplit * self.columns.len() as f64) as usize).max(1);
        let cols = if sampled >= open.len() {
            open
        } else {
            let mut cols: Vec<usize> = rand::seq::index::sample(rng, open.len(), sampled)
                .into_iter()
                .map(|index| open[index])
                .collect();
            cols.sort_unstable();
            cols
        };
        let mut best: Option<Action> = None;
        for col in cols {
            let total = self.columns[col].open.len();
            let mut consider = |open_index: usize| {
                if let Some(split) = self.score_split(evaluator, col, open_index) {
                    if best.as_ref().is_none_or(|best| split.gain > best.gain) {
                        best = Some(split);
                    }
                }
            };
            if total < self.split_try {
                (0..total).for_each(&mut consider);
            } else {
                rand::seq::index::sample(rng, total, self.split_try)
                    .into_iter()
                    .for_each(&mut consider);
            }
        }
        best
    }

    /// Score a split at an open edge; `None` leaves a single row to its right.
    fn score_split(
        &self,
        evaluator: &SplitEvaluator,
        col: usize,
        open_index: usize,
    ) -> Option<Action> {
        let column = &self.columns[col];
        let edges = &self.input.columns[col].edges;
        let edge = column.open[open_index] as usize;
        let interval = column
            .boundaries
            .partition_point(|&boundary| boundary <= edge);
        let (first, last) = column.bin_range(interval);
        let end = edges.get(last).copied().unwrap_or(self.input.n);
        if edges[edge] + 1 == end {
            return None;
        }
        let (left, left_gain) = evaluator.evaluate_side(between(&column.cumulative, first, edge));
        let (right, right_gain) =
            evaluator.evaluate_side(between(&column.cumulative, edge + 1, last));
        Some(Action {
            gain: left_gain + right_gain,
            col,
            interval,
            left_end: edge,
            open_index: Some(open_index),
            updates: [left, right],
        })
    }

    /// The best refit of two adjacent intervals.
    fn best_resplit(&self, evaluator: &SplitEvaluator) -> Option<Action> {
        if self.consecutive_resplits >= MAX_CONSECUTIVE_RESPLIT {
            return None;
        }
        let mut best: Option<Action> = None;
        for (col, column) in self.columns.iter().enumerate() {
            if column.boundaries.is_empty() {
                continue;
            }
            let side = |interval: usize| {
                let (first, last) = column.bin_range(interval);
                evaluator.evaluate_side(between(&column.cumulative, first, last))
            };
            let mut left = side(0);
            for (interval, &boundary) in column.boundaries.iter().enumerate() {
                let right = side(interval + 1);
                let gain = left.1 + right.1;
                if best.as_ref().is_none_or(|best| gain > best.gain) {
                    best = Some(Action {
                        gain,
                        col,
                        interval,
                        left_end: boundary,
                        open_index: None,
                        updates: [left.0, right.0],
                    });
                }
                left = right;
            }
        }
        best
    }

    /// Rescale both sides of `action` and update every column's statistics.
    fn apply(&mut self, action: Action, refinement: &RefinementStrategy) {
        let positive_only = self.is_positive_only();
        let (v_min, v_max) = refinement.multiplier_bounds();
        let multipliers = action.updates.map(|(plus, minus)| {
            let plus = (1.0 + plus).clamp(v_min, v_max);
            if positive_only {
                (plus, 0.0)
            } else {
                convert_multipliers_to_backbone_tilt(plus, (1.0 + minus).clamp(v_min, v_max))
            }
        });

        let column = &mut self.columns[action.col];
        let interval = action.interval;
        if let Some(open_index) = action.open_index {
            column.boundaries.insert(interval, action.left_end);
            column.backbone.insert(interval, column.backbone[interval]);
            column.tilt.insert(interval, column.tilt[interval]);
            close_edges(
                &mut column.open,
                open_index,
                &self.input.columns[action.col].edges,
                self.min_interval_samples,
            );
            self.splits_made += 1;
            self.consecutive_resplits = 0;
        } else {
            self.consecutive_resplits += 1;
        }
        let ratios = [0, 1].map(|side| {
            let k = interval + side;
            let old = axis_factors(column.backbone[k], column.tilt[k]);
            (column.backbone[k], column.tilt[k]) =
                scaled_parameters(column.backbone[k], column.tilt[k], multipliers[side]);
            let new = axis_factors(column.backbone[k], column.tilt[k]);
            (new.0 / old.0, new.1 / old.1)
        });
        let first = column.bin_range(interval).0;
        let last = column.bin_range(interval + 1).1;
        self.rescale_rows(
            action.col,
            (first, action.left_end, last),
            ratios,
            refinement,
        );
    }

    /// Multiply the branches of the rows in bins `first..=left_end` and `left_end + 1..=last`
    /// of `col` by their side's ratios, and update every column's statistics.
    fn rescale_rows(
        &mut self,
        col: usize,
        (first, left_end, last): (usize, usize, usize),
        [left, right]: [(f64, f64); 2],
        refinement: &RefinementStrategy,
    ) {
        // Row groups: 0 left, 1 right, 2 outside the action.
        let ratios = [left, right, (1.0, 1.0)];
        let groups = RowGroups {
            first: first as u16,
            left: (left_end - first) as u16,
            width: (last - first) as u16,
        };
        if matches!(refinement, RefinementStrategy::L2Refinement { .. }) {
            self.rescale_squared_loss(col, &groups, ratios);
        } else {
            self.rescale_reweighted_loss(col, &groups, ratios, refinement);
        }
        self.columns.iter_mut().for_each(Column::accumulate);
    }

    /// Squared loss: rescale the histograms by the base group's factors, then scatter the
    /// other groups' rows with the difference to theirs. The base is the largest group, or
    /// none, with factor zero, when the groups' factors lie too far apart.
    fn rescale_squared_loss(&mut self, col: usize, groups: &RowGroups, ratios: [(f64, f64); 3]) {
        let scales = ratios.map(statistics_scale);
        let before = &self.rows_before[col];
        let first = groups.first as usize;
        let middle = first + groups.left as usize + 1;
        let end = first + groups.width as usize + 1;
        let (left, right) = (before[middle] - before[first], before[end] - before[middle]);
        let sizes = [left, right, self.target.len() as u32 - left - right];
        let largest = (0..3).max_by_key(|&group| sizes[group]).unwrap_or(2);
        let occupied = || (0..3).filter(|&group| sizes[group] > 0);
        let comparable = (0..2).all(|branch| {
            let factors = || occupied().map(|group| scales[group][branch]);
            factors().fold(0.0, f64::max)
                <= MAX_SCALE_RATIO * factors().fold(f64::INFINITY, f64::min)
        });
        let (kept, base) = if comparable {
            (Some(largest), scales[largest])
        } else {
            (None, [0.0; 5])
        };
        let offsets: [Statistics; 3] =
            scales.map(|scale| std::array::from_fn(|k| scale[k] - base[k]));

        for (c, column) in self.columns.iter_mut().enumerate() {
            if c == col {
                for (bin, statistics) in column.bins.iter_mut().enumerate() {
                    let scale = &scales[groups.of(bin as u16)];
                    statistics.iter_mut().zip(scale).for_each(|(s, k)| *s *= k);
                }
            } else if kept != Some(2) {
                for statistics in &mut column.bins {
                    statistics.iter_mut().zip(&base).for_each(|(s, k)| *s *= k);
                }
            }
        }

        self.error = 0.0;
        let mut rows = [0u16; BLOCK];
        let mut deltas = [[0.0; 5]; BLOCK];
        for start in (0..self.target.len()).step_by(BLOCK) {
            let end = (start + BLOCK).min(self.target.len());
            let (target, weight) = (&self.target[start..end], &self.weight[start..end]);
            let (plus, minus) = (&mut self.plus[start..end], &mut self.minus[start..end]);
            let mut count = 0;
            for (row, &bin) in self.row_bins[col][start..end].iter().enumerate() {
                let group = groups.of(bin);
                let statistics = row_statistics(weight[row], target[row], plus[row], minus[row]);
                let offset = &offsets[group];
                deltas[count] = std::array::from_fn(|k| statistics[k] * offset[k]);
                rows[count] = row as u16;
                count += usize::from(Some(group) != kept);
                plus[row] *= ratios[group].0;
                minus[row] *= ratios[group].1;
                let residual = target[row] - (plus[row] - minus[row]);
                self.error += weight[row] * residual * residual;
            }
            for (c, (column, bins)) in self.columns.iter_mut().zip(&self.row_bins).enumerate() {
                if c != col && !bins.is_empty() {
                    scatter(&mut column.bins, &bins[start..end], &rows[..count], &deltas);
                }
            }
        }
    }

    /// Reweighted loss: a row's weight moves with its residual, so every rescaled row
    /// scatters the change of its own statistics.
    fn rescale_reweighted_loss(
        &mut self,
        col: usize,
        groups: &RowGroups,
        ratios: [(f64, f64); 3],
        refinement: &RefinementStrategy,
    ) {
        let mut rows = [0u16; BLOCK];
        let mut deltas = [[0.0; 5]; BLOCK];
        for start in (0..self.target.len()).step_by(BLOCK) {
            let end = (start + BLOCK).min(self.target.len());
            let mut count = 0;
            for row in start..end {
                let group = groups.of(self.row_bins[col][row]);
                if group == 2 {
                    continue;
                }
                let (target, weight) = (self.target[row], self.weight[row]);
                let evaluate = |plus: f64, minus: f64| {
                    let residual = target - (plus - minus);
                    let weight = weight * refinement.weight(residual);
                    (
                        row_statistics(weight, target, plus, minus),
                        weight * residual * residual,
                    )
                };
                let (old, old_error) = evaluate(self.plus[row], self.minus[row]);
                self.plus[row] *= ratios[group].0;
                self.minus[row] *= ratios[group].1;
                let (new, new_error) = evaluate(self.plus[row], self.minus[row]);
                self.error += new_error - old_error;
                deltas[count] = std::array::from_fn(|k| new[k] - old[k]);
                rows[count] = (row - start) as u16;
                count += 1;
            }
            for (column, bins) in self.columns.iter_mut().zip(&self.row_bins) {
                if !bins.is_empty() {
                    scatter(&mut column.bins, &bins[start..end], &rows[..count], &deltas);
                }
            }
        }
    }

    /// The identified grid over the original feature values.
    fn finish(self) -> GridTensor {
        let n = self.input.n;
        let p = self.columns.len();
        let mut splits = Vec::with_capacity(p);
        let mut intervals = Vec::with_capacity(p);
        let mut counts = Vec::with_capacity(p);
        let mut backbone = Vec::with_capacity(p);
        let mut tilt = Vec::with_capacity(p);
        for (column, input) in self.columns.into_iter().zip(&self.input.columns) {
            let values: Vec<f64> = column.boundaries.iter().map(|&k| input.values[k]).collect();
            let positions: Vec<usize> = std::iter::once(0)
                .chain(column.boundaries.iter().map(|&k| input.edges[k]))
                .chain(std::iter::once(n))
                .collect();
            let limits: Vec<f64> = std::iter::once(f64::NEG_INFINITY)
                .chain(values.iter().copied())
                .chain(std::iter::once(f64::INFINITY))
                .collect();
            counts.push(positions.windows(2).map(|pair| pair[1] - pair[0]).collect());
            intervals.push(limits.windows(2).map(|pair| (pair[0], pair[1])).collect());
            splits.push(values);
            backbone.push(column.backbone);
            tilt.push(column.tilt);
        }
        let (mut lambda_plus, mut lambda_minus) = self.lambda;
        l2_identify(
            &mut backbone,
            &mut tilt,
            &counts,
            &mut lambda_plus,
            &mut lambda_minus,
        );
        GridTensor::new_two_tensor(
            splits,
            counts,
            intervals,
            backbone,
            tilt,
            lambda_plus,
            lambda_minus,
        )
    }
}

/// `(1, 0)` for a nonnegative target, else the weighted mean positive and negative mass.
fn initial_lambda(target: &[f64], weight: &[f64], refinement: &RefinementStrategy) -> (f64, f64) {
    if target.iter().all(|&y| y >= 0.0) {
        return (1.0, 0.0);
    }
    let (mut total, mut positive, mut negative) = (0.0, 0.0, 0.0);
    for (&y, &weight) in target.iter().zip(weight) {
        let weight = weight * refinement.weight(y);
        total += weight;
        if y > 0.0 {
            positive += weight * y;
        } else {
            negative -= weight * y;
        }
    }
    let total = f64::max(total, EPS_LAMBDA);
    (
        (positive / total).max(EPS_LAMBDA),
        (negative / total).max(EPS_LAMBDA),
    )
}

/// Edges that leave at least `margin` rows before them, and `margin` rows but never fewer
/// than two after them.
fn open_edges(edges: &[usize], n: usize, margin: usize) -> Vec<u16> {
    edges
        .iter()
        .enumerate()
        .filter(|&(_, &position)| position >= margin && position + margin <= n && position + 1 < n)
        .map(|(edge, _)| edge as u16)
        .collect()
}

/// Close the open edge at `index` and the open edges reached from it through consecutive
/// positions fewer than `margin` rows away.
fn close_edges(open: &mut Vec<u16>, index: usize, edges: &[usize], margin: usize) {
    let position = |k: usize| edges[open[k] as usize];
    let split = position(index);
    let (mut first, mut last) = (index, index);
    while first > 0
        && position(first - 1) + 1 == position(first)
        && split - position(first - 1) < margin
    {
        first -= 1;
    }
    while last + 1 < open.len()
        && position(last) + 1 == position(last + 1)
        && position(last + 1) - split < margin
    {
        last += 1;
    }
    open.drain(first..=last);
}

#[cfg(test)]
mod tests {
    use ndarray::Array2;
    use rand::{rngs::StdRng, SeedableRng};

    use super::*;
    use crate::grid_tensor::{
        fit::{fit_initialized, initialize_weighted_state},
        params::{RefinementStrategyParamsBuilder, SplitStrategyParamsBuilder},
        GridTensorParamsBuilder,
    };
    use crate::stage_predictor::extract_two_tensor_predictions_unscaled;

    const N: usize = 1300;

    /// Four features, one constant and one with few distinct values, and a target with an
    /// interaction that changes sign unless `offset` lifts it.
    fn data(offset: f64) -> (Array2<f64>, Array1<f64>) {
        let x = Array2::from_shape_fn((N, 4), |(i, j)| match j {
            2 => 1.0,
            3 => (i % 5) as f64,
            _ => ((i * (389 + 206 * j)) % 1301) as f64 / 400.0 - 1.6,
        });
        let y = Array1::from_shape_fn(N, |i| {
            let noise = ((i * i * 31) % 101) as f64 / 200.0;
            x[[i, 0]] * x[[i, 1]].cos() + 0.3 * x[[i, 3]] + noise + offset
        });
        (x, y)
    }

    fn params(
        refinement: RefinementStrategyParamsBuilder,
        colsample: f64,
        margin: usize,
        bins: u16,
    ) -> GridTensorParams {
        GridTensorParamsBuilder::new()
            .n_iter(12)
            .max_bins(Some(bins))
            .split_strategy(
                SplitStrategyParamsBuilder::new()
                    .random_split()
                    .split_try(6)
                    .colsample_bysplit(colsample)
                    .min_interval_samples(margin)
                    .build(),
            )
            .refinement_strategy(refinement.build())
            .build()
    }

    fn assert_close(actual: &[Vec<f64>], expected: &[Vec<f64>]) {
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().flatten().zip(expected.iter().flatten()) {
            assert!(
                (actual - expected).abs() <= 1e-6 * expected.abs().max(1.0),
                "{actual} {expected}"
            );
        }
    }

    #[test]
    fn grids_equal_those_of_the_cached_candidate_fit() {
        let l2 = || {
            RefinementStrategyParamsBuilder::new()
                .l2()
                .alpha(0.01)
                .tilt_tau(0.01)
        };
        let huber = || {
            RefinementStrategyParamsBuilder::new()
                .huber()
                .alpha(0.01)
                .tilt_tau(0.01)
        };
        let resample = Array1::from_shape_fn(N, |i| ((i * 7) % 5 / 2) as f64);
        for offset in [-1.0, 10.0] {
            let (x, y) = data(offset);
            for params in [
                params(l2(), 1.0, 1, 4095),
                params(l2(), 0.5, 1, 64),
                params(l2(), 1.0, 40, 255),
                params(l2().update_clamp(0.2), 1.0, 1, 255),
                params(huber(), 1.0, 1, 255),
            ] {
                // Clamped growth toward a positive target saturates both sides of every split,
                // which ties the candidates and leaves the choice to rounding.
                let clamped = params.refinement_strategy_params.update_clamp.is_finite();
                if clamped && offset > 0.0 {
                    continue;
                }
                let prepared = PreparedInput::new(x.view(), params.max_bins);
                for weights in [None, Some(resample.view())] {
                    let (y, seed) = (y.view(), 11);
                    let actual = fit(
                        &prepared,
                        y,
                        weights,
                        &params,
                        &mut StdRng::seed_from_u64(seed),
                    );
                    let state =
                        initialize_weighted_state(x.view(), y, weights, &params, Some(&prepared));
                    let (_, expected) =
                        fit_initialized(state, &params, &mut StdRng::seed_from_u64(seed));
                    assert!(expected.splits.iter().any(|splits| !splits.is_empty()));
                    assert_eq!(actual.splits, expected.splits);
                    assert_eq!(actual.observation_counts, expected.observation_counts);
                    assert_eq!(actual.intervals, expected.intervals);
                    assert_close(&actual.backbone_values, &expected.backbone_values);
                    assert_close(&actual.tilt_values, &expected.tilt_values);
                    assert_close(
                        &[vec![actual.lambda_plus, actual.lambda_minus]],
                        &[vec![expected.lambda_plus, expected.lambda_minus]],
                    );
                    let rows = extract_two_tensor_predictions_unscaled(&expected, x.view());
                    let binned = prepared.binned_columns().branches(&expected);
                    assert_close(
                        &[binned.0.to_vec(), binned.1.to_vec()],
                        &[rows.0.to_vec(), rows.1.to_vec()],
                    );
                }
            }
        }
    }

    #[test]
    fn statistics_equal_their_sums_over_rows_for_multipliers_of_any_size() {
        let (x, y) = data(-1.0);
        let params = params(RefinementStrategyParamsBuilder::new().l2(), 1.0, 1, 255);
        let refinement = params.refinement_strategy_params.get_refinement_strategy();
        let prepared = PreparedInput::new(x.view(), params.max_bins);
        let mut grid = SampledGrid::new(
            prepared.binned_columns(),
            y.view(),
            None,
            &refinement,
            &params,
        );
        for (col, bins, ratios) in [
            (0, (0, 120, 254), [(1.5, 0.7), (0.9, 1.2)]),
            (1, (0, 200, 254), [(1e4, 1e-4), (1.0, 1.0)]),
            (0, (30, 60, 100), [(1e-5, 1e5), (1e3, 1e-3)]),
            (1, (0, 200, 254), [(1e-4, 1e4), (1.0, 1.0)]),
            (0, (0, 253, 254), [(1e6, 1e-3), (1e-6, 1e2)]),
        ] {
            grid.rescale_rows(col, bins, ratios, &refinement);
            for (column, row_bins) in grid.columns.iter().zip(&grid.row_bins) {
                if row_bins.is_empty() {
                    continue;
                }
                let mut expected = vec![[0.0; 5]; column.bins.len()];
                for (row, &bin) in row_bins.iter().enumerate() {
                    let row =
                        row_statistics(1.0, grid.target[row], grid.plus[row], grid.minus[row]);
                    // The target moments cancel across rows; compare against their magnitude.
                    add(&mut expected[bin as usize], &row.map(f64::abs));
                }
                let mut signed = vec![[0.0; 5]; column.bins.len()];
                for (row, &bin) in row_bins.iter().enumerate() {
                    add(
                        &mut signed[bin as usize],
                        &row_statistics(1.0, grid.target[row], grid.plus[row], grid.minus[row]),
                    );
                }
                for ((actual, signed), size) in column.bins.iter().zip(&signed).zip(&expected) {
                    for k in 0..5 {
                        assert!(
                            (actual[k] - signed[k]).abs() <= 1e-6 * size[k],
                            "{k}: {} {}",
                            actual[k],
                            signed[k]
                        );
                    }
                }
            }
        }
    }
}
