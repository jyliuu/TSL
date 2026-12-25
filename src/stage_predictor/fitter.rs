use ndarray::{ArrayView1, ArrayView2};
use rand::{Rng, SeedableRng};

use crate::{
    grid_tensor::{self, fit, sampled_fit, state::FittingState, GridTensor, GridTensorParams},
    logging::{self},
    stage_predictor::aggregate_bagged::{
        aggregate_bagged_two_tensor, aggregate_bagged_with_counts,
    },
    FitResult,
};

use super::params::StagePredictorParams;
use super::StagePredictor;

#[cfg(feature = "use-rayon")]
use rayon::prelude::*;

/// Fit one bag member; `fit_results` keeps its training evaluation.
#[allow(clippy::too_many_arguments)]
fn fit_grid_tensor_with_context<'a>(
    tree_id: usize,
    seed: u64,
    x: ArrayView2<'a, f64>,
    y: ArrayView1<'a, f64>,
    sample_weight: Option<ArrayView1<'a, f64>>,
    tg_params: &GridTensorParams,
    initial_state: Option<&FittingState<'a>>,
    prepared: Option<&grid_tensor::prepared_input::PreparedInput<'_>>,
    fit_results: bool,
) -> (Option<FitResult>, GridTensor) {
    logging::with_tree_id(tree_id, || {
        let mut thread_rng = rand::rngs::StdRng::seed_from_u64(seed);
        if let Some(prepared) =
            prepared.filter(|_| !fit_results && sampled_fit::supports(tg_params))
        {
            let grid = sampled_fit::fit(prepared, y, sample_weight, tg_params, &mut thread_rng);
            return (None, grid);
        }
        let state = match initial_state {
            Some(initial_state) => initial_state.clone(),
            None => fit::initialize_weighted_state(x, y, sample_weight, tg_params, prepared),
        };
        let state = fit::fit_structure(state, tg_params, &mut thread_rng);

        let (fit_res, tg) = if fit_results {
            let (fit_res, tg) = fit::finish_fit(state);
            logging::log_grid_error_fitted(fit_res.err, logging::GridErrorVariant::Train);
            (Some(fit_res), tg)
        } else {
            (None, fit::finish_grid(state))
        };
        log::debug!(
            "Fitted tree grid, lambda+: {:?}, lambda-: {:?}, error: {:?}",
            tg.lambda_plus,
            tg.lambda_minus,
            fit_res.as_ref().map(|fit_res| fit_res.err)
        );
        (fit_res, tg)
    })
}

pub fn fit_ensemble<R: Rng + ?Sized>(
    x: ArrayView2<f64>,
    y: ArrayView1<f64>,
    hyperparameters: &StagePredictorParams,
    rng: &mut R,
) -> (FitResult, StagePredictor) {
    fit_and_evaluate(x.view(), y.view(), None, hyperparameters, rng)
}

/// Fit one stage to the weighted squared error `Σᵢ sᵢ (yᵢ − f(xᵢ))²`.
pub fn fit_ensemble_weighted<R: Rng + ?Sized>(
    x: ArrayView2<f64>,
    y: ArrayView1<f64>,
    sample_weight: ArrayView1<f64>,
    hyperparameters: &StagePredictorParams,
    rng: &mut R,
) -> (FitResult, StagePredictor) {
    fit_and_evaluate(
        x.view(),
        y.view(),
        Some(sample_weight.view()),
        hyperparameters,
        rng,
    )
}

fn fit_and_evaluate<'a, R: Rng + ?Sized>(
    x: ArrayView2<'a, f64>,
    y: ArrayView1<'a, f64>,
    sample_weight: Option<ArrayView1<'a, f64>>,
    hyperparameters: &StagePredictorParams,
    rng: &mut R,
) -> (FitResult, StagePredictor) {
    let stage = fit_stage(x, y, sample_weight, hyperparameters, rng, None);
    (evaluate_stage(x, y, sample_weight, &stage), stage)
}

/// Fit one stage. Its training error is evaluated only when logging reports it.
pub(crate) fn fit_stage<'a, R: Rng + ?Sized>(
    x: ArrayView2<'a, f64>,
    y: ArrayView1<'a, f64>,
    sample_weight: Option<ArrayView1<'a, f64>>,
    hyperparameters: &StagePredictorParams,
    rng: &mut R,
    prepared: Option<&grid_tensor::prepared_input::PreparedInput<'_>>,
) -> StagePredictor {
    let grid_tensors =
        fit_grid_bag_with_input(x, y, sample_weight, hyperparameters, rng, prepared, false)
            .into_iter()
            .map(|(_, grid)| grid)
            .collect();
    let columns = prepared
        .filter(|_| sampled_fit::supports(&hyperparameters.tg_params))
        .map(|prepared| prepared.binned_columns());
    let stage = combine_fitted_grids(x, columns, hyperparameters, grid_tensors);
    if logging::is_logging_enabled() {
        let fit = evaluate_stage(x, y, sample_weight, &stage);
        logging::log_grid_error_combined(fit.err, logging::GridErrorVariant::Train);
    }
    stage
}

/// Fit the ordered bag and retain each grid's normalized training predictions.
pub fn fit_grid_bag<R: Rng + ?Sized>(
    x: ArrayView2<f64>,
    y: ArrayView1<f64>,
    hyperparameters: &StagePredictorParams,
    rng: &mut R,
) -> Vec<(FitResult, GridTensor)> {
    fit_grid_bag_with_input(x.view(), y.view(), None, hyperparameters, rng, None, true)
        .into_iter()
        .map(|(fit, grid)| (fit.expect("bag members keep their fit results"), grid))
        .collect()
}

/// Fit the bag; `fit_results` keeps each member's training evaluation, which the
/// ensemble path does not consume.
fn fit_grid_bag_with_input<'a, R: Rng + ?Sized>(
    x: ArrayView2<'a, f64>,
    y: ArrayView1<'a, f64>,
    sample_weight: Option<ArrayView1<'a, f64>>,
    hyperparameters: &StagePredictorParams,
    rng: &mut R,
    prepared: Option<&grid_tensor::prepared_input::PreparedInput<'_>>,
    fit_results: bool,
) -> Vec<(Option<FitResult>, GridTensor)> {
    let StagePredictorParams {
        n_trees,
        tg_params,
        consensus,
        bootstrap,
        ..
    } = hyperparameters;

    // Each member's training evaluation is kept when a caller asks for it or when logging
    // reports it; otherwise the member only yields its identified grid.
    let fit_results = fit_results || logging::is_logging_enabled();
    let epoch_opt = logging::current_epoch();
    let seeds: Vec<u64> = (0..*n_trees).map(|_| rng.gen()).collect();
    if *bootstrap && *n_trees > 1 && *consensus == 0.0 {
        let bag = BootstrapBag {
            x,
            y,
            sample_weight,
            tg_params,
            fit_results,
        };
        // Bootstrap members share the sort orders and binning of the rows, not their weights.
        return match prepared {
            Some(prepared) => bag.fit(&seeds, epoch_opt, prepared),
            None => {
                let prepared =
                    grid_tensor::prepared_input::PreparedInput::new(x, tg_params.max_bins);
                bag.fit(&seeds, epoch_opt, &prepared)
            }
        };
    }
    let sampled = prepared.is_some() && !fit_results && sampled_fit::supports(tg_params);
    let consensus_bag = *consensus > 0.0 && *n_trees > 1;
    let share_state = *n_trees > 1 && !logging::is_logging_enabled();
    let initial_state = if share_state && (consensus_bag || !sampled) {
        Some(grid_tensor::fit::initialize_weighted_state(
            x,
            y,
            sample_weight,
            tg_params,
            prepared,
        ))
    } else {
        None
    };

    if consensus_bag {
        return super::consensus::fit_consensus_bag(
            x,
            y,
            sample_weight,
            hyperparameters,
            &seeds,
            initial_state.as_ref(),
            prepared,
            epoch_opt,
            fit_results,
        );
    }

    let fit_member = |tree_id: usize, seed: u64| {
        fit_grid_tensor_with_context(
            tree_id,
            seed,
            x,
            y,
            sample_weight,
            tg_params,
            initial_state.as_ref(),
            prepared,
            fit_results,
        )
    };
    let fitted_grids = fit_members(&seeds, epoch_opt, fit_member);
    drop(initial_state);
    fitted_grids
}

/// Fit one member per seed, in parallel with the `use-rayon` feature.
fn fit_members<F>(
    seeds: &[u64],
    epoch_opt: Option<usize>,
    fit_member: F,
) -> Vec<(Option<FitResult>, GridTensor)>
where
    F: Fn(usize, u64) -> (Option<FitResult>, GridTensor) + Sync,
{
    #[cfg(not(feature = "use-rayon"))]
    {
        let _ = epoch_opt;
        seeds
            .iter()
            .enumerate()
            .map(|(tree_id, &seed)| fit_member(tree_id, seed))
            .collect()
    }

    // Rayon workers carry no logging context, so each member re-enters the epoch.
    #[cfg(feature = "use-rayon")]
    seeds
        .par_iter()
        .enumerate()
        .map(|(tree_id, &seed)| match epoch_opt {
            Some(epoch) => logging::with_epoch(epoch, || fit_member(tree_id, seed)),
            None => fit_member(tree_id, seed),
        })
        .collect()
}

/// The rows and settings shared by the members of a bootstrap bag.
struct BootstrapBag<'a, 'p> {
    x: ArrayView2<'a, f64>,
    y: ArrayView1<'a, f64>,
    sample_weight: Option<ArrayView1<'a, f64>>,
    tg_params: &'p GridTensorParams,
    fit_results: bool,
}

impl BootstrapBag<'_, '_> {
    /// Fit one member per seed, each to its own bootstrap resample of the rows.
    fn fit(
        &self,
        seeds: &[u64],
        epoch_opt: Option<usize>,
        prepared: &grid_tensor::prepared_input::PreparedInput<'_>,
    ) -> Vec<(Option<FitResult>, GridTensor)> {
        fit_members(seeds, epoch_opt, |tree_id, seed| {
            let weights = bootstrap_weights(seed, self.sample_weight, self.x.nrows());
            fit_grid_tensor_with_context(
                tree_id,
                seed,
                self.x.view(),
                self.y.view(),
                Some(weights.view()),
                self.tg_params,
                None,
                Some(prepared),
                self.fit_results,
            )
        })
    }
}

/// Bootstrap weights of one member: each row's sample weight times the number of times it
/// is drawn in `n` uniform draws with replacement, from a stream derived from `seed`.
fn bootstrap_weights(
    seed: u64,
    sample_weight: Option<ArrayView1<f64>>,
    n: usize,
) -> ndarray::Array1<f64> {
    const BOOTSTRAP_STREAM: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed ^ BOOTSTRAP_STREAM);
    let mut weights = ndarray::Array1::<f64>::zeros(n);
    for _ in 0..n {
        weights[rng.gen_range(0..n)] += 1.0;
    }
    if let Some(sample_weight) = sample_weight {
        weights *= &sample_weight;
    }
    weights
}

/// Aggregate the bag into its stage; `columns` holds the bins of `x` when every grid splits
/// at their edges.
fn combine_fitted_grids(
    x: ArrayView2<f64>,
    columns: Option<&sampled_fit::BinnedColumns>,
    hyperparameters: &StagePredictorParams,
    grid_tensors: Vec<GridTensor>,
) -> StagePredictor {
    let StagePredictorParams {
        similarity_threshold,
        aggregation_method,
        ..
    } = hyperparameters;

    let trim_percentage = 1.0 - *similarity_threshold;
    log::info!(
        "Using bagged two-tensor aggregation with similarity_threshold={}, trim_percentage={}",
        similarity_threshold,
        trim_percentage
    );

    let primary_grid_tensor = match columns {
        Some(columns) => {
            aggregate_bagged_with_counts(&grid_tensors, trim_percentage, |axis, splits| {
                columns.observation_counts(axis, splits)
            })
        }
        None => aggregate_bagged_two_tensor(&grid_tensors, x.view(), trim_percentage),
    };

    let candidate_indices: Vec<usize> = (0..grid_tensors.len()).collect();

    StagePredictor::new_ensemble(
        grid_tensors,
        primary_grid_tensor,
        candidate_indices,
        aggregation_method.clone(),
    )
}

fn evaluate_stage(
    x: ArrayView2<f64>,
    y: ArrayView1<f64>,
    sample_weight: Option<ArrayView1<f64>>,
    tgf: &StagePredictor,
) -> FitResult {
    let preds = tgf.predict(x);
    log::debug!("Combined preds mean: {:?}", preds.mean());

    let residuals = &y - &preds;
    let err = crate::weighted_mean_squared_error(residuals.view(), sample_weight);
    log::info!(
        "Combined tree grid error: {:?}, lambda+: {:?}, lambda-: {:?}",
        err,
        tgf.primary_grid_tensor.lambda_plus,
        tgf.primary_grid_tensor.lambda_minus
    );

    FitResult {
        err,
        residuals: residuals.to_owned(),
        y_hat: preds,
    }
}
