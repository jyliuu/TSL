use std::sync::{Arc, OnceLock};

use ndarray::ArrayView2;
#[cfg(feature = "use-rayon")]
use rayon::prelude::*;

use super::{
    histogram_binning::quantile_bin_edge_positions, sampled_fit::BinnedColumns, state::BinEdges,
};

/// Input-dependent ordering and candidate boundaries shared across boosting stages.
pub(crate) struct PreparedInput<'a> {
    x: ArrayView2<'a, f64>,
    max_bins: Option<u16>,
    pub(crate) sorted_indices: Vec<Vec<usize>>,
    pub(crate) sort_order: Vec<Vec<usize>>,
    pub(crate) bin_edges: BinEdges,
    pub(crate) bin_indices: Vec<Arc<[u16]>>,
    bin_ranks: OnceLock<Vec<Arc<[u16]>>>,
    binned_columns: OnceLock<BinnedColumns>,
}

impl<'a> PreparedInput<'a> {
    pub(crate) fn new(x: ArrayView2<'a, f64>, max_bins: Option<u16>) -> Self {
        let mut sorted_indices = Vec::with_capacity(x.ncols());
        let mut sort_order = Vec::with_capacity(x.ncols());
        let mut bin_edges = Vec::with_capacity(x.ncols());
        let mut bin_indices = Vec::with_capacity(x.ncols());
        let prepare = |col: usize| {
            let (indices, ranks) = sort_column(x, col);
            let edges = if let Some(bins) = max_bins.filter(|&bins| bins >= 2) {
                let values: Vec<_> = x.column(col).iter().copied().collect();
                quantile_bin_edge_positions(&indices, &values, bins as usize)
            } else {
                vec![]
            };
            let bins = super::histogram_binning::row_bin_indices(&indices, &edges);
            (indices, ranks, edges, bins)
        };
        #[cfg(feature = "use-rayon")]
        let columns: Vec<_> = (0..x.ncols()).into_par_iter().map(prepare).collect();
        #[cfg(not(feature = "use-rayon"))]
        let columns: Vec<_> = (0..x.ncols()).map(prepare).collect();
        for (indices, ranks, edges, bins) in columns {
            sorted_indices.push(indices);
            sort_order.push(ranks);
            bin_edges.push(edges);
            bin_indices.push(bins);
        }
        Self {
            x,
            max_bins,
            sorted_indices,
            sort_order,
            bin_edges,
            bin_indices,
            bin_ranks: OnceLock::new(),
            binned_columns: OnceLock::new(),
        }
    }

    /// Every feature's bins in each column's sorted-row order, built on first use.
    pub(crate) fn bin_ranks(&self) -> &[Arc<[u16]>] {
        self.bin_ranks.get_or_init(|| {
            super::histogram_binning::rank_ordered_bin_streams(
                &self.sorted_indices,
                &self.bin_indices,
                self.x.nrows(),
            )
        })
    }

    /// Candidate boundaries and row bins of every column, built on first use.
    pub(crate) fn binned_columns(&self) -> &BinnedColumns {
        self.binned_columns.get_or_init(|| {
            BinnedColumns::new(
                self.x,
                &self.sorted_indices,
                &self.bin_edges,
                &self.bin_indices,
            )
        })
    }

    pub(crate) fn assert_matches(&self, x: ArrayView2<f64>, max_bins: Option<u16>) {
        assert!(
            self.x.as_ptr() == x.as_ptr()
                && self.x.shape() == x.shape()
                && self.x.strides() == x.strides()
                && self.max_bins == max_bins,
            "Prepared input must belong to the same feature view and bin configuration"
        );
    }
}

/// Rows of column `col` in stable ascending order, and each row's rank in that order.
///
/// # Panics
/// If the column holds a NaN.
pub(crate) fn sort_column(x: ArrayView2<f64>, col: usize) -> (Vec<usize>, Vec<usize>) {
    let mut indices: Vec<_> = (0..x.nrows()).collect();
    let values: Vec<f64> = x.column(col).iter().copied().collect();
    indices.sort_by(|&a, &b| values[a].partial_cmp(&values[b]).unwrap());
    let mut ranks = vec![0; x.nrows()];
    for (rank, &row) in indices.iter().enumerate() {
        ranks[row] = rank;
    }
    (indices, ranks)
}
