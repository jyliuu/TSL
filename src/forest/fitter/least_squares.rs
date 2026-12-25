//! Least squares over a design that gains columns stage by stage.

use nalgebra::{DMatrix, DVector};
use ndarray::{Array1, ArrayView1, ArrayViewMut1};

/// Orthogonal factorization `X = Q R` of a growing design, with the target's projection.
///
/// A new column costs one pass over the columns before it, and a solve works on the small
/// triangular factor only.
pub(super) struct GrowingLeastSquares {
    target: Array1<f64>,
    root_weight: Option<Array1<f64>>,
    /// Orthonormal columns; a column that depends on earlier ones is zero.
    basis: Vec<Array1<f64>>,
    /// Column `j` of `R`, of length `j + 1`.
    factor: Vec<Vec<f64>>,
    projection: Vec<f64>,
}

impl GrowingLeastSquares {
    /// Least squares on `target` that weighs row `i` by `sample_weight[i]`.
    pub(super) fn new(target: ArrayView1<f64>, sample_weight: Option<ArrayView1<f64>>) -> Self {
        let root_weight = sample_weight.map(|weight| weight.mapv(f64::sqrt));
        let mut target = target.to_owned();
        if let Some(root) = &root_weight {
            target *= root;
        }
        Self {
            target,
            root_weight,
            basis: Vec::new(),
            factor: Vec::new(),
            projection: Vec::new(),
        }
    }

    pub(super) fn push(&mut self, column: ArrayView1<f64>) {
        let mut residual = column.to_owned();
        if let Some(root) = &self.root_weight {
            residual *= root;
        }
        let norm = dot(residual.view(), residual.view()).sqrt();
        let mut coefficients = vec![0.0; self.basis.len() + 1];
        // The second pass removes the rounding error the first leaves along the basis.
        for _ in 0..2 {
            for (coefficient, direction) in coefficients.iter_mut().zip(&self.basis) {
                let along = dot(direction.view(), residual.view());
                subtract(residual.view_mut(), along, direction.view());
                *coefficient += along;
            }
        }
        let remainder = dot(residual.view(), residual.view()).sqrt();
        if remainder > norm * residual.len() as f64 * f64::EPSILON {
            residual /= remainder;
            coefficients[self.basis.len()] = remainder;
        } else {
            residual.fill(0.0);
        }
        self.projection
            .push(dot(residual.view(), self.target.view()));
        self.basis.push(residual);
        self.factor.push(coefficients);
    }

    /// Minimum-norm least-squares coefficients of the columns.
    ///
    /// `R` has the singular values of the design. Those at or below `σ_max · max(n, k) · ε`
    /// are treated as zero, so near-collinear stages yield the pseudo-inverse solution.
    /// Returns `None` when the decomposition fails.
    pub(super) fn solve(&self) -> Option<Array1<f64>> {
        let k = self.factor.len();
        let factor = DMatrix::from_fn(k, k, |row, col| {
            self.factor[col].get(row).copied().unwrap_or(0.0)
        });
        if factor.iter().any(|value| !value.is_finite()) {
            return None;
        }
        let svd = factor.svd(true, true);
        let largest = svd.singular_values.iter().copied().fold(0.0_f64, f64::max);
        let cutoff = largest * (self.target.len().max(k) as f64) * f64::EPSILON;
        let solution = svd
            .solve(&DVector::from_column_slice(&self.projection), cutoff)
            .ok()?;
        Some(Array1::from_iter(solution.iter().copied()))
    }
}

fn dot(a: ArrayView1<f64>, b: ArrayView1<f64>) -> f64 {
    a.dot(&b)
}

fn subtract(mut target: ArrayViewMut1<f64>, scale: f64, direction: ArrayView1<f64>) {
    target.scaled_add(-scale, &direction);
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    fn design() -> Array2<f64> {
        Array2::from_shape_fn((40, 4), |(i, j)| {
            ((i * (j + 3)) % 17) as f64 / 5.0 - j as f64 * 0.3
        })
    }

    fn target() -> Array1<f64> {
        Array1::from_shape_fn(40, |i| ((i * i) % 23) as f64 / 7.0 - 1.0)
    }

    fn solve(x: &Array2<f64>, y: &Array1<f64>, weight: Option<&Array1<f64>>) -> Array1<f64> {
        let mut system = GrowingLeastSquares::new(y.view(), weight.map(|w| w.view()));
        for column in x.columns() {
            system.push(column);
        }
        system.solve().unwrap()
    }

    /// The weighted residual is orthogonal to every column at the least-squares solution.
    fn assert_stationary(x: &Array2<f64>, y: &Array1<f64>, weight: &Array1<f64>, w: &Array1<f64>) {
        let gradient = x.t().dot(&((y - &x.dot(w)) * weight));
        assert!(gradient.iter().all(|g| g.abs() < 1e-9), "{gradient}");
    }

    #[test]
    fn coefficients_minimize_the_weighted_squared_error() {
        let (x, y) = (design(), target());
        assert_stationary(&x, &y, &Array1::ones(40), &solve(&x, &y, None));
        let weight = Array1::from_shape_fn(40, |i| (i % 4) as f64);
        assert_stationary(&x, &y, &weight, &solve(&x, &y, Some(&weight)));
    }

    #[test]
    fn repeated_columns_share_their_coefficient() {
        let (x, y) = (design(), target());
        let expected = solve(&x, &y, None);
        let mut repeated = Array2::zeros((40, 6));
        for (slot, source) in [0, 1, 2, 3, 1, 1].into_iter().enumerate() {
            repeated.column_mut(slot).assign(&x.column(source));
        }
        let actual = solve(&repeated, &y, None);
        for (slot, source, share) in [(0, 0, 1.0), (1, 1, 3.0), (4, 1, 3.0), (5, 1, 3.0)] {
            assert!((actual[slot] * share - expected[source]).abs() < 1e-9);
        }
    }

    #[test]
    fn a_zero_design_keeps_zero_coefficients() {
        let actual = solve(&Array2::zeros((40, 2)), &target(), None);
        assert_eq!(actual, Array1::<f64>::zeros(2));
    }
}
