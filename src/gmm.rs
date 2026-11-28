use crate::serialization::mat_serde;
use faer::{Mat, zip};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CovarianceType {
    Diagonal,
    Full,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct Component {
    /// Component mean vector of shape `[1 x p]`.
    #[serde(with = "mat_serde")]
    pub(crate) mu: Mat<f64>,
    /// Covariance matrix: `[1 x p]` variances for `Diagonal`, `[p x p]` for `Full`.
    #[serde(with = "mat_serde")]
    pub(crate) sigma: Mat<f64>,
    /// Cached precision (`1 / var` for `Diagonal`, `sigma^-1` or Cholesky factor for `Full`).
    #[serde(with = "mat_serde")]
    pub(crate) precision: Mat<f64>,
    /// Cached log-determinant `ln |Sigma_k|`.
    pub(crate) log_det: f64,
    /// Mixing weight `pi_k` in `(0, 1)`, summing to `1.0` across components.
    pub(crate) pi: f64,
}

impl Component {
    pub fn new(mu: Mat<f64>, sigma: Mat<f64>, precision: Mat<f64>, log_det: f64, pi: f64) -> Self {
        Self {
            mu,
            sigma,
            precision,
            log_det,
            pi,
        }
    }

    // Returns a row vector [1 x n]
    pub(crate) fn log_prob(&self, x: &Mat<f64>, cov_type: CovarianceType) -> Mat<f64> {
        let (n, p) = x.shape();
        let const_term = (p as f64) * (2.0 * PI).ln() + self.log_det;

        match cov_type {
            CovarianceType::Diagonal => {
                // `self.precision` is `[1 x p]` holding `1.0 / sigma_j^2`
                Mat::from_fn(1, n, |_, i| {
                    let mut mahal_sq = 0.0;
                    for j in 0..p {
                        let diff = x[(i, j)] - self.mu[(0, j)];
                        mahal_sq += diff * diff * self.precision[(0, j)];
                    }
                    -0.5 * (const_term + mahal_sq)
                })
            }
            CovarianceType::Full => {
                // `self.precision` is `[p x p]` holding `Sigma_k^-1`
                Mat::from_fn(1, n, |_, i| {
                    let mut mahal_sq = 0.0;
                    for r in 0..p {
                        let dr = x[(i, r)] - self.mu[(0, r)];
                        for c in 0..p {
                            let dc = x[(i, c)] - self.mu[(0, c)];
                            mahal_sq += dr * self.precision[(r, c)] * dc;
                        }
                    }
                    -0.5 * (const_term + mahal_sq)
                })
            }
        }
    }

    /// Updates `self.mu` (`[1 x p]`) from this component's `[1 x n]` posterior
    /// responsibility row `gamma_k` and the input data `x` (`[n x p]`).
    pub(crate) fn update_mu(&mut self, gamma_k: faer::RowRef<'_, f64>, x: &Mat<f64>) {
        let n_k: f64 = gamma_k.sum();
        if n_k <= f64::EPSILON {
            return;
        }

        // `gamma_k.as_mat()` is a `[1 x n]` `MatRef`, so `[1 x n] * [n x p]` yields `Mat<f64>`
        self.mu = (gamma_k.as_mat() * x) * (1.0 / n_k);
    }
}
