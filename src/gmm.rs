use crate::serialization::mat_serde;
use faer::Mat;
use faer::linalg::solvers::DenseSolveCore;
use rand::distr::{Distribution, weighted::WeightedIndex};
use rand::prelude::*;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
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

    pub(crate) fn set_covariance(
        &mut self,
        sigma: Mat<f64>,
        cov_type: CovarianceType,
        reg_covar: f64,
    ) {
        let p = self.mu.ncols();

        match cov_type {
            CovarianceType::Diagonal => {
                debug_assert_eq!(sigma.shape(), (1, p));
                let mut log_det = 0.0;
                let mut reg_sigma = Mat::<f64>::zeros(1, p);
                let mut precision = Mat::<f64>::zeros(1, p);

                for j in 0..p {
                    let var = sigma[(0, j)].max(reg_covar);
                    reg_sigma[(0, j)] = var;
                    precision[(0, j)] = 1.0 / var;
                    log_det += var.ln();
                }

                self.sigma = reg_sigma;
                self.precision = precision;
                self.log_det = log_det;
            }
            CovarianceType::Full => {
                debug_assert_eq!(sigma.shape(), (p, p));
                let mut reg_sigma = sigma;
                for j in 0..p {
                    reg_sigma[(j, j)] += reg_covar;
                }

                // Cholesky decomposition: Sigma = L * L^T
                let llt = reg_sigma
                    .llt(faer::Side::Lower)
                    .expect("Regularized covariance matrix must be positive definite");
                let l = llt.L();

                // ln |Sigma| = 2 * sum_j ln(L_jj)
                let mut log_det = 0.0;
                for j in 0..p {
                    log_det += 2.0 * l[(j, j)].ln();
                }

                // Solve Sigma * Precision = I -> Precision = Sigma^-1
                let precision = llt.inverse();

                self.sigma = reg_sigma;
                self.precision = precision;
                self.log_det = log_det;
            }
        }
    }

    /// The function calculates the log likelihood for each point in the dataset for the specific component.
    /// Returns a row vector [1 x n].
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
    /// The parameter gamma_k is a row of the responsibility matrix corresponds to
    /// the responsibilities of this component his a row vector [1xn].
    pub(crate) fn m_step(
        &mut self,
        gamma_k: faer::RowRef<'_, f64>,
        x: &Mat<f64>,
        cov_type: CovarianceType,
        reg_covar: f64,
    ) {
        let (n, p) = x.shape();
        let n_k: f64 = gamma_k.sum();

        if n_k <= f64::EPSILON {
            return;
        }

        let inv_nk = 1.0 / n_k;

        // Update mixing weight (prior)
        self.pi = n_k / (n as f64);

        // Update mean vector: [1 x n] * [n x p] -> [1 x p]
        self.mu = (gamma_k.as_mat() * x) * inv_nk;

        // Update covariance matrix using the newly updated `self.mu`.
        // If the covariance matrix is a diagonal then we compute a [1xp] row vector.
        // If the covariance is full we compute a [pxp] vector.
        let new_sigma = match cov_type {
            //For each feature j
            CovarianceType::Diagonal => Mat::from_fn(1, p, |_, j| {
                //Take the mean value for the pth dimension of the
                let mu_j = self.mu[(0, j)];
                let mut weighted_sq = 0.0;
                for i in 0..n {
                    let diff = x[(i, j)] - mu_j;
                    weighted_sq += gamma_k[i] * diff * diff;
                }
                weighted_sq * inv_nk
            }),
            CovarianceType::Full => {
                let weighted_centered = Mat::from_fn(n, p, |i, j| {
                    gamma_k[i].sqrt() * (x[(i, j)] - self.mu[(0, j)])
                });
                (weighted_centered.transpose() * &weighted_centered) * inv_nk
            }
        };

        // 4. Apply `reg_covar` floor and refresh cached `precision` and `log_det`
        self.set_covariance(new_sigma, cov_type, reg_covar);
    }
}

pub struct GaussianMixtureModel {
    components: Vec<Component>,
    cov_type: CovarianceType,
    history: Vec<f64>,
}

impl GaussianMixtureModel {
    /// The function is used to initialize:
    /// 1. The prior probability of rach component.
    /// 2. The mean vector mu of each component.
    /// 3. The covariance sigma of each component.
    ///
    fn init(
        x: &Mat<f64>,
        k: usize,
        reg_covar: f64,
        cov_type: CovarianceType,
        history: Vec<f64>,
    ) -> Self {
        let (n, p) = x.shape();
        assert!(k > 0 && k <= n, "k must be in 1..=n");

        // Shuffle the indexes. The reason is that the mean of each component will be
        // initialized to a radnom vector from the input matrix.
        let mut rng = rand::rng();
        let mut indexes: Vec<usize> = (0..n).collect();
        indexes.shuffle(&mut rng);

        // Calculate the column variances. This returns a column vector [1 x p] where each
        // value in the vector is the variance of the corresponding column.
        let global_var = crate::utils::column_variances(x);

        // The prior is initialized to be equal to 1/K, where K is the number of components in the mix.
        // This is a uniform prior.
        let init_pi = 1.0 / (k as f64);
        let mut components = Vec::with_capacity(k);

        for &sample_idx in indexes.iter().take(k) {
            let mu = Mat::from_fn(1, p, |_, j| x[(sample_idx, j)]);

            let init_sigma = match cov_type {
                CovarianceType::Diagonal => global_var.clone(),
                CovarianceType::Full => {
                    // Start as diagonal matrix of feature variances; M-step learns off-diagonals
                    Mat::from_fn(p, p, |r, c| if r == c { global_var[(0, r)] } else { 0.0 })
                }
            };

            let mut comp = Component {
                mu,
                sigma: Mat::zeros(0, 0),
                precision: Mat::zeros(0, 0),
                log_det: 0.0,
                pi: init_pi,
            };
            comp.set_covariance(init_sigma, cov_type, reg_covar);
            components.push(comp);
        }

        GaussianMixtureModel {
            components,
            cov_type,
            history,
        }
    }

    /// Runs the Expectation (E) step on input data `x` (`[n x p]`).
    /// The function returns a tuple. The first element of the tuple is a matrix that
    /// consists of the responsibility for each pattern per component. The second element
    /// of the tuple is the total log probability of obsering the whole dataset
    /// and this should increase during the expectation maximization process and
    /// can be used as a convergence criterion.
    ///
    /// Returns `(gamma, log_likelihood)` where:
    /// - `gamma` is a `[K x n]` matrix of posterior responsibilities (`gamma[(k, i)] = P(z_i = k | x_i)`),
    ///   with each column summing to `1.0`.
    /// - `log_likelihood` is the total marginal log-likelihood `sum_i ln P(x_i)`
    ///
    pub(crate) fn e_step(&self, x: &Mat<f64>) -> (Mat<f64>, f64) {
        let n = x.nrows();
        let k = self.components.len();

        //This is waht will be returned: a matrix [Kxn] where each row corresponds to a
        //component and each column has the value for the responsibility (posterior) for the ith input pattern x
        let mut gamma = Mat::<f64>::zeros(k, n);
        self.components.iter().enumerate().for_each(|(c, comp)| {
            let log_prior = comp.pi.max(f64::EPSILON).ln();
            //Returns the log likelihood for the given component for each pattern. This is fo
            //dimenstion [1xn]
            let log_lik = comp.log_prob(x, self.cov_type);
            for i in 0..n {
                //Calculate the nominator of the log responsibility.
                gamma[(c, i)] = log_prior + log_lik[(0, i)];
            }
        });

        //We now need to calculate the denominator
        let mut total_log_likelihood = 0.0;
        for i in 0..n {
            let mut max_log = f64::NEG_INFINITY;
            for c in 0..k {
                if gamma[(c, i)] > max_log {
                    max_log = gamma[(c, i)];
                }
            }

            let mut sum_exp = 0.0;
            for c in 0..k {
                sum_exp += (gamma[(c, i)] - max_log).exp();
            }

            let log_denom = max_log + sum_exp.ln();
            total_log_likelihood += log_denom;

            // Convert log-responsibility -> responsibility in [0, 1]
            // The gamm return is the posterior responsibility.
            for c in 0..k {
                gamma[(c, i)] = (gamma[(c, i)] - log_denom).exp();
            }
        }

        (gamma, total_log_likelihood)
    }

    /// The mu step is handed the posterior responsibility and
    /// it uses it to update the parameters of each mixing component.
    /// The gamma has shape [Kxn], in other words each row corresponds
    /// to the responsibility of a single component across all the values.
    /// The function
    fn m_step(&mut self, gamma: &Mat<f64>, x: &Mat<f64>, reg_covar: f64) {
        let cov_type = self.cov_type;
        self.components
            .par_iter_mut()
            .enumerate()
            .for_each(|(c, comp)| {
                comp.m_step(gamma.row(c), x, cov_type, reg_covar);
            });
    }

    pub fn fit(
        k: usize,
        cov_type: CovarianceType,
        x: &Mat<f64>,
        max_iter: usize,
        tol: f64,
        reg_covar: f64,
    ) -> Self {
        let (n, _p) = x.shape();
        assert!(k > 0 && k <= n, "k must be in 1..=n");
        let reg_covar = reg_covar.max(1e-12);

        let history = Vec::with_capacity(max_iter);
        let mut model = Self::init(x, k, reg_covar, cov_type, history);

        let mut prev_ll = f64::NEG_INFINITY;

        for _ in 0..max_iter {
            let (gamma, log_likelihood) = model.e_step(x);
            model.history.push(log_likelihood);

            if (log_likelihood - prev_ll).abs() < tol {
                break;
            }
            prev_ll = log_likelihood;

            model.m_step(&gamma, x, reg_covar);
        }

        model
    }

    /// Computes the total marginal log-likelihood of the dataset `x` (`[n x p]`)
    /// under the current Gaussian Mixture Model parameters:
    ///
    /// $$\mathcal{L}(\theta \mid X) = \sum_{i=1}^n \ln \left( \sum_{k=1}^K \pi_k \, \mathcal{N}(\mathbf{x}_i \mid \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k) \right)$$
    ///
    /// Unlike distortion-based models (`FuzzyMeans`, `PossibilisticMeans`, `SubspaceKMeans`)
    /// that minimize a cost objective, EM maximizes this log-likelihood (so higher values
    /// indicate a better fit, increasing monotonically across training iterations).
    ///
    /// # Arguments
    /// - `x`: Input data matrix of shape `(n, p)`.
    ///
    /// # Returns
    /// The total observed log-likelihood across all `n` samples.
    pub fn objective(&self, x: &Mat<f64>) -> f64 {
        assert!(
            !self.components.is_empty(),
            "Model must be fitted before calling objective()"
        );
        let (_gamma, log_likelihood) = self.e_step(x);
        log_likelihood
    }

    /// Predicts hard component assignments (`0..k`) for each row in `x` (`[n x p]`)
    /// by taking the component with maximum posterior responsibility.
    pub fn predict_hard(&self, x: &Mat<f64>) -> Vec<usize> {
        let (gamma, _) = self.e_step(x); // [k x n]
        let (k, n) = gamma.shape();

        (0..n)
            .map(|i| {
                let mut best_c = 0;
                let mut best_val = f64::NEG_INFINITY;
                for c in 0..k {
                    let val = gamma[(c, i)];
                    if val > best_val {
                        best_val = val;
                        best_c = c;
                    }
                }
                best_c
            })
            .collect()
    }

    pub fn get_history(&self) -> &[f64] {
        &self.history
    }

    pub fn get_members(&self, x: &Mat<f64>, cluster_id: usize) -> Vec<usize> {
        assert!(
            cluster_id < self.components.len(),
            "cluster_id {} out of bounds for {} components",
            cluster_id,
            self.components.len()
        );

        self.predict_hard(x)
            .into_iter()
            .enumerate()
            .filter_map(|(idx, cid)| if cid == cluster_id { Some(idx) } else { None })
            .collect()
    }

    /// Generates `n_samples` synthetic data points from the learned mixture distribution.
    ///
    /// Returns `(samples, labels)` where:
    /// - `samples` has shape `[n_samples x p]`,
    /// - `labels` contains the generating component index `0..k` for each sample.
    pub fn sample(&self, n_samples: usize) -> (Mat<f64>, Vec<usize>) {
        assert!(
            !self.components.is_empty(),
            "Model must be fitted before sampling"
        );
        let p = self.components[0].mu.ncols();
        let mut rng = rand::rng();

        // 1. Build categorical sampler over component mixing weights `pi_k`
        let weights: Vec<f64> = self.components.iter().map(|c| c.pi.max(0.0)).collect();
        let cat_dist = WeightedIndex::new(&weights)
            .expect("Component mixing weights must be non-negative and sum to > 0");

        // Precompute Cholesky factors `L_k` (`Sigma_k = L_k * L_k^T`) for `Full` mode
        let cholesky_factors: Vec<Option<Mat<f64>>> = self
            .components
            .iter()
            .map(|comp| match self.cov_type {
                CovarianceType::Diagonal => None,
                CovarianceType::Full => {
                    let llt = comp
                        .sigma
                        .llt(faer::Side::Lower)
                        .expect("Component covariance must be positive definite");
                    Some(llt.L().to_owned())
                }
            })
            .collect();

        let mut samples = Mat::<f64>::zeros(n_samples, p);
        let mut labels = Vec::with_capacity(n_samples);

        for i in 0..n_samples {
            // draw component k ~ Categorical(pi)
            let k = cat_dist.sample(&mut rng);
            labels.push(k);
            let comp = &self.components[k];

            // draw standard normal noise z ~ N(0, I_p)
            let z: Vec<f64> = (0..p)
                .map(|_| crate::utils::sample_standard_normal(&mut rng))
                .collect();

            match self.cov_type {
                CovarianceType::Diagonal => {
                    for j in 0..p {
                        let std_j = comp.sigma[(0, j)].sqrt();
                        samples[(i, j)] = comp.mu[(0, j)] + std_j * z[j];
                    }
                }
                CovarianceType::Full => {
                    let l = cholesky_factors[k].as_ref().unwrap();
                    // x = mu_k + z * L^T  =>  x_j = mu_kj + sum_{r <= j} L_{jr} * z_r
                    for j in 0..p {
                        let mut dot = 0.0;
                        for r in 0..=j {
                            dot += l[(j, r)] * z[r];
                        }
                        samples[(i, j)] = comp.mu[(0, j)] + dot;
                    }
                }
            }
        }

        (samples, labels)
    }

    pub fn infer_classes(
        &self,
        x: &Mat<f64>,
        class_labels: &HashMap<String, Vec<usize>>,
    ) -> HashMap<usize, String> {
        let memberships = self.predict_hard(x);
        let memberships = memberships.into_iter().enumerate().fold(
            HashMap::<usize, Vec<usize>>::new(),
            |mut acc, (idx, cluster_idx)| {
                if acc.get(&cluster_idx).is_some() {
                    acc.get_mut(&cluster_idx).unwrap().push(idx);
                } else {
                    acc.insert(cluster_idx, vec![idx]);
                }

                acc
            },
        );

        let mut cluster_labels: HashMap<usize, String> = HashMap::new();
        for (cluster_label, cluster_indexes) in &memberships {
            if cluster_labels.contains_key(&cluster_label) {
                continue;
            } else {
                let mut max_similarity = 0.0;
                let mut max_class_label = String::default();
                for (class_label, class_indexes) in class_labels {
                    let similarity = crate::metrics::hard_cluster_cosine_similarity(
                        &cluster_indexes,
                        &class_indexes,
                    );
                    if similarity > max_similarity {
                        max_similarity = similarity;
                        max_class_label = class_label.clone();
                    }
                }
                cluster_labels.insert(*cluster_label, max_class_label);
            }
        }

        cluster_labels
    }
}
