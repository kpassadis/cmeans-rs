use crate::serialization::option_mat_serde;
use crate::utils::{Axis, Cmp, which};
use faer::Mat;
use rand::prelude::*;
use serde::{Deserialize, Serialize};

/// Hard subspace clustering model based on the Subspace K-Means variant.
///
/// The model stores both the hyperparameters used for training and the learned
/// clustering state after fitting.
///
/// # Fields
///
/// - `c`: Number of clusters.
/// - `alpha`: Subspace weighting exponent. Must be greater than `1.0`.
/// - `epsilon`: Small positive constant used for numerical stability.
/// - `weights`: Learned feature-weight matrix of shape `(c, p)`, where `p` is
///    the number of input features. Each row contains the feature weights of one cluster.
/// - `centers`: Learned cluster-center matrix of shape `(c, p)`.
/// - `members`: Hard cluster assignments for the training points. If present,
///   `members[i]` is the cluster index assigned to input point `i`, so each value belongs to `{0, ..., c - 1}`.
/// - `progress`: Objective-function value at each training iteration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubspaceKMeans {
    c: usize,
    alpha: f64,
    epsilon: f64,
    #[serde(with = "option_mat_serde")]
    weights: Option<Mat<f64>>,
    #[serde(with = "option_mat_serde")]
    pub(crate) centers: Option<Mat<f64>>,
    members: Option<Vec<usize>>,
    progress: Vec<f64>,
}

impl SubspaceKMeans {
    /// Internal constructor used in the fit function to initialize the hyperparameters of a model.
    fn new(c: usize, alpha: f64, epsilon: f64) -> Self {
        assert!(c > 0, "c must be > 0");
        assert!(alpha > 1.0, "alpha must be > 1.0");
        let epsilon = epsilon.max(1e-12);
        Self {
            c,
            alpha,
            epsilon,
            weights: None,
            centers: None,
            members: None,
            progress: vec![],
        }
    }

    /// Returns a reference to the the scores that the objective value that were recorded
    /// during the training process.
    pub fn get_progress<'a>(&'a self) -> &'a Vec<f64> {
        let progress = self.progress.as_ref();
        progress
    }

    /// Returns a reference to the weight matrix.
    pub fn get_weights<'a>(&'a self) -> &'a Mat<f64> {
        let weights = self
            .weights
            .as_ref()
            .expect("model has not been initialized");
        weights
    }

    /// Returns a reference to the cluster-center matrix.
    pub fn get_centers<'a>(&'a self) -> &'a Mat<f64> {
        self.centers
            .as_ref()
            .expect("model has not been initialized")
    }

    /// Computes soft cluster affinities of shape `(n, c)` from subspace-weighted
    /// squared distances via row-normalized RBF softmax:
    /// `p[i, k] = exp(-d[k, i]) / sum_l exp(-d[l, i])`.
    pub fn predict_proba(&self, x: &Mat<f64>) -> Mat<f64> {
        let weights = self.get_weights();
        let dists = self.weighted_distances(x, weights); // [c x n]
        let (c, n) = dists.shape();

        let mut probs = Mat::<f64>::zeros(n, c);
        for i in 0..n {
            // Log-sum-exp shift for numerical stability on large distances
            let mut max_neg_d = f64::NEG_INFINITY;
            for k in 0..c {
                let neg_d = -dists[(k, i)];
                if neg_d > max_neg_d {
                    max_neg_d = neg_d;
                }
            }

            let mut sum_exp = 0.0;
            for k in 0..c {
                let e = (-dists[(k, i)] - max_neg_d).exp();
                probs[(i, k)] = e;
                sum_exp += e;
            }

            let inv_sum = 1.0 / sum_exp;
            for k in 0..c {
                probs[(i, k)] *= inv_sum;
            }
        }
        probs
    }

    /// Returns a reference to an index vector where each position of the vector is assigned a discrete value in the set {0,...c-1}
    pub fn get_cluster_members(&self) -> &[usize] {
        self.members
            .as_ref()
            .expect("model has not been initialized")
    }

    /// Predicts hard cluster assignments for an input matrix `x` of shape `(n, p)`.
    pub fn predict_hard(&self, x: &Mat<f64>) -> Vec<usize> {
        let weights = self.get_weights();
        let distances = self.weighted_distances(x, weights);
        which(&distances, Axis::Vertical, Cmp::Min)
    }

    /// Given some input matrix and a cluster index the function returns the indices of the
    /// rows of the matrix that belong to the particular cluster center.
    ///
    /// # Arguments
    /// - `x`: the input matrix of shape [n x p]
    /// - `cluster_idx`: The index of the cluster
    pub fn get_members(&self, x: &Mat<f64>, cluster_idx: usize) -> Vec<usize> {
        let centers = self.get_centers();
        assert!(cluster_idx < centers.nrows(), "cluster_idx out of bounds");
        let preds = self.predict_hard(x);

        preds
            .into_iter()
            .enumerate()
            .filter_map(|(i, c)| if c == cluster_idx { Some(i) } else { None })
            .collect()
    }

    /// Initializes the model state from the input data.
    ///
    /// This method initializes:
    /// - the cluster-specific weight matrix,
    /// - the cluster-center matrix,
    /// - and the initial hard membership assignments.
    ///
    /// Both the weight matrix and the center matrix have shape `(c, p)`, where
    /// `c` is the number of clusters and `p` is the number of input features.
    ///
    /// Initialization proceeds as follows:
    /// - all feature weights are initialized uniformly to `1.0 / p`,
    /// - `c` input samples are selected uniformly at random as the initial cluster centers,
    /// - memberships are assigned using the initial centers and weights,
    /// - centers are updated from the initial memberships,
    /// - weights are updated from the initial memberships and centers.
    ///
    /// # Arguments
    ///
    /// - `x`: Input data matrix of shape `(n, p)`, where `n` is the number of samples.
    ///
    /// # Panics
    ///
    /// Panics if `self.c > n`.
    fn init(&mut self, x: &Mat<f64>) {
        let (n, p) = x.shape();
        assert!(self.c <= n, "c must be <= n");
        let init_weight = 1.0 / p as f64;
        let weights = Mat::<f64>::from_fn(self.c, p, |_, _| init_weight);
        let mut centers = Mat::<f64>::zeros(self.c, p);

        let mut rng = rand::rng();
        let mut indexes: Vec<usize> = (0..n).collect();
        indexes.shuffle(&mut rng);

        for (i, &r) in indexes.iter().take(self.c).enumerate() {
            for j in 0..p {
                centers[(i, j)] = x[(r, j)];
            }
        }

        self.weights = Some(weights);
        self.centers = Some(centers);
        self.update_members(x);
        self.update_centers(x);
        self.update_weights(x);
        self.progress.push(self.objective(x));
    }

    /// Updates the hard cluster assignment of each input sample.
    ///
    /// For each sample, this method computes the weighted distance to every cluster
    /// center and assigns the sample to the cluster with minimum distance.
    ///
    /// # Arguments
    ///
    /// - `x`: Input data matrix of shape `(n, p)`, where `n` is the number of samples
    ///   and `p` is the number of features.
    fn update_members(&mut self, x: &Mat<f64>) {
        let weights = self
            .weights
            .as_ref()
            .expect("model has not been initialized");
        let distances = self.weighted_distances(x, weights);
        let members = which(&distances, Axis::Vertical, Cmp::Min);
        self.members = Some(members);
    }

    /// Computes the weighted squared Euclidean distance matrix.
    ///
    /// For cluster `k` and sample `i`, the returned matrix contains
    ///
    /// `d[k, i] = sum_j w[k, j]^alpha * (x[i, j] - center[k, j])^2`.
    ///
    /// The returned matrix has shape `(c, n)`, where `c` is the number of clusters
    /// and `n` is the number of input samples.
    ///
    /// # Arguments
    ///
    /// - `x`: Input data matrix of shape `(n, p)`.
    /// - `weights`: Cluster-specific feature-weight matrix of shape `(c, p)`.
    ///
    /// # Returns
    ///
    /// A distance matrix of shape `(c, n)`.
    ///
    /// # Panics
    ///
    /// Panics if the model centers have not been initialized.
    pub fn weighted_distances(&self, x: &Mat<f64>, weights: &Mat<f64>) -> Mat<f64> {
        let (n, p) = x.shape();
        let centers = self
            .centers
            .as_ref()
            .expect("Init method must have been called");
        debug_assert_eq!(weights.shape(), (self.c, p));
        debug_assert_eq!(centers.shape(), (self.c, p));

        let mut distances = Mat::<f64>::zeros(self.c, n);
        let mut walpha = vec![0.0; p];

        for k in 0..self.c {
            for j in 0..p {
                walpha[j] = weights[(k, j)].powf(self.alpha);
            }

            // Column-major outer loop for cache locality on `x`
            for j in 0..p {
                let w = walpha[j];
                let c_kj = centers[(k, j)];
                for i in 0..n {
                    let d = x[(i, j)] - c_kj;
                    distances[(k, i)] += w * d * d;
                }
            }
        }

        distances
    }

    /// Updates the cluster-specific feature-weight matrix.
    ///
    /// For each cluster, this method computes the within-cluster dispersion of each
    /// feature and updates the corresponding weight vector so that features with
    /// smaller within-cluster variance receive larger weights.
    ///
    /// The updated weights are normalized so that each cluster weight vector sums to `1`.
    ///
    /// # Arguments
    ///
    /// - `x`: Input data matrix of shape `(n, p)`.
    ///
    /// # Panics
    ///
    /// Panics if the model has not been initialized.
    fn update_weights(&mut self, x: &Mat<f64>) {
        let (_, p) = x.shape();
        let mut weights = self
            .weights
            .take()
            .expect("Init method must have been called");
        let centers = self.centers.as_ref().unwrap();
        let members = self.members.as_ref().unwrap();

        let mut clusters = vec![Vec::new(); self.c];
        for (i, &k) in members.iter().enumerate() {
            clusters[k].push(i);
        }

        let power = -1.0 / (self.alpha - 1.0);
        let uniform_weight = 1.0 / p as f64;
        let mut col_dispersions = vec![0.0; p];

        for (k, cluster_members) in clusters.iter().enumerate() {
            if cluster_members.is_empty() {
                for j in 0..p {
                    weights[(k, j)] = uniform_weight;
                }
                continue;
            }

            // Column-major accumulation: zero heap allocations per cluster
            for j in 0..p {
                let c_kj = centers[(k, j)];
                let mut disp = 0.0;
                for &sample_idx in cluster_members {
                    let diff = x[(sample_idx, j)] - c_kj;
                    disp += diff * diff;
                }
                col_dispersions[j] = (disp + self.epsilon).powf(power);
            }

            let total: f64 = col_dispersions.iter().sum();
            if total > 0.0 && total.is_finite() {
                let inv_total = 1.0 / total;
                for j in 0..p {
                    weights[(k, j)] = col_dispersions[j] * inv_total;
                }
            } else {
                for j in 0..p {
                    weights[(k, j)] = uniform_weight;
                }
            }
        }

        self.weights = Some(weights);
    }

    /// Updates the cluster centers of the model.
    ///
    /// # Arguments
    ///
    /// - `x`: Input data matrix of shape `(n, p)`, where `n` is the number of samples
    ///   and `p` is the number of features.
    fn update_centers(&mut self, x: &Mat<f64>) {
        let (n, p) = x.shape();
        let mut centers = self.centers.take().expect("Init must be called");
        let members = self.members.as_ref().unwrap();

        let mut clusters = vec![Vec::new(); self.c];
        for (i, &k) in members.iter().enumerate() {
            clusters[k].push(i);
        }

        let has_empty = clusters.iter().any(|c| c.is_empty());

        for (k, cluster_members) in clusters.iter().enumerate() {
            if !cluster_members.is_empty() {
                let inv_len = 1.0 / cluster_members.len() as f64;
                // Column-major outer loop for cache-friendly reads on `x`
                for j in 0..p {
                    let mut sum = 0.0;
                    for &sample_idx in cluster_members {
                        sum += x[(sample_idx, j)];
                    }
                    centers[(k, j)] = sum * inv_len;
                }
            }
        }

        self.centers = Some(centers);

        // Re-seed empty clusters to the worst-fitted samples
        if has_empty {
            let weights = self.weights.as_ref().unwrap();
            let d = self.weighted_distances(x, weights);
            let mut sample_costs: Vec<(usize, f64)> =
                (0..n).map(|i| (i, d[(members[i], i)])).collect();
            sample_costs.sort_by(|a, b| b.1.total_cmp(&a.1));

            let centers = self.centers.as_mut().unwrap();
            let mut fallback_idx = 0;
            for (k, cluster_members) in clusters.iter().enumerate() {
                if cluster_members.is_empty() && fallback_idx < n {
                    let chosen_sample = sample_costs[fallback_idx].0;
                    fallback_idx += 1;
                    for j in 0..p {
                        centers[(k, j)] = x[(chosen_sample, j)];
                    }
                }
            }
        }
    }

    /// Computes the value of the clustering objective under the current model state.
    ///
    /// The objective is the sum, over all input samples, of the weighted squared
    /// Euclidean distance to the cluster currently assigned to each sample.
    ///
    /// This value is useful for:
    /// - monitoring training progress,
    /// - checking convergence,
    /// - and comparing different runs of the algorithm.
    ///
    /// In a correctly implemented alternating optimization scheme, the objective
    /// should decrease monotonically up to numerical tolerance.
    ///
    /// # Arguments
    ///
    /// - `x`: Input data matrix of shape `(n, p)`, where `n` is the number of samples
    ///   and `p` is the number of features.
    ///
    /// # Returns
    ///
    /// The objective value given a cluster configuration.
    ///
    /// # Panics
    ///
    /// Panics if the model has not been initialized.
    pub fn objective(&self, x: &Mat<f64>) -> f64 {
        let weights = self.weights.as_ref().expect("init() must be called");
        let d = self.weighted_distances(x, weights); // [c x n]
        let members = self.members.as_ref().expect("members must be set");

        let mut obj = 0.0;
        for (i, &k) in members.iter().enumerate() {
            obj += d[(k, i)];
        }
        obj
    }

    /// Fits the model parameters to the input data.
    ///
    /// The input data matrix `x` has shape `(n, p)`, where `n` is the number of
    /// samples and `p` is the number of features.
    ///
    /// Training proceeds by alternating between three steps:
    /// 1. update the hard cluster assignment of each sample,
    /// 2. update the cluster centers,
    /// 3. update the cluster-specific feature weights.
    ///
    /// The procedure stops when either:
    /// - no sample changes cluster assignment, or
    /// - the maximum number of iterations `n_iter` is reached.
    ///
    /// # Arguments
    ///
    /// - `x`: Input data matrix of shape `(n, p)`.
    /// - `n_iter`: Maximum number of training iterations.
    ///
    /// # Panics
    ///
    /// Panics if the model has not been initialized.
    fn fit_model(&mut self, x: &Mat<f64>, n_iter: usize) {
        assert!(
            self.centers.is_some() && self.weights.is_some(),
            "Call init() before fit()"
        );

        for _ in 0..n_iter {
            let prev = self.members.clone();
            self.update_members(x);
            if prev.as_ref() == self.members.as_ref() {
                break; // no members changed cluster, converged
            }
            self.update_centers(x);
            self.update_weights(x);
            self.progress.push(self.objective(x));
        }
    }

    /// Fits a Subspace K-Means model to the input data and returns the trained model.
    ///
    /// This is the main entry point for training.
    ///
    /// # Arguments
    ///
    /// - `c`: Number of clusters.
    /// - `alpha`: Subspace weighting exponent. Must be greater than `1.0`.
    /// - `epsilon`: Small positive constant used for numerical stability.
    /// - `x`: Input data matrix of shape `(n, p)`.
    /// - `n_iter`: Maximum number of training iterations.
    ///
    /// # Returns
    ///
    /// A trained [`SubspaceKMeans`] model containing the learned cluster centers,
    /// feature weights, hard assignments, and objective-value history.
    ///
    /// # Panics
    ///
    /// Panics if:
    /// - `c > n`, where `n` is the number of input samples,
    /// - or if `alpha <= 1.0`.
    ///
    /// # Notes
    ///
    /// For real-world datasets, it is usually advisable to standardize the input
    /// features before fitting the model. A preprocessing module is provided in the library that
    /// enables feature scaling without resorting to a separate dependency.
    pub fn fit(c: usize, alpha: f64, epsilon: f64, x: &Mat<f64>, n_iter: usize) -> Self {
        let mut model = SubspaceKMeans::new(c, alpha, epsilon);
        model.init(x);
        model.fit_model(x, n_iter);
        model
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::mat;

    #[test]
    fn test_weighted_distances_shape() {
        let x = mat![
            [0.1, 0.1, 0.2],
            [0.1, 0.2, 0.3],
            [0.2, 0.2, 0.5],
            [0.3, 0.2, 0.8],
            [0.6, 0.7, 0.5],
            [0.1, 0.3, 0.9],
        ];

        let c: usize = 3;
        let alpha = 1.5;
        let epsilon = 1e-8;
        let mut model = SubspaceKMeans::new(c, alpha, epsilon);
        model.init(&x);

        let weights = Mat::<f64>::ones(c, 3);
        let distances = model.weighted_distances(&x, &weights);
        assert_eq!(distances.nrows(), c);
        assert_eq!(distances.ncols(), x.nrows());
    }

    #[test]
    #[should_panic(expected = "alpha must be > 1.0")]
    fn test_invalid_alpha_panics() {
        let _ = SubspaceKMeans::new(2, 1.0, 1e-8);
    }

    #[test]
    fn test_init() {
        let x = mat![
            [0.1, 0.1, 0.2],
            [0.1, 0.2, 0.3],
            [0.2, 0.2, 0.5],
            [0.3, 0.2, 0.8],
            [0.6, 0.7, 0.5],
            [0.1, 0.3, 0.9],
            [0.123, 0.11, 0.9],
            [0.42, 0.122, 0.5],
        ];

        let c: usize = 2;
        let alpha = 2.0;
        let epsilon = 1e-8;
        let mut model = SubspaceKMeans::new(c, alpha, epsilon);
        model.init(&x);

        model.update_weights(&x);
        let weight_sum = model.weights.as_ref().unwrap().sum();
        assert!((weight_sum - 2.0).abs() < 1e-12);
        assert!(!model.get_progress().is_empty());
    }
}
