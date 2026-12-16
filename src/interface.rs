use crate::gmm::{CovarianceType, GaussianMixtureModel};
use crate::pcm::PossibilisticMeans;
use crate::subspace::SubspaceKMeans;
use crate::{FuzzyMeans, UpdateMethod};
use faer::Mat;
use rayon::prelude::*;
use serde::{Serialize, de::DeserializeOwned};
use std::collections::HashMap;
use std::error::Error;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OptimizationGoal {
    Minimize,
    Maximize,
}

/// Wrap all prossible types of hyper parameters in an enum
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Param {
    Int(usize),
    Float(f64),
    UpdateMethod(UpdateMethod),
    CovarianceType(CovarianceType),
}

impl From<usize> for Param {
    fn from(value: usize) -> Self {
        Param::Int(value)
    }
}

impl From<UpdateMethod> for Param {
    fn from(value: UpdateMethod) -> Self {
        Param::UpdateMethod(value)
    }
}

impl From<CovarianceType> for Param {
    fn from(value: CovarianceType) -> Self {
        Param::CovarianceType(value)
    }
}

/// Helper function to get the value of a hyperparameter of usize
fn get_usize(params: &HyperParams<'_>, key: &str, default: Option<usize>) -> usize {
    match params.get(key) {
        Some(Param::Int(v)) => *v,
        Some(_) => panic!("Expected integer parameter for {key}"),
        None => default.unwrap_or_else(|| panic!("Missing required parameter '{key}'")),
    }
}

fn get_f64(params: &HyperParams<'_>, key: &str, default: Option<f64>) -> f64 {
    match params.get(key) {
        Some(Param::Float(v)) => *v,
        Some(Param::Int(v)) => *v as f64,
        Some(_) => panic!("Expected numeric parameter for '{key}'"),
        None => default.unwrap_or_else(|| panic!("Missing required parameter '{key}'")),
    }
}

pub type HyperParams<'a> = HashMap<&'a str, Param>;

/// Common interface across all clustering algorithms
pub trait Clusterer: Sized + Send + Sync + Serialize + DeserializeOwned {
    /// Whether this algorithm minimizes a cost/distortion objective or maximizes log-likelihood.
    const GOAL: OptimizationGoal;

    /// Fit a new model
    fn fit(x: &Mat<f64>, params: &HyperParams<'_>) -> Self;

    /// Runs `n_restarts` independent initializations in parallel with `rayon`
    /// and returns the model achieving the best `objective(x)`.
    fn fit_multiple(x: &Mat<f64>, params: &HyperParams<'_>, n_restarts: usize) -> Self {
        assert!(n_restarts > 0, "n_restarts must be at least 1");

        if n_restarts == 1 {
            return Self::fit(x, params);
        }

        (0..n_restarts)
            .into_par_iter()
            .map(|_| {
                let model = Self::fit(x, params);
                let score = model.objective(x);
                (model, score)
            })
            .reduce_with(|best, candidate| {
                let is_better = match Self::GOAL {
                    OptimizationGoal::Minimize => candidate.1 < best.1,
                    OptimizationGoal::Maximize => candidate.1 > best.1,
                };
                if is_better { candidate } else { best }
            })
            .expect("n_restarts > 0 guarantees at least one run")
            .0
    }

    /// Predict a hard cluster assignment for each pattern
    fn predict_hard(&self, x: &Mat<f64>) -> Vec<usize>;

    /// Evaluate the underlying algorithms objective function
    fn objective(&self, x: &Mat<f64>) -> f64;

    /// Returns an `[n x 1]` column vector representing how strongly each sample in `x`
    /// belongs to `cluster_idx`:
    /// - Soft/probabilistic models (`FuzzyMeans`, `PossibilisticMeans`, `GaussianMixtureModel`):
    ///   memberships, typicalities, or posterior responsibilities in `[0.0, 1.0]`.
    /// - Hard clustering models (`SubspaceKMeans`): binary indicator `1.0` if assigned to
    ///   `cluster_idx`, else `0.0`.
    fn get_weights(&self, x: &Mat<f64>, cluster_idx: usize) -> Mat<f64> {
        let probs = self.predict_proba(x);
        assert!(
            cluster_idx < probs.ncols(),
            "cluster_idx ({cluster_idx}) out of bounds for {} clusters",
            probs.ncols()
        );
        Mat::from_fn(probs.nrows(), 1, |i, _| probs[(i, cluster_idx)])
    }

    fn get_members(&self, x: &Mat<f64>, cluster_idx: usize) -> Vec<usize>;

    /// Computes soft cluster affinities or posterior probabilities for each row in `x`.
    ///
    /// Projects the input data matrix `x` of shape `(n, p)` into an `(n, c)` matrix of
    /// continuous cluster representations, where `n` is the number of samples, `p` is the
    /// number of input features, and `c` is the number of clusters.
    ///
    /// # Representation by Algorithm
    /// - **`GaussianMixtureModel`**: Posterior component responsibilities $\gamma_{ik} = P(z_i = k \mid \mathbf{x}_i)$,
    ///   with rows summing to `1.0`.
    /// - **`FuzzyMeans`**: Normalized fuzzy partition memberships $u_{ik} \in [0, 1]$,
    ///   with rows summing to `1.0`.
    /// - **`PossibilisticMeans`**: Unnormalized possibilistic typicalities $t_{ik} \in (0, 1]$
    ///   evaluated independently per cluster (rows do not necessarily sum to `1.0`, allowing
    ///   outliers to receive near-zero scores across all columns).
    /// - **`SubspaceKMeans`**: Row-normalized softmax RBF affinities computed from the
    ///   subspace-weighted squared Euclidean distances, with rows summing to `1.0`.
    ///
    /// Across all implementations, higher values indicate stronger affinity to a cluster,
    /// ensuring that `argmax` across each row agrees with [`Clusterer::predict_hard`].
    ///
    /// # Arguments
    /// - `x`: Input data matrix of shape `(n, p)`.
    ///
    /// # Returns
    /// A [`Mat<f64>`] of shape `(n, c)` containing continuous cluster affinities for each sample.
    fn predict_proba(&self, x: &Mat<f64>) -> Mat<f64>;

    /// Predicts crisp class assignments (`ClassLabel -> sorted row indices`) on `x`
    /// using a previously inferred `cluster_labels` mapping (`cluster_idx -> ClassLabel`).
    ///
    /// If multiple clusters map to the same class label, their sample indices are merged
    /// in ascending order.
    fn predict_classes(
        &self,
        x: &Mat<f64>,
        cluster_labels: &HashMap<usize, String>,
    ) -> HashMap<String, Vec<usize>> {
        let mut class_members: HashMap<String, Vec<usize>> = HashMap::new();

        for (idx, cluster_idx) in self.predict_hard(x).into_iter().enumerate() {
            if let Some(label) = cluster_labels.get(&cluster_idx) {
                class_members.entry(label.clone()).or_default().push(idx);
            }
        }

        class_members
    }

    /// Predicts per-class soft affinity/probability vectors (`ClassLabel -> Vec<f64>`) on `x`.
    ///
    /// Every entry in the returned map has length `n = x.nrows()`, where `map[label][i]`
    /// is the summed affinity/probability for sample `i` across all clusters mapped to `label`.
    fn predict_class_probas(
        &self,
        x: &Mat<f64>,
        cluster_labels: &HashMap<usize, String>,
    ) -> HashMap<String, Vec<f64>> {
        let probs = self.predict_proba(x); // [n x c]
        let n = probs.nrows();

        // Pre-allocate a length-`n` vector for every unique class label in `cluster_labels`
        let mut class_probas: HashMap<String, Vec<f64>> = cluster_labels
            .values()
            .map(|label| (label.clone(), vec![0.0; n]))
            .collect();

        // Accumulate probabilities per sample `i` (summing across clusters if many-to-one)
        for (&cluster_idx, label) in cluster_labels {
            if let Some(scores) = class_probas.get_mut(label) {
                for i in 0..n {
                    scores[i] += probs[(i, cluster_idx)];
                }
            }
        }

        class_probas
    }

    /// Infers a mapping from discovered cluster indices (`0..c`) to ground-truth class labels
    /// by maximizing hard-cluster cosine similarity against `class_labels`.
    ///
    /// # Arguments
    /// - `x`: Input data matrix of shape `(n, p)` (typically the training matrix).
    /// - `class_labels`: Map from class name to sorted sample row indices belonging to that class.
    ///
    /// # Returns
    /// A `HashMap<usize, String>` mapping each populated cluster index to its best-matching class label.
    fn infer_classes(
        &self,
        x: &Mat<f64>,
        class_labels: &HashMap<String, Vec<usize>>,
    ) -> HashMap<usize, String> {
        let mut cluster_members: HashMap<usize, Vec<usize>> = HashMap::new();
        for (idx, cluster_idx) in self.predict_hard(x).into_iter().enumerate() {
            cluster_members.entry(cluster_idx).or_default().push(idx);
        }

        cluster_members
            .into_iter()
            .filter_map(|(cluster_idx, cluster_indexes)| {
                class_labels
                    .iter()
                    .map(|(class_label, class_indexes)| {
                        let sim = crate::metrics::hard_cluster_cosine_similarity(
                            &cluster_indexes,
                            class_indexes,
                        );
                        (sim, class_label)
                    })
                    .max_by(|(sim_a, _), (sim_b, _)| sim_a.total_cmp(sim_b))
                    .map(|(_, best_label)| (cluster_idx, best_label.clone()))
            })
            .collect()
    }

    /// Returns a vector of length `c` containing the learned cluster centers,
    /// where each center is a `[1 x p]` row matrix (`Mat<f64>`).
    fn get_clusters(&self) -> Vec<Mat<f64>>;

    /// Serializes the fitted clustering model to a JSON file at `path`.
    fn save<P: AsRef<Path>>(&self, path: P) -> Result<(), Box<dyn Error>> {
        crate::utils::save_model_to_json(self, path)
    }

    /// Loads a previously saved clustering model from a JSON file at `path`.
    fn load<P: AsRef<Path>>(path: P) -> Result<Self, Box<dyn Error>> {
        crate::utils::load_model_from_json(path)
    }
}

// Concrete implementations

impl Clusterer for FuzzyMeans {
    const GOAL: OptimizationGoal = OptimizationGoal::Minimize;

    fn fit(x: &Mat<f64>, params: &HyperParams<'_>) -> Self {
        let c = get_usize(params, "c", None);
        let m = get_f64(params, "m", Some(2.0));
        let n_iter = get_usize(params, "n_iter", Some(100));
        let method = match params.get("method") {
            Some(Param::UpdateMethod(m)) => *m,
            Some(_) => panic!("Expected UpdateMethod for 'method'"),
            None => UpdateMethod::BatchCenterUpdate,
        };
        FuzzyMeans::fit(c, m, x, n_iter, method)
    }

    fn predict_hard(&self, x: &Mat<f64>) -> Vec<usize> {
        self.predict_hard(x)
    }

    fn predict_proba(&self, x: &Mat<f64>) -> Mat<f64> {
        self.predict_memberships(x)
    }

    fn objective(&self, x: &Mat<f64>) -> f64 {
        self.objective(x)
    }

    fn get_members(&self, x: &Mat<f64>, cluster_idx: usize) -> Vec<usize> {
        self.get_members(x, cluster_idx)
    }

    fn get_clusters(&self) -> Vec<Mat<f64>> {
        self.clusters.iter().map(|cl| cl.v.clone()).collect()
    }
}

impl Clusterer for PossibilisticMeans {
    const GOAL: OptimizationGoal = OptimizationGoal::Minimize;

    fn fit(x: &Mat<f64>, params: &HyperParams<'_>) -> Self {
        let c = get_usize(params, "c", None);
        let m = get_f64(params, "m", Some(2.0));
        let n_iter = get_usize(params, "n_iter", Some(100));
        PossibilisticMeans::fit(c, m, x, n_iter)
    }

    fn predict_hard(&self, x: &Mat<f64>) -> Vec<usize> {
        self.predict_hard(x)
    }

    fn predict_proba(&self, x: &Mat<f64>) -> Mat<f64> {
        self.predict_typicalities(x)
    }

    fn objective(&self, x: &Mat<f64>) -> f64 {
        self.objective(x)
    }

    fn get_members(&self, x: &Mat<f64>, cluster_idx: usize) -> Vec<usize> {
        self.get_members(x, cluster_idx)
    }

    fn get_clusters(&self) -> Vec<Mat<f64>> {
        self.clusters.iter().map(|cl| cl.v.clone()).collect()
    }
}

impl Clusterer for SubspaceKMeans {
    const GOAL: OptimizationGoal = OptimizationGoal::Minimize;

    fn fit(x: &Mat<f64>, params: &HyperParams<'_>) -> Self {
        let c = get_usize(params, "c", None);
        let alpha = get_f64(params, "alpha", Some(2.0));
        let epsilon = get_f64(params, "epsilon", Some(1e-6));
        let n_iter = get_usize(params, "n_iter", Some(100));
        SubspaceKMeans::fit(c, alpha, epsilon, x, n_iter)
    }

    fn predict_hard(&self, x: &Mat<f64>) -> Vec<usize> {
        self.predict_hard(x)
    }

    fn predict_proba(&self, x: &Mat<f64>) -> Mat<f64> {
        self.predict_proba(x)
    }

    fn objective(&self, x: &Mat<f64>) -> f64 {
        self.objective(x)
    }

    fn get_weights(&self, x: &Mat<f64>, cluster_idx: usize) -> Mat<f64> {
        let c = self.get_centers().nrows();
        assert!(
            cluster_idx < c,
            "cluster_idx ({cluster_idx}) out of bounds for {c} clusters"
        );
        let assignments = self.predict_hard(x);
        Mat::from_fn(assignments.len(), 1, |i, _| {
            if assignments[i] == cluster_idx {
                1.0
            } else {
                0.0
            }
        })
    }

    fn get_members(&self, x: &Mat<f64>, cluster_idx: usize) -> Vec<usize> {
        self.get_members(x, cluster_idx)
    }

    fn get_clusters(&self) -> Vec<Mat<f64>> {
        let centers = self
            .centers
            .as_ref()
            .expect("SubspaceKMeans must be fitted before calling get_clusters()");
        let (c, p) = centers.shape();

        (0..c)
            .map(|k| Mat::from_fn(1, p, |_, j| centers[(k, j)]))
            .collect()
    }
}

impl Clusterer for GaussianMixtureModel {
    const GOAL: OptimizationGoal = OptimizationGoal::Maximize;

    fn fit(x: &Mat<f64>, params: &HyperParams<'_>) -> Self {
        let c = get_usize(params, "c", None);
        let cov_type = match params.get("cov_type") {
            Some(Param::CovarianceType(ct)) => *ct,
            Some(_) => panic!("Expected CovarianceType for 'cov_type'"),
            None => CovarianceType::Diagonal,
        };
        let n_iter = get_usize(params, "n_iter", Some(100));
        let tol = get_f64(params, "tol", Some(1e-4));
        let reg_covar = get_f64(params, "reg_covar", Some(1e-6));
        GaussianMixtureModel::fit(c, cov_type, x, n_iter, tol, reg_covar)
    }

    fn predict_proba(&self, x: &Mat<f64>) -> Mat<f64> {
        self.predict_proba(x)
    }

    fn predict_hard(&self, x: &Mat<f64>) -> Vec<usize> {
        self.predict_hard(x)
    }

    fn objective(&self, x: &Mat<f64>) -> f64 {
        self.objective(x)
    }

    fn get_members(&self, x: &Mat<f64>, cluster_idx: usize) -> Vec<usize> {
        self.get_members(x, cluster_idx)
    }

    fn get_clusters(&self) -> Vec<Mat<f64>> {
        self.components.iter().map(|comp| comp.mu.clone()).collect()
    }
}
