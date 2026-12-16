use faer::{Mat, MatRef, RowRef};
use std::collections::HashMap;

/// If x is large, swapping the loop order so j is the outer loop over columns and i is the
/// inner loop over rows aligns with faer's column-major memory layout and enables LLVM auto-vectorization
/// # Returns
/// A column matrix of shape `[n x 1]` containing the distances.
/// # Arguments:
/// - `v`: A reference to a row vector of dimension [1xp], where p is the dimensionality of the input
/// - `x`: A reference to a matrix of shape [nxp], where n is the number of patterns (rows) and p is the dimensionality of the problem (number of columns)
/// - `g`: A reference to a row vector of shape [1xp]
///
/// # Returns
///
/// A matrix of shape [nx1], which represents the squared distance of each pattern from the cluster center
///  
pub(crate) fn weighted_sq_distances(
    v: RowRef<'_, f64>,
    x: MatRef<'_, f64>,
    g: RowRef<'_, f64>,
) -> Mat<f64> {
    let p = v.ncols();
    assert_eq!(x.ncols(), p);
    assert_eq!(g.ncols(), p);

    let n = x.nrows();
    Mat::from_fn(n, 1, |i, _| {
        let mut sum = 0.0;
        for j in 0..p {
            let diff = x[(i, j)] - v[j];
            sum += diff * g[j] * diff;
        }
        sum
    })
}

/// Computes the squared Euclidean distances between a reference row vector `v`
/// and each row of the data matrix `x`.
///
/// For each row $i \in \{0, \dots, n - 1\}$, this function evaluates:
///
/// $$d_i^2 = \sum_{j=0}^{p-1} (x_{ij} - v_j)^2$$
///
/// # Arguments
///
/// - `v`: Reference row vector of shape `[1 x p]`.
/// - `x`: Data matrix of shape `[n x p]`.
///
/// # Returns
///
/// A column vector (`Mat<f64>`) of shape `[n x 1]` containing the squared Euclidean
/// distance from `v` to each row of `x`.
///
/// # Panics
///
/// Panics if `v.ncols() != x.ncols()`.
///
/// # Examples
///
/// ```
/// use cmeans::metrics::sq_euclidean_distances;
/// use faer::mat;
///
/// let v = mat![[1.0, 2.0]];
/// let x = mat![
///     [1.0, 2.0],
///     [4.0, 6.0],
///     [0.0, 0.0],
/// ];
///
/// let dists = sq_euclidean_distances(v.row(0), x.as_ref());
///
/// assert_eq!(dists.shape(), (3, 1));
/// assert!((dists[(0, 0)] - 0.0).abs() < 1e-12);
/// assert!((dists[(1, 0)] - 25.0).abs() < 1e-12);
/// assert!((dists[(2, 0)] - 5.0).abs() < 1e-12);
/// ```
pub fn sq_euclidean_distances(v: RowRef<'_, f64>, x: MatRef<'_, f64>) -> Mat<f64> {
    let p = v.ncols();
    assert_eq!(x.ncols(), p);

    let n = x.nrows();
    Mat::from_fn(n, 1, |i, _| {
        let mut sum = 0.0;
        for j in 0..p {
            let diff = x[(i, j)] - v[j];
            sum += diff * diff;
        }
        sum
    })
}

/// Computes the cosine similarity between two hard clusters given their sorted
/// sample index lists (as returned by `get_members`).
///
/// Equals `|A ∩ B| / sqrt(|A| * |B|)` in `[0.0, 1.0]`. Returns `0.0` if either cluster is empty.
pub fn hard_cluster_cosine_similarity(members_a: &[usize], members_b: &[usize]) -> f64 {
    if members_a.is_empty() || members_b.is_empty() {
        return 0.0;
    }

    // Two-pointer intersection count (assumes sorted indices from `get_members`)
    let mut i = 0;
    let mut j = 0;
    let mut intersection = 0usize;

    while i < members_a.len() && j < members_b.len() {
        match members_a[i].cmp(&members_b[j]) {
            std::cmp::Ordering::Equal => {
                intersection += 1;
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
        }
    }

    let denom = ((members_a.len() as f64) * (members_b.len() as f64)).sqrt();
    (intersection as f64) / denom
}

/// Computes the `[c_a x c_b]` pairwise cosine similarity matrix between the columns
/// of two soft assignment matrices `u_a` (`[n x c_a]`) and `u_b` (`[n x c_b]`).
pub fn soft_cluster_cosine_matrix(u_a: MatRef<'_, f64>, u_b: MatRef<'_, f64>) -> faer::Mat<f64> {
    assert_eq!(u_a.nrows(), u_b.nrows(), "Sample count mismatch");
    let c_a = u_a.ncols();
    let c_b = u_b.ncols();

    // Precompute column L2 norms
    let norms_a: Vec<f64> = (0..c_a).map(|k| u_a.col(k).norm_l2()).collect();
    let norms_b: Vec<f64> = (0..c_b).map(|k| u_b.col(k).norm_l2()).collect();

    // Gram cross-product [c_a x c_b] via BLAS GEMM
    let dots = u_a.transpose() * u_b;

    faer::Mat::from_fn(c_a, c_b, |i, j| {
        let denom = norms_a[i] * norms_b[j];
        if denom > f64::EPSILON {
            dots[(i, j)] / denom
        } else {
            0.0
        }
    })
}

/// Classification metrics.
pub mod classification {
    use std::collections::{BTreeSet, HashMap};

    /// Computes a confusion matrix from ground-truth and predicted class index maps
    /// (`ClassLabel -> sorted sample indices`).
    ///
    /// Keys in the returned map are `(actual_label, predicted_label)` pairs, and values
    /// are the number of samples belonging to `actual_label` that were predicted as `predicted_label`.
    pub fn confusion_matrix(
        actual: &HashMap<String, Vec<usize>>,
        predictions: &HashMap<String, Vec<usize>>,
    ) -> HashMap<(String, String), usize> {
        // Collect the union of all class labels so missing predicted classes still appear as 0s
        let all_labels: BTreeSet<&String> = actual.keys().chain(predictions.keys()).collect();
        let mut matrix = HashMap::with_capacity(all_labels.len() * all_labels.len());

        for y_label in &all_labels {
            let true_indices = actual.get(*y_label).map(Vec::as_slice).unwrap_or(&[]);
            for yhat_label in &all_labels {
                let pred_indices = predictions
                    .get(*yhat_label)
                    .map(Vec::as_slice)
                    .unwrap_or(&[]);
                let overlap = sorted_intersection_count(true_indices, pred_indices);
                matrix.insert(((*y_label).clone(), (*yhat_label).clone()), overlap);
            }
        }

        matrix
    }

    /// Counts common elements between two sorted `usize` slices in `O(n + m)` time.
    fn sorted_intersection_count(a: &[usize], b: &[usize]) -> usize {
        let (mut i, mut j, mut count) = (0, 0, 0);
        while i < a.len() && j < b.len() {
            match a[i].cmp(&b[j]) {
                std::cmp::Ordering::Equal => {
                    count += 1;
                    i += 1;
                    j += 1;
                }
                std::cmp::Ordering::Less => i += 1,
                std::cmp::Ordering::Greater => j += 1,
            }
        }
        count
    }

    /// Overall classification accuracy: `(sum of diagonal counts) / (total samples)`.
    /// Returns `0.0` if the confusion matrix is empty.
    pub fn accuracy(conf_mat: &HashMap<(String, String), usize>) -> f64 {
        let mut total = 0usize;
        let correct: usize = conf_mat
            .iter()
            .map(|((actual, pred), &count)| {
                total += count;
                if actual == pred { count } else { 0 }
            })
            .sum();

        if total == 0 {
            0.0
        } else {
            correct as f64 / total as f64
        }
    }

    pub fn classification_report(
        conf_mat: &HashMap<(String, String), usize>,
    ) -> HashMap<String, (f64, f64, f64)> {
        let labels: BTreeSet<&String> = conf_mat.keys().flat_map(|(a, p)| [a, p]).collect();

        labels
            .into_iter()
            .map(|label| {
                let tp = *conf_mat.get(&(label.clone(), label.clone())).unwrap_or(&0) as f64;
                let row_sum: usize = conf_mat
                    .iter()
                    .filter_map(|((actual, _), &v)| (actual == label).then_some(v))
                    .sum();
                let col_sum: usize = conf_mat
                    .iter()
                    .filter_map(|((_, pred), &v)| (pred == label).then_some(v))
                    .sum();

                let precision = if col_sum == 0 {
                    0.0
                } else {
                    tp / col_sum as f64
                };
                let recall = if row_sum == 0 {
                    0.0
                } else {
                    tp / row_sum as f64
                };
                let f1 = if precision + recall == 0.0 {
                    0.0
                } else {
                    2.0 * precision * recall / (precision + recall)
                };

                (label.clone(), (precision, recall, f1))
            })
            .collect()
    }
}

pub mod clustering {

    use faer::{ColRef, Mat, MatRef, RowRef};

    use crate::Clusterer;

    /// Computes the root-mean-square within-cluster scatter `S_i` for a single cluster.
    ///
    /// For cluster center `v_i` (`[1 x p]`), input matrix `x` (`[n x p]`), and sample
    /// membership weights `w_i` (`[1 x n]`, e.g., binary `0.0`/`1.0` indicators or soft
    /// memberships), this evaluates:
    ///
    /// $$S_i = \sqrt{\frac{\sum_{k=1}^{n} w_{ik} \, \|\mathbf{x}_k - \mathbf{v}_i\|_2^2}{\sum_{k=1}^{n} w_{ik}}}$$
    ///
    /// Returns `0.0` if the total cluster weight `sum(w_i)` is zero (empty cluster).
    pub(crate) fn scatter(
        cluster_center: RowRef<'_, f64>,
        x: MatRef<'_, f64>,
        weights: ColRef<'_, f64>,
    ) -> f64 {
        let n = x.nrows();
        let p = x.ncols();
        assert_eq!(cluster_center.ncols(), p);
        assert_eq!(weights.nrows(), n);

        let total_weight = weights.sum();
        if total_weight <= f64::EPSILON {
            return 0.0;
        }

        let mut weighted_sq_sum = 0.0;
        for i in 0..n {
            let w = weights[i];
            if w > 0.0 {
                let mut sq_dist = 0.0;
                for j in 0..p {
                    let diff = x[(i, j)] - cluster_center[j];
                    sq_dist += diff * diff;
                }
                weighted_sq_sum += w * sq_dist;
            }
        }

        (weighted_sq_sum / total_weight).sqrt()
    }

    /// Measures the Euclidean separation $M_{ij} = \|\mathbf{c}_1 - \mathbf{c}_2\|_2$ between two cluster centers.
    ///
    /// # Arguments
    ///
    /// - `c1`: The center of the first cluster, a row vector of dimensions `[1 x p]`.
    /// - `c2`: The center of the second cluster, a row vector of dimensions `[1 x p]`.
    ///
    /// # Returns
    ///
    /// The Euclidean distance between `c1` and `c2`.
    pub(crate) fn separation(c1: RowRef<'_, f64>, c2: RowRef<'_, f64>) -> f64 {
        assert_eq!(c1.ncols(), c2.ncols());

        let mut distance = 0.0;
        for i in 0..c1.ncols() {
            let diff = c1[i] - c2[i];
            distance += diff * diff;
        }

        distance.sqrt()
    }

    /// Computes the Davies-Bouldin Index for a fitted clustering model on `x`.
    ///
    /// Evaluates the average worst-case similarity ratio between each cluster `i` and
    /// its most similar counterpart `j != i`:
    ///
    /// $$\text{DB} = \frac{1}{c} \sum_{i=1}^{c} \max_{j \neq i} \left( \frac{S_i + S_j}{M_{ij}} \right)$$
    ///
    /// where $S_i$ is the within-cluster root-mean-square scatter and $M_{ij}$ is the
    /// Euclidean distance between cluster centers $\mathbf{v}_i$ and $\mathbf{v}_j$.
    /// Lower values indicate better-separated, more compact clusters.
    ///
    /// Returns `0.0` if fewer than 2 clusters are present.
    pub fn davies_bouldin_index(model: &impl Clusterer, x: &Mat<f64>) -> f64 {
        let clusters = model.get_clusters();
        let c = clusters.len();
        if c < 2 {
            return 0.0;
        }

        let scatters: Vec<f64> = clusters
            .iter()
            .enumerate()
            .map(|(i, center)| {
                let weights = model.get_weights(x, i); // [n x 1]
                scatter(center.row(0), x.as_ref(), weights.col(0))
            })
            .collect();

        let mut total_ratio = 0.0;
        for (i, c1) in clusters.iter().enumerate() {
            let mut max_ratio = 0.0;
            for (j, c2) in clusters.iter().enumerate() {
                if i != j {
                    let sep = separation(c1.row(0), c2.row(0));
                    let ratio = if sep > f64::EPSILON {
                        (scatters[i] + scatters[j]) / sep
                    } else if scatters[i] + scatters[j] > 0.0 {
                        f64::INFINITY
                    } else {
                        0.0
                    };

                    if ratio > max_ratio {
                        max_ratio = ratio;
                    }
                }
            }
            total_ratio += max_ratio;
        }

        total_ratio / (c as f64)
    }
}

pub trait ClusterMetrics {
    fn partition_coefficient(u: &Mat<f64>) -> f64;
    fn entropy_coefficient(u: &Mat<f64>) -> f64;
    fn evaluate(&self, x: &Mat<f64>) -> HashMap<String, f64>;
}
