use faer::{Mat, MatRef, RowRef};
use std::collections::HashMap;

/// If x is large, swapping the loop order so j is the outer loop over columns and i is the
/// inner loop over rows aligns with faer's column-major memory layout and enables LLVM auto-vectorization
/// # Returns
/// A column matrix of shape `[n x 1]` containing the distances.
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
pub mod classification {}

pub trait ClusterMetrics {
    fn partition_coefficient(u: &Mat<f64>) -> f64;
    fn entropy_coefficient(u: &Mat<f64>) -> f64;
    fn evaluate(&self, x: &Mat<f64>) -> HashMap<String, f64>;
}
