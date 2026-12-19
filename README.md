# cmeans-rs

A high-performance, pure-Rust crate built on `faer` for soft, possibilistic, subspace, and probabilistic clustering algorithms.

`cmeans-rs` unifies four distinct geometric clustering paradigms under a common `Clusterer` trait:

- **Fuzzy C-Means (`FuzzyMeans`)**: Soft spherical/weighted partitioning where each point holds fractional memberships summing to `1`.
- **Subspace K-Means (`SubspaceKMeans`)**: Per-cluster feature weighting designed for high-dimensional (`p >> n`) numeric datasets without requiring prior dimensionality reduction.
- **Possibilistic C-Means (`PossibilisticMeans`)**: Unnormalized typicality-based clustering where each cluster evaluates compatibility independently, allowing outliers to receive near-zero scores across all clusters.
- **Gaussian Mixture Model (`GaussianMixtureModel`)**: Density-based probabilistic clustering via Expectation-Maximization (EM), supporting both `Diagonal` and ridge-regularized `Full` covariance matrices for elliptical clusters.

| Algorithm | Struct | Clustering Paradigm | Soft Output | Optimization Goal |
| :--- | :--- | :--- | :--- | :--- |
| **Fuzzy C-Means (FCM)** | `FuzzyMeans` | Soft distance-based partitioning | Memberships *u*<sub>ij</sub> ∈ [0, 1] (rows sum to `1`) | Minimize distortion |
| **Subspace K-Means** | `SubspaceKMeans` | Per-cluster feature-weighted clustering | Weighted-distance soft affinities (rows sum to `1`) | Minimize weighted distortion |
| **Possibilistic C-Means (PCM)** | `PossibilisticMeans` | Noise- and outlier-resistant typicality | Typicalities *t*<sub>ij</sub> ∈ (0, 1] (unconstrained) | Minimize cost + penalty |
| **Gaussian Mixture Model (GMM)** | `GaussianMixtureModel` | Elliptical density modeling (`Diagonal` / `Full`) | Posterior responsibilities *γ*<sub>ij</sub> ∈ [0, 1] (rows sum to `1`) | Maximize log-likelihood |

## Fuzzy C-Means

The fuzzy c-means algorithm performs soft clustering, where each data point can belong to multiple clusters with a varying degree of membership. It minimizes the following objective:

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://latex.codecogs.com/svg.latex?{\color{white}J_m%20=%20\sum_{j=0}^{k-1}\sum_{i=0}^{n-1}u_{ij}^m%20D_{mh}(x_i,\mu_j)^2}">
    <img src="https://latex.codecogs.com/svg.latex?{\color{black}J_m%20=%20\sum_{j=0}^{k-1}\sum_{i=0}^{n-1}u_{ij}^m%20D_{mh}(x_i,\mu_j)^2}" alt="Fuzzy C-Means Objective">
  </picture>
</div>

where:
- *u*<sub>ij</sub> is the membership of the *i*<sup>th</sup> data vector to cluster *j*.
- *m* is the fuzzifier (weight exponent) that controls cluster fuzziness.
- *μ*<sub>j</sub> is the center of cluster *j*.
- *D*<sub>mh</sub> is the Mahalanobis (or standardized Euclidean) distance.

## Subspace Clustering

In subspace clustering, each attribute has a degree of membership associated with each cluster, indicating the importance of that feature to the cluster's formation. This algorithm is incredibly powerful for datasets with a large number of numeric features.

For example, in a wine dataset with 13 numeric features, the algorithm learns feature weights to best assign a quality class label. In a breast cancer dataset with 60 features, it learns the optimal feature subspaces to distinguish between benign and malignant tumors.

The Subspace clustering algorithm minimizes the following objective:

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://latex.codecogs.com/svg.latex?\fg_white%20E_{\alpha,\epsilon}%20=%20\sum_{j=0}^{k-1}\sum_{x%20\in%20C_j}\sum_{r=0}^{d-1}w_{jr}^\alpha(x_r%20-%20\mu_{jr})^2%20%2B%20\epsilon%20\sum_{j=0}^{k-1}\sum_{r=0}^{d-1}w_{jr}^\alpha">
    <img src="https://latex.codecogs.com/svg.latex?\fg_black%20E_{\alpha,\epsilon}%20=%20\sum_{j=0}^{k-1}\sum_{x%20\in%20C_j}\sum_{r=0}^{d-1}w_{jr}^\alpha(x_r%20-%20\mu_{jr})^2%20%2B%20\epsilon%20\sum_{j=0}^{k-1}\sum_{r=0}^{d-1}w_{jr}^\alpha" alt="Subspace Clustering Objective">
  </picture>
</div>

where:
- *α* ∈ (1, ∞) is a weight component or fuzzifier.
- *ε* is a very small positive constant for numerical stability.
- *w*<sub>jr</sub> ∈ [0, 1] is an entry in the weight matrix.

The equation to update the feature weights is given by:

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://latex.codecogs.com/svg.latex?\fg_white%20w_{jr}%20=%20\frac{(\sum_{x%20\in%20C_j}(x_r%20-%20\mu_{jr})^2%20%2B%20\epsilon)^{\frac{-1}{\alpha-1}}}{\sum_{i=0}^{d-1}(\sum_{x%20\in%20C_j}(x_i%20-%20\mu_{ji})^2%20%2B%20\epsilon)^{\frac{-1}{\alpha-1}}}">
    <img src="https://latex.codecogs.com/svg.latex?\fg_black%20w_{jr}%20=%20\frac{(\sum_{x%20\in%20C_j}(x_r%20-%20\mu_{jr})^2%20%2B%20\epsilon)^{\frac{-1}{\alpha-1}}}{\sum_{i=0}^{d-1}(\sum_{x%20\in%20C_j}(x_i%20-%20\mu_{ji})^2%20%2B%20\epsilon)^{\frac{-1}{\alpha-1}}}" alt="Weight Update">
  </picture>
</div>

And the equation to update the cluster centers is given by:

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://latex.codecogs.com/svg.latex?\fg_white%20\mu_{jr}%20=%20\frac{\sum_{x%20\in%20C_j}%20x_r}{|C_j|}">
    <img src="https://latex.codecogs.com/svg.latex?\fg_black%20\mu_{jr}%20=%20\frac{\sum_{x%20\in%20C_j}%20x_r}{|C_j|}" alt="Center Update">
  </picture>
</div>

## Possibilistic C-Means

Possibilistic C-Means (PCM, Krishnapuram & Keller, 1993) relaxes Fuzzy C-Means' sum-to-one constraint across clusters. Instead of relative memberships, each cluster assigns an independent *typicality* score measuring how compatible a data point is with that specific cluster prototype. This makes PCM naturally resistant to noise and outliers, since points far from every cluster receive low typicalities across all clusters rather than being forced to sum to `1`.

Using the coupled update equations (PCM-II), the objective balances intra-cluster compactness (first term) against an anti-triviality penalty (second term) that prevents all typicalities from collapsing to zero:

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://latex.codecogs.com/svg.latex?\fg_white%20J_m(T,V)%20=%20\sum_{j=0}^{k-1}\sum_{i=0}^{n-1}t_{ij}^m%20d_{ij}^2%20%2B%20\sum_{j=0}^{k-1}\gamma_j\sum_{i=0}^{n-1}(1-t_{ij})^m">
    <img src="https://latex.codecogs.com/svg.latex?\fg_black%20J_m(T,V)%20=%20\sum_{j=0}^{k-1}\sum_{i=0}^{n-1}t_{ij}^m%20d_{ij}^2%20%2B%20\sum_{j=0}^{k-1}\gamma_j\sum_{i=0}^{n-1}(1-t_{ij})^m" alt="Possibilistic C-Means Objective">
  </picture>
</div>

subject to *t*<sub>ij</sub> ∈ [0, 1] and 0 < Σ<sub>i</sub> *t*<sub>ij</sub> < *n*, where:
- *t*<sub>ij</sub> is the unnormalized typicality of the *i*<sup>th</sup> data vector with respect to cluster *j*.
- *d*<sub>ij</sub><sup>2</sup> = ‖*x*<sub>i</sub> − *v*<sub>j</sub>‖<sub>2</sub><sup>2</sup> is the squared Euclidean distance between sample *x*<sub>i</sub> and cluster center *v*<sub>j</sub>.
- *m* ∈ (1, ∞) is the fuzzifier exponent (typically `2.0`).
- *γ*<sub>j</sub> > 0 is the cluster-specific scale (bandwidth) parameter, representing the squared distance at which typicality drops to `0.5`.

The typicality update (and inference prediction) equation is given by (with *t*<sub>ij</sub> = 1 when *d*<sub>ij</sub><sup>2</sup> = 0):

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://latex.codecogs.com/svg.latex?\fg_white%20t_{ij}%20=%20\frac{1}{1%20%2B%20\left(\frac{d_{ij}^2}{\gamma_j}\right)^{\frac{1}{m-1}}}">
    <img src="https://latex.codecogs.com/svg.latex?\fg_black%20t_{ij}%20=%20\frac{1}{1%20%2B%20\left(\frac{d_{ij}^2}{\gamma_j}\right)^{\frac{1}{m-1}}}" alt="Typicality Update">
  </picture>
</div>

The cluster center update equation is given by:

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://latex.codecogs.com/svg.latex?\fg_white%20v_j%20=%20\frac{\sum_{i=0}^{n-1}t_{ij}^m%20x_i}{\sum_{i=0}^{n-1}t_{ij}^m}">
    <img src="https://latex.codecogs.com/svg.latex?\fg_black%20v_j%20=%20\frac{\sum_{i=0}^{n-1}t_{ij}^m%20x_i}{\sum_{i=0}^{n-1}t_{ij}^m}" alt="PCM Center Update">
  </picture>
</div>

And the coupled scale parameter update (typically with *K* = 1, initialized from a preliminary Fuzzy C-Means pass using *u*<sub>ij</sub><sup>m</sup> in place of *t*<sub>ij</sub><sup>m</sup>) is given by:

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://latex.codecogs.com/svg.latex?\fg_white%20\gamma_j%20=%20K\frac{\sum_{i=0}^{n-1}t_{ij}^m%20d_{ij}^2}{\sum_{i=0}^{n-1}t_{ij}^m}">
    <img src="https://latex.codecogs.com/svg.latex?\fg_black%20\gamma_j%20=%20K\frac{\sum_{i=0}^{n-1}t_{ij}^m%20d_{ij}^2}{\sum_{i=0}^{n-1}t_{ij}^m}" alt="Scale Parameter Update">
  </picture>
</div>

*Note:* Because *γ*<sub>j</sub> is re-estimated iteratively in PCM-II, the objective *J*<sub>m</sub> is not strictly guaranteed to decrease monotonically; convergence is typically checked via prototype or typicality change.

## Gaussian Mixture Model (GMM)

A Gaussian Mixture Model models the dataset as a weighted combination of *k* multivariate Gaussian distributions, each parameterized by a mixing weight *π*<sub>j</sub>, mean vector *μ*<sub>j</sub>, and covariance matrix Σ<sub>j</sub>. Unlike distortion-based models that minimize a cost function, GMM **maximizes** the total observed marginal log-likelihood via Expectation-Maximization (EM) using the log-sum-exp trick for numerical stability:

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://latex.codecogs.com/svg.latex?\fg_white%20\mathcal{L}(\theta%20\mid%20X)%20=%20\sum_{i=0}^{n-1}\ln\left(\sum_{j=0}^{k-1}\pi_j\,\mathcal{N}(x_i\mid\mu_j,\Sigma_j)\right)">
    <img src="https://latex.codecogs.com/svg.latex?\fg_black%20\mathcal{L}(\theta%20\mid%20X)%20=%20\sum_{i=0}^{n-1}\ln\left(\sum_{j=0}^{k-1}\pi_j\,\mathcal{N}(x_i\mid\mu_j,\Sigma_j)\right)" alt="GMM Log-Likelihood Objective">
  </picture>
</div>

where each component density over a *p*-dimensional feature space is:

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://latex.codecogs.com/svg.latex?\fg_white%20\mathcal{N}(x_i\mid\mu_j,\Sigma_j)%20=%20\frac{1}{(2\pi)^{p/2}|\Sigma_j|^{1/2}}\exp\left(-\frac{1}{2}(x_i-\mu_j)^T\Sigma_j^{-1}(x_i-\mu_j)\right)">
    <img src="https://latex.codecogs.com/svg.latex?\fg_black%20\mathcal{N}(x_i\mid\mu_j,\Sigma_j)%20=%20\frac{1}{(2\pi)^{p/2}|\Sigma_j|^{1/2}}\exp\left(-\frac{1}{2}(x_i-\mu_j)^T\Sigma_j^{-1}(x_i-\mu_j)\right)" alt="Multivariate Gaussian Density">
  </picture>
</div>

- *π*<sub>j</sub> is the mixing weight of component *j* (with *π*<sub>j</sub> ≥ 0 and Σ<sub>j</sub> *π*<sub>j</sub> = 1).
- *μ*<sub>j</sub> ∈ ℝ<sup>p</sup> is the mean (center) of component *j*.
- Σ<sub>j</sub> ∈ ℝ<sup>p×p</sup> is the covariance matrix of component *j*. Two modes are supported:
  - `CovarianceType::Diagonal`: assumes conditionally independent features (feature-wise variance scaling), well suited for high-dimensional datasets where full covariance estimation would be singular or expensive.
  - `CovarianceType::Full`: models full cross-feature correlations for rotated elliptical clusters, stabilized with ridge regularization (*εI* via `reg_covar`).

In the **E-step**, EM computes the posterior responsibility *γ*<sub>ij</sub> = *P*(*z*<sub>i</sub> = *j* | *x*<sub>i</sub>) of component *j* for sample *i*:

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://latex.codecogs.com/svg.latex?\fg_white%20\gamma_{ij}%20=%20\frac{\pi_j\,\mathcal{N}(x_i\mid\mu_j,\Sigma_j)}{\sum_{l=0}^{k-1}\pi_l\,\mathcal{N}(x_i\mid\mu_l,\Sigma_l)}">
    <img src="https://latex.codecogs.com/svg.latex?\fg_black%20\gamma_{ij}%20=%20\frac{\pi_j\,\mathcal{N}(x_i\mid\mu_j,\Sigma_j)}{\sum_{l=0}^{k-1}\pi_l\,\mathcal{N}(x_i\mid\mu_l,\Sigma_l)}" alt="GMM E-Step Responsibility">
  </picture>
</div>

In the **M-step**, component parameters are updated from the effective responsibility mass *N*<sub>j</sub>:

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://latex.codecogs.com/svg.latex?\fg_white%20\pi_j%20=%20\frac{N_j}{n},\quad%20\mu_j%20=%20\frac{1}{N_j}\sum_{i=0}^{n-1}\gamma_{ij}x_i,\quad%20N_j%20=%20\sum_{i=0}^{n-1}\gamma_{ij}">
    <img src="https://latex.codecogs.com/svg.latex?\fg_black%20\pi_j%20=%20\frac{N_j}{n},\quad%20\mu_j%20=%20\frac{1}{N_j}\sum_{i=0}^{n-1}\gamma_{ij}x_i,\quad%20N_j%20=%20\sum_{i=0}^{n-1}\gamma_{ij}" alt="GMM M-Step Mean and Weight">
  </picture>
</div>

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://latex.codecogs.com/svg.latex?\fg_white%20\Sigma_j%20=%20\frac{1}{N_j}\sum_{i=0}^{n-1}\gamma_{ij}(x_i-\mu_j)(x_i-\mu_j)^T%20%2B%20\epsilon%20I">
    <img src="https://latex.codecogs.com/svg.latex?\fg_black%20\Sigma_j%20=%20\frac{1}{N_j}\sum_{i=0}^{n-1}\gamma_{ij}(x_i-\mu_j)(x_i-\mu_j)^T%20%2B%20\epsilon%20I" alt="GMM M-Step Covariance">
  </picture>
</div>

## Clustering Perspectives

![Clustering perspective](assets/cluster_shapes.png)

## Example Usage

The following example (adapted from the integration test suite on `gender.csv`) demonstrates a leak-free train/test workflow: splitting before scaling, fitting `MinMaxScaler` only on the training split, training a clustering model, inferring cluster-to-class labels on the training set, and evaluating both classification and clustering metrics on unseen test data.

```rust
use std::collections::HashMap;
use std::time::{Duration, Instant};

use cmeans::fuzzy::UpdateMethod;
use cmeans::gmm::CovarianceType;
use cmeans::preprocessing::MinMaxScaler;
use cmeans::{
    Clusterer, FuzzyMeans, GaussianMixtureModel, PossibilisticMeans, SubspaceKMeans,
};
use faer::Mat;

fn evaluate_model<C: Clusterer>(
    name: &str,
    model: &C,
    x_train: &Mat<f64>,
    y_train: &HashMap<String, Vec<usize>>,
    x_test: &Mat<f64>,
    y_test: &HashMap<String, Vec<usize>>,
    elapsed: Duration,
) {
    // 1. Infer cluster -> class mapping strictly on the training set
    let class_assignment = model.infer_classes(x_train, y_train);

    // 2. Evaluate on train and unseen test splits
    let train_preds = model.predict_classes(x_train, &class_assignment);
    let train_cm = cmeans::metrics::classification::confusion_matrix(y_train, &train_preds);
    let train_acc = cmeans::metrics::classification::accuracy(&train_cm);

    let test_preds = model.predict_classes(x_test, &class_assignment);
    let test_cm = cmeans::metrics::classification::confusion_matrix(y_test, &test_preds);
    let test_acc = cmeans::metrics::classification::accuracy(&test_cm);

    let test_dbi = cmeans::metrics::clustering::davies_bouldin_index(model, x_test);

    println!(
        "{name:<20} | Train Acc: {train_acc:.4} | Test Acc: {test_acc:.4} | Test DBI: {test_dbi:.4} | Time: {elapsed:.2?}"
    );
}

fn main() {
    let (x, y) = common::load_gender("tests/data/gender.csv", true);
    let mut rng = rand::rng();

    // 1. Split first (80% train / 20% test)
    let (x_train_raw, y_train, x_test_raw, y_test) =
        train_test_split_labeled(&x, &y, 0.8, &mut rng);

    // 2. Fit MinMaxScaler on training split only, then transform test split
    let (scaler, x_train) = MinMaxScaler::fit_transform(&x_train_raw);
    let x_test = scaler.transform(&x_test_raw);

    let k = 2;
    let max_iter = 100;

    // 3. Fit and evaluate Fuzzy C-Means
    let start = Instant::now();
    let model = FuzzyMeans::fit(k, 2.0, &x_train, max_iter, UpdateMethod::BatchCenterUpdate);
    evaluate_model("FuzzyMeans", &model, &x_train, &y_train, &x_test, &y_test, start.elapsed());

    // 4. The same evaluation pipeline applies to all other `Clusterer` models
    let start = Instant::now();
    let pcm = PossibilisticMeans::fit(k, 2.0, &x_train, max_iter);
    evaluate_model("PossibilisticMeans", &pcm, &x_train, &y_train, &x_test, &y_test, start.elapsed());

    let start = Instant::now();
    let skm = SubspaceKMeans::fit(k, 2.0, 1e-6, &x_train, max_iter);
    evaluate_model("SubspaceKMeans", &skm, &x_train, &y_train, &x_test, &y_test, start.elapsed());

    let start = Instant::now();
    let gmm = GaussianMixtureModel::fit(k, CovarianceType::Diagonal, &x_train, max_iter, 1e-4, 1e-2);
    evaluate_model("GMM (Diagonal)", &gmm, &x_train, &y_train, &x_test, &y_test, start.elapsed());
}
```

*Note:* `common::load_gender` and `train_test_split_labeled` are test-suite helpers for loading labeled CSVs into `(Mat<f64>, HashMap<String, Vec<usize>>)` and keeping class index maps synchronized across splits.

## Evaluation Metrics

`cmeans-rs` supports both **internal clustering metrics** (no ground-truth labels required) and **external classification metrics** (used when benchmarking unsupervised models against labeled datasets).

### Clustering Metrics (`cmeans::metrics::clustering`)

- **Davies-Bouldin Index (`davies_bouldin_index(model, x) -> f64`)**: Measures the average worst-case similarity ratio between each cluster and its most similar neighbor across all *c* clusters:

  <div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://latex.codecogs.com/svg.latex?\fg_white%20\text{DB}%20=%20\frac{1}{c}\sum_{i=0}^{c-1}\max_{j\neq%20i}\left(\frac{S_i%20%2B%20S_j}{M_{ij}}\right)">
    <img src="https://latex.codecogs.com/svg.latex?\fg_black%20\text{DB}%20=%20\frac{1}{c}\sum_{i=0}^{c-1}\max_{j\neq%20i}\left(\frac{S_i%20%2B%20S_j}{M_{ij}}\right)" alt="Davies-Bouldin Index">
  </picture>
</div>

  where *M*<sub>ij</sub> is the Euclidean distance between cluster centers *v*<sub>i</sub> and *v*<sub>j</sub>, and *S*<sub>i</sub> is the weighted root-mean-square intra-cluster scatter computed using the model's per-cluster sample weights `model.get_weights(x, i)` (generalizing seamlessly across hard assignments, fuzzy memberships, typicalities, and posterior responsibilities):

  <div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://latex.codecogs.com/svg.latex?\fg_white%20S_i%20=%20\sqrt{\frac{\sum_{r=0}^{n-1}w_{ir}\|x_r%20-%20v_i\|_2^2}{\sum_{r=0}^{n-1}w_{ir}}}">
    <img src="https://latex.codecogs.com/svg.latex?\fg_black%20S_i%20=%20\sqrt{\frac{\sum_{r=0}^{n-1}w_{ir}\|x_r%20-%20v_i\|_2^2}{\sum_{r=0}^{n-1}w_{ir}}}" alt="Weighted Intra-Cluster Scatter">
  </picture>
</div>

  - **Range:** [0, ∞). Lower values indicate more compact, better-separated clusters; `0.0` is returned when fewer than 2 clusters exist.
  - **Interpretation:** Values below `1.0` indicate that inter-cluster centroid separation dominates combined intra-cluster scatter on average. Very large values (or `∞`) typically signal overlapping or coincident centroids (where *M*<sub>ij</sub> → 0, which can occur in PCM under certain `m` values). Because it is an average over *c* clusters, a single colliding pair can be diluted when *c* is large.

- **Hard-Cluster Cosine Similarity (`hard_cluster_cosine_similarity(a, b) -> f64`)**: Compares two clusters (or a cluster and a ground-truth class) from their **sorted** sample row index slices *C*<sub>a</sub> and *C*<sub>b</sub> using the Ochiai / binary cosine overlap:

  <div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://latex.codecogs.com/svg.latex?\fg_white%20\text{sim}_{\cos}(C_a,C_b)%20=%20\frac{|C_a%20\cap%20C_b|}{\sqrt{|C_a|\cdot|C_b|}}">
    <img src="https://latex.codecogs.com/svg.latex?\fg_black%20\text{sim}_{\cos}(C_a,C_b)%20=%20\frac{|C_a%20\cap%20C_b|}{\sqrt{|C_a|\cdot|C_b|}}" alt="Hard Cluster Cosine Similarity">
  </picture>
</div>
  - **Range:** [0, 1]. Computed via a two-pointer scan in *O*(|*C*<sub>a</sub>| + |*C*<sub>b</sub>|) time without allocating dense indicator vectors. Useful for comparing cluster agreement within a model or across different algorithms, and used internally by `infer_classes`.

- **Model Objective (`model.objective(&x) -> f64`)**: Exposes each algorithm's native objective on any input matrix `x`—distortion/cost (lower is better) for `FuzzyMeans`, `PossibilisticMeans`, and `SubspaceKMeans`, and total observed marginal log-likelihood (higher is better) for `GaussianMixtureModel`.

- **Cluster Variance & Standard Deviation**: Per-cluster variance and standard deviation metrics (introduced in `v0.2.0`) for inspecting cluster dispersion.

### Classification Metrics (`cmeans::metrics::classification`)

When a dataset carries ground-truth labels, clustering quality can be assessed intuitively using standard classification metrics after aligning cluster IDs to class names via `infer_classes` and `predict_classes`. Class labels are represented as `HashMap<String, Vec<usize>>`, mapping each class name to its **sorted** sample row indices.

- **Confusion Matrix (`confusion_matrix(actual, predictions) -> HashMap<(String, String), usize>`)**: Builds a map keyed by `(actual_label, predicted_label)` pairs, where each entry counts the sorted set intersection |*Y*<sub>actual</sub> ∩ *Ŷ*<sub>pred</sub>| in *O*(*n* + *m*) time. Taking the union of keys across `actual` and `predictions` handles unpredicted classes gracefully by filling missing columns with `0`. Per-class precision, recall, and F1-score can be derived directly from its diagonal entries (`TP`), row sums (actual support), and column sums (predicted counts).
- **Accuracy (`accuracy(cm) -> f64`)**: Computes overall classification accuracy as the sum of diagonal counts divided by the total sample count in the confusion matrix.

## How `infer_classes` Works

Clustering algorithms produce arbitrary numeric cluster indices (`0..c`) that have no intrinsic connection to semantic class labels. `infer_classes` is defined on the `Clusterer` trait so every model (`FuzzyMeans`, `PossibilisticMeans`, `SubspaceKMeans`, and `GaussianMixtureModel`) can be aligned with ground-truth labels and evaluated as a classifier:

```rust
fn infer_classes(
    &self,
    x: &Mat<f64>,
    class_labels: &HashMap<String, Vec<usize>>,
) -> HashMap<usize, String>
```

1. **Hard assignment grouping**: Calls `self.predict_hard(x)` and groups sample row indices by their assigned cluster ID (`cluster_idx -> Vec<usize>`). Because sample indices are visited `0..n`, each cluster's index vector is naturally sorted in ascending order.
2. **Cosine similarity matching**: For each populated cluster *C*<sub>k</sub>, computes `hard_cluster_cosine_similarity(&cluster_indexes, class_indexes)` against every ground-truth class *Y*<sub>c</sub> in `class_labels`. Normalizing by the geometric mean √(|*C*<sub>k</sub>| · |*Y*<sub>c</sub>|) prevents large clusters or majority classes from dominating purely by raw overlap count.
3. **Greedy assignment**: Maps each cluster ID *k* to the class label with the highest similarity score (`argmax`), returning a `HashMap<usize, String>`.
4. **Prediction (`predict_classes`)**: Passing that mapping and a feature matrix (e.g., `x_test`) into `model.predict_classes(&x_test, &class_assignment)` converts hard cluster assignments back into `HashMap<String, Vec<usize>>`. If multiple clusters map to the same class label, their sample indices are merged.

### Important Caveats

- **Prevent leakage in train/test benchmarks**: Call `infer_classes` strictly on the **training** split (`x_train`, `y_train`), then pass the resulting map to `predict_classes` on the unseen **test** split (`x_test`).
- **Many-to-one mapping**: Because each cluster selects its best-matching class independently, two clusters can map to the same class label—leaving an overlapping or minority class unrepresented (0% recall) if no cluster aligns most strongly with it.
- **Sorted input slices**: `hard_cluster_cosine_similarity` relies on a two-pointer scan, so index slices provided in `class_labels` must be sorted in ascending order.

## Hyperparameter Tuning & Tips

- **Subspace Exponent (`alpha` / `beta`)**: Controls the strength of feature weighting. Recommended ranges for high-dimensional genomic/expression data fall between **3.3 and 5.3**. Higher values enforce stricter feature selection, while lower values behave closer to standard weighted K-Means.
- **PCM Fuzzifier (`m`)**: Defaulting to `m = 2.0` is generally recommended for PCM-II. Values `m < 2.0` can shrink *γ*<sub>j</sub> and typicalities toward zero across iterations, while values `m > 2.0` can allow cluster centers to become coincident (showing up as a spike in Davies-Bouldin Index).
- **GMM Covariance & Regularization**: Use `CovarianceType::Diagonal` for high-dimensional (`p >> n`) datasets to avoid singular matrices and keep EM fast. Use `CovarianceType::Full` with a small positive `reg_covar` when sample count comfortably exceeds dimensionality and features are correlated.
- **Random Seeding**: All four models can settle into local optima depending on initial placement; running multiple random restarts or sweeping hyperparameters is recommended.

## What's New

🚀 **What's New in v0.2.0**

- Disk I/O & Serialization: Full `serde` support for seamlessly saving and loading trained models to and from disk.
- Cluster Variance Metrics: Calculate cluster variance and standard deviations.

🚀 **What's New in v0.3.0**

- Enhance preprocessing module with `MinMaxScaler` and a function to drop zero-variance columns from a matrix.
- Provide a utility function to read a CSV file into a `faer` matrix.

🚀 **What's New in v0.4.0**

- **Possibilistic C-Means (`PossibilisticMeans`)**: Added adaptive PCM-II clustering with unnormalized typicality scores and dynamic scale (`gamma`) estimation, initialized from a preliminary Fuzzy C-Means pass.
- **Gaussian Mixture Model (`GaussianMixtureModel`)**: Added EM-based probabilistic clustering supporting `CovarianceType::Diagonal` and ridge-regularized `CovarianceType::Full` covariance modes, log-sum-exp numerical stability, cached precision/log-determinants, `rayon`-parallelized component updates, and marginal log-likelihood evaluation via `objective`.
- **Unified `Clusterer` Trait (`src/interface.rs`)**: Unified `FuzzyMeans`, `PossibilisticMeans`, `SubspaceKMeans`, and `GaussianMixtureModel` under a shared trait exposing `fit`, `fit_multiple`, `predict_hard`, `predict_proba`, `get_weights`, `get_members`, `get_clusters`, `objective`, `infer_classes`, `predict_classes`, and default JSON `save`/`load`.
- **Parallel Multi-Start Restarts (`Clusterer::fit_multiple`)**: Run independent random initializations in parallel with `rayon`, automatically retaining the model with the best converged `objective` (minimizing cost/distortion for FCM, PCM, and Subspace K-Means; maximizing marginal log-likelihood for GMM).
- **Clustering & Classification Metrics (`cmeans::metrics`)**: Added `davies_bouldin_index` (weighted via each model's `get_weights`), `hard_cluster_cosine_similarity` for set-overlap comparison, and classification evaluation helpers (`confusion_matrix`, `accuracy`) for assessing unsupervised models aligned via `infer_classes`.
- **Subspace K-Means Improvements**: Added `predict_hard`, `predict_proba`, `get_members`, and `get_centers`/`get_clusters`, strict `alpha > 1.0` validation, initial objective tracking, empty-cluster re-seeding, and zero-allocation column-wise `update_centers` and `update_weights`.

## Roadmap & Future Development

- [ ] **Additional Unsupervised Internal Validation Metrics**: Expand beyond Davies-Bouldin Index with native support for Weighted Silhouette Coefficient and Calinski-Harabasz Index (plus per-cluster worst-case ratio diagnostics alongside the mean DBI).
- [ ] **External & Soft-Cluster Comparison Metrics**: Add Adjusted Rand Index (ARI), Normalized Mutual Information (NMI), soft-assignment cosine similarity matrices, and per-class classification report helpers (precision, recall, F1-score, macro/weighted averages).
- [ ] **Feature Weight Entropy & Sparsity Diagnostics**: Implement entropy tracking for the weight matrix *W* in `SubspaceKMeans` to detect and prevent uniform dimension weight collapse or noise hyper-concentration.
- [ ] **Parallelize `PossibilisticMeans::fit` (`rayon`)**: Update clusters independently in parallel via `clusters.par_iter_mut()` (`update_tau`, `update_gamma`, and `update_v`).
- [ ] **Parallelize `SubspaceKMeans` Distance Calculations (`rayon`)**: Compute per-cluster weighted distance rows in parallel via `clusters.par_iter().map(...)`.
- [ ] **Complete `GaussianMixtureModel` Verification & Seeding**: Expand unit tests for monotonic log-likelihood, elliptical cluster recovery, high-dimensional diagonal stability, and Serde JSON round-trips; consider optional K-Means/Subspace seeding to reduce sensitivity on tilted overlapping geometries.
- [ ] **Wrap `kmedoids` (`FasterPAM`)**: Expose `KMedoids` behind an optional Cargo feature flag (`kmedoids`) with `predict_hard`, `get_members`, and a `Clusterer` implementation.
- [ ] **Parallel Multi-Model Training/Comparison Helper**: Add a helper or macro to fit multiple heterogeneous `Clusterer` implementations concurrently via `rayon` and compare their validation scores.
- [ ] **HDLSS Benchmarks & `hrbf` Integration**: Expand integration benchmarks across additional high-dimensional biological datasets (e.g., Golub Leukemia, UCI Arcene, UCI Mice Protein Expression) and connect `cmeans` to the downstream `hrbf` (Heterogeneous RBF) ensemble crate.