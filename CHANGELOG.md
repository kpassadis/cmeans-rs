# Changelog

All notable changes to `cmeans-rs` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Possibilistic C-Means (`PCM`) clustering model with adaptive bandwidth estimation (`gamma`).
- `SubspaceKMeans::predict` and `SubspaceKMeans::get_centers` methods.
- Empty-cluster re-seeding and strict `alpha > 1.0` validation in `SubspaceKMeans`.

### Changed
- Optimized `SubspaceKMeans::update_centers` and `update_weights` to compute column-wise without intermediate matrix allocations.

## [0.3.1] - 2026-03-XX

### Fixed
- Guarded `utils::load_csv_to_mat` against empty files and jagged row lengths instead of panicking on `rows[0]`.

## [0.3.0] - 2026-03-XX

### Added
- `preprocessing` module featuring `MinMaxScaler`, `log2_transform`, and `drop_zero_variance_columns`.
- Dependency-free `utils::load_csv_to_mat` helper.

## [0.2.0] - 2026-02-XX

### Added
- `SubspaceKMeans` clustering algorithm for high-dimensional datasets.
- Custom Serde proxies (`mat_serde` and `option_mat_serde`) for `faer::Mat<f64>` serialization and disk JSON I/O (`save_model_to_json`, `load_model_from_json`).

### Fixed

- Strict alpha > 1.0 Validation: Replaced silent .max(1.5) clamping with assert!(alpha > 1.0, "alpha must be > 1.0"), and updated test_weighted_distances_shape to pass alpha = 1.5.

- Initial Objective Tracking & Empty Cluster Re-seeding: Recorded the initial objective value at the end of init() so get_progress() always contains at least one score even if convergence happens immediately, and added empty-cluster re-seeding in update_centers (moving an empty cluster to the sample furthest from its current assigned center and resetting its weights uniformly in update_weights).

- Zero-Allocation update_centers & update_weights: Eliminated submat and dists heap allocations by accumulating column-wise directly over faer::Mat (which is column-major, making j in 0..p the outer loop cache-friendly).

- Exposed get_centers and predict + Fixed test_init Float Comparison: Added get_centers(&self) -> &Mat<f64> and predict(&self, x: &Mat<f64>) -> Vec<usize>, and replaced as usize truncation in test_init with a floating-point tolerance check.

## [0.4.0] - 2026-12-19

- Added possibilistic means and gaussian mixture models
- Created a unified interface for all clustering methods
- Added the capability to infer classes when used in cliassification mode
- Added the possibility to restart and escape local minima