use std::time::{Duration, Instant};

use cmeans::UpdateMethod;
use cmeans::gmm::CovarianceType;
use cmeans::utils::{Axis, submat};
use cmeans::preprocessing::{MinMaxScaler, StandardScaler, log2_transform};
use cmeans::{
    Clusterer, FuzzyMeans, gmm::GaussianMixtureModel, pcm::PossibilisticMeans,
    subspace::SubspaceKMeans,
};
use faer::Mat;
use rand::seq::SliceRandom;
use std::collections::HashMap;

mod common;

/// Builds a leave-one-out fold holding out `holdout_idx`.
fn make_loo_fold(
    x: &Mat<f64>,
    row_labels: &[String],
    holdout_idx: usize,
) -> (Mat<f64>, HashMap<String, Vec<usize>>, Mat<f64>, String) {
    let (nrows, ncols) = x.shape();
    let mut x_train = Mat::zeros(nrows - 1, ncols);
    let mut x_test = Mat::zeros(1, ncols);
    let mut y_train: HashMap<String, Vec<usize>> = HashMap::new();

    x_test.row_mut(0).copy_from(x.row(holdout_idx));
    let test_label = row_labels[holdout_idx].clone();

    let mut train_row = 0;
    for i in 0..nrows {
        if i == holdout_idx {
            continue;
        }
        x_train.row_mut(train_row).copy_from(x.row(i));
        y_train
            .entry(row_labels[i].clone())
            .or_default()
            .push(train_row);
        train_row += 1;
    }

    (x_train, y_train, x_test, test_label)
}

/// Runs LOOCV for any clustering model via a `fit_fn` closure.
fn run_loocv<C, F>(name: &'static str, x: &Mat<f64>, y: &HashMap<String, Vec<usize>>, fit_fn: F)
where
    C: Clusterer,
    F: Fn(&Mat<f64>) -> C,
{
    let nrows = x.nrows();
    let mut row_labels = vec![String::new(); nrows];
    for (label, indices) in y {
        for &idx in indices {
            row_labels[idx] = label.clone();
        }
    }

    let start = Instant::now();
    let mut correct = 0usize;
    let mut conf_mat: HashMap<(String, String), usize> = HashMap::new();

    for i in 0..nrows {
        let (x_train_raw, y_train, x_test_raw, true_label) = make_loo_fold(x, &row_labels, i);

        let (scaler, x_train) = StandardScaler::fit_transform(&x_train_raw);
        let x_test = scaler.transform(&x_test_raw);

        let model = fit_fn(&x_train);
        let mapping = model.infer_classes(&x_train, &y_train);
        let pred_cluster = model.predict_hard(&x_test)[0];
        let pred_label = mapping
            .get(&pred_cluster)
            .cloned()
            .unwrap_or_else(|| "unknown".to_string());

        if pred_label == true_label {
            correct += 1;
        }
        *conf_mat.entry((true_label, pred_label)).or_default() += 1;
    }

    let elapsed: Duration = start.elapsed();
    let acc = correct as f64 / nrows as f64;
    println!("=== {name} (LOOCV) ===");
    println!("Correct: {correct}/{nrows} | Accuracy: {acc:.4} | Time: {elapsed:.2?}");
    println!("Confusion matrix: {conf_mat:?}\n");
}

#[test]
fn benchmark_all_methods_on_alon_loocv() {
    let k = 2;
    let max_iter = 100;
    let (x, y) = common::load_gender("tests/data/alon.csv", true);

    let mut idx: Vec<usize> = (0..x.ncols()).collect();
    idx.shuffle(&mut rand::rng()); 
    idx.truncate(250);

    let x = submat(&x, &idx, Axis::Vertical);

    run_loocv("SubspaceKMeans", &x, &y, |xt| {
        SubspaceKMeans::fit(k, 4.7, 1e-6, xt, max_iter)
    });

    run_loocv("FuzzyMeans", &x, &y, |xt| {
        FuzzyMeans::fit(k, 1.5, xt, max_iter, UpdateMethod::ImmediateCenterUpdate)
    });

    run_loocv("GMM (Diagonal)", &x, &y, |xt| {
        GaussianMixtureModel::fit(k, CovarianceType::Diagonal, xt, max_iter, 1e-4, 1e-2)
    });
    run_loocv("PossibilisticMeans", &x, &y, |xt| {
        PossibilisticMeans::fit(k, 1.8, xt, max_iter)
    });
}
