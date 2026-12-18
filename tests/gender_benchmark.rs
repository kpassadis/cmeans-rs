use std::collections::HashMap;
use std::time::{Duration, Instant};

use cmeans::UpdateMethod;
use cmeans::gmm::CovarianceType;
use cmeans::metrics::{classification, clustering};
use cmeans::preprocessing::MinMaxScaler;
use cmeans::utils::export_results_to_csv;
use cmeans::utils::train_test_split_labeled;
use cmeans::{
    Clusterer, FuzzyMeans, gmm::GaussianMixtureModel, pcm::PossibilisticMeans,
    subspace::SubspaceKMeans,
};

use faer::Mat;

mod common;

struct BenchResult {
    name: &'static str,
    train_acc: f64,
    test_acc: f64,
    test_dbi: f64,
    elapsed: Duration,
    test_preds: HashMap<String, Vec<usize>>,
}

fn evaluate_model<C: Clusterer>(
    name: &'static str,
    model: &C,
    x_train: &Mat<f64>,
    y_train: &HashMap<String, Vec<usize>>,
    x_test: &Mat<f64>,
    y_test: &HashMap<String, Vec<usize>>,
    elapsed: Duration,
) -> BenchResult {
    // 1. Infer cluster -> class mapping strictly on the training set
    let class_assignment = model.infer_classes(x_train, y_train);

    // 2. Evaluate on train and unseen test splits
    let train_preds = model.predict_classes(x_train, &class_assignment);
    let train_cm = classification::confusion_matrix(y_train, &train_preds);
    let train_acc = classification::accuracy(&train_cm);

    let test_preds = model.predict_classes(x_test, &class_assignment);
    let test_cm = classification::confusion_matrix(y_test, &test_preds);
    let test_acc = classification::accuracy(&test_cm);

    let test_dbi = clustering::davies_bouldin_index(model, x_test);

    println!("=== {name} ===");
    println!("Class mapping (train): {class_assignment:?}");
    println!("Test confusion matrix: {test_cm:?}");
    println!(
        "Train Acc: {train_acc:.4} | Test Acc: {test_acc:.4} | Test DBI: {test_dbi:.4} | Time: {:.2?}\n",
        elapsed
    );

    BenchResult {
        name,
        train_acc,
        test_acc,
        test_dbi,
        elapsed,
        test_preds,
    }
}

#[test]
fn benchmark_all_methods_on_gender_split() {
    let (x, y) = common::load_gender("tests/data/gender.csv");
    let mut rng = rand::rng();

    // 1. Split first (80% train / 20% test)
    let (x_train_raw, y_train, x_test_raw, y_test) =
        train_test_split_labeled(&x, &y, 0.8, &mut rng);

    // 2. Fit MinMaxScaler on training split only, then transform test split
    let (scaler, x_train) = MinMaxScaler::fit_transform(&x_train_raw);
    let x_test = scaler.transform(&x_test_raw);

    let k = 2;
    let max_iter = 100;
    let mut results = Vec::with_capacity(4);

    // 1. Fuzzy C-Means
    let start = Instant::now();
    let fcm = FuzzyMeans::fit(k, 2.0, &x_train, max_iter, UpdateMethod::BatchCenterUpdate);
    results.push(evaluate_model(
        "FuzzyMeans",
        &fcm,
        &x_train,
        &y_train,
        &x_test,
        &y_test,
        start.elapsed(),
    ));

    // 3. Subspace K-Means
    let start = Instant::now();
    let subspace = SubspaceKMeans::fit(k, 2.0, 1e-6, &x_train, max_iter);
    results.push(evaluate_model(
        "SubspaceKMeans",
        &subspace,
        &x_train,
        &y_train,
        &x_test,
        &y_test,
        start.elapsed(),
    ));

    // 4. Gaussian Mixture Model
    let start = Instant::now();
    let gmm =
        GaussianMixtureModel::fit(k, CovarianceType::Diagonal, &x_train, max_iter, 1e-4, 1e-2);
    results.push(evaluate_model(
        "GMM (Diagonal)",
        &gmm,
        &x_train,
        &y_train,
        &x_test,
        &y_test,
        start.elapsed(),
    ));

    // 2. Possibilistic C-Means
    let start = Instant::now();
    let pcm = PossibilisticMeans::fit(k, 2.0, &x_train, max_iter);
    results.push(evaluate_model(
        "PossibilisticMeans",
        &pcm,
        &x_train,
        &y_train,
        &x_test,
        &y_test,
        start.elapsed(),
    ));

    // Summary table
    println!(
        "{:<20} {:>10} {:>10} {:>10} {:>12}",
        "Method", "Train Acc", "Test Acc", "Test DBI", "Time"
    );
    println!("{}", "-".repeat(66));
    for r in &results {
        println!(
            "{:<20} {:>10.4} {:>10.4} {:>10.4} {:>12.2?}",
            r.name, r.train_acc, r.test_acc, r.test_dbi, r.elapsed
        );
    }

    export_results_to_csv(
        "gender_results.csv",
        &x_test,
        &["Height", "Weight", "BMI"],
        &y_test,
        &[
            ("FuzzyMeans", &results[0].test_preds),
            ("SubspaceKMeans", &results[1].test_preds),
            ("GMM", &results[2].test_preds),
            ("PossibilisticMeans", &results[3].test_preds),
        ],
    )
    .expect("Failed to write test results to file");
}
