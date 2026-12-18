use std::time::Instant;

use cmeans::UpdateMethod;
use cmeans::gmm::CovarianceType;
use cmeans::preprocessing::MinMaxScaler;
use cmeans::utils::export_results_to_csv;
use cmeans::utils::train_test_split_labeled;
use cmeans::{
    FuzzyMeans, gmm::GaussianMixtureModel, pcm::PossibilisticMeans, subspace::SubspaceKMeans,
};

mod common;

#[test]
fn benchmark_all_methods_on_gender_split() {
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
    let mut results = Vec::with_capacity(4);

    // 1. Fuzzy C-Means
    let start = Instant::now();
    let fcm = FuzzyMeans::fit(k, 2.0, &x_train, max_iter, UpdateMethod::BatchCenterUpdate);
    results.push(common::evaluate_model(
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
    results.push(common::evaluate_model(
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
    results.push(common::evaluate_model(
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
    results.push(common::evaluate_model(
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
