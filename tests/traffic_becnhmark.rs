use std::time::Instant;

use cmeans::UpdateMethod;
use cmeans::gmm::CovarianceType;
use cmeans::utils::train_test_split_labeled;
use cmeans::{
    FuzzyMeans, gmm::GaussianMixtureModel, pcm::PossibilisticMeans, subspace::SubspaceKMeans,
};
use faer::{unzip, zip};

mod common;

#[test]
fn benchmark_all_methods_on_traffic_signs_split() {
    let (mut x, y) = common::load_traffic_signs();
    zip!(&mut x).for_each(|unzip!(v)| *v /= 255.0);

    let mut rng = rand::rng();

    let (x_train, y_train, x_test, y_test) =
        train_test_split_labeled(&x, &y, 0.85, &mut rng);

    let k = 3;
    let max_iter = 300;
    let mut results = Vec::with_capacity(4);

    // 1. Fuzzy C-Means
    let start = Instant::now();
    let fcm = FuzzyMeans::fit(k, 1.1, &x_train, max_iter, UpdateMethod::ImmediateCenterUpdate);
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
    let subspace = SubspaceKMeans::fit(k, 1.45, 1e-4, &x_train, max_iter);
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
        GaussianMixtureModel::fit(k, CovarianceType::Full, &x_train, max_iter, 1e-4, 1e-5);
    results.push(common::evaluate_model(
        "GMM (Full)",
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

}
