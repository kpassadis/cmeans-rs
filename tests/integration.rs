use cmeans::preprocessing::StandardScaler;
use cmeans::subspace::SubspaceKMeans;
use cmeans::utils;
use itertools::Itertools;

mod common;

#[test]
fn load_iris_returns_array() {
    let (x, groups) = common::load_iris("tests/data/iris.csv", true);
    assert_eq!(x.nrows(), 150);
    assert_eq!(x.ncols(), 4);
    assert_eq!(groups.keys().len(), 3);
    println!("{:?}", groups);
}

#[test]
fn iris_data_is_clustered() {
    let (x, _) = common::load_iris("tests/data/iris.csv", true);
    let model =
        cmeans::FuzzyMeans::fit(3, 2.0, &x, 150, cmeans::UpdateMethod::ImmediateCenterUpdate);
    let memberships = model.predict_memberships(&x);
    assert_eq!(memberships.ncols(), 3);
    let preds = model.predict_hard(&x);
    // Check each class chunk (50 samples) has a dominant cluster
    for (chunk_idx, chunk) in preds.chunks(50).enumerate() {
        let counts = chunk.iter().counts();
        let (&_label, &max) = counts.iter().max_by_key(|(_, v)| *v).unwrap();

        assert!(
            max >= 30,
            "chunk {chunk_idx} not clustered: counts={counts:?}"
        );
    }
}

#[test]
fn test_faithful() {
    let c = 10;
    let x = common::load_faithful("tests/data/faithful_geyser.csv");
    let model =
        cmeans::FuzzyMeans::fit(c, 2.0, &x, 150, cmeans::UpdateMethod::ImmediateCenterUpdate);
    let memberships = model.predict_memberships(&x);
    assert_eq!(memberships.ncols(), c);
    let eps = 1e-4;
    for row in memberships.row_iter() {
        let sum = row.sum();
        assert!((1.0 - eps <= sum) && (sum <= 1.0 + eps));
    }

    //println!("{:?}", model.evaluate(&x));
}

#[test]
fn test_wine() {
    let (x, y) = common::load_wine("tests/data/wine.csv");
    assert_eq!(x.shape().0, 178);
    assert_eq!(x.shape().0, y.shape().0);

    let scaler = StandardScaler::fit(&x);
    let x_scaled = scaler.transform(&x);

    let model = SubspaceKMeans::fit(3, 2.0, 1e-6, &x_scaled, 30);
    println!("{:?}", model.get_progress());
    println!("{:?}", model.get_cluster_members());
    println!("{:?}", model.get_weights());
}

#[test]
fn test_breast_cancer_subspace() {
    let (x, y) = common::load_breast_cancer("tests/data/breast_cancer.csv");
    assert_eq!(x.shape().0, y.shape().0);

    let scaler = StandardScaler::fit(&x);
    let x_scaled = scaler.transform(&x);

    let model = SubspaceKMeans::fit(2, 2.0, 1e-6, &x_scaled, 30);
    println!("{:?}", model.get_cluster_members());
    println!("{:?}", model.get_weights());

    let weights = model.get_weights();
    let progress = model.get_progress();
    println!("{}", utils::print_membership_matrix(weights, 0));
}

#[test]
fn test_breast_cancer_cmeans() {
    let (x, y) = common::load_breast_cancer("tests/data/breast_cancer.csv");
    assert_eq!(x.shape().0, y.shape().0);

    let scaler = StandardScaler::fit(&x);
    let x_scaled = scaler.transform(&x);
    let model = cmeans::FuzzyMeans::fit(
        2,
        2.0,
        &x_scaled,
        20,
        cmeans::UpdateMethod::ImmediateCenterUpdate,
    );
    let memberships = model.predict_memberships(&x_scaled);
    let hard = model.predict_hard(&x_scaled);
    println!("{:?}", hard);
    println!("{:?}", model.get_history());
}
