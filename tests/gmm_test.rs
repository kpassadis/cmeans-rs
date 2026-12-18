use cmeans::gmm::{CovarianceType, GaussianMixtureModel};
use cmeans::{Clusterer, metrics};
use std::collections::HashMap;
mod common;

#[test]
fn gmm_test_on_gender() {
    let (x, y) = common::load_gender("tests/data/gender.csv", true);
    let max_iter = 100;
    let k = 2;
    let cov_type = CovarianceType::Diagonal;
    let tol = 0.0001;
    let reg_covar = 0.01;
    let gmm: GaussianMixtureModel =
        GaussianMixtureModel::fit(k, cov_type, &x, max_iter, tol, reg_covar);

    let memberships = gmm.predict_hard(&x);
    let memberships = memberships.into_iter().enumerate().fold(
        HashMap::<usize, Vec<usize>>::new(),
        |mut acc, (idx, cluster_idx)| {
            if acc.get(&cluster_idx).is_some() {
                acc.get_mut(&cluster_idx).unwrap().push(idx);
            } else {
                acc.insert(cluster_idx, vec![idx]);
            }

            acc
        },
    );

    let class_assignment = gmm.infer_classes(&x, &y);
    println!("{:?}", memberships);
    println!("{:?}", y);
    println!("{:?}", class_assignment);

    let predictions = gmm.predict_classes(&x, &class_assignment);

    let conf_mat = cmeans::metrics::classification::confusion_matrix(&y, &predictions);
    let acc = cmeans::metrics::classification::accuracy(&conf_mat);
    println!("{:?}", conf_mat);
    println!("Accuracy: {acc}");

    let dbi = metrics::clustering::davies_bouldin_index(&gmm, &x);

    println!("{dbi}");
}

#[test]
fn test_gmm_on_iris() {
    let (x, groups) = common::load_iris("tests/data/iris.csv", true);
    let max_iter = 100;
    let k = 3;
    let cov_type = CovarianceType::Diagonal;
    let tol = 0.0001;
    let reg_covar = 0.01;
    let gmm: GaussianMixtureModel =
        GaussianMixtureModel::fit(k, cov_type, &x, max_iter, tol, reg_covar);

    let memberships = gmm.predict_hard(&x);
    let memberships = memberships.into_iter().enumerate().fold(
        HashMap::<usize, Vec<usize>>::new(),
        |mut acc, (idx, cluster_idx)| {
            if acc.get(&cluster_idx).is_some() {
                acc.get_mut(&cluster_idx).unwrap().push(idx);
            } else {
                acc.insert(cluster_idx, vec![idx]);
            }

            acc
        },
    );

    let class_assignment = gmm.infer_classes(&x, &groups);
    println!("{:?}", memberships);
    println!("{:?}", groups);
    println!("{:?}", class_assignment);

    let predictions = gmm.predict_classes(&x, &class_assignment);

    let conf_mat = cmeans::metrics::classification::confusion_matrix(&groups, &predictions);
    let acc = cmeans::metrics::classification::accuracy(&conf_mat);
    println!("{:?}", conf_mat);
    println!("Accuracy: {acc}");

    let dbi = metrics::clustering::davies_bouldin_index(&gmm, &x);

    println!("{dbi}");
}
