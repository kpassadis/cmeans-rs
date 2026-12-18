use cmeans::Clusterer;
use csv::ReaderBuilder;
use faer::Mat;
use std::collections::HashMap;
use std::path::Path;
use std::time::Duration;

pub struct BenchResult {
    pub(crate) name: &'static str,
    pub(crate) train_acc: f64,
    pub(crate) test_acc: f64,
    pub(crate) test_dbi: f64,
    pub(crate) elapsed: Duration,
    pub(crate) test_preds: HashMap<String, Vec<usize>>,
}

pub fn evaluate_model<C: Clusterer>(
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
    let train_cm = cmeans::metrics::classification::confusion_matrix(y_train, &train_preds);
    let train_acc = cmeans::metrics::classification::accuracy(&train_cm);

    let test_preds = model.predict_classes(x_test, &class_assignment);
    let test_cm = cmeans::metrics::classification::confusion_matrix(y_test, &test_preds);
    let test_acc = cmeans::metrics::classification::accuracy(&test_cm);

    let test_dbi = cmeans::metrics::clustering::davies_bouldin_index(model, x_test);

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

pub fn load_breast_cancer<P: AsRef<Path>>(path: P) -> (Mat<f64>, Mat<f64>) {
    let mut rdr = ReaderBuilder::new()
        .has_headers(true)
        .from_path(path)
        .unwrap();

    let mut x: Vec<Vec<f64>> = Vec::new();
    let mut y: Vec<f64> = Vec::new();

    rdr.records().for_each(|r| {
        let r = r.unwrap();
        let mut x_row: Vec<f64> = Vec::new();
        r.iter().enumerate().for_each(|(j, x)| {
            if j == 1 {
                let value = if x == "M" { 1.0 } else { 0.0 };
                y.push(value);
            }
            if j > 1 {
                let value: f64 = x.parse().unwrap();
                x_row.push(value);
            }
        });
        x.push(x_row);
    });

    let n = x.len();
    let p = x[0].len();
    let mut x_mat = Mat::<f64>::zeros(n, p);
    let mut y_mat = Mat::<f64>::zeros(n, 1);

    for i in 0..n {
        y_mat[(i, 0)] = y[i];
        for j in 0..p {
            x_mat[(i, j)] = x[i][j];
        }
    }

    (x_mat, y_mat)
}

pub fn load_wine<P: AsRef<Path>>(path: P) -> (Mat<f64>, Mat<f64>) {
    let mut rdr = ReaderBuilder::new()
        .has_headers(true)
        .from_path(path)
        .unwrap();

    let mut x: Vec<Vec<f64>> = Vec::new();
    let mut y: Vec<f64> = Vec::new();

    rdr.records().for_each(|r| {
        let r = r.unwrap();
        let mut x_row: Vec<f64> = Vec::new();
        r.iter().enumerate().for_each(|(j, x)| {
            let value: f64 = x.parse().unwrap();
            if j == 0 {
                y.push(value);
            } else {
                x_row.push(value);
            }
        });
        x.push(x_row);
    });

    let n = x.len();
    let p = x[0].len();
    let mut x_mat = Mat::<f64>::zeros(n, p);
    let mut y_mat = Mat::<f64>::zeros(n, 1);

    for i in 0..n {
        y_mat[(i, 0)] = y[i];
        for j in 0..p {
            x_mat[(i, j)] = x[i][j];
        }
    }

    (x_mat, y_mat)
}

pub fn load_faithful<P: AsRef<Path>>(path: P) -> Mat<f64> {
    let mut rdr = ReaderBuilder::new()
        .has_headers(true)
        .from_path(path)
        .unwrap();

    let array = rdr
        .records()
        .map(|r| {
            let r = r.unwrap();
            r.iter()
                .map(|x| {
                    let x: f64 = x.parse().unwrap();
                    x
                })
                .collect::<Vec<f64>>()
        })
        .collect::<Vec<Vec<f64>>>();

    let n = array.len();
    let p = array[0].len();
    let mut x = Mat::<f64>::zeros(n, p);
    for i in 0..n {
        for j in 0..p {
            x[(i, j)] = array[i][j];
        }
    }

    x
}

pub fn load_synthetic() -> (Mat<f64>, HashMap<String, Vec<usize>>) {
    load_iris("tests/data/synthetic_clusters_abc.csv", true)
}

pub fn load_traffic_signs() -> (Mat<f64>, HashMap<String, Vec<usize>>) {
    load_iris("tests/data/traffic_signs.csv", true)
}

pub fn load_gender<P: AsRef<Path>>(
    path: P,
    has_headers: bool,
) -> (Mat<f64>, HashMap<String, Vec<usize>>) {
    load_iris(path, has_headers)
}

pub fn load_iris<P: AsRef<Path>>(
    path: P,
    has_headers: bool,
) -> (Mat<f64>, HashMap<String, Vec<usize>>) {
    let mut rdr = ReaderBuilder::new()
        .has_headers(has_headers)
        .from_path(path)
        .unwrap();

    let mut groups: HashMap<String, Vec<usize>> = HashMap::new();

    let input_array: Vec<Vec<f64>> = rdr
        .records()
        .enumerate()
        .map(|(i, r)| {
            let r = r.unwrap();
            let r: Vec<f64> = r
                .iter()
                .map(|x| {
                    let f: Result<f64, _> = x.parse();
                    (i, f, x)
                })
                .map(|(i, r, s)| {
                    if r.is_err() {
                        let indexes = groups.get_mut(s);
                        if let Some(indexes) = indexes {
                            indexes.push(i);
                        } else {
                            groups.insert(s.to_owned(), vec![i]);
                        }
                    }
                    r
                })
                .filter(|x| x.is_ok())
                .map(|x| x.unwrap())
                .collect();
            r
        })
        .collect();

    let n = input_array.len();
    let p = input_array[0].len();
    let mut x = Mat::<f64>::zeros(n, p);
    for i in 0..n {
        for j in 0..p {
            x[(i, j)] = input_array[i][j];
        }
    }

    (x, groups)
}

#[test]
fn test_load_gender() {
    let (x, y) = load_gender("tests/data/gender.csv", true);
    assert_eq!(y.keys().len(), 2);
    assert_eq!(x.nrows(), 10_000);
}
