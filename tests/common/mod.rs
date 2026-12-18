use csv::ReaderBuilder;
use faer::Mat;
use std::collections::HashMap;
use std::path::Path;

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

pub fn load_gender<P: AsRef<Path>>(path: P) -> (Mat<f64>, HashMap<String, Vec<usize>>) {
    load_iris(path)
}

pub fn load_iris<P: AsRef<Path>>(path: P) -> (Mat<f64>, HashMap<String, Vec<usize>>) {
    let mut rdr = ReaderBuilder::new()
        .has_headers(true)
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
    let (x, y) = load_gender("tests/data/gender.csv");
    assert_eq!(y.keys().len(), 2);
    assert_eq!(x.nrows(), 10_000);
}
