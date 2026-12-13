//! Shared geometry functions, and the reference example of the zero-copy
//! binding pattern used by every program module.

use aseis_core::geom;
use ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

/// Fault normals and slip vectors (north, east, down) of mechanisms.
///
/// Inputs are borrowed without copying; the two (n, 3) outputs are moved
/// into numpy without copying.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn sdr_to_vectors<'py>(
    py: Python<'py>,
    strike: PyReadonlyArray1<'py, f64>,
    dip: PyReadonlyArray1<'py, f64>,
    rake: PyReadonlyArray1<'py, f64>,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
    let (s, d, r) = (strike.as_array(), dip.as_array(), rake.as_array());
    if s.len() != d.len() || s.len() != r.len() {
        return Err(PyValueError::new_err(
            "strike, dip and rake must have the same length",
        ));
    }
    let n = s.len();
    let pairs: Vec<_> = py.detach(|| {
        (0..n)
            .into_par_iter()
            .map(|i| geom::sdr_to_vectors(s[i], d[i], r[i]))
            .collect()
    });
    let mut normal = Array2::<f64>::zeros((n, 3));
    let mut slip = Array2::<f64>::zeros((n, 3));
    for (i, (nv, sv)) in pairs.iter().enumerate() {
        for j in 0..3 {
            normal[[i, j]] = nv[j];
            slip[[i, j]] = sv[j];
        }
    }
    Ok((normal.into_pyarray(py), slip.into_pyarray(py)))
}

/// Strike, dip and rake of the auxiliary planes of mechanisms.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn auxiliary_plane<'py>(
    py: Python<'py>,
    strike: PyReadonlyArray1<'py, f64>,
    dip: PyReadonlyArray1<'py, f64>,
    rake: PyReadonlyArray1<'py, f64>,
) -> PyResult<(
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
)> {
    let (s, d, r) = (strike.as_array(), dip.as_array(), rake.as_array());
    if s.len() != d.len() || s.len() != r.len() {
        return Err(PyValueError::new_err(
            "strike, dip and rake must have the same length",
        ));
    }
    let n = s.len();
    let out: Vec<(f64, f64, f64)> = py.detach(|| {
        (0..n)
            .into_par_iter()
            .map(|i| geom::auxiliary_plane(s[i], d[i], r[i]))
            .collect()
    });
    let (a, (b, c)): (Vec<f64>, (Vec<f64>, Vec<f64>)) =
        out.into_iter().map(|(a, b, c)| (a, (b, c))).unzip();
    Ok((a.into_pyarray(py), b.into_pyarray(py), c.into_pyarray(py)))
}

/// Address of the first element of a borrowed array, for tests that check
/// inputs are not copied.
#[pyfunction]
fn _data_address(array: PyReadonlyArray1<'_, f64>) -> usize {
    array.as_array().as_ptr() as usize
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(sdr_to_vectors, m)?)?;
    m.add_function(wrap_pyfunction!(auxiliary_plane, m)?)?;
    m.add_function(wrap_pyfunction!(_data_address, m)?)?;
    Ok(())
}
