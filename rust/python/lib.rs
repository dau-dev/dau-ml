use ::dau_ml::{logistic, Isotonic, LinearModel, LinearOp, Link, TreeEnsemble, TreeOutput};
use polars::prelude::*;
use pyo3::prelude::*;
use pyo3_polars::derive::polars_expr;
use pyo3_polars::error::PyPolarsErr;
use pyo3_polars::PySeries;
use serde::Deserialize;

#[derive(Deserialize, FromPyObject)]
#[pyo3(from_item_all)]
struct CalibratorKwargs {
    x: Vec<f64>,
    y: Vec<f64>,
    frac_bits: i32,
}

/// What a tree ensemble's margin maps to, as `model["output"]` gives it.
#[derive(Deserialize, FromPyObject)]
#[pyo3(from_item_all)]
struct OutputKwargs {
    link: String,
    frac_bits: i32,
    divisor: f64,
    calibrator: Option<CalibratorKwargs>,
}

impl OutputKwargs {
    fn build(self) -> Result<TreeOutput, String> {
        Ok(match self.calibrator {
            Some(knots) => {
                TreeOutput::Calibrated(Isotonic::new(knots.x, knots.y, knots.frac_bits)?)
            }
            None => TreeOutput::Link {
                link: Link::parse(&self.link)?,
                frac_bits: self.frac_bits,
                divisor: self.divisor,
            },
        })
    }
}

/// A tree ensemble, the plain-data `model` keyword argument of `predict_trees`.
#[derive(Deserialize)]
struct TreeModel {
    feature: Vec<Vec<i64>>,
    threshold: Vec<Vec<i64>>,
    left: Vec<Vec<i64>>,
    right: Vec<Vec<i64>>,
    leaf: Vec<Vec<i64>>,
    base: i64,
    depth: usize,
    output: OutputKwargs,
}

/// A linear model, the plain-data `model` keyword argument of `predict_linear`.
#[derive(Deserialize)]
struct LinearModelKwargs {
    weights: Vec<Vec<i64>>,
    bias: Vec<i64>,
    op: String,
    frac_bits: i32,
    offset: i64,
    feature_bits: u32,
    logistic: bool,
}

/// A plugin's keyword arguments: one, `model`.
#[derive(Deserialize)]
struct Kwargs<T> {
    model: T,
}

fn invalid(function: &str, error: String) -> PolarsError {
    polars_err!(InvalidOperation: "dau_ml.{function}: {error}")
}

/// The inputs as Int64 columns of one chunk with nulls as zero, and which
/// rows have no null in any input. Any integer dtype is accepted, and the
/// inputs must be of one length.
fn integer_columns(
    inputs: &[Series],
    function: &str,
) -> PolarsResult<(Vec<Int64Chunked>, Option<BooleanChunked>)> {
    polars_ensure!(!inputs.is_empty(), InvalidOperation: "dau_ml.{function} reads at least one column");
    let mut valid: Option<BooleanChunked> = None;
    let mut columns = Vec::with_capacity(inputs.len());
    for input in inputs {
        polars_ensure!(
            input.len() == inputs[0].len(),
            InvalidOperation: "dau_ml.{function} reads columns of one length, and {} is {} long", input.name(), input.len()
        );
        polars_ensure!(
            input.dtype().is_integer(),
            InvalidOperation: "dau_ml.{function} reads integer columns, and {} is {}", input.name(), input.dtype()
        );
        if input.null_count() > 0 {
            let present = input.is_not_null();
            valid = Some(match valid {
                Some(valid) => &valid & &present,
                None => present,
            });
        }
        let column = input.strict_cast(&DataType::Int64)?;
        columns.push(
            column
                .i64()?
                .fill_null_with_values(0)?
                .rechunk()
                .into_owned(),
        );
    }
    Ok((columns, valid))
}

/// `values` with a null wherever `valid` is false.
fn masked<T: PolarsNumericType>(
    values: Vec<T::Native>,
    valid: Option<BooleanChunked>,
    name: &PlSmallStr,
) -> Series
where
    ChunkedArray<T>: IntoSeries,
{
    let out: ChunkedArray<T> = match valid {
        None => ChunkedArray::from_vec(name.clone(), values),
        Some(valid) => valid
            .iter()
            .zip(values)
            .map(|(present, value)| present.unwrap_or(false).then_some(value))
            .collect(),
    };
    out.with_name(name.clone()).into_series()
}

/// The output of a tree ensemble for each row of the inputs, the feature
/// columns in the model's order. A null in any feature gives a null.
#[polars_expr(output_type = Float64)]
fn predict_trees(inputs: &[Series], kwargs: Kwargs<TreeModel>) -> PolarsResult<Series> {
    let error = |error| invalid("predict_trees", error);
    let kwargs = kwargs.model;
    let ensemble = TreeEnsemble::new(
        &kwargs.feature,
        &kwargs.threshold,
        &kwargs.left,
        &kwargs.right,
        &kwargs.leaf,
        kwargs.base,
        kwargs.depth,
    )
    .map_err(error)?;
    let output = kwargs.output.build().map_err(error)?;
    polars_ensure!(
        inputs.len() >= ensemble.features(),
        InvalidOperation: "dau_ml.predict_trees: the model reads {} columns and is given {}", ensemble.features(), inputs.len()
    );
    let (columns, valid) = integer_columns(inputs, "predict_trees")?;
    let slices: Vec<&[i64]> = columns
        .iter()
        .map(|column| column.cont_slice())
        .collect::<PolarsResult<_>>()?;
    let mut margins = vec![0i64; inputs[0].len()];
    ensemble.margins(&slices, &mut margins);
    let values = margins
        .into_iter()
        .map(|margin| output.probability(margin))
        .collect();
    Ok(masked::<Float64Type>(values, valid, inputs[0].name()))
}

fn linear_dtype(_inputs: &[Field], kwargs: Kwargs<LinearModelKwargs>) -> PolarsResult<Field> {
    let dtype = if kwargs.model.logistic {
        DataType::Float64
    } else {
        DataType::Int64
    };
    Ok(Field::new("predict_linear".into(), dtype))
}

/// A linear model's value for each row of the inputs: its probability for
/// a logistic score, else vector 0's score or the best vector's index. A
/// null in any feature gives a null.
#[polars_expr(output_type_func_with_kwargs = linear_dtype)]
fn predict_linear(inputs: &[Series], kwargs: Kwargs<LinearModelKwargs>) -> PolarsResult<Series> {
    let error = |error| invalid("predict_linear", error);
    let kwargs = kwargs.model;
    let op = match kwargs.op.as_str() {
        "score" => LinearOp::Score,
        "argmax" => LinearOp::Argmax,
        op => return Err(error(format!("op is score or argmax, not {op:?}"))),
    };
    let model = LinearModel::new(
        kwargs.weights,
        kwargs.bias,
        kwargs.offset,
        kwargs.feature_bits,
        op,
    )
    .map_err(error)?;
    polars_ensure!(
        inputs.len() == model.features(),
        InvalidOperation: "dau_ml.predict_linear: the model reads {} columns and is given {}", model.features(), inputs.len()
    );
    let (columns, valid) = integer_columns(inputs, "predict_linear")?;
    let slices: Vec<&[i64]> = columns
        .iter()
        .map(|column| column.cont_slice())
        .collect::<PolarsResult<_>>()?;
    let mut row = vec![0i64; slices.len()];
    let mut values = Vec::with_capacity(inputs[0].len());
    for i in 0..inputs[0].len() {
        // a row with a null is masked out below, and its features are not checked
        if valid
            .as_ref()
            .is_some_and(|valid| valid.get(i) != Some(true))
        {
            values.push(0);
            continue;
        }
        for (value, column) in row.iter_mut().zip(&slices) {
            *value = column[i];
        }
        values.push(model.value(&row).map_err(error)?);
    }
    let name = inputs[0].name();
    Ok(if kwargs.logistic {
        let values = values
            .into_iter()
            .map(|score| logistic(score, kwargs.frac_bits))
            .collect();
        masked::<Float64Type>(values, valid, name)
    } else {
        masked::<Int64Type>(values, valid, name)
    })
}

fn probabilities(values: PySeries, map: impl Fn(i64) -> f64) -> PyResult<PySeries> {
    let series = values
        .0
        .strict_cast(&DataType::Int64)
        .map_err(PyPolarsErr::from)?;
    let out: Float64Chunked = series
        .i64()
        .map_err(PyPolarsErr::from)?
        .iter()
        .map(|value| value.map(&map))
        .collect();
    Ok(PySeries(out.into_series()))
}

/// The output `predict_trees` gives each margin, for `model["output"]`.
#[pyfunction]
fn tree_probability(margin: PySeries, output: OutputKwargs) -> PyResult<PySeries> {
    let output = output
        .build()
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    probabilities(margin, |margin| output.probability(margin))
}

/// The probability `predict_linear` gives each logistic score.
#[pyfunction]
fn linear_probability(score: PySeries, frac_bits: i32) -> PyResult<PySeries> {
    probabilities(score, |score| logistic(score, frac_bits))
}

#[pymodule]
fn dau_ml(m: &Bound<PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(tree_probability, m)?)?;
    m.add_function(wrap_pyfunction!(linear_probability, m)?)?;
    Ok(())
}
