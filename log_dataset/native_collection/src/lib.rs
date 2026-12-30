mod actions;
mod candidate;
mod collector;
mod features;
mod history;
#[cfg(test)]
mod nyanten;
mod packed;
mod riichi_prior;
mod schema;
mod scoring;
#[cfg(test)]
mod yaku;
use packed::{FIELDS, Row};
use pyo3::{
    prelude::*,
    types::{PyBytes, PyDict},
};
fn columns<'py>(py: Python<'py>, rows: &[&Row]) -> PyResult<Bound<'py, PyDict>> {
    let output = PyDict::new(py);
    for field in FIELDS {
        let bytes = PyBytes::new_with(py, field.size * rows.len(), |bytes| {
            for (destination, row) in bytes.chunks_exact_mut(field.size).zip(rows) {
                destination.copy_from_slice(&row.bytes[field.offset..field.offset + field.size]);
            }
            Ok(())
        })?;
        output.set_item(field.name, bytes)?;
    }
    let mut calls = Vec::new();
    for row in rows {
        for (option, state) in &row.post_calls {
            calls.push(*option);
            calls.extend_from_slice(&state.bytes);
        }
    }
    output.set_item("post_call", PyBytes::new(py, &calls))?;
    Ok(output)
}
#[pyclass]
struct FeatureReplay {
    history: history::PublicHistory,
}
#[pymethods]
impl FeatureReplay {
    #[new]
    fn new() -> Self {
        Self {
            history: history::PublicHistory::new(),
        }
    }
    fn apply(&mut self, events: &str) -> PyResult<()> {
        let events: Vec<serde_json::Value> = serde_json::from_str(events)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        for event in events {
            self.history.apply(&event);
            if event["type"] == "tsumo" {
                if let Some(left) = event["tiles_left"].as_i64() {
                    self.history.live_wall = left as i32;
                }
            }
        }
        Ok(())
    }
    fn pack<'py>(
        &mut self,
        py: Python<'py>,
        actor: usize,
        phase: u8,
    ) -> PyResult<Bound<'py, PyDict>> {
        let row = py.detach(|| {
            let obs = self.history.legal_observation(actor);
            let mut row = Row::new();
            features::pack(&mut row, &mut self.history, &obs, actor, phase);
            row
        });
        columns(py, &[&row])
    }
}
#[pyfunction]
fn hand_frames<'py>(py: Python<'py>, events: &[u8]) -> PyResult<Bound<'py, PyBytes>> {
    use pyo3::exceptions::PyValueError;
    let hand: Vec<serde_json::Value> = serde_json::from_slice(events)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let start = hand.first()
        .filter(|event| event["type"] == "start_kyoku")
        .ok_or_else(|| PyValueError::new_err("Expected start_kyoku"))?;
    let mut result = Vec::new();
    for actor in 0..4 {
        result.extend_from_slice(&history::initial_hand(start, actor));
        for event in &hand {
            result.extend_from_slice(&history::frame(event, actor));
        }
    }
    Ok(PyBytes::new(py, &result))
}

#[pymodule]
fn _native_collection(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let inputs = PyDict::new(m.py());
    for field in FIELDS {
        let spec = PyDict::new(m.py());
        spec.set_item("shape", field.shape.to_vec())?;
        spec.set_item("dtype", field.dtype.name())?;
        inputs.set_item(field.name, spec)?;
    }
    m.add("INPUTS", inputs)?;
    m.add_function(wrap_pyfunction!(hand_frames, m)?)?;
    m.add_function(wrap_pyfunction!(scoring::score_hand, m)?)?;
    m.add_function(wrap_pyfunction!(riichi_prior::legacy_prior, m)?)?;
    m.add_class::<FeatureReplay>()?;
    m.add_class::<collector::NativeCollector>()?;
    m.add_class::<collector::NativeRoot>()?;
    Ok(())
}
