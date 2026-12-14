//! Silero VAD (v5, ONNX) run with tract, in pure Rust.
//!
//! The model takes 512-sample chunks at 16 kHz (32 ms) plus the last 64 samples of the previous
//! chunk as context, and carries a recurrent state between calls. It costs about 1.2 ms of CPU
//! per chunk. Unlike an energy threshold it tells speech from other sounds (keyboard, music,
//! a closing door), so loud noise doesn't open a turn and quiet speech still does.

use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result};
use tract_onnx::prelude::*;

const CHUNK: usize = 512;
const CONTEXT: usize = 64;

/// The loaded model; cheap to clone and share between detectors.
#[derive(Clone)]
pub struct SileroModel(Arc<TypedRunnableModel>);

impl SileroModel {
    pub fn load(path: &Path) -> Result<Self> {
        let model = tract_onnx::onnx()
            .model_for_path(path)
            .with_context(|| format!("loading the Silero VAD model {}", path.display()))?
            .with_input_fact(0, f32::fact([1, CONTEXT + CHUNK]).into())?
            .with_input_fact(1, f32::fact([2, 1, 128]).into())?
            .with_input_fact(2, i64::scalar_fact().into())?
            .into_optimized()?
            .into_runnable()?;
        Ok(Self(model))
    }
}

/// One stream's detector: feed it audio in any frame size, read `prob` (0..1, speech likelihood
/// of the most recent 32 ms chunk).
pub struct Silero {
    model: SileroModel,
    state: Tensor,
    context: Vec<f32>,
    pending: Vec<f32>,
    pub prob: f32,
}

impl Silero {
    pub fn new(model: SileroModel) -> Self {
        Self {
            model,
            state: Tensor::zero::<f32>(&[2, 1, 128]).unwrap(),
            context: vec![0.0; CONTEXT],
            pending: Vec::with_capacity(CHUNK * 2),
            prob: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.state = Tensor::zero::<f32>(&[2, 1, 128]).unwrap();
        self.context.iter_mut().for_each(|x| *x = 0.0);
        self.pending.clear();
        self.prob = 0.0;
    }

    /// Add PCM16 at 16 kHz; runs the model on every complete 512-sample chunk.
    pub fn push(&mut self, pcm: &[i16]) -> Result<()> {
        self.pending.extend(pcm.iter().map(|&s| s as f32 / 32768.0));
        while self.pending.len() >= CHUNK {
            let chunk: Vec<f32> = self.pending.drain(..CHUNK).collect();
            let mut input = Vec::with_capacity(CONTEXT + CHUNK);
            input.extend_from_slice(&self.context);
            input.extend_from_slice(&chunk);
            self.context.copy_from_slice(&chunk[CHUNK - CONTEXT..]);
            let input = tract_ndarray::Array2::from_shape_vec((1, CONTEXT + CHUNK), input)?.into_tensor();
            let out = self.model.0.run(tvec!(input.into(), self.state.clone().into(), tensor0(16000i64).into()))?;
            self.prob = out[0].try_as_plain_ram()?.as_slice::<f32>()?[0];
            self.state = out[1].clone().into_tensor();
        }
        Ok(())
    }
}
