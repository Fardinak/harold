mod comp;
#[cfg(feature = "nn")]
mod nn;
mod wakeword_detector;
mod wakeword_file;
#[cfg(feature = "nn")]
mod wakeword_model;
mod wakeword_ref;
mod wakeword_v2;

pub use comp::{WakewordRefBuildFromBuffers, WakewordRefBuildFromFiles};
#[cfg(feature = "nn")]
pub use nn::{WakewordModelTrain, WakewordModelTrainOptions};
pub(crate) use wakeword_detector::WakewordDetector;
pub(crate) use wakeword_file::WakewordFile;
pub use wakeword_file::{WakewordLoad, WakewordSave};
#[cfg(feature = "nn")]
pub use wakeword_model::{ModelType, ModelWeights, TensorData, WakewordModel};
pub use wakeword_ref::WakewordRef;
pub(crate) use wakeword_v2::WakewordV2;
