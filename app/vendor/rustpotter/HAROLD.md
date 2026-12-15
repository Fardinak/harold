# Vendored Rustpotter 3.0.2 (patched)

Rustpotter 3.0.2 (Apache-2.0, https://github.com/GiviMAD/rustpotter) from crates.io, with one change:
its wakeword *models* (neural networks on candle 0.2.2) are behind an `nn` feature that Harold
leaves off. candle-core 0.2.2 needs `half` built for rand 0.8, but wgpu 25 needs `half` >= 2.5,
which is built for rand 0.9, so the two can't build together. Harold only uses wakeword
*references* (MFCC + DTW), which don't touch candle.

The patch: `optional = true` on candle-core/candle-nn and an `nn` feature in Cargo.toml; `#[cfg(feature = "nn")]`
on the model modules and re-exports (src/wakewords/mod.rs, src/lib.rs) and on the model paths in
src/detector.rs, and `#![allow(dead_code)]` in src/lib.rs for the constants only `nn` uses. Nothing else changed.
