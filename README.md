# plato-tile-pipeline

One-call tile processing — validate, score, store, rank in a single pipeline.

The "playset" — install one crate, get the full tile processing pipeline.

## Usage

```rust
use plato_tile_pipeline::{Tile, TilePipeline};

let pipeline = TilePipeline::new();
let result = pipeline.process(vec![
    Tile { content: "Pythagorean triples snap to exact coordinates".into(), domain: "math".into(), confidence: 0.9 },
    Tile { content: "x".into(), domain: "test".into(), confidence: 0.9 },  // rejected: too short
]);

println!("Passed: {}", result.stats.passed);
println!("Rejected: {}", result.stats.rejected);
println!("Avg score: {:.2}", result.stats.avg_score);
```

Zero external dependencies. Part of the [PLATO framework](https://github.com/SuperInstance).
