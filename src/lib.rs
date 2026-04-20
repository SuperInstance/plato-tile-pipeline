//! Plato Tile Pipeline — a zero-dependency facade crate for one-call tile processing.
//!
//! Provides [`TilePipeline`], which validates, scores, and partitions [`Tile`]s into
//! passed and rejected buckets, returning a full [`PipelineResult`] with statistics.

/// A single tile of content with an associated domain and confidence score.
#[derive(Debug, Clone, PartialEq)]
pub struct Tile {
    /// The textual content of the tile.
    pub content: String,
    /// The domain the tile belongs to.
    pub domain: String,
    /// Confidence value in the range `[0.0, 1.0]` (or beyond, though validation gates at `0.3`).
    pub confidence: f64,
}

/// Aggregate statistics produced by a pipeline run.
#[derive(Debug, Clone, PartialEq)]
pub struct PipelineStats {
    /// Number of tiles submitted to the pipeline.
    pub total_input: usize,
    /// Number of tiles that passed validation.
    pub passed: usize,
    /// Number of tiles that were rejected.
    pub rejected: usize,
    /// Average score across **all** input tiles (including rejected).
    pub avg_score: f64,
}

/// The full result of a [`TilePipeline::process`] call.
#[derive(Debug, Clone, PartialEq)]
pub struct PipelineResult {
    /// Tiles that passed validation.
    pub passed_tiles: Vec<Tile>,
    /// Tiles that failed validation, paired with a rejection reason.
    pub rejected_tiles: Vec<(Tile, String)>,
    /// Every input tile paired with its computed score.
    pub scored_tiles: Vec<(Tile, f64)>,
    /// Summary statistics for this run.
    pub stats: PipelineStats,
}

/// Default pipeline implementation.
///
/// # Example
/// ```
/// use plato_tile_pipeline::{Tile, TilePipeline};
///
/// let pipeline = TilePipeline::new();
/// let tiles = vec![
///     Tile {
///         content: "This is a sufficiently long content piece.".to_string(),
///         domain: "example.com".to_string(),
///         confidence: 0.9,
///     },
/// ];
/// let result = pipeline.process(tiles);
/// assert_eq!(result.passed_tiles.len(), 1);
/// ```
#[derive(Debug, Clone, Default)]
pub struct TilePipeline;

impl TilePipeline {
    /// Create a new [`TilePipeline`].
    pub fn new() -> Self {
        Self
    }

    /// Process a batch of tiles.
    ///
    /// For each tile:
    /// - **Validate**: `content.len() >= 10` and `confidence >= 0.3`.
    /// - **Score**: `confidence * 0.5 + min(content.len() / 100.0, 1.0) * 0.5`.
    /// - **Partition**: passed tiles go into `passed_tiles`; rejected tiles are recorded in
    ///   `rejected_tiles` along with a human-readable reason.
    ///
    /// After processing all tiles, [`PipelineStats`] are computed.
    pub fn process(&self, tiles: Vec<Tile>) -> PipelineResult {
        let total_input = tiles.len();
        let mut passed_tiles = Vec::new();
        let mut rejected_tiles = Vec::new();
        let mut scored_tiles = Vec::with_capacity(total_input);
        let mut score_sum = 0.0;

        for tile in tiles {
            let len_factor = (tile.content.len() as f64 / 100.0).min(1.0);
            let score = tile.confidence * 0.5 + len_factor * 0.5;
            score_sum += score;
            scored_tiles.push((tile.clone(), score));

            let mut reasons = Vec::new();
            if tile.content.len() < 10 {
                reasons.push(format!(
                    "content too short ({} chars, need >= 10)",
                    tile.content.len()
                ));
            }
            if tile.confidence < 0.3 {
                reasons.push(format!(
                    "confidence too low ({:.2}, need >= 0.3)",
                    tile.confidence
                ));
            }

            if reasons.is_empty() {
                passed_tiles.push(tile);
            } else {
                rejected_tiles.push((tile, reasons.join("; ")));
            }
        }

        let passed = passed_tiles.len();
        let rejected = rejected_tiles.len();
        let avg_score = if total_input > 0 {
            score_sum / total_input as f64
        } else {
            0.0
        };

        PipelineResult {
            passed_tiles,
            rejected_tiles,
            scored_tiles,
            stats: PipelineStats {
                total_input,
                passed,
                rejected,
                avg_score,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_tile(content: &str, confidence: f64) -> Tile {
        Tile {
            content: content.to_string(),
            domain: "test.domain".to_string(),
            confidence,
        }
    }

    #[test]
    fn process_filters_bad_tiles_short_content() {
        let pipeline = TilePipeline::new();
        let tiles = vec![make_tile("short", 0.5)];
        let result = pipeline.process(tiles);
        assert!(result.passed_tiles.is_empty());
        assert_eq!(result.rejected_tiles.len(), 1);
        assert!(result.rejected_tiles[0].1.contains("content too short"));
    }

    #[test]
    fn process_filters_bad_tiles_low_confidence() {
        let pipeline = TilePipeline::new();
        let tiles = vec![make_tile("This is a long enough content string.", 0.1)];
        let result = pipeline.process(tiles);
        assert!(result.passed_tiles.is_empty());
        assert_eq!(result.rejected_tiles.len(), 1);
        assert!(result.rejected_tiles[0].1.contains("confidence too low"));
    }

    #[test]
    fn process_filters_bad_tiles_both_reasons() {
        let pipeline = TilePipeline::new();
        let tiles = vec![make_tile("tiny", 0.05)];
        let result = pipeline.process(tiles);
        assert!(result.passed_tiles.is_empty());
        assert_eq!(result.rejected_tiles.len(), 1);
        let reason = &result.rejected_tiles[0].1;
        assert!(reason.contains("content too short"));
        assert!(reason.contains("confidence too low"));
    }

    #[test]
    fn process_passes_good_tiles() {
        let pipeline = TilePipeline::new();
        let tiles = vec![make_tile("This is definitely long enough content here.", 0.9)];
        let result = pipeline.process(tiles);
        assert_eq!(result.passed_tiles.len(), 1);
        assert!(result.rejected_tiles.is_empty());
    }

    #[test]
    fn scores_are_reasonable() {
        let pipeline = TilePipeline::new();
        let tiles = vec![
            make_tile("1234567890", 0.3),           // len = 10  -> len_factor = 0.1
            make_tile("x".repeat(100).as_str(), 1.0), // len = 100 -> len_factor = 1.0
        ];
        let result = pipeline.process(tiles);

        // Score for first: 0.3 * 0.5 + 0.1 * 0.5 = 0.15 + 0.05 = 0.20
        let (_, s0) = result.scored_tiles[0];
        assert!((s0 - 0.20).abs() < f64::EPSILON);

        // Score for second: 1.0 * 0.5 + 1.0 * 0.5 = 1.0
        let (_, s1) = result.scored_tiles[1];
        assert!((s1 - 1.0).abs() < f64::EPSILON);
    }

    #[test]
    fn stats_are_accurate() {
        let pipeline = TilePipeline::new();
        let tiles = vec![
            make_tile("good content here", 0.5), // passes
            make_tile("bad", 0.5),               // rejected (short)
            make_tile("also good content", 0.4), // passes
        ];
        let result = pipeline.process(tiles);
        let stats = result.stats;
        assert_eq!(stats.total_input, 3);
        assert_eq!(stats.passed, 2);
        assert_eq!(stats.rejected, 1);
        // avg_score = (score0 + score1 + score2) / 3
        let avg = (result.scored_tiles[0].1 + result.scored_tiles[1].1 + result.scored_tiles[2].1)
            / 3.0;
        assert!((stats.avg_score - avg).abs() < f64::EPSILON);
    }

    #[test]
    fn empty_input_works() {
        let pipeline = TilePipeline::new();
        let result = pipeline.process(vec![]);
        assert!(result.passed_tiles.is_empty());
        assert!(result.rejected_tiles.is_empty());
        assert!(result.scored_tiles.is_empty());
        assert_eq!(result.stats.total_input, 0);
        assert_eq!(result.stats.passed, 0);
        assert_eq!(result.stats.rejected, 0);
        assert_eq!(result.stats.avg_score, 0.0);
    }

    #[test]
    fn batch_of_100_works() {
        let pipeline = TilePipeline::new();
        let mut tiles = Vec::with_capacity(100);
        for i in 0..100 {
            // Even indices get good tiles, odd indices get short content
            if i % 2 == 0 {
                tiles.push(make_tile(
                    "This is a valid tile with more than enough characters.",
                    0.8,
                ));
            } else {
                tiles.push(make_tile("nope", 0.8));
            }
        }
        let result = pipeline.process(tiles);
        assert_eq!(result.stats.total_input, 100);
        assert_eq!(result.stats.passed, 50);
        assert_eq!(result.stats.rejected, 50);
        assert_eq!(result.scored_tiles.len(), 100);
    }

    #[test]
    fn mixed_batch_partitioning() {
        let pipeline = TilePipeline::new();
        let tiles = vec![
            make_tile("A long and confident piece of content for the pipeline.", 0.95),
            make_tile("short", 0.95),                        // rejected: short
            make_tile("Another long piece that should pass.", 0.25), // rejected: low confidence
            make_tile("tiny", 0.05),                         // rejected: both
        ];
        let result = pipeline.process(tiles);
        assert_eq!(result.passed_tiles.len(), 1);
        assert_eq!(result.rejected_tiles.len(), 3);
    }
}
