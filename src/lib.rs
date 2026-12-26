//! plato-tile-pipeline — One-Call Tile Processing
//!
//! The facade crate. Wires validate → score → store → search → rank.
//! This is the "playset" — one struct, one method, one result.

#[derive(Debug, Clone)]
pub struct RawTile {
    pub id: String,
    pub question: String,
    pub answer: String,
    pub domain: String,
    pub confidence: f64,
}

#[derive(Debug, Clone)]
pub struct ProcessedTile {
    pub id: String,
    pub question: String,
    pub answer: String,
    pub domain: String,
    pub confidence: f64,
    pub score: f64,
    pub rank: usize,
}

#[derive(Debug, Clone)]
pub struct PipelineConfig {
    pub min_confidence: f64,
    pub min_content_len: usize,
    pub max_results: usize,
    pub keyword_gate: f64,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self {
            min_confidence: 0.3,
            min_content_len: 10,
            max_results: 20,
            keyword_gate: 0.01,
        }
    }
}

#[derive(Debug, Clone)]
pub struct RejectedTile {
    pub id: String,
    pub reasons: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct PipelineSummary {
    pub total_input: usize,
    pub accepted_count: usize,
    pub rejected_count: usize,
    pub ranked_count: usize,
    pub pass_rate: f64,
    pub top_score: f64,
    pub avg_score: f64,
    pub domain_counts: std::collections::HashMap<String, usize>,
}

#[derive(Debug, Clone)]
pub struct PipelineResult {
    pub accepted: Vec<ProcessedTile>,
    pub rejected: Vec<RejectedTile>,
    pub ranked: Vec<ProcessedTile>,
    pub summary: PipelineSummary,
}

// --- Internal store ---

struct TileStore {
    tiles: Vec<RawTile>,
}

impl TileStore {
    fn new() -> Self {
        Self { tiles: Vec::new() }
    }

    fn insert(&mut self, tile: &RawTile) {
        self.tiles.push(tile.clone());
    }

    fn all(&self) -> &[RawTile] {
        &self.tiles
    }

    fn len(&self) -> usize {
        self.tiles.len()
    }
}

// --- Scoring ---

fn keyword_overlap(question: &str, answer: &str, query: &str) -> f64 {
    let q_words: std::collections::HashSet<&str> = query.split_whitespace().collect();
    let t_words: std::collections::HashSet<&str> = question
        .split_whitespace()
        .chain(answer.split_whitespace())
        .collect();
    if q_words.is_empty() || t_words.is_empty() {
        return 0.0;
    }
    let intersection: usize = q_words.intersection(&t_words).count();
    intersection as f64 / q_words.len().max(t_words.len()) as f64
}

// --- Pipeline ---

pub struct TilePipeline {
    store: TileStore,
    config: PipelineConfig,
}

impl TilePipeline {
    pub fn new() -> Self {
        Self {
            store: TileStore::new(),
            config: PipelineConfig::default(),
        }
    }

    pub fn with_config(config: PipelineConfig) -> Self {
        Self {
            store: TileStore::new(),
            config,
        }
    }

    /// One-call: validate → score → store → rank.
    pub fn process(&mut self, tiles: &[RawTile], query: &str) -> PipelineResult {
        let mut accepted: Vec<ProcessedTile> = Vec::new();
        let mut rejected: Vec<RejectedTile> = Vec::new();
        let mut domains: std::collections::HashMap<String, usize> =
            std::collections::HashMap::new();

        for tile in tiles {
            // Validate
            let mut issues: Vec<String> = Vec::new();
            if tile.confidence < self.config.min_confidence {
                issues.push(format!(
                    "confidence {:.2} < {:.2}",
                    tile.confidence, self.config.min_confidence
                ));
            }
            if tile.question.len() < self.config.min_content_len {
                issues.push("question too short".into());
            }
            if tile.answer.len() < self.config.min_content_len {
                issues.push("answer too short".into());
            }
            if tile.domain.is_empty() {
                issues.push("empty domain".into());
            }

            if !issues.is_empty() {
                rejected.push(RejectedTile {
                    id: tile.id.clone(),
                    reasons: issues,
                });
                continue;
            }

            // Score
            let kw = keyword_overlap(&tile.question, &tile.answer, query);
            let score = if kw < self.config.keyword_gate {
                0.0
            } else {
                kw * 0.30 + tile.confidence * 0.25 + 0.8 * 0.20 + 1.0 * 0.15 + 0.10
            };

            accepted.push(ProcessedTile {
                id: tile.id.clone(),
                question: tile.question.clone(),
                answer: tile.answer.clone(),
                domain: tile.domain.clone(),
                confidence: tile.confidence,
                score,
                rank: 0,
            });
            *domains.entry(tile.domain.clone()).or_insert(0) += 1;
            self.store.insert(tile);
        }

        // Rank: sort by score descending
        let mut ranked: Vec<ProcessedTile> =
            accepted.iter().filter(|t| t.score > 0.0).cloned().collect();
        ranked.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        for (i, tile) in ranked.iter_mut().enumerate() {
            tile.rank = i + 1;
        }
        ranked.truncate(self.config.max_results);

        let top_score = ranked.first().map(|t| t.score).unwrap_or(0.0);
        let avg_score = if ranked.is_empty() {
            0.0
        } else {
            ranked.iter().map(|t| t.score).sum::<f64>() / ranked.len() as f64
        };

        let total = tiles.len();
        let acc_count = accepted.len();

        PipelineResult {
            accepted: accepted.clone(),
            rejected: rejected.clone(),
            ranked: ranked.clone(),
            summary: PipelineSummary {
                total_input: total,
                accepted_count: acc_count,
                rejected_count: rejected.len(),
                ranked_count: ranked.len(),
                pass_rate: if total == 0 {
                    0.0
                } else {
                    acc_count as f64 / total as f64
                },
                top_score,
                avg_score,
                domain_counts: domains,
            },
        }
    }

    /// Search stored tiles by query.
    pub fn search(&self, query: &str, limit: usize) -> Vec<ProcessedTile> {
        let all = self.store.all();
        let mut scored: Vec<ProcessedTile> = all
            .iter()
            .map(|t| {
                let kw = keyword_overlap(&t.question, &t.answer, query);
                ProcessedTile {
                    id: t.id.clone(),
                    question: t.question.clone(),
                    answer: t.answer.clone(),
                    domain: t.domain.clone(),
                    confidence: t.confidence,
                    score: kw,
                    rank: 0,
                }
            })
            .filter(|t| t.score > 0.01)
            .collect();
        scored.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        scored.truncate(limit);
        for (i, t) in scored.iter_mut().enumerate() {
            t.rank = i + 1;
        }
        scored
    }

    pub fn tile_count(&self) -> usize {
        self.store.len()
    }
}

impl Default for TilePipeline {
    fn default() -> Self {
        Self::new()
    }
}

// --- Helper for tests ---

#[cfg(test)]
fn raw(id: &str, q: &str, a: &str, d: &str, c: f64) -> RawTile {
    RawTile {
        id: id.into(),
        question: q.into(),
        answer: a.into(),
        domain: d.into(),
        confidence: c,
    }
}

// --- Tests ---

#[cfg(test)]
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_basic_pipeline() {
        let mut p = TilePipeline::new();
        let tiles = vec![raw(
            "t1",
            "What is constraint theory?",
            "Geometric snapping for exact computation.",
            "ct",
            0.9,
        )];
        let r = p.process(&tiles, "constraint theory");
        assert_eq!(r.summary.accepted_count, 1);
        assert_eq!(r.summary.rejected_count, 0);
    }

    #[test]
    fn test_rejects_low_confidence() {
        let mut p = TilePipeline::new();
        let tiles = vec![raw(
            "t1",
            "A question that is valid",
            "An answer that is valid too",
            "x",
            0.1,
        )];
        let r = p.process(&tiles, "test");
        assert_eq!(r.summary.rejected_count, 1);
        assert_eq!(r.summary.accepted_count, 0);
    }

    #[test]
    fn test_rejects_short_content() {
        let mut p = TilePipeline::new();
        let tiles = vec![raw("t1", "Q?", "A.", "domain", 0.9)];
        let r = p.process(&tiles, "test");
        assert_eq!(r.summary.rejected_count, 1);
        assert!(r.rejected[0].reasons.iter().any(|s| s.contains("short")));
    }

    #[test]
    fn test_rejects_empty_domain() {
        let mut p = TilePipeline::new();
        let tiles = vec![raw(
            "t1",
            "Valid question content here",
            "Valid answer content here",
            "",
            0.9,
        )];
        let r = p.process(&tiles, "test");
        assert_eq!(r.summary.rejected_count, 1);
        assert!(r.rejected[0].reasons.iter().any(|s| s.contains("domain")));
    }

    #[test]
    fn test_ranks_by_relevance() {
        let mut p = TilePipeline::new();
        let tiles = vec![
            raw("t1", "What is flux?", "Bytecode runtime.", "flux", 0.8),
            raw("t2", "What is fishing?", "Catching fish.", "fishing", 0.9),
            raw(
                "t3",
                "What is constraint theory?",
                "Geometric snapping.",
                "ct",
                0.9,
            ),
        ];
        let r = p.process(&tiles, "constraint theory geometric");
        assert!(!r.ranked.is_empty());
        assert_eq!(r.ranked[0].id, "t3");
        assert_eq!(r.ranked[0].rank, 1);
    }

    #[test]
    fn test_keyword_gating() {
        let mut p = TilePipeline::new();
        let tiles = vec![raw(
            "t1",
            "What is quantum computing?",
            "Qubits and superposition states.",
            "physics",
            0.9,
        )];
        let r = p.process(&tiles, "fishing boats ocean");
        assert_eq!(r.ranked.len(), 0);
        // but tile was accepted into pipeline (not rejected)
        assert_eq!(r.summary.accepted_count, 1);
    }

    #[test]
    fn test_rejection_multiple_reasons() {
        let mut p = TilePipeline::new();
        let tiles = vec![raw("t1", "Q?", "A.", "", 0.1)];
        let r = p.process(&tiles, "test");
        assert_eq!(r.rejected.len(), 1);
        assert!(r.rejected[0].reasons.len() >= 3);
    }

    #[test]
    fn test_batch_10_passes_all() {
        let mut p = TilePipeline::new();
        let tiles: Vec<RawTile> = (0..10)
            .map(|i| {
                raw(
                    &format!("t{}", i),
                    &format!("Question number {} about PLATO tiles and rooms", i),
                    &format!(
                        "Answer number {} describing the PLATO framework architecture",
                        i
                    ),
                    "plato",
                    0.5 + (i as f64) * 0.05,
                )
            })
            .collect();
        let r = p.process(&tiles, "PLATO tiles rooms framework");
        assert_eq!(r.summary.total_input, 10);
        assert_eq!(r.summary.accepted_count, 10);
        assert!(r.summary.pass_rate > 0.99);
    }

    #[test]
    fn test_max_results_config() {
        let cfg = PipelineConfig {
            max_results: 2,
            ..Default::default()
        };
        let mut p = TilePipeline::with_config(cfg);
        let tiles: Vec<RawTile> = (0..5)
            .map(|i| {
                raw(
                    &format!("t{}", i),
                    &format!("PLATO question {} about tiles", i),
                    &format!("PLATO answer {} about framework", i),
                    "plato",
                    0.9,
                )
            })
            .collect();
        let r = p.process(&tiles, "PLATO tiles framework");
        assert!(r.ranked.len() <= 2);
    }

    #[test]
    fn test_search_stored() {
        let mut p = TilePipeline::new();
        p.process(
            &[raw(
                "t1",
                "What is deadband?",
                "P0 P1 P2 priority protocol.",
                "deadband",
                0.9,
            )],
            "test",
        );
        p.process(
            &[raw("t2", "What is flux?", "Bytecode runtime.", "flux", 0.8)],
            "test",
        );
        let results = p.search("deadband protocol priority", 10);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].id, "t1");
    }

    #[test]
    fn test_tile_count() {
        let mut p = TilePipeline::new();
        assert_eq!(p.tile_count(), 0);
        p.process(
            &[raw(
                "t1",
                "Valid question about PLATO tiles",
                "Valid answer about PLATO framework rooms",
                "plato",
                0.9,
            )],
            "test",
        );
        assert_eq!(p.tile_count(), 1);
    }

    #[test]
    fn test_summary_scores() {
        let mut p = TilePipeline::new();
        let tiles = vec![
            raw("t1", "PLATO question one", "PLATO answer one", "plato", 0.9),
            raw("t2", "PLATO question two", "PLATO answer two", "plato", 0.8),
        ];
        let r = p.process(&tiles, "PLATO");
        assert!(r.summary.top_score > 0.0);
        assert!(r.summary.avg_score > 0.0);
        assert!(r.summary.top_score >= r.summary.avg_score);
    }

    #[test]
    fn test_domain_counts() {
        let mut p = TilePipeline::new();
        let tiles = vec![
            raw("t1", "PLATO question", "PLATO answer", "plato", 0.9),
            raw("t2", "Flux question", "Flux answer", "flux", 0.9),
            raw("t3", "PLATO question two", "PLATO answer two", "plato", 0.9),
        ];
        let r = p.process(&tiles, "test");
        assert_eq!(*r.summary.domain_counts.get("plato").unwrap_or(&0), 2);
        assert_eq!(*r.summary.domain_counts.get("flux").unwrap_or(&0), 1);
    }

    #[test]
    fn test_empty_input() {
        let mut p = TilePipeline::new();
        let r = p.process(&[], "test");
        assert_eq!(r.summary.total_input, 0);
        assert_eq!(r.summary.pass_rate, 0.0);
        assert_eq!(r.summary.top_score, 0.0);
    }
}
