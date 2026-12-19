//! Cohort batching for Jev/v-splade-style search and 40-block moderation.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const MODERATION_BLOCK_BATCH: usize = 40;

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct CohortKey {
    pub region: String,
    pub season_event: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CohortQuery {
    pub id: String,
    pub key: CohortKey,
    pub language: String,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModerationBlock {
    pub id: String,
    pub text: String,
}

pub trait CohortSearchBackend {
    fn search(&mut self, queries: &[CohortQuery]) -> Vec<String>;
    fn gpu_forwards(&self) -> usize;
}

pub fn group_queries(queries: &[CohortQuery]) -> BTreeMap<CohortKey, Vec<CohortQuery>> {
    let mut groups: BTreeMap<CohortKey, Vec<CohortQuery>> = BTreeMap::new();
    for query in queries {
        groups
            .entry(query.key.clone())
            .or_default()
            .push(query.clone());
    }
    groups
}

pub fn run_cohort_search(
    backend: &mut impl CohortSearchBackend,
    queries: &[CohortQuery],
) -> Vec<String> {
    let mut out = Vec::new();
    for (_, group) in group_queries(queries) {
        out.extend(backend.search(&group));
    }
    out
}

pub fn moderation_batches(blocks: &[ModerationBlock]) -> Vec<&[ModerationBlock]> {
    blocks.chunks(MODERATION_BLOCK_BATCH).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct MockBackend {
        calls: usize,
        gpu_forwards: usize,
    }

    impl CohortSearchBackend for MockBackend {
        fn search(&mut self, queries: &[CohortQuery]) -> Vec<String> {
            self.calls += 1;
            queries.iter().map(|q| q.id.clone()).collect()
        }

        fn gpu_forwards(&self) -> usize {
            self.gpu_forwards
        }
    }

    fn query(id: &str, region: &str, season: &str) -> CohortQuery {
        CohortQuery {
            id: id.into(),
            key: CohortKey {
                region: region.into(),
                season_event: season.into(),
            },
            language: "ko".into(),
            text: "query".into(),
        }
    }

    #[test]
    fn same_region_season_queries_share_one_backend_call() {
        let mut backend = MockBackend::default();
        let queries = vec![
            query("a", "seoul", "spring"),
            query("b", "seoul", "spring"),
            query("c", "busan", "spring"),
            query("d", "seoul", "summer"),
        ];
        let out = run_cohort_search(&mut backend, &queries);
        assert_eq!(backend.calls, 3);
        assert_eq!(out.len(), 4);
        assert_eq!(backend.gpu_forwards(), 0);
    }

    #[test]
    fn moderation_blocks_are_chunked_by_forty() {
        let blocks = (0..95)
            .map(|i| ModerationBlock {
                id: format!("b{i}"),
                text: "text".into(),
            })
            .collect::<Vec<_>>();
        let batches = moderation_batches(&blocks);
        assert_eq!(batches.len(), 3);
        assert_eq!(batches[0].len(), 40);
        assert_eq!(batches[1].len(), 40);
        assert_eq!(batches[2].len(), 15);
    }
}