//! # nlp-nms-router
//!
//! Stage 3 of Raon Zena: decide *which one* of many simultaneous requests/alerts Zena reacts to.
//!
//! The domain-neutral NLP-NMS core (josa peeling, role / negation analysis, hashed and granite embedders, the
//! generic domain bank, span / temporal-semantic / spatial-text NMS) is premium-discount's `premium-discount-nms`
//! (moved there from this crate, originally ported from Qntology/logis-center); its modules are re-exported here
//! under their old paths. What stays is Raon Zena's own:
//!
//! * [`domain`] – the word dictionary (`zena-lexicon`) as a domain bank whose entries carry Zena's
//!   [`zena_lexicon::Action`], and Zena's wake words.
//! * [`router`] – glue producing system commands, dictionary expressions (no LLM), Lv3 queries and a single gaze
//!   target.

pub use premium_discount_nms::{analyze, embed, korean, normalize, semantic, span, spatial};

pub mod domain;
pub mod router;

pub use domain::{DomainBank, Hit, LexiconBank};
pub use router::{Caught, FeedbackCatch, FeedbackSpan, FeedbackWord, NlpNmsRouter, RouterInput, RouterOutput};

/// Unified EmbeddingGemma-2 identifier & full embedding dimension paired with `Mrl256Bank` (Doc 3 Rule 2).
pub const UNIFIED_EMBED_MODEL_ID: &str = "google/embeddinggemma-2";
pub const UNIFIED_EMBED_FULL_DIM: usize = premium_discount_distill::mrl::FULL_DIM;

/// Constructs a 2-stage SoA Int8 MRL-256 + 768D exact rerank bank for `google/embeddinggemma-2`.
pub fn new_gemma2_mrl256_bank() -> anyhow::Result<premium_discount_distill::mrl_bank::Mrl256Bank> {
    premium_discount_distill::mrl_bank::Mrl256Bank::new(
        premium_discount_distill::mrl::EmbedModelFamily::MrlNative768,
        UNIFIED_EMBED_FULL_DIM,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gemma2_mrl256_bank_scans_256d_and_ranks_768d_exact_top1() {
        let mut bank = new_gemma2_mrl256_bank().expect("bank init");
        assert_eq!(bank.scan_dim, 256);
        assert_eq!(bank.full_dim, 768);

        let mut d0 = vec![0.0f32; 768];
        d0[0] = 1.0;
        let mut d1 = vec![0.0f32; 768];
        d1[1] = 1.0;
        bank.push_vector(&d0).unwrap();
        bank.push_vector(&d1).unwrap();

        let mut q = vec![0.0f32; 768];
        q[1] = 1.0;
        let top = bank.search_top_k(&q, 1, 128, false, None).unwrap();
        assert_eq!(top.len(), 1);
        assert_eq!(top[0].0, 1);
        assert!(top[0].1 > 0.99);
    }
}

/// Where the granite model is installed (tests and diagnostics).
#[cfg(feature = "neural")]
#[doc(hidden)]
pub fn __granite_dir() -> Option<std::path::PathBuf> {
    premium_discount_nms::__granite_dir()
}

/// Installs the multi-core `raon-cpu-kernels` SiLU-GLU kernel into `premium-discount-nlp::granite`
/// (bit-identical to candle's CPU `silu(gate) * up`, zero narrow copies, falls back off-CPU).
pub fn install_cpu_glu_kernel() -> bool {
    #[cfg(feature = "neural")]
    {
        fn cpu_silu_glu(x: &candle_core::Tensor) -> candle_core::Result<candle_core::Tensor> {
            if x.device().is_cpu() && x.dtype() == candle_core::DType::F32 && x.is_contiguous() {
                let dims = x.dims();
                if let Some(&last) = dims.last() {
                    if last > 0 && last % 2 == 0 {
                        let half = last / 2;
                        let src = x.flatten_all()?.to_vec1::<f32>()?;
                        let mut out = vec![0.0f32; src.len() / 2];
                        raon_cpu_kernels::silu_mul_halves(&src, half, &mut out);
                        let mut out_dims = dims.to_vec();
                        *out_dims.last_mut().unwrap() = half;
                        return candle_core::Tensor::from_vec(out, out_dims, x.device());
                    }
                }
            }
            premium_discount_nlp::granite::silu_glu(x)
        }
        premium_discount_nlp::granite::set_glu_kernel(cpu_silu_glu)
    }
    #[cfg(not(feature = "neural"))]
    {
        false
    }
}
