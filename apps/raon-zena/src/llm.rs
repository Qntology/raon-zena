//! Lv3 generation backends.
//!
//! * [`RaonNanoBackend`] — KRAFTON Raon-1-nano from the pyramid GGUF through `raon-infer`
//!   (candle + the candle-rocm-vulkan fork: CPU / CUDA / ROCm / Vulkan / Metal). The constant
//!   part of the prompt (persona + tool definitions) is prefilled once and its recurrent/KV
//!   state is cloned for every request, so only the situation lines are prefilled per call.
//! * [`TemplateBackend`] — a rule-based stand-in emitting the same `<tool_call>` wire format,
//!   used when no model is configured.
//!
//! [`LlmWorker`] runs a backend on its own thread so generation never blocks the sensor loop. Backends stream
//! their text deltas to a [`JobHandler`] while generating, so the avatar can react before the call is complete
//! (see `zena_core::stream`).

use raon_infer::device::{select_device, Backend};
use raon_infer::generate::Generator;
use raon_infer::head::HeadMode;
use raon_infer::model::State;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, RecvTimeoutError, SyncSender, TrySendError};
use std::sync::Arc;
use std::time::Duration;
use zena_core::prompt::{build_fast_path_prompt, Situation};

pub trait LlmBackend: Send {
    fn name(&self) -> &'static str;
    /// Generate a completion for the fast-path prompt, passing each new piece of text to `on_text` as it is
    /// produced; returns the whole completion. `situation` is passed alongside the rendered prompt so non-neural
    /// backends can respond without parsing text.
    fn generate(&mut self, prompt: &str, situation: &Situation, on_text: &mut dyn FnMut(&str)) -> String;

    /// Interruptible variant polled between tokens so superseded requests (`ask_epoch`) or privacy locks
    /// abort immediately instead of burning remaining decode tokens.
    fn generate_cancellable(
        &mut self,
        prompt: &str,
        situation: &Situation,
        on_text: &mut dyn FnMut(&str),
        _is_cancelled: &dyn Fn() -> bool,
    ) -> String {
        self.generate(prompt, situation, on_text)
    }
}

/// Receives what the LLM thread produces for each job.
pub trait JobHandler: Send + 'static {
    /// A piece of the completion, while it is being generated.
    fn delta(&mut self, _job: &LlmJob, _text: &str) {}
    /// The whole completion (empty when generation or loading failed).
    fn done(&mut self, job: LlmJob, text: String);
    /// The job went stale while it was generating (ask epoch or privacy lock), so no `done` follows; drop any
    /// partial state so the next job starts clean.
    fn cancelled(&mut self, _job: LlmJob) {}
}

/// A handler that only wants the finished completion.
#[cfg_attr(not(test), allow(dead_code))]
pub struct OnDone<F>(pub F);

impl<F: FnMut(LlmJob, String) + Send + 'static> JobHandler for OnDone<F> {
    fn done(&mut self, job: LlmJob, text: String) {
        (self.0)(job, text)
    }
}

const USER_TURN: &str = "<|im_start|>user\n";

pub struct RaonNanoBackend {
    gen: Generator,
    prefix: State,
    pub max_new: usize,
}

impl RaonNanoBackend {
    /// `model` is either a pyramid GGUF written by `raon-quant`, or the original Hugging Face
    /// safetensors directory, quantized while loading with `preset` (`prd`, `zena`, `q8`) and an
    /// optional imatrix. With a block cache (default) the blocks are built from the originals on
    /// the first run and mapped on later runs, like logis-center's runtime towers.
    pub fn load(
        model: &Path,
        tokenizer: &Path,
        device: Backend,
        head: HeadMode,
        preset: &str,
        imatrix: Option<&Path>,
        cache: &raon_infer::weights::BlockCache,
    ) -> anyhow::Result<Self> {
        let dev = select_device(device, 0)?;
        let t = std::time::Instant::now();
        let gen = if model.is_dir() {
            let cfg = raon_quant::pyramid::PyramidConfig::preset(preset)?;
            let g = Generator::load_safetensors_quantized(model, tokenizer, dev.clone(), preset, &cfg, imatrix, cache, head)?;
            if let Some(q) = &g.model.w.quant {
                let s = q.stats.lock().unwrap();
                eprintln!(
                    "[llm] load-time pyramid '{preset}': cache {} ({} of {} tensors from it), {:.0} MiB of blocks, total {:.1}s",
                    s.cache,
                    s.cached_tensors,
                    s.tensors,
                    s.bytes as f64 / 1048576.0,
                    t.elapsed().as_secs_f32()
                );
            }
            g
        } else {
            Generator::load_gguf(model, tokenizer, dev.clone(), None, head)?
        };
        let full = build_fast_path_prompt(&Situation::default());
        let cut = full.find(USER_TURN).ok_or_else(|| anyhow::anyhow!("prompt has no user turn"))?;
        let t = std::time::Instant::now();
        let prefix_ids = gen.encode(&full[..cut])?;
        let prefix = gen.prefix_state(&prefix_ids)?;
        eprintln!(
            "[llm] Raon-1-nano on {} (head {:?}); cached {}-token system/tools prefix in {:.1}s",
            raon_infer::device::describe(&dev),
            gen.head.mode,
            prefix_ids.len(),
            t.elapsed().as_secs_f32()
        );
        Ok(Self { gen, prefix, max_new: 96 })
    }
}

impl LlmBackend for RaonNanoBackend {
    fn name(&self) -> &'static str {
        "raon-1-nano"
    }

    fn generate(&mut self, prompt: &str, situation: &Situation, on_text: &mut dyn FnMut(&str)) -> String {
        self.generate_cancellable(prompt, situation, on_text, &|| false)
    }

    fn generate_cancellable(
        &mut self,
        prompt: &str,
        _situation: &Situation,
        on_text: &mut dyn FnMut(&str),
        is_cancelled: &dyn Fn() -> bool,
    ) -> String {
        // Special tokens are atomic, so splitting right before the user turn tokenizes exactly
        // like the whole prompt.
        let suffix = prompt.find(USER_TURN).map(|i| &prompt[i..]).unwrap_or(prompt);
        let mut run = || -> anyhow::Result<String> {
            let ids = self.gen.encode(suffix)?;
            let t0 = std::time::Instant::now();
            let mut first: Option<f64> = None;
            let (text, stats) = self.gen.generate_from_cancellable(
                self.prefix.clone(),
                &ids,
                self.max_new,
                |d| {
                    first.get_or_insert_with(|| t0.elapsed().as_secs_f64() * 1e3);
                    on_text(d)
                },
                is_cancelled,
            )?;
            eprintln!(
                "[llm] {} prompt tok, {} new tok, prefill {:.0} ms, first text {:.0} ms, {:.1} tok/s",
                stats.prompt_tokens,
                stats.new_tokens,
                stats.prefill_ms,
                first.unwrap_or(0.0),
                stats.decode_tok_per_s
            );
            Ok(text)
        };
        run().unwrap_or_else(|e| {
            eprintln!("[llm] generation failed: {e:#}");
            String::new()
        })
    }
}

pub struct TemplateBackend;

impl LlmBackend for TemplateBackend {
    fn name(&self) -> &'static str {
        "template-stub"
    }

    fn generate(&mut self, _prompt: &str, s: &Situation, on_text: &mut dyn FnMut(&str)) -> String {
        let out = Self::complete(s);
        // Stream it a few characters at a time, like a model would.
        let chars: Vec<char> = out.chars().collect();
        for piece in chars.chunks(6) {
            on_text(&piece.iter().collect::<String>());
        }
        out
    }
}

impl TemplateBackend {
    fn complete(s: &Situation) -> String {
        let (emotion, motion, line) = if let Some(q) = &s.user_query {
            if q.contains("물약") || q.contains("인벤") || q.contains("포션") {
                (
                    "FOCUSED",
                    "THINK",
                    "인벤토리는 I 키로 열 수 있어. 물약은 보통 소모품 칸에 있어!".to_string(),
                )
            } else {
                (
                    "FOCUSED",
                    "NOD",
                    "패턴 시작 모션이 보이면 옆으로 구르고, 끝나면 바로 반격해!".to_string(),
                )
            }
        } else if s.hp_ratio.is_some_and(|h| h < 0.3) {
            (
                "SURPRISED_URGENT",
                "LEAN_FORWARD_POINT",
                "체력이 위험해! 당장 회복하고 거리 벌려!".to_string(),
            )
        } else {
            (
                "SURPRISED_URGENT",
                "LEAN_FORWARD_POINT",
                format!("{} 조심해!", s.event_label.clone().unwrap_or_else(|| "적".into())),
            )
        };
        let gaze = s
            .polar
            .map(|p| format!("{{\"angle_deg\": {:.0}, \"distance_norm\": {:.2}}}", p.theta_deg, p.r))
            .unwrap_or_else(|| "{\"angle_deg\": 0, \"distance_norm\": 0.0}".into());
        format!(
            "<tool_call>\n<function=control_zena_avatar>\n<parameter=gaze_target>\n{gaze}\n</parameter>\n<parameter=emotion_state>\n{emotion}\n</parameter>\n<parameter=body_motion>\n{motion}\n</parameter>\n<parameter=speech_text>\n{line}\n</parameter>\n</function>\n</tool_call>"
        )
    }
}

/// A request for the LLM thread.
pub struct LlmJob {
    pub prompt: String,
    pub situation: Situation,
    pub level: zena_core::reaction::ReactionLevel,
    /// Generation epoch (`0` means unscoped). When non-zero and behind `ask_epoch`, generation
    /// is skipped or its remaining deltas are discarded cleanly (CR-06 / PS-12).
    pub epoch: u64,
    /// The privacy epoch a screen-originated job (proximity or proactive coaching) was built under; the job goes
    /// stale as soon as a privacy lock starts. `None` is a BlindAssist answer or another job not tied to the
    /// screen, which a lock does not stop.
    pub privacy: Option<PrivacyWatch>,
}

/// The privacy epoch a screen-originated job was built under; it goes stale when a privacy lock starts
/// (zena-core `window.rs`: while locked, "no screen reactions").
#[derive(Clone)]
pub struct PrivacyWatch {
    epoch: Arc<AtomicU64>,
    captured: u64,
}

impl PrivacyWatch {
    pub fn capture(epoch: &Arc<AtomicU64>) -> Self {
        Self {
            epoch: epoch.clone(),
            captured: epoch.load(Ordering::Acquire),
        }
    }

    /// A privacy lock started after the job was built.
    pub fn moved(&self) -> bool {
        self.epoch.load(Ordering::Acquire) != self.captured
    }
}

impl LlmJob {
    /// Still worth generating and showing: not superseded by a newer question (`epoch`, `0` = unscoped) and not
    /// overtaken by a privacy lock (`privacy`).
    pub fn is_current(&self, ask_epoch: &AtomicU64) -> bool {
        (self.epoch == 0 || self.epoch == ask_epoch.load(Ordering::Acquire))
            && !self.privacy.as_ref().is_some_and(PrivacyWatch::moved)
    }
}

/// Loads a backend when it is first needed.
pub type Loader = Box<dyn Fn() -> anyhow::Result<Box<dyn LlmBackend>> + Send>;

/// Step 1 small-summary engine selection (Doc 3 Rule 1): `Raon-1-nano` holds a fixed Hangul+ASCII
/// kept vocabulary, so non-Hangul/non-ASCII Core-12 scripts route to `Qwen3.5-0.8B` (`Nano08B`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub enum Step1SummaryEngine {
    Raon1Nano,
    Qwen35Nano08B,
}

#[allow(dead_code)]
impl Step1SummaryEngine {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Raon1Nano => "raon-1-nano",
            Self::Qwen35Nano08B => "qwen3.5-0.8b",
        }
    }
}

/// Returns `true` when every non-whitespace char is ASCII, Hangul, or shared punctuation.
#[allow(dead_code)]
pub fn is_hangul_or_ascii(text: &str) -> bool {
    text.chars().all(|c| {
        c.is_whitespace()
            || c.is_ascii()
            || ('\u{AC00}'..='\u{D7A3}').contains(&c)
            || ('\u{1100}'..='\u{11FF}').contains(&c)
            || ('\u{3130}'..='\u{318F}').contains(&c)
            || matches!(
                c,
                '·' | '—' | '–' | '…' | '₩' | '→' | '←' | '▲' | '▼' | '“' | '”' | '‘' | '’'
            )
    })
}

/// Returns `true` when non-Core-12 Tier-2 script ranges (`ru/uk`, `th`, `hi`, `el`, `he`) appear (Doc 3 Rule 5).
#[allow(dead_code)]
pub fn has_tier2_fallback_script(text: &str) -> bool {
    text.chars().any(|c| {
        ('\u{0400}'..='\u{04FF}').contains(&c)
            || ('\u{0E00}'..='\u{0E7F}').contains(&c)
            || ('\u{0900}'..='\u{097F}').contains(&c)
            || ('\u{0370}'..='\u{03FF}').contains(&c)
            || ('\u{0590}'..='\u{05FF}').contains(&c)
    })
}

#[allow(dead_code)]
pub fn select_step1_summary_engine(text: &str) -> Step1SummaryEngine {
    if is_hangul_or_ascii(text) {
        Step1SummaryEngine::Raon1Nano
    } else {
        Step1SummaryEngine::Qwen35Nano08B
    }
}

/// Outcome of Track B-2 pre-VLM readability gate + cascade step + GPU-lease-aware precision routing
/// (Doc 3 Rules 3, 4, 5).
#[derive(Debug, Clone, PartialEq)]
#[allow(dead_code)]
pub enum TrackB2GateOutcome {
    BlockedReposition(lv_planar::gate::ApproachForRead),
    Routed {
        step: lv_core::qwen35::CascadeStep,
        precision: lv_core::qwen35::QwenPrecision,
        sds_scope_key: String,
    },
}

/// Runs the pre-VLM `ApproachForRead` gate (0 VLM calls on illegible crops), pins Tier-2 scripts to
/// `Step2Base2B`, reserves `DEFAULT_COEXIST_MARGIN_BYTES` (512 MiB) under `CoexistSim`, and suffixes the
/// SDS scope key with `quant_fingerprint_suffix()`.
#[allow(dead_code, clippy::too_many_arguments)]
pub fn route_track_b2_cascade(
    base_sds_scope: &str,
    text_hint: &str,
    patch3d: &lv_spatial::planar::PlanarPatch3D,
    intr: &lv_spatial::camera::Intrinsics,
    pose: &lv_spatial::camera::Pose,
    gate_cfg: &lv_planar::gate::ReadabilityGateCfg,
    ambiguous_margin_only: bool,
    needs_crop_escalation: bool,
    dev: &lv_core::device::RuntimeDeviceSummary,
    free_vram_bytes: u64,
    has_runtime_q8_0: bool,
    coord: &lv_router::cross_app_coord::CrossAppCoordinator,
) -> TrackB2GateOutcome {
    if let lv_planar::gate::ReadabilityVerdict::NeedReposition(approach) =
        lv_planar::gate::evaluate_readability(patch3d, intr, pose, gate_cfg)
    {
        return TrackB2GateOutcome::BlockedReposition(approach);
    }
    let step = lv_core::qwen35::select_cascade_step(
        ambiguous_margin_only,
        has_tier2_fallback_script(text_hint),
        needs_crop_escalation,
    );
    let precision = match coord.gpu_lease {
        lv_router::cross_app_coord::GpuLeaseState::StagePinnedLock { .. } => {
            lv_core::qwen35::QwenPrecision::Q4Km
        }
        lv_router::cross_app_coord::GpuLeaseState::CoexistSim => {
            let eff_free =
                free_vram_bytes.saturating_sub(lv_core::residency::DEFAULT_COEXIST_MARGIN_BYTES);
            lv_core::qwen35::select_heavy4b_precision(dev, eff_free, has_runtime_q8_0)
        }
        lv_router::cross_app_coord::GpuLeaseState::LouisExclusive => {
            lv_core::qwen35::select_heavy4b_precision(dev, free_vram_bytes, has_runtime_q8_0)
        }
    };
    let sds_scope_key = format!("{base_sds_scope}{}", precision.quant_fingerprint_suffix());
    TrackB2GateOutcome::Routed {
        step,
        precision,
        sds_scope_key,
    }
}

/// Runs a backend on its own thread; at most one job in flight (new Lv3 requests are dropped
/// while busy — the reaction router has already rate-limited them).
pub struct LlmWorker {
    tx: SyncSender<LlmJob>,
    pub name: String,
}

impl LlmWorker {
    /// A backend that stays loaded.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn spawn(backend: Box<dyn LlmBackend>, handler: impl JobHandler) -> Self {
        Self::spawn_with_epoch(backend, handler, Arc::new(AtomicU64::new(0)))
    }

    /// A resident backend guarded by a shared `ask_epoch` for instant cancellation.
    pub fn spawn_with_epoch(
        backend: Box<dyn LlmBackend>,
        handler: impl JobHandler,
        ask_epoch: Arc<AtomicU64>,
    ) -> Self {
        let name = backend.name().to_string();
        let mut slot = Some(backend);
        Self::start(
            name,
            Box::new(move || slot.take().ok_or_else(|| anyhow::anyhow!("backend already taken"))),
            None,
            handler,
            ask_epoch,
        )
    }

    /// Not resident: the backend is loaded on the first request and dropped after `idle` without one, so
    /// Raon-1-nano only holds VRAM / RAM while Zena is actually answering (with the block cache a reload takes
    /// about a second). Requests that arrive while it loads fall back to cached cues, as when it is busy.
    #[allow(dead_code)]
    pub fn spawn_lazy(name: &str, loader: Loader, idle: Duration, handler: impl JobHandler) -> Self {
        Self::spawn_lazy_with_epoch(name, loader, idle, handler, Arc::new(AtomicU64::new(0)))
    }

    /// Lazy backend guarded by a shared `ask_epoch`.
    pub fn spawn_lazy_with_epoch(
        name: &str,
        loader: Loader,
        idle: Duration,
        handler: impl JobHandler,
        ask_epoch: Arc<AtomicU64>,
    ) -> Self {
        Self::start(name.to_string(), Box::new(loader), Some(idle), handler, ask_epoch)
    }

    fn start(
        name: String,
        mut load: Box<dyn FnMut() -> anyhow::Result<Box<dyn LlmBackend>> + Send>,
        idle: Option<Duration>,
        mut handler: impl JobHandler,
        ask_epoch: Arc<AtomicU64>,
    ) -> Self {
        let (tx, rx): (SyncSender<LlmJob>, Receiver<LlmJob>) = sync_channel(0);
        let label = name.clone();
        std::thread::Builder::new()
            .name("zena-llm".into())
            .spawn(move || {
                let mut backend: Option<Box<dyn LlmBackend>> = None;
                loop {
                    let job = match (&backend, idle) {
                        (Some(_), Some(idle)) => match rx.recv_timeout(idle) {
                            Ok(j) => j,
                            Err(RecvTimeoutError::Timeout) => {
                                backend = None;
                                raon_infer::device::trim_all_opened_gpu_pools();
                                raon_infer::device::trim_process_working_set();
                                eprintln!("[llm] {label}: idle for {}s, unloaded (GPU pool + working set trimmed)", idle.as_secs());
                                continue;
                            }
                            Err(RecvTimeoutError::Disconnected) => break,
                        },
                        _ => match rx.recv() {
                            Ok(j) => j,
                            Err(_) => break,
                        },
                    };
                    if !job.is_current(&ask_epoch) {
                        continue;
                    }
                    if backend.is_none() {
                        let t = std::time::Instant::now();
                        match load() {
                            Ok(b) => {
                                if idle.is_some() {
                                    eprintln!("[llm] {label}: loaded on demand in {:.1}s", t.elapsed().as_secs_f32());
                                }
                                backend = Some(b);
                            }
                            Err(e) => {
                                eprintln!("[llm] {label}: load failed: {e:#}");
                                handler.done(job, String::new());
                                continue;
                            }
                        }
                    }
                    if !job.is_current(&ask_epoch) {
                        continue;
                    }
                    let out = backend
                        .as_mut()
                        .expect("loaded")
                        .generate_cancellable(
                            &job.prompt,
                            &job.situation,
                            &mut |d| {
                                if job.is_current(&ask_epoch) {
                                    handler.delta(&job, d);
                                }
                            },
                            &|| !job.is_current(&ask_epoch),
                        );
                    if job.is_current(&ask_epoch) {
                        handler.done(job, out);
                    } else {
                        handler.cancelled(job);
                    }
                }
            })
            .expect("spawn llm thread");
        Self { tx, name }
    }

    /// `false` when the worker is busy (or gone).
    pub fn try_submit(&self, job: LlmJob) -> bool {
        !matches!(self.tx.try_send(job), Err(TrySendError::Full(_) | TrySendError::Disconnected(_)))
    }
}

/// Test backend that holds a completion half-way: it streams the template completion into its spoken line,
/// reports the job's `user_query` on `started`, waits for `release`, then streams the rest unless the job was
/// cancelled meanwhile, and reports on `cancelled` whether it saw the cancel.
#[cfg(test)]
pub(crate) struct GatedBackend {
    pub started: std::sync::mpsc::Sender<Option<String>>,
    pub release: Receiver<()>,
    pub cancelled: std::sync::mpsc::Sender<bool>,
}

#[cfg(test)]
impl LlmBackend for GatedBackend {
    fn name(&self) -> &'static str {
        "gated-stub"
    }

    fn generate(&mut self, prompt: &str, situation: &Situation, on_text: &mut dyn FnMut(&str)) -> String {
        self.generate_cancellable(prompt, situation, on_text, &|| false)
    }

    fn generate_cancellable(
        &mut self,
        _prompt: &str,
        situation: &Situation,
        on_text: &mut dyn FnMut(&str),
        is_cancelled: &dyn Fn() -> bool,
    ) -> String {
        let out = TemplateBackend::complete(situation);
        // Stop one character into the spoken line, as a model cut off mid-sentence would.
        const SPEECH: &str = "<parameter=speech_text>\n";
        let cut = out
            .find(SPEECH)
            .map(|i| i + SPEECH.len())
            .map(|s| s + out[s..].chars().next().map_or(0, char::len_utf8))
            .unwrap_or(out.len());
        on_text(&out[..cut]);
        let _ = self.started.send(situation.user_query.clone());
        let _ = self.release.recv_timeout(Duration::from_secs(3));
        let cancelled = is_cancelled();
        let _ = self.cancelled.send(cancelled);
        if cancelled {
            return out[..cut].to_string();
        }
        on_text(&out[cut..]);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zena_core::tools::{parse_model_output, ToolCall};

    /// Records what the worker hands the handler, in order.
    struct Log(Arc<std::sync::Mutex<Vec<String>>>);
    impl JobHandler for Log {
        fn delta(&mut self, _job: &LlmJob, text: &str) {
            self.0.lock().unwrap().push(format!("delta:{text}"));
        }
        fn done(&mut self, _job: LlmJob, _text: String) {
            self.0.lock().unwrap().push("done".into());
        }
    }

    #[test]
    fn a_privacy_lock_stops_a_screen_job_mid_stream() {
        let (started_tx, started) = std::sync::mpsc::channel();
        let (release, release_rx) = std::sync::mpsc::channel();
        let (cancelled_tx, cancelled) = std::sync::mpsc::channel();
        let log = Arc::new(std::sync::Mutex::new(Vec::new()));
        let w = LlmWorker::spawn(
            Box::new(GatedBackend {
                started: started_tx,
                release: release_rx,
                cancelled: cancelled_tx,
            }),
            Log(log.clone()),
        );
        let pe = Arc::new(AtomicU64::new(0));
        let submit = |privacy: Option<PrivacyWatch>| {
            let job = || LlmJob {
                prompt: String::new(),
                situation: Situation::default(),
                level: zena_core::reaction::ReactionLevel::Lv3Coaching,
                epoch: 0,
                privacy: privacy.clone(),
            };
            for _ in 0..200 {
                if w.try_submit(job()) {
                    return;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            panic!("worker never free");
        };

        // A screen job (unscoped ask epoch, as proximity coaching is) built before the lock.
        submit(Some(PrivacyWatch::capture(&pe)));
        started.recv_timeout(Duration::from_secs(5)).expect("the job starts streaming");
        pe.fetch_add(1, Ordering::AcqRel); // the lock starts mid-stream
        release.send(()).unwrap();
        assert!(cancelled.recv_timeout(Duration::from_secs(5)).unwrap(), "the backend is told to stop");
        std::thread::sleep(Duration::from_millis(100));
        {
            let l = log.lock().unwrap();
            assert_eq!(l.len(), 1, "only the delta before the lock is handed on, and no done: {l:?}");
            assert!(l[0].starts_with("delta:"), "{l:?}");
        }

        // Control: a job not tied to the screen (BlindAssist) is not stopped by a privacy lock.
        log.lock().unwrap().clear();
        submit(None);
        started.recv_timeout(Duration::from_secs(5)).expect("the job starts streaming");
        pe.fetch_add(1, Ordering::AcqRel);
        release.send(()).unwrap();
        assert!(!cancelled.recv_timeout(Duration::from_secs(5)).unwrap(), "an unscoped job runs on");
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while !log.lock().unwrap().iter().any(|e| e == "done") && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        let l = log.lock().unwrap();
        assert_eq!(l.len(), 3, "both deltas and done arrive: {l:?}");
        let whole = TemplateBackend.generate("", &Situation::default(), &mut |_| {});
        let streamed: String = l[..2].iter().map(|e| e.strip_prefix("delta:").expect("a delta")).collect();
        assert_eq!(streamed, whole, "the two deltas add up to the whole completion");
        assert_eq!(l[2], "done");
    }

    #[test]
    fn stub_output_parses_with_the_real_parser() {
        let s = Situation {
            event_label: Some("보스".into()),
            polar: Some(zena_core::Polar { r: 0.1, theta_deg: 30.0 }),
            ..Default::default()
        };
        let mut streamed = String::new();
        let out = TemplateBackend.generate("", &s, &mut |d| streamed.push_str(d));
        assert_eq!(streamed, out, "the deltas add up to the completion");
        let p = parse_model_output(&out);
        assert!(matches!(p.calls.as_slice(), [ToolCall::ControlZenaAvatar(_)]), "{:?}", p.rejected);
    }

    #[test]
    fn worker_runs_jobs_off_thread() {
        let (tx, rx) = std::sync::mpsc::channel();
        let w = LlmWorker::spawn(Box::new(TemplateBackend), OnDone(move |_, out| tx.send(out).unwrap()));
        // sync_channel(0): a send only succeeds when the worker is waiting; retry briefly.
        let mut ok = false;
        for _ in 0..100 {
            if w.try_submit(LlmJob {
                prompt: String::new(),
                situation: Situation::default(),
                level: zena_core::reaction::ReactionLevel::Lv3Coaching,
                epoch: 0,
                privacy: None,
            }) {
                ok = true;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(ok);
        assert!(rx.recv_timeout(std::time::Duration::from_secs(5)).unwrap().contains("<tool_call>"));
    }

    #[test]
    fn a_lazy_backend_loads_on_demand_and_unloads_when_idle() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;
        let loads = Arc::new(AtomicUsize::new(0));
        let l = loads.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        let w = LlmWorker::spawn_lazy(
            "stub",
            Box::new(move || {
                l.fetch_add(1, Ordering::SeqCst);
                Ok(Box::new(TemplateBackend) as Box<dyn LlmBackend>)
            }),
            Duration::from_millis(50),
            OnDone(move |_, out| tx.send(out).unwrap()),
        );
        assert_eq!(loads.load(Ordering::SeqCst), 0, "nothing is loaded before the first request");
        let submit = |w: &LlmWorker| {
            for _ in 0..200 {
                if w.try_submit(LlmJob {
                    prompt: String::new(),
                    situation: Situation::default(),
                    level: zena_core::reaction::ReactionLevel::Lv3Coaching,
                    epoch: 0,
                    privacy: None,
                }) {
                    return;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            panic!("worker never free");
        };
        submit(&w);
        assert!(rx.recv_timeout(Duration::from_secs(5)).unwrap().contains("<tool_call>"));
        assert_eq!(loads.load(Ordering::SeqCst), 1);
        std::thread::sleep(Duration::from_millis(200));
        submit(&w);
        rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(
            loads.load(Ordering::SeqCst),
            2,
            "unloaded while idle, loaded again for the next request"
        );
    }

    #[test]
    fn step1_routes_hangul_ascii_to_raon_and_non_hangul_core12_to_nano08b() {
        assert_eq!(
            select_step1_summary_engine("우측 사다리 지름길 Route A-1"),
            Step1SummaryEngine::Raon1Nano
        );
        assert_eq!(
            select_step1_summary_engine("右側の梯子ルート"),
            Step1SummaryEngine::Qwen35Nano08B
        );
        assert_eq!(
            select_step1_summary_engine("Résumé du parcours"),
            Step1SummaryEngine::Qwen35Nano08B
        );
    }

    #[test]
    fn track_b2_cascade_blocks_illegible_pins_tier2_enforces_coexist_margin_and_isolates_sds_scope() {
        let intr = lv_spatial::camera::Intrinsics::pinhole(1280, 720, 60.0);
        let pose = lv_spatial::camera::Pose::at_pos(0.0, 1.6, 0.0);
        let cfg = lv_planar::gate::ReadabilityGateCfg::default();
        let obs = lv_spatial::egoexo::ViewObs {
            origin: [0.0, 1.6, 0.0],
            point: [0.0, 1.0, 1.5],
            sigma_z: 0.005,
            sigma_theta: 0.002,
            weight: 1.0,
        };
        let mut patch = lv_spatial::planar::PlanarPatch3D {
            center_w: [0.0, 1.0, 1.5],
            normal_w: [0.0, 0.0, -1.0],
            tangent_u_w: [1.0, 0.0, 0.0],
            tangent_v_w: [0.0, 1.0, 0.0],
            width_mm: 210.0,
            height_mm: 297.0,
            form_factor: lv_spatial::planar::PhysicalFormFactor::IsoA4,
            hint: lv_spatial::planar::SurfaceClassHint::PaperDocument,
            corners_w: [[0.0; 3]; 4],
            corners_px: [[200.0, 100.0], [1000.0, 100.0], [1000.0, 600.0], [200.0, 600.0]],
            effective_px_per_mm_u: 1.5,
            effective_px_per_mm_v: 6.0,
            view_cos: 0.95,
            depth_hole_frac: 0.0,
            plane_rmse_m: 0.001,
            sigma_z_m: 0.002,
            inliers: 128,
            view_obs: obs,
        };
        let dev = lv_core::device::RuntimeDeviceSummary {
            backend_kind: lv_core::device::RuntimeBackendKind::Vulkan,
            runtime_ordinal: 0,
            pci_bus_id: None,
            device_uuid: None,
            total_vram_bytes: Some(8 * 1024 * 1024 * 1024),
            is_unified_memory: false,
            is_software_adapter: false,
        };
        let mut coord = lv_router::cross_app_coord::CrossAppCoordinator::default();

        let blocked = route_track_b2_cascade(
            "scope:nav",
            "Invoice Total",
            &patch,
            &intr,
            &pose,
            &cfg,
            false,
            true,
            &dev,
            5_000 << 20,
            true,
            &coord,
        );
        assert!(matches!(blocked, TrackB2GateOutcome::BlockedReposition(_)));

        patch.effective_px_per_mm_u = 6.0;
        let tier2 = route_track_b2_cascade(
            "scope:nav",
            "Накладная №123",
            &patch,
            &intr,
            &pose,
            &cfg,
            false,
            true,
            &dev,
            5_000 << 20,
            true,
            &coord,
        );
        assert_eq!(
            tier2,
            TrackB2GateOutcome::Routed {
                step: lv_core::qwen35::CascadeStep::Step2Base2B,
                precision: lv_core::qwen35::QwenPrecision::Q8_0,
                sds_scope_key: "scope:nav|q=q8_0".to_string(),
            }
        );

        // Under CoexistSim, subtracting DEFAULT_COEXIST_MARGIN_BYTES (512 MiB) from 5000 MiB drops
        // effective free VRAM to 4488 MiB (< 4608 MiB), falling back cleanly to Q4Km with isolated scope.
        coord.enter_coexist_sim();
        let coexist = route_track_b2_cascade(
            "scope:nav",
            "성문 우회 경로",
            &patch,
            &intr,
            &pose,
            &cfg,
            false,
            true,
            &dev,
            5_000 << 20,
            true,
            &coord,
        );
        assert_eq!(
            coexist,
            TrackB2GateOutcome::Routed {
                step: lv_core::qwen35::CascadeStep::Step3Heavy4B,
                precision: lv_core::qwen35::QwenPrecision::Q4Km,
                sds_scope_key: "scope:nav|q=q4km".to_string(),
            }
        );
    }
}
