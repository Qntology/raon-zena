//! Companion situation routing (`T2 closed_loop`), L0 surface-switch planning (`T3 l0_first` /
//! context-carry), and loop-order invariant auditing tailored specifically for Raon Zena's
//! desktop/browser/game companion runtime (distinct from physical robotics).
//!
//! A future coordinated 3-repo re-pin (`louis-vision` → `premium-discount 9c53374`) can reconcile
//! these pure companion types with `premium_discount_sds::{route, dimension, chain}` once Tier 1
//! advances past `7810fdc`.

use serde::{Deserialize, Serialize};

/// Surface rendering / coordinate regime of the foreground application (`T3 switch_dimension`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SurfaceDimension {
    /// Standard desktop / native Win32/UIA application.
    #[default]
    Fixed2D,
    /// Chromium/Edge/Firefox web page or GPU-composited 2D application.
    GpuFlat2D,
    /// 3D full-screen/windowed game where camera motion decouples world from screen rectangles.
    True3D,
}

/// Bitmask of context allowed to carry across a surface/app transition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ContextCarryBits(pub u8);

impl ContextCarryBits {
    pub const NONE: Self = Self(0);
    pub const SPOKEN_SLOT_LOCK: Self = Self(1 << 0);
    pub const RELAY_KEY_CARRIED: Self = Self(1 << 1);
    pub const FROZEN_SPAN_HELD: Self = Self(1 << 2);

    pub fn contains(self, bit: Self) -> bool {
        (self.0 & bit.0) == bit.0
    }
}

/// Pure transition plan when foreground window `cc` or [`SurfaceDimension`] changes (`T3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SurfaceSwitchEffect {
    /// Whether `cc` or dimension changed.
    pub changed: bool,
    /// Flush and store the leaving surface's course run into `ZoneVault` with privacy frozen spans.
    pub close_prior_run: bool,
    /// Clear stale screen-bound state (`active_web_brief`, `active_course_brief`, `active_nav_overlay`,
    /// `active_defeat_trap`, `sticky_numberer`, `last_uia_regions`) before any new perception/RAG.
    pub clear_screen_bound_state: bool,
    /// Do not charge unfinished exploration on the leaving surface as friction on the new surface.
    pub exempt_prior_exploration: bool,
    /// Cross-app topic bridging is permitted only when a shared `RelayKey` links the two scopes.
    pub allow_topic_bridge: bool,
    /// Explicit bits allowed to survive across the switch.
    pub carry_bits: ContextCarryBits,
}

/// Computes the deterministic L0 state-cleanup plan when switching between surfaces/apps.
pub fn plan_surface_switch(
    prev_cc: &str,
    next_cc: &str,
    prev_dim: SurfaceDimension,
    next_dim: SurfaceDimension,
    has_shared_relay_key: bool,
) -> SurfaceSwitchEffect {
    let cc_changed = !prev_cc.eq_ignore_ascii_case(next_cc);
    let dim_changed = prev_dim != next_dim;
    let changed = cc_changed || dim_changed;
    if !changed {
        return SurfaceSwitchEffect {
            changed: false,
            close_prior_run: false,
            clear_screen_bound_state: false,
            exempt_prior_exploration: false,
            allow_topic_bridge: true,
            carry_bits: ContextCarryBits::SPOKEN_SLOT_LOCK | ContextCarryBits::FROZEN_SPAN_HELD,
        };
    }

    let mut carry = ContextCarryBits::FROZEN_SPAN_HELD.0;
    if has_shared_relay_key {
        carry |= ContextCarryBits::RELAY_KEY_CARRIED.0;
    }
    SurfaceSwitchEffect {
        changed: true,
        close_prior_run: cc_changed,
        clear_screen_bound_state: true,
        exempt_prior_exploration: true,
        allow_topic_bridge: has_shared_relay_key,
        carry_bits: ContextCarryBits(carry),
    }
}

/// Selected loop topology for one tick of the companion runtime (`T2 closed_loop`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompanionTopology {
    /// Decouple fast reflex/survival perception (Lv1/Lv2 < 16.6 ms) from async background RAG/Lv3.
    DualPlane,
    /// Wait/stabilize noisy input (speech coalescing in flight, pending URL, redaction, CLS shift).
    GuardFirst,
    /// Hard L0 block (privacy lock, sensitive field): halt capture and screen-bound perception first.
    GateBlockFirst,
    /// Unresolved RAG-vs-telemetry conflict or A3 label tie: abstain/decompose before recommending.
    CrossTestimony,
    /// Established prior course with dense candidate pool (>= 5 controls): anchor course hints first.
    CourseFirst,
}

/// Observable per-tick situation inputs for [`route_companion`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CompanionSituation {
    pub privacy_locked: bool,
    pub urgent_threat_inward: bool,
    pub input_unstable: bool,
    pub cross_testimony_conflict: bool,
    pub has_prior_course: bool,
    pub candidate_count: usize,
}

/// Selects the active companion control topology in strict safety-first priority order:
/// `GateBlockFirst > DualPlane > GuardFirst > CrossTestimony > CourseFirst`.
pub fn route_companion(sit: &CompanionSituation) -> CompanionTopology {
    if sit.privacy_locked {
        CompanionTopology::GateBlockFirst
    } else if sit.urgent_threat_inward {
        CompanionTopology::DualPlane
    } else if sit.input_unstable {
        CompanionTopology::GuardFirst
    } else if sit.cross_testimony_conflict {
        CompanionTopology::CrossTestimony
    } else if sit.has_prior_course && sit.candidate_count >= 5 {
        CompanionTopology::CourseFirst
    } else {
        CompanionTopology::GuardFirst
    }
}

/// Auditable per-tick execution record to verify T2/T3 loop invariants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CompanionLoopTrace {
    pub l0_gate_ran_before_perception: bool,
    pub privacy_locked: bool,
    pub ran_screen_perception: bool,
    pub cross_testimony_conflict: bool,
    pub emitted_unguarded_primary: bool,
}

/// Structural invariant violation detected by [`audit_loop_trace`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoopInvariantViolation {
    /// Perception or RAG ran before L0 surface/privacy gate completed (`T3 l0_first`).
    PerceptionBeforeL0Gate,
    /// Screen pixels or visual observers executed while privacy lock was active (`A4`).
    ScreenPerceptionUnderPrivacyLock,
    /// An unguarded primary recommendation was emitted while conflict/tie was unresolved (`A3`/`T2`).
    UnguardedPrimaryUnderConflict,
}

/// Audits a tick trace against L0-first, privacy-zeroize, and conflict-abstention invariants.
pub fn audit_loop_trace(trace: &CompanionLoopTrace) -> Vec<LoopInvariantViolation> {
    let mut violations = Vec::new();
    if trace.ran_screen_perception && !trace.l0_gate_ran_before_perception {
        violations.push(LoopInvariantViolation::PerceptionBeforeL0Gate);
    }
    if trace.privacy_locked && trace.ran_screen_perception {
        violations.push(LoopInvariantViolation::ScreenPerceptionUnderPrivacyLock);
    }
    if trace.cross_testimony_conflict && trace.emitted_unguarded_primary {
        violations.push(LoopInvariantViolation::UnguardedPrimaryUnderConflict);
    }
    violations
}

impl std::ops::BitOr for ContextCarryBits {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self::Output {
        Self(self.0 | rhs.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn t3_surface_switch_clears_screen_state_and_gates_topic_bridge_on_relay_key() {
        let same = plan_surface_switch(
            "amazon.com",
            "amazon.com",
            SurfaceDimension::GpuFlat2D,
            SurfaceDimension::GpuFlat2D,
            false,
        );
        assert!(!same.changed);
        assert!(!same.clear_screen_bound_state);
        assert!(same.carry_bits.contains(ContextCarryBits::SPOKEN_SLOT_LOCK));

        let sw_no_relay = plan_surface_switch(
            "amazon.com",
            "eldenring.exe",
            SurfaceDimension::GpuFlat2D,
            SurfaceDimension::True3D,
            false,
        );
        assert!(sw_no_relay.changed);
        assert!(sw_no_relay.close_prior_run);
        assert!(sw_no_relay.clear_screen_bound_state);
        assert!(sw_no_relay.exempt_prior_exploration);
        assert!(!sw_no_relay.allow_topic_bridge);
        assert!(!sw_no_relay.carry_bits.contains(ContextCarryBits::SPOKEN_SLOT_LOCK));
        assert!(sw_no_relay.carry_bits.contains(ContextCarryBits::FROZEN_SPAN_HELD));

        let sw_with_relay = plan_surface_switch(
            "fextralife.com",
            "eldenring.exe",
            SurfaceDimension::GpuFlat2D,
            SurfaceDimension::True3D,
            true,
        );
        assert!(sw_with_relay.allow_topic_bridge);
        assert!(sw_with_relay.carry_bits.contains(ContextCarryBits::RELAY_KEY_CARRIED));
    }

    #[test]
    fn t2_companion_topology_router_respects_safety_priority() {
        assert_eq!(
            route_companion(&CompanionSituation {
                privacy_locked: true,
                urgent_threat_inward: true,
                input_unstable: true,
                cross_testimony_conflict: true,
                has_prior_course: true,
                candidate_count: 9,
            }),
            CompanionTopology::GateBlockFirst
        );
        assert_eq!(
            route_companion(&CompanionSituation {
                urgent_threat_inward: true,
                input_unstable: true,
                has_prior_course: true,
                candidate_count: 9,
                ..Default::default()
            }),
            CompanionTopology::DualPlane
        );
        assert_eq!(
            route_companion(&CompanionSituation {
                input_unstable: true,
                cross_testimony_conflict: true,
                ..Default::default()
            }),
            CompanionTopology::GuardFirst
        );
        assert_eq!(
            route_companion(&CompanionSituation {
                cross_testimony_conflict: true,
                has_prior_course: true,
                candidate_count: 8,
                ..Default::default()
            }),
            CompanionTopology::CrossTestimony
        );
        assert_eq!(
            route_companion(&CompanionSituation {
                has_prior_course: true,
                candidate_count: 6,
                ..Default::default()
            }),
            CompanionTopology::CourseFirst
        );
    }

    #[test]
    fn t2_t3_audit_loop_trace_flags_violations_and_passes_clean_ticks() {
        let clean = CompanionLoopTrace {
            l0_gate_ran_before_perception: true,
            privacy_locked: false,
            ran_screen_perception: true,
            cross_testimony_conflict: true,
            emitted_unguarded_primary: false,
        };
        assert!(audit_loop_trace(&clean).is_empty());

        let broken = CompanionLoopTrace {
            l0_gate_ran_before_perception: false,
            privacy_locked: true,
            ran_screen_perception: true,
            cross_testimony_conflict: true,
            emitted_unguarded_primary: true,
        };
        assert_eq!(
            audit_loop_trace(&broken),
            vec![
                LoopInvariantViolation::PerceptionBeforeL0Gate,
                LoopInvariantViolation::ScreenPerceptionUnderPrivacyLock,
                LoopInvariantViolation::UnguardedPrimaryUnderConflict,
            ]
        );
    }
}
