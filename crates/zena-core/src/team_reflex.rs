//! Signed team-reflex client. Personal two-accept templates and team-signed
//! reflex packages are deliberately separate.

use crate::coach::{ReflexCompiler, ReflexTemplate};
use hmac::{Hmac, Mac};
use premium_discount_schema::{N2sfGrade, ReflexDeployment, ReflexDeploymentState};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

type HmacSha256 = Hmac<Sha256>;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TeamReflexPackage {
    pub deployment: ReflexDeployment,
    pub cc: String,
    pub screen_key: String,
    pub anchor: Option<String>,
    pub line: String,
    pub point_at: Option<u8>,
}

impl TeamReflexPackage {
    pub fn content_digest(&self) -> String {
        let mut hasher = Sha256::new();
        hasher.update(b"team-reflex-content-v1\0");
        for part in [
            self.cc.as_bytes(),
            self.screen_key.as_bytes(),
            self.anchor.as_deref().unwrap_or("").as_bytes(),
            self.line.as_bytes(),
        ] {
            hasher.update((part.len() as u64).to_be_bytes());
            hasher.update(part);
        }
        hasher.update([self.point_at.unwrap_or(u8::MAX)]);
        hex::encode(hasher.finalize())
    }
}

#[derive(Debug)]
pub struct TeamReflexClient {
    team_id: String,
    signing_key: [u8; 32],
    compiler: ReflexCompiler,
    history: BTreeMap<String, Vec<TeamReflexPackage>>,
}

impl TeamReflexClient {
    pub fn new(team_id: impl Into<String>, signing_key: [u8; 32]) -> Self {
        Self {
            team_id: team_id.into(),
            signing_key,
            compiler: ReflexCompiler::new(),
            history: BTreeMap::new(),
        }
    }

    pub fn compiler(&self) -> &ReflexCompiler {
        &self.compiler
    }

    pub fn current_generation(&self, lineage_id: &str) -> Option<u64> {
        self.history
            .get(lineage_id)
            .and_then(|packages| packages.last())
            .map(|package| package.deployment.header.generation)
    }

    pub fn lookup(&self, cc: &str, screen_key: &str, anchor: Option<&str>) -> Option<&ReflexTemplate> {
        self.compiler.lookup(cc, screen_key, anchor)
    }

    pub fn apply_package(&mut self, package: TeamReflexPackage) -> Result<u64, String> {
        let header = &package.deployment.header;
        if header.scope.team_id != self.team_id {
            return Err("team reflex belongs to another team".into());
        }
        if header.scope.grade == N2sfGrade::Classified {
            return Err("classified team reflex cannot leave the enclave".into());
        }
        if package.deployment.state != ReflexDeploymentState::Signed {
            return Err("team reflex is not signed".into());
        }
        if package.content_digest() != header.payload_sha256 {
            return Err("team reflex content digest mismatch".into());
        }
        let signature = package
            .deployment
            .signature_hex
            .as_deref()
            .ok_or_else(|| "missing team reflex signature".to_string())?;
        let signature = hex::decode(signature).map_err(|_| "invalid signature hex")?;
        let mut mac =
            HmacSha256::new_from_slice(&self.signing_key).expect("HMAC accepts any key");
        mac.update(&header.signing_material());
        mac.verify_slice(&signature)
            .map_err(|_| "team reflex signature verification failed")?;
        if let Some(current) = self.current_generation(&header.lineage_id) {
            if header.generation <= current {
                return Err("team reflex generation is not monotonic".into());
            }
        }
        if let Some(previous) = self
            .history
            .get(&header.lineage_id)
            .and_then(|packages| packages.last())
        {
            self.compiler
                .revoke(&previous.cc, &previous.screen_key, previous.anchor.as_deref());
        }
        self.compiler.install_team_template(ReflexTemplate {
            cc: package.cc.clone(),
            screen_key: package.screen_key.clone(),
            anchor: package.anchor.clone(),
            line: package.line.clone(),
            point_at: package.point_at,
            verified_accepts: 0,
            distilled: true,
        });
        let generation = header.generation;
        self.history
            .entry(header.lineage_id.clone())
            .or_default()
            .push(package);
        Ok(generation)
    }

    pub fn rollback(&mut self, lineage_id: &str) -> Option<u64> {
        let packages = self.history.get_mut(lineage_id)?;
        let current = packages.pop()?;
        self.compiler
            .revoke(&current.cc, &current.screen_key, current.anchor.as_deref());
        if let Some(previous) = packages.last() {
            self.compiler.install_team_template(ReflexTemplate {
                cc: previous.cc.clone(),
                screen_key: previous.screen_key.clone(),
                anchor: previous.anchor.clone(),
                line: previous.line.clone(),
                point_at: previous.point_at,
                verified_accepts: 0,
                distilled: true,
            });
        }
        packages.last().map(|p| p.deployment.header.generation)
    }
}

/// 팀 반사 승격 최소 독립 세션 수 (CN3-07).
pub const TEAM_REFLEX_MIN_SESSIONS: usize = 3;
/// 팀 반사 승격 최소 합산 유효 표본 크기 (CN3-07, 상관 매크로 블록 차단).
pub const TEAM_REFLEX_MIN_ESS: f64 = 2.5;
/// 즉시 철회 거부 횟수 (CN3-07, CN2-74).
pub const TEAM_REFLEX_MAX_REJECTIONS: u32 = 2;

/// 반사 라인 위생 스크러버 (CN3-07, CN2-76). 0x 해시·이메일·전화번호 PII·정답 슬롯
/// 직접 유출이 있으면 승격을 거부한다.
pub fn reflex_line_is_clean(line: &str) -> bool {
    let lower = line.to_lowercase();
    // 0x + 40 hex 해시 유출.
    if let Some(pos) = lower.find("0x") {
        let tail: String = lower[pos + 2..].chars().take(40).collect();
        if tail.len() == 40 && tail.chars().all(|c| c.is_ascii_hexdigit()) {
            return false;
        }
    }
    // 이메일 PII.
    if lower.split_whitespace().any(|w| {
        w.contains('@') && w.split('@').nth(1).is_some_and(|d| d.contains('.'))
    }) {
        return false;
    }
    // 전화번호 PII (9자리 이상 연속 숫자).
    let mut run = 0usize;
    for c in line.chars() {
        if c.is_ascii_digit() {
            run += 1;
            if run >= 9 {
                return false;
            }
        } else {
            run = 0;
        }
    }
    // 정답 슬롯 직접 유출 ("정답 N번" / "answer slot N").
    if (lower.contains("정답") || lower.contains("answer"))
        && line.chars().any(|c| c.is_ascii_digit())
    {
        return false;
    }
    true
}

/// 독립 세션 accepts 로부터 합산 ESS 를 낸다 (CN3-07). 동일 토큰의 반복 수락은 한 세션으로
/// 접고, 상관 매크로 블록은 정칙화 Ising 역행렬로 수축한다. `corr` 이 독립 세션 수와 맞지
/// 않으면 독립(단위 행렬)으로 간주한다.
pub fn team_reflex_ess(accepts: &[premium_discount_schema::AnonymousAcceptance], corr: &[Vec<f64>]) -> f64 {
    use std::collections::BTreeSet;
    let distinct: BTreeSet<&str> = accepts
        .iter()
        .filter(|a| !a.token_hash.is_empty())
        .map(|a| a.token_hash.as_str())
        .collect();
    let m = distinct.len();
    if m == 0 {
        return 0.0;
    }
    let counts = vec![1u32; m];
    let identity: Vec<Vec<f64>> = (0..m)
        .map(|i| (0..m).map(|j| if i == j { 1.0 } else { 0.0 }).collect())
        .collect();
    let corr_use = if corr.len() == m && corr.iter().all(|r| r.len() == m) { corr } else { &identity };
    premium_discount_sds::ising_saturated_ess(&counts, corr_use, premium_discount_sds::ISING_LAMBDA)
}

/// 팀 반사 승격 게이트 (CN3-07). 코디네이터의 quorum/canary 위에 ESS·K-OPSD·스크럽을 더한다.
pub fn promotion_gate_ok(
    candidate: &premium_discount_schema::ReflexCandidate,
    ess: f64,
    k_opsd_verified: bool,
    line: &str,
) -> bool {
    candidate.independent_accepts() >= TEAM_REFLEX_MIN_SESSIONS
        && ess >= TEAM_REFLEX_MIN_ESS
        && k_opsd_verified
        && candidate.condition_disjoint_ok
        && candidate.polarity_conflicts == 0
        && candidate.receipt_clean
        && reflex_line_is_clean(line)
}

/// 거부 누적 추적기 (CN3-07). 동일 계보에서 2회 거부되면 즉시 철회 신호를 낸다.
#[derive(Debug, Clone, Default)]
pub struct TeamReflexRejectionTracker {
    counts: BTreeMap<String, u32>,
}

impl TeamReflexRejectionTracker {
    pub fn new() -> Self {
        Self::default()
    }

    /// 거부 기록. 2회째에 true(즉시 철회)를 반환한다.
    pub fn note_rejection(&mut self, lineage_id: &str) -> bool {
        let c = self.counts.entry(lineage_id.to_string()).or_insert(0);
        *c += 1;
        *c >= TEAM_REFLEX_MAX_REJECTIONS
    }

    pub fn is_revoked(&self, lineage_id: &str) -> bool {
        self.counts.get(lineage_id).copied().unwrap_or(0) >= TEAM_REFLEX_MAX_REJECTIONS
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use premium_discount_schema::{
        AnonymousAcceptance, ArtifactHeader, ArtifactKind, N2sfGrade, ReflexCandidate, TeamScope,
    };
    use premium_discount_team::{CoordinatorConfig, TeamCoordinator};

    fn scope() -> TeamScope {
        TeamScope {
            org_id: "org".into(),
            team_id: "team".into(),
            epoch: 5,
            role_trait_bucket: "fast-track".into(),
            grade: N2sfGrade::Sensitive,
        }
    }

    fn package(generation: u64, line: &str) -> TeamReflexPackage {
        let mut coordinator =
            TeamCoordinator::new(scope(), CoordinatorConfig::default(), [3u8; 32], 2.0).unwrap();
        let mut package = TeamReflexPackage {
            deployment: ReflexDeployment {
                header: ArtifactHeader {
                    schema_version: 1,
                    kind: ArtifactKind::ReflexRule,
                    recipe: "org-xsd/1".into(),
                    scope: scope(),
                    lineage_id: "lineage-a".into(),
                    generation,
                    parent_generation: generation.checked_sub(1),
                    payload_sha256: String::new(),
                },
                state: ReflexDeploymentState::Candidate,
                signature_hex: None,
                previous_generation: generation.checked_sub(1),
            },
            cc: "app://game".into(),
            screen_key: "boss".into(),
            anchor: Some("phase-2".into()),
            line: line.into(),
            point_at: Some(3),
        };
        package.deployment.header.payload_sha256 = package.content_digest();
        let candidate = ReflexCandidate {
            header: package.deployment.header.clone(),
            accepts: (0..3)
                .map(|i| AnonymousAcceptance {
                    epoch: 5,
                    token_hash: format!("t{i}"),
                    accepted_at_ms: i,
                })
                .collect(),
            condition_disjoint_ok: true,
            polarity_conflicts: 0,
            receipt_clean: true,
        };
        assert!(coordinator.submit_reflex(candidate).unwrap());
        assert_eq!(
            coordinator.promote_reflex("lineage-a", true).unwrap(),
            ReflexDeploymentState::Signed
        );
        package.deployment = coordinator.deployment("lineage-a").unwrap().clone();
        package
    }

    #[test]
    fn signed_package_installs_and_tampered_content_is_rejected() {
        let mut client = TeamReflexClient::new("team", [3u8; 32]);
        let package = package(1, "dodge");
        assert_eq!(client.apply_package(package.clone()).unwrap(), 1);
        assert!(client.lookup("app://game", "boss", Some("phase-2")).is_some());
        let mut tampered = package;
        tampered.line = "jump".into();
        assert!(client.apply_package(tampered).is_err());
    }

    #[test]
    fn cross_team_replay_fails_signature_verification() {
        let mut client = TeamReflexClient::new("team", [3u8; 32]);
        let mut package = package(1, "dodge");
        package.deployment.header.scope.team_id = "other-team".into();
        assert!(client.apply_package(package).is_err());
        assert!(client.lookup("app://game", "boss", Some("phase-2")).is_none());
    }

    #[test]
    fn classified_team_reflex_is_never_installed() {
        let mut client = TeamReflexClient::new("team", [3u8; 32]);
        let mut package = package(1, "classified-sop");
        package.deployment.header.scope.grade = N2sfGrade::Classified;
        assert!(client.apply_package(package).is_err());
        assert!(client.lookup("app://game", "boss", Some("phase-2")).is_none());
    }

    #[test]
    fn newer_generation_replaces_old_and_rollback_restores_it() {
        let mut client = TeamReflexClient::new("team", [3u8; 32]);
        client.apply_package(package(1, "dodge")).unwrap();
        client.apply_package(package(2, "parry")).unwrap();
        assert_eq!(client.current_generation("lineage-a"), Some(2));
        assert_eq!(
            client.lookup("app://game", "boss", Some("phase-2")).unwrap().line,
            "parry"
        );
        assert_eq!(client.rollback("lineage-a"), Some(1));
        assert_eq!(
            client.lookup("app://game", "boss", Some("phase-2")).unwrap().line,
            "dodge"
        );
    }

    fn gate_candidate(sessions: usize) -> ReflexCandidate {
        ReflexCandidate {
            header: ArtifactHeader {
                schema_version: 1,
                kind: ArtifactKind::ReflexRule,
                recipe: "org-xsd/1".into(),
                scope: scope(),
                lineage_id: "lineage-a".into(),
                generation: 1,
                parent_generation: None,
                payload_sha256: "cd".repeat(32),
            },
            accepts: (0..sessions)
                .map(|i| AnonymousAcceptance { epoch: 5, token_hash: format!("t{i}"), accepted_at_ms: i as u64 })
                .collect(),
            condition_disjoint_ok: true,
            polarity_conflicts: 0,
            receipt_clean: true,
        }
    }

    fn corr(m: usize, off: f64) -> Vec<Vec<f64>> {
        (0..m).map(|i| (0..m).map(|j| if i == j { 1.0 } else { off }).collect()).collect()
    }

    /// CN3-07: 단일 오염 세션 전파 0건, 독립 3세션 + K-OPSD 정상 승격.
    #[test]
    fn team_reflex_gate_blocks_single_session_and_promotes_independent_three() {
        // 단일 세션 5회 반복 → 독립 1 < 3.
        let mut single = gate_candidate(1);
        single.accepts = (0..5).map(|i| AnonymousAcceptance { epoch: 5, token_hash: "same".into(), accepted_at_ms: i }).collect();
        let ess_single = team_reflex_ess(&single.accepts, &corr(1, 0.0));
        assert!(!promotion_gate_ok(&single, ess_single, true, "dodge"), "단일 오염 세션 전파 차단");

        // 독립 3세션 + K-OPSD → 승격.
        let three = gate_candidate(3);
        let ess3 = team_reflex_ess(&three.accepts, &corr(3, 0.0));
        assert!(ess3 >= TEAM_REFLEX_MIN_ESS, "독립 3세션 ESS={ess3}");
        assert!(promotion_gate_ok(&three, ess3, true, "dodge"));
        // K-OPSD 미검증 → 거부.
        assert!(!promotion_gate_ok(&three, ess3, false, "dodge"));
    }

    /// CN3-07: 상관 매크로 4인 블록은 ESS 수축으로 승격 차단.
    #[test]
    fn team_reflex_gate_blocks_correlated_macro_block() {
        let macro4 = gate_candidate(4);
        let ess = team_reflex_ess(&macro4.accepts, &corr(4, 0.95));
        assert!(ess < TEAM_REFLEX_MIN_ESS, "상관 블록 ESS={ess} < 2.5");
        assert!(!promotion_gate_ok(&macro4, ess, true, "dodge"));
    }

    /// CN3-07: PII·0x 해시·정답 슬롯 유출 라인은 승격 거부.
    #[test]
    fn team_reflex_gate_scrubs_pii_and_answer_leak() {
        assert!(reflex_line_is_clean("보스 2페이즈에서 구르기"));
        assert!(!reflex_line_is_clean("hash 0x7404358246d491ed2f9dac694f7dea789037424c"));
        assert!(!reflex_line_is_clean("contact user@example.com"));
        assert!(!reflex_line_is_clean("call 01012345678"));
        assert!(!reflex_line_is_clean("정답 3번"));
        let three = gate_candidate(3);
        let ess = team_reflex_ess(&three.accepts, &corr(3, 0.0));
        assert!(!promotion_gate_ok(&three, ess, true, "정답 3번"));
    }

    /// CN3-07: 2회 거부 시 즉시 철회.
    #[test]
    fn team_reflex_two_rejections_revoke() {
        let mut tracker = TeamReflexRejectionTracker::new();
        assert!(!tracker.note_rejection("lineage-a"));
        assert!(!tracker.is_revoked("lineage-a"));
        assert!(tracker.note_rejection("lineage-a"), "2회째 즉시 철회");
        assert!(tracker.is_revoked("lineage-a"));
    }

    /// CN3-07: ReflexCompiler 실제 설치 경로가 승격 게이트와 2회 거부 철회를 강제한다.
    #[test]
    fn coach_compiler_enforces_team_gate_and_revocation() {
        let candidate = gate_candidate(3);
        let ess = team_reflex_ess(&candidate.accepts, &corr(3, 0.0));
        let template = ReflexTemplate {
            cc: "app://game".into(),
            screen_key: "boss".into(),
            anchor: Some("phase-2".into()),
            line: "dodge".into(),
            point_at: Some(3),
            verified_accepts: 0,
            distilled: false,
        };
        let mut compiler = ReflexCompiler::new();
        assert!(!compiler.try_promote_team_template(&candidate, ess, false, template.clone()));
        assert!(compiler.lookup("app://game", "boss", Some("phase-2")).is_none());
        assert!(compiler.try_promote_team_template(&candidate, ess, true, template));
        assert!(compiler.lookup("app://game", "boss", Some("phase-2")).is_some());

        let mut tracker = TeamReflexRejectionTracker::new();
        assert!(!compiler.revoke_team_template_on_rejection(
            &mut tracker,
            "lineage-a",
            "app://game",
            "boss",
            Some("phase-2"),
        ));
        assert!(compiler.revoke_team_template_on_rejection(
            &mut tracker,
            "lineage-a",
            "app://game",
            "boss",
            Some("phase-2"),
        ));
        assert!(compiler.lookup("app://game", "boss", Some("phase-2")).is_none());
    }
}