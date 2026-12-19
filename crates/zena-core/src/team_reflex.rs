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
}