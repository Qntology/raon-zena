//! Track A bridge to SolidCraft's headless MCP server (`solidcraft-cli mcp --allow-path DIR`).
//!
//! Each asset is one session round: `new_design` → `batch {commands, rollback: true}` →
//! `export {path, format: "glb"}` (binary glTF in metres, Y up, body colours kept), then the file is checked
//! with [`crate::mesh::load_glb`]. The robot body additionally gets the forge's morphing face grafted on
//! ([`crate::forge::robot_face`]) because SolidCraft exports carry no morph targets.
//!
//! **Unverified value formats.** SolidCraft's `docs/mcp.md` names the batch commands and their parameters but
//! not the value syntax, so the built-in scripts are a best guess: lengths in millimetres, points / vectors as
//! `[x, y, z]` arrays, sketch planes `"XY" | "XZ" | "YZ"`, sketch points as `[u, v]`, colours `"#RRGGBB"`,
//! axes `"X" | "Y" | "Z"`, angles in degrees, `operation: "new_body"`, bodies named Fusion-style `Body1, Body2…`
//! in creation order and edge selectors `"<body>/edges"`. Modelling is Z-up with the viewer at −Y (the glb
//! exporter's Y-up conversion then makes −Y the +Z front). To correct any of this without recompiling, drop a
//! `<template_dir>/<name>.json` (`prop_<EMOTE>`, `part_<PART>`, `robot`) holding a command array (or
//! `{"commands": [...]}`) with `{{angle_deg}}`-style placeholders — see [`load_template`]. On connect the bridge
//! calls `list_commands` once and logs which needed commands are missing; any failure is returned as `Err` so
//! callers fall back to the built-in [`crate::forge`].

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use zena_core::tools::{AvatarPart, CharacterEmote};

pub use lv_avatar::solidcraft_spec::{
    candidate_binary_paths, list_commands_compact_params, mcp_cli_args, part_script, prop_script,
    robot_articulated_script, robot_script, NEEDED_COMMANDS,
};

use crate::protocol::{result_json, McpClient};

const TOOL_TIMEOUT: Duration = Duration::from_secs(120);

/// A live SolidCraft MCP session.
pub struct SolidCraftBridge {
    client: McpClient,
    allow_dir: PathBuf,
    template_dir: Option<PathBuf>,
    missing: Vec<String>,
}

/// Every string that looks like a command id in a `list_commands` result (arrays of strings, `id` / `command`
/// / `name` fields, or dotted object keys).
fn command_ids(v: &Value, out: &mut HashSet<String>) {
    match v {
        Value::String(s) if s.contains('.') && !s.contains(' ') => {
            out.insert(s.clone());
        }
        Value::Array(a) => a.iter().for_each(|x| command_ids(x, out)),
        Value::Object(o) => {
            for (k, x) in o {
                if k.contains('.') && !k.contains(' ') {
                    out.insert(k.clone());
                }
                match (k.as_str(), x) {
                    ("id" | "command" | "name", Value::String(s)) => {
                        out.insert(s.clone());
                    }
                    (_, Value::Array(_) | Value::Object(_)) => command_ids(x, out),
                    _ => {}
                }
            }
        }
        _ => {}
    }
}

fn display_path(p: &Path) -> String {
    let s = p.display().to_string();
    s.strip_prefix(r"\\?\").map(str::to_string).unwrap_or(s)
}

impl SolidCraftBridge {
    /// Spawns `exe mcp --headless --structured --allow-path allow_dir`, checks the session tools and logs missing batch commands.
    pub fn connect(exe: &Path, allow_dir: &Path, template_dir: Option<&Path>) -> Result<Self> {
        std::fs::create_dir_all(allow_dir).with_context(|| format!("creating {}", allow_dir.display()))?;
        let allow_dir = allow_dir.canonicalize()?;
        let args = mcp_cli_args(&display_path(&allow_dir));
        let mut client = McpClient::spawn(exe, &args)?;
        let tools = client.list_tools()?;
        for t in ["new_design", "batch", "export"] {
            if !tools.iter().any(|x| x == t) {
                bail!("{} does not offer the `{t}` tool (has: {})", client.server_name(), tools.join(", "));
            }
        }
        let mut missing = Vec::new();
        if tools.iter().any(|x| x == "list_commands") {
            match client.call_tool("list_commands", list_commands_compact_params(), Duration::from_secs(30)) {
                Ok(r) => {
                    let mut ids = HashSet::new();
                    command_ids(&result_json(&r), &mut ids);
                    if ids.is_empty() {
                        eprintln!("[solidcraft] could not read list_commands output; assuming every command exists");
                    } else {
                        missing = NEEDED_COMMANDS
                            .iter()
                            .filter(|c| !ids.contains(**c))
                            .map(|c| c.to_string())
                            .collect();
                    }
                }
                Err(e) => eprintln!("[solidcraft] list_commands failed: {e:#}"),
            }
        }
        if !missing.is_empty() {
            eprintln!(
                "[solidcraft] missing batch commands: {} (templates or the built-in forge cover them)",
                missing.join(", ")
            );
        }
        Ok(SolidCraftBridge {
            client,
            allow_dir,
            template_dir: template_dir.map(Path::to_path_buf),
            missing,
        })
    }

    /// Needed batch commands `list_commands` did not report.
    pub fn missing_commands(&self) -> &[String] {
        &self.missing
    }

    pub fn server_name(&self) -> &str {
        self.client.server_name()
    }

    fn script(&self, name: &str, vars: &[(&str, f64)], builtin: impl FnOnce() -> Option<Vec<Value>>) -> Result<Vec<Value>> {
        if let Some(dir) = &self.template_dir {
            if let Some(s) = load_template(dir, name, vars) {
                return Ok(s);
            }
        }
        let s = builtin().with_context(|| format!("no SolidCraft script for {name}"))?;
        let used: HashSet<&str> = s.iter().filter_map(|c| c.get("command").and_then(Value::as_str)).collect();
        let lacking: Vec<&String> = self.missing.iter().filter(|m| used.contains(m.as_str())).collect();
        if !lacking.is_empty() {
            bail!("SolidCraft lacks {lacking:?} needed by the built-in {name} script");
        }
        Ok(s)
    }

    fn output_path(&self, out: &Path, default_name: &str) -> Result<PathBuf> {
        let out = if out.is_dir() { out.join(default_name) } else { out.to_path_buf() };
        let parent = out.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
        std::fs::create_dir_all(parent)?;
        let parent = parent.canonicalize()?;
        if !parent.starts_with(&self.allow_dir) {
            bail!(
                "{} is outside the SolidCraft allow path {}",
                out.display(),
                self.allow_dir.display()
            );
        }
        Ok(parent.join(out.file_name().context("output file name")?))
    }

    fn run(&mut self, design: &str, commands: Vec<Value>, out: &Path) -> Result<PathBuf> {
        let out = self.output_path(out, &format!("{design}.glb"))?;
        let _ = std::fs::remove_file(&out);
        self.client.call_tool("new_design", json!({"name": design}), TOOL_TIMEOUT)?;
        self.client
            .call_tool("batch", json!({"commands": commands, "rollback": true}), TOOL_TIMEOUT)?;
        self.client
            .call_tool("export", json!({"path": display_path(&out), "format": "glb"}), TOOL_TIMEOUT)?;
        let bytes = std::fs::read(&out).with_context(|| format!("SolidCraft reported success but {} is missing", out.display()))?;
        let mesh = crate::mesh::load_glb(&bytes).context("SolidCraft export does not parse")?;
        if mesh.positions.is_empty() {
            bail!("SolidCraft exported an empty model");
        }
        Ok(out)
    }

    /// Builds an emote prop; `out` is a `.glb` path (or a directory for `prop_<EMOTE>.glb`) inside the allow dir.
    pub fn forge_prop(&mut self, emote: CharacterEmote, angle_deg: f32, out: &Path) -> Result<PathBuf> {
        let a = angle_deg as f64;
        let vars = [("angle_deg", a), ("neg_angle_deg", -a), ("angle_rad", a.to_radians())];
        let name = format!("prop_{}", emote.name());
        let s = self.script(&name, &vars, || prop_script(emote, angle_deg))?;
        self.run(&name, s, out)
    }

    pub fn forge_part(&mut self, part: AvatarPart, out: &Path) -> Result<PathBuf> {
        let name = format!("part_{}", part.name());
        let s = self.script(&name, &[], || Some(part_script(part)))?;
        self.run(&name, s, out)
    }

    /// The Track A robot body, with the forge face (and its VRM-named morph targets) grafted on
    /// node-locally (`head`) and grounded at `Y = 0.0`.
    pub fn forge_robot(&mut self, out: &Path) -> Result<PathBuf> {
        let s = self.script("robot", &[], || Some(robot_script()))?;
        let path = self.run("robot", s, out)?;
        let mut body = crate::mesh::load_glb(&std::fs::read(&path)?)?;
        let face = crate::forge::robot_face();
        if crate::mesh::graft_to_node(&mut body, &face, "head").is_err() {
            body.append(&face, crate::mesh::IDENTITY);
        }
        crate::mesh::ground_to_y_zero(&mut body);
        std::fs::write(&path, crate::mesh::write_glb(&body))?;
        Ok(path)
    }
}

/// Loads `<dir>/<name>.json` (a command array or `{"commands": [...]}`), substituting `{{var}}` placeholders —
/// a quoted `"{{var}}"` becomes a JSON number, an embedded one is replaced in place. `None` when the file is
/// absent or malformed (malformed files are logged).
pub fn load_template(dir: &Path, name: &str, vars: &[(&str, f64)]) -> Option<Vec<Value>> {
    let path = dir.join(format!("{name}.json"));
    let mut text = std::fs::read_to_string(&path).ok()?;
    for (k, v) in vars {
        let num = if v.is_finite() { format!("{v}") } else { "0".into() };
        text = text
            .replace(&format!("\"{{{{{k}}}}}\""), &num)
            .replace(&format!("{{{{{k}}}}}"), &num);
    }
    let parsed: Value = match serde_json::from_str(&text) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("[solidcraft] template {} is not valid JSON: {e}", path.display());
            return None;
        }
    };
    let cmds = match parsed {
        Value::Array(a) => a,
        Value::Object(mut o) => match o.remove("commands") {
            Some(Value::Array(a)) => a,
            _ => return None,
        },
        _ => return None,
    };
    let mut out = Vec::with_capacity(cmds.len());
    for c in cmds {
        let Some(command) = c.get("command").and_then(Value::as_str) else {
            eprintln!("[solidcraft] template {} has an element without `command`", path.display());
            return None;
        };
        let params = c.get("params").cloned().unwrap_or_else(|| json!({}));
        out.push(json!({"command": command, "params": params}));
    }
    Some(out)
}

/// `SOLIDCRAFT_CLI`, then candidates on `PATH`, then official Windows MSI install paths.
pub fn find_solidcraft() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("SOLIDCRAFT_CLI").map(PathBuf::from).filter(|p| p.is_file()) {
        return Some(p);
    }
    let candidates = candidate_binary_paths();
    if let Some(path) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path) {
            for c in &candidates {
                let p_cand = Path::new(c);
                if p_cand.is_absolute() {
                    continue;
                }
                let p = dir.join(p_cand);
                if p.is_file() {
                    return Some(p);
                }
            }
        }
    }
    for c in candidates {
        let p = Path::new(c);
        if p.is_absolute() && p.is_file() {
            return Some(p.to_path_buf());
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("zena-mcp-test-{}-{}", std::process::id(), name));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn assert_well_formed(cmds: &[Value], what: &str) {
        assert!(!cmds.is_empty(), "{what}");
        for c in cmds {
            let name = c["command"].as_str().unwrap_or_else(|| panic!("{what}: {c}"));
            assert!(NEEDED_COMMANDS.contains(&name), "{what}: undocumented command {name}");
            assert!(c["params"].is_object(), "{what}: {c}");
            assert_eq!(c.as_object().unwrap().len(), 2, "{what}: only command + params");
        }
        // Every body gets a colour.
        let bodies = cmds
            .iter()
            .filter(|c| c["command"] == "solid.box" || c["command"] == "solid.extrude")
            .count();
        let colours = cmds.iter().filter(|c| c["command"] == "appearance.assign").count();
        assert_eq!(bodies, colours, "{what}");
    }

    #[test]
    fn scripts_are_well_formed() {
        let mut props = 0;
        for e in CharacterEmote::ALL {
            let s = prop_script(e, 30.0);
            assert_eq!(s.is_some(), crate::forge::emote_prop(e, 30.0).is_some(), "{}", e.name());
            if let Some(s) = s {
                assert_well_formed(&s, e.name());
                props += 1;
            }
        }
        assert_eq!(props, 10);
        for p in AvatarPart::ALL {
            assert_well_formed(&part_script(p), p.name());
        }
        assert_well_formed(&robot_script(), "robot");
        let arrow = prop_script(CharacterEmote::ThreatArrow3d, 30.0).unwrap();
        let spin = arrow.iter().find(|c| c["command"] == "solid.move").unwrap();
        assert_eq!(spin["params"]["angle"], json!(-30.0));
        assert_eq!(spin["params"]["bodies"].as_array().unwrap().len(), 10);
        let first_box = robot_script()[0].clone();
        assert_eq!(
            first_box["params"]["corner"],
            json!([-500.0, -430.0, -410.0]),
            "mm, Z up, centred head"
        );
    }

    #[test]
    fn templates_substitute_placeholders() {
        let dir = temp("templates");
        std::fs::write(
            dir.join("prop_THREAT_ARROW_3D.json"),
            r#"{"commands": [
                {"command": "solid.box", "params": {"corner": [0, 0, 0], "length": 10, "width": 10, "height": 10}},
                {"command": "solid.move", "params": {"bodies": ["Body1"], "axis": "Y", "angle": "{{neg_angle_deg}}", "note": "a={{angle_deg}}"}},
                {"command": "sketch.finish"}
            ]}"#,
        )
        .unwrap();
        std::fs::write(dir.join("broken.json"), "[{\"params\": {}}]").unwrap();
        let s = load_template(&dir, "prop_THREAT_ARROW_3D", &[("angle_deg", 45.0), ("neg_angle_deg", -45.0)]).unwrap();
        assert_eq!(s.len(), 3);
        assert_eq!(
            s[1]["params"]["angle"].as_f64(),
            Some(-45.0),
            "a quoted placeholder becomes a number"
        );
        assert_eq!(s[1]["params"]["note"], "a=45");
        assert_eq!(s[2]["params"], json!({}));
        assert!(load_template(&dir, "missing", &[]).is_none());
        assert!(load_template(&dir, "broken", &[]).is_none());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn command_ids_are_found_in_any_shape() {
        let mut ids = HashSet::new();
        command_ids(
            &json!({"commands": [{"id": "solid.box", "description": "a box"}, "sketch.finish"], "groups": {"solid.fillet": {}}}),
            &mut ids,
        );
        assert!(ids.contains("solid.box") && ids.contains("sketch.finish") && ids.contains("solid.fillet"));
    }

    #[test]
    fn missing_solidcraft_is_an_error() {
        let dir = temp("nosc");
        assert!(SolidCraftBridge::connect(&dir.join("solidcraft-cli-missing.exe"), &dir, None).is_err());
        let _ = std::fs::remove_dir_all(dir);
    }
}
