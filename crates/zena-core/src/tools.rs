//! Tool-call schema shared by Raon-1-nano, the avatar adapter and the window controller.
//!
//! Three tools: `control_zena_avatar` (gaze, emotion, motion, a character emote and a short line),
//! `manage_zena_system` (window/app state) and `manage_avatar_asset` (which avatar track is shown and which
//! accessory parts it wears — the dual-track SolidCraft / subculture pipeline of `zena-avatar-mcp`).
//!
//! Two wire formats are accepted:
//! * the JSON envelope of PRD §4.1 (`{"tool_calls":[{"name":…,"arguments":{…}}]}`), and
//! * Raon-1-nano's native chat-template format:
//!   `<tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>…</function>\n</tool_call>`.

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

pub use lv_sds::avatar_schema::{
    truncate_speech, AssetAction, AvatarPart, AvatarTrack, BodyMotion, CharacterEmote, EmoteForm,
    EmotionState, GazeTarget, ZenaAssetArgs, ZenaAvatarArgs, MAX_SPEECH_CHARS,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum SystemCommand {
    ExitApp,
    SetTopmostOn,
    SetTopmostOff,
    HideAvatar,
    ShowAvatar,
    #[serde(other)]
    KeepActive,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum WindowLayerMode {
    GhostClickThrough,
    InteractivePet,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ZenaSystemArgs {
    pub command: SystemCommand,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window_layer_mode: Option<WindowLayerMode>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "name", content = "arguments", rename_all = "snake_case")]
pub enum ToolCall {
    ControlZenaAvatar(ZenaAvatarArgs),
    ManageZenaSystem(ZenaSystemArgs),
    ManageAvatarAsset(ZenaAssetArgs),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct ToolCallEnvelope {
    pub tool_calls: Vec<ToolCall>,
}

impl ToolCall {
    /// Clamp/normalise model output into the ranges the renderer expects.
    pub fn sanitized(self) -> Self {
        match self {
            ToolCall::ControlZenaAvatar(a) => ToolCall::ControlZenaAvatar(a.sanitized()),
            other => other,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ParsedOutput {
    /// Text the model wrote before its first tool call (optional reasoning/plain answer).
    pub preamble: String,
    pub calls: Vec<ToolCall>,
    /// Calls that were syntactically present but failed validation (name, message).
    pub rejected: Vec<(String, String)>,
}

/// Parse a model completion in either supported format.
pub fn parse_model_output(text: &str) -> ParsedOutput {
    let text = strip_think(text);
    if let Some(start) = text.find("<tool_call>") {
        let preamble = text[..start].trim().to_string();
        let mut calls = Vec::new();
        let mut rejected = Vec::new();
        let mut rest = &text[start..];
        while let Some(s) = rest.find("<tool_call>") {
            let body_start = s + "<tool_call>".len();
            let end = rest[body_start..].find("</tool_call>").map(|e| body_start + e);
            let body = &rest[body_start..end.unwrap_or(rest.len())];
            match parse_xml_call(body) {
                Ok((name, args)) => push_call(&name, args, &mut calls, &mut rejected),
                Err(e) => rejected.push(("<malformed>".into(), e)),
            }
            rest = match end {
                Some(e) => &rest[e + "</tool_call>".len()..],
                None => "",
            };
        }
        return ParsedOutput { preamble, calls, rejected };
    }
    // JSON envelope (possibly wrapped in prose or a code fence).
    if let Some(v) = first_json_object(text) {
        let mut calls = Vec::new();
        let mut rejected = Vec::new();
        let items: Vec<Value> = match v.get("tool_calls") {
            Some(Value::Array(a)) => a.clone(),
            _ if v.get("name").is_some() => vec![v.clone()],
            _ => vec![],
        };
        for it in items {
            let it = it.get("function").cloned().unwrap_or(it);
            let name = it.get("name").and_then(Value::as_str).unwrap_or("").to_string();
            let mut args = it.get("arguments").cloned().unwrap_or(Value::Object(Map::new()));
            if let Value::String(s) = &args {
                args = serde_json::from_str(s).unwrap_or(Value::Object(Map::new()));
            }
            push_call(&name, args, &mut calls, &mut rejected);
        }
        if !calls.is_empty() || !rejected.is_empty() {
            return ParsedOutput {
                preamble: String::new(),
                calls,
                rejected,
            };
        }
    }
    ParsedOutput {
        preamble: text.trim().to_string(),
        calls: vec![],
        rejected: vec![],
    }
}

pub(crate) fn strip_think(text: &str) -> &str {
    match text.find("</think>") {
        Some(i) => &text[i + "</think>".len()..],
        None => text,
    }
}

/// Validate a named call against the schema.
pub fn to_call(name: &str, args: Value) -> Result<ToolCall, String> {
    let v = json!({ "name": name, "arguments": args });
    serde_json::from_value::<ToolCall>(v)
        .map(ToolCall::sanitized)
        .map_err(|e| e.to_string())
}

fn push_call(name: &str, args: Value, calls: &mut Vec<ToolCall>, rejected: &mut Vec<(String, String)>) {
    match to_call(name, args) {
        Ok(c) => calls.push(c),
        Err(e) => rejected.push((name.to_string(), e)),
    }
}

/// One `<parameter=…>` value as the native format writes it: JSON objects/arrays/numbers/booleans, else a string.
pub(crate) fn param_value(raw: &str) -> Value {
    let raw = raw.trim_matches(|c| c == '\n' || c == '\r');
    serde_json::from_str::<Value>(raw.trim())
        .ok()
        .filter(|x| x.is_object() || x.is_array() || x.is_number() || x.is_boolean())
        .unwrap_or_else(|| Value::String(raw.trim().to_string()))
}

fn parse_xml_call(body: &str) -> Result<(String, Value), String> {
    let f = body.find("<function=").ok_or("missing <function=")?;
    let after = &body[f + "<function=".len()..];
    let gt = after.find('>').ok_or("unterminated <function=")?;
    let name = after[..gt].trim().to_string();
    let mut args = Map::new();
    let mut rest = &after[gt + 1..];
    while let Some(p) = rest.find("<parameter=") {
        let a = &rest[p + "<parameter=".len()..];
        let gt = a.find('>').ok_or("unterminated <parameter=")?;
        let key = a[..gt].trim().to_string();
        let v = &a[gt + 1..];
        let end = v.find("</parameter>").unwrap_or(v.len());
        args.insert(key, param_value(&v[..end]));
        rest = if end < v.len() { &v[end + "</parameter>".len()..] } else { "" };
    }
    Ok((name, Value::Object(args)))
}

/// Extract the first balanced top-level `{…}` JSON object from free text.
pub fn first_json_object(text: &str) -> Option<Value> {
    let bytes = text.as_bytes();
    let mut i = 0;
    while let Some(off) = text[i..].find('{') {
        let start = i + off;
        let (mut depth, mut in_str, mut esc) = (0i32, false, false);
        for (j, &b) in bytes.iter().enumerate().skip(start) {
            if in_str {
                match (esc, b) {
                    (true, _) => esc = false,
                    (false, b'\\') => esc = true,
                    (false, b'"') => in_str = false,
                    _ => {}
                }
                continue;
            }
            match b {
                b'"' => in_str = true,
                b'{' => depth += 1,
                b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        if let Ok(v) = serde_json::from_str(&text[start..=j]) {
                            return Some(v);
                        }
                        break;
                    }
                }
                _ => {}
            }
        }
        i = start + 1;
    }
    None
}

/// Tool definitions injected into the system prompt (`tools` of the chat template).
pub fn tool_definitions() -> Value {
    let emotes: Vec<&str> = CharacterEmote::ALL.iter().map(|e| e.name()).collect();
    json!([
      {
        "type": "function",
        "function": {
          "name": "control_zena_avatar",
          "description": "Drive Zena's gaze, facial emotion, body motion and an optional short spoken line.",
          "parameters": {
            "type": "object",
            "properties": {
              "gaze_target": {
                "type": "object",
                "description": "Where to look, around the player at screen centre.",
                "properties": {
                  "angle_deg": {"type": "number", "description": "0=right, 90=up, 180=left, 270=down"},
                  "distance_norm": {"type": "number", "description": "0=player, 1=screen corner"}
                },
                "required": ["angle_deg", "distance_norm"]
              },
              "emotion_state": {"type": "string", "enum": ["NEUTRAL","JOY","EXCITED","SURPRISED","SURPRISED_URGENT","ANGRY","SORROW","WORRIED","FOCUSED","RELIEVED"]},
              "body_motion": {"type": "string", "enum": ["IDLE","NOD","LEAN_FORWARD_POINT","CHEER","CLAP","FLINCH","THINK","HIDE_CROUCH","WAVE_GOODBYE"]},
              "character_emote": {"type": "string", "description": "Optional emote of Zena above her head (default: one matching the emotion).", "enum": emotes},
              "speech_text": {"type": "string", "description": "One short coaching sentence (<= 90 chars)."}
            },
            "required": ["emotion_state", "body_motion"]
          }
        }
      },
      {
        "type": "function",
        "function": {
          "name": "manage_zena_system",
          "description": "Change Zena's window/app state.",
          "parameters": {
            "type": "object",
            "properties": {
              "command": {"type": "string", "enum": ["KEEP_ACTIVE","EXIT_APP","SET_TOPMOST_ON","SET_TOPMOST_OFF","HIDE_AVATAR","SHOW_AVATAR"]},
              "window_layer_mode": {"type": "string", "enum": ["GHOST_CLICK_THROUGH","INTERACTIVE_PET"]}
            },
            "required": ["command"]
          }
        }
      },
      {
        "type": "function",
        "function": {
          "name": "manage_avatar_asset",
          "description": "Change Zena's look, only when the player asks: switch the body track or put on / take off an accessory.",
          "parameters": {
            "type": "object",
            "properties": {
              "action": {"type": "string", "enum": ["SWITCH_TRACK","EQUIP_PART","REMOVE_PART","RESET_PARTS"]},
              "track": {"type": "string", "description": "PROCEDURAL=default face, SOLIDCRAFT=robot/toy Zena, SUBCULTURE_2D, SUBCULTURE_3D", "enum": ["PROCEDURAL","SOLIDCRAFT","SUBCULTURE_2D","SUBCULTURE_3D"]},
              "part": {"type": "string", "enum": ["HEADSET","GLASSES","CAT_EARS","RIBBON"]}
            },
            "required": ["action"]
          }
        }
      }
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    const PRD_JSON: &str = r#"{
      "tool_calls": [
        {"name": "control_zena_avatar", "arguments": {
            "gaze_target": { "angle_deg": 45, "distance_norm": 0.35 },
            "emotion_state": "SURPRISED_URGENT",
            "body_motion": "LEAN_FORWARD_POINT",
            "speech_text": "오른쪽 바로 코앞에 보스가 나타났어! 체력이 바닥이니까 당장 회피기 써!"}},
        {"name": "manage_zena_system", "arguments": {"command": "KEEP_ACTIVE", "window_layer_mode": "GHOST_CLICK_THROUGH"}}
      ]}"#;

    #[test]
    fn parses_prd_json_envelope() {
        let p = parse_model_output(PRD_JSON);
        assert_eq!(p.calls.len(), 2, "{:?}", p.rejected);
        match &p.calls[0] {
            ToolCall::ControlZenaAvatar(a) => {
                assert_eq!(a.emotion_state, EmotionState::SurprisedUrgent);
                assert_eq!(a.body_motion, BodyMotion::LeanForwardPoint);
                assert_eq!(a.gaze_target.unwrap().angle_deg, 45.0);
            }
            c => panic!("{c:?}"),
        }
        assert_eq!(
            p.calls[1],
            ToolCall::ManageZenaSystem(ZenaSystemArgs {
                command: SystemCommand::KeepActive,
                window_layer_mode: Some(WindowLayerMode::GhostClickThrough)
            })
        );
    }

    #[test]
    fn parses_raon_native_format() {
        let out = "<think></think>\n\n<tool_call>\n<function=control_zena_avatar>\n<parameter=gaze_target>\n{\"angle_deg\": -90, \"distance_norm\": 1.7}\n</parameter>\n<parameter=emotion_state>\nWORRIED\n</parameter>\n<parameter=body_motion>\nDANCE\n</parameter>\n<parameter=speech_text>\n아래쪽 조심해!\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=manage_zena_system>\n<parameter=command>\nEXIT_APP\n</parameter>\n</function>\n</tool_call>";
        let p = parse_model_output(out);
        assert_eq!(p.calls.len(), 2, "{:?}", p.rejected);
        let ToolCall::ControlZenaAvatar(a) = &p.calls[0] else { panic!() };
        let g = a.gaze_target.unwrap();
        assert_eq!(g.angle_deg, 270.0);
        assert_eq!(g.distance_norm, 1.0);
        assert_eq!(a.emotion_state, EmotionState::Worried);
        assert_eq!(a.body_motion, BodyMotion::Idle, "unknown motion falls back to IDLE");
        assert_eq!(a.speech_text.as_deref(), Some("아래쪽 조심해!"));
        assert!(matches!(
            p.calls[1],
            ToolCall::ManageZenaSystem(ZenaSystemArgs {
                command: SystemCommand::ExitApp,
                ..
            })
        ));
    }

    #[test]
    fn unknown_tool_is_rejected_and_plain_text_passes_through() {
        let p = parse_model_output("<tool_call>\n<function=format_disk>\n</function>\n</tool_call>");
        assert!(p.calls.is_empty());
        assert_eq!(p.rejected.len(), 1);
        let p = parse_model_output("그냥 대답이야.");
        assert_eq!(p.preamble, "그냥 대답이야.");
    }

    #[test]
    fn speech_is_truncated_at_sentence_boundary() {
        let long = "가".repeat(80) + "! " + &"나".repeat(40);
        let t = truncate_speech(&long, MAX_SPEECH_CHARS);
        assert!(t.ends_with('!'));
        assert!(t.chars().count() <= MAX_SPEECH_CHARS);
    }

    #[test]
    fn roundtrip_serialization_matches_prd_shape() {
        let p = parse_model_output(PRD_JSON);
        let env = ToolCallEnvelope { tool_calls: p.calls };
        let v = serde_json::to_value(&env).unwrap();
        assert_eq!(v["tool_calls"][0]["name"], "control_zena_avatar");
        assert_eq!(v["tool_calls"][1]["arguments"]["window_layer_mode"], "GHOST_CLICK_THROUGH");
        assert!(tool_definitions().as_array().unwrap().len() == 3);
    }

    #[test]
    fn emotes_parse_leniently_and_default_from_the_expression() {
        let out = "<tool_call>\n<function=control_zena_avatar>\n<parameter=emotion_state>\nANGRY\n</parameter>\n<parameter=body_motion>\nNOD\n</parameter>\n<parameter=character_emote>\nCOMIC_ANGER_3D\n</parameter>\n</function>\n</tool_call>";
        let p = parse_model_output(out);
        let ToolCall::ControlZenaAvatar(a) = &p.calls[0] else {
            panic!("{p:?}")
        };
        assert_eq!(a.character_emote, Some(CharacterEmote::ComicAnger3d));
        let p = parse_model_output(&out.replace("COMIC_ANGER_3D", "PARTY_PARROT"));
        let ToolCall::ControlZenaAvatar(a) = &p.calls[0] else {
            panic!("{p:?}")
        };
        assert_eq!(a.character_emote, None, "an unknown emote is dropped, not the whole call");
        assert_eq!(
            a.emote(),
            Some(CharacterEmote::ComicAnger3d),
            "ANGRY shows the anger mark by default"
        );
        for e in CharacterEmote::ALL {
            assert_eq!(CharacterEmote::parse(e.name()), Some(e));
            assert_eq!(serde_json::to_value(e).unwrap(), json!(e.name()));
            assert_eq!(CharacterEmote::ALL[e.index()], e);
        }
        let point = ZenaAvatarArgs {
            emotion_state: EmotionState::SurprisedUrgent,
            body_motion: BodyMotion::LeanForwardPoint,
            ..Default::default()
        };
        assert_eq!(point.emote(), Some(CharacterEmote::ThreatArrow3d));
        assert_eq!(ZenaAvatarArgs::default().emote(), None);
    }

    #[test]
    fn asset_calls_parse() {
        let out = "<tool_call>\n<function=manage_avatar_asset>\n<parameter=action>\nEQUIP_PART\n</parameter>\n<parameter=part>\nGLASSES\n</parameter>\n</function>\n</tool_call>";
        assert_eq!(
            parse_model_output(out).calls,
            vec![ToolCall::ManageAvatarAsset(ZenaAssetArgs {
                action: AssetAction::EquipPart,
                track: None,
                part: Some(AvatarPart::Glasses)
            })]
        );
        let v = serde_json::to_value(AvatarTrack::Subculture3d).unwrap();
        assert_eq!(v, json!("SUBCULTURE_3D"));
        for p in AvatarPart::ALL {
            assert_eq!(serde_json::to_value(p).unwrap(), json!(p.name()));
        }
        let names: Vec<String> = tool_definitions()
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["function"]["name"].as_str().unwrap().to_string())
            .collect();
        assert_eq!(names, ["control_zena_avatar", "manage_zena_system", "manage_avatar_asset"]);
    }
}
