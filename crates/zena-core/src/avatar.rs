//! Avatar abstraction adapter re-exported from `louis-vision`'s unified `lv_avatar::puppet`
//! (Live2D `.model3.json` + VRM 0.x/1.0 + Korean Hangul & English viseme timeline).

pub use lv_avatar::puppet::{
    live2d_expression, live2d_gaze_params, live2d_motion, live2d_mouth, look_at_event,
    look_at_point, to_live2d, to_vrm, viseme_of, viseme_timeline, AvatarPlacement, Live2DFrame,
    LookAt, Viseme, VrmFrame, VrmVersion, MAX_PITCH, MAX_YAW,
};
