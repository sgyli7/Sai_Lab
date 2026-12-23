//! Unified sandbox HUD for the Bevy 0.20.1 + Multi-Rate Jolt 5.6.0 playground.
//!
//! Displays runtime telemetry written by the application into [`UnifiedHudState`]
//! without owning physics, policy execution, or the `Space` key.

use bevy::{
    camera::RenderTarget,
    prelude::*,
    ui::Pressed,
    ui_widgets::{Button as UiButton, ButtonPlugin},
};

/// Exact centered banner text displayed while simulation is paused (`P` only).
pub const PAUSED_BANNER_TEXT: &str = "PAUSED — Press P to Resume";

/// Compact bottom keybind hint strip matching the unified playground bindings.
pub const KEYBIND_STRIP_TEXT: &str =
    "F1 HUD | F2 Scan | Tab Goose/Dozer | F3 Edit | W/S/A/D/Q/E Move | Shift+W Run | Arrows Blade | C Crouch | F StandUp/Float | X Stumble | Shift+X Knockdown | G Grab | 7 Hold | P Pause | R Reset | V Cam";

/// Active interactive control mode shown in the top-left HUD.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ControlMode {
    #[default]
    Goose3C,
    Bulldozer,
    FreeEdit,
}

impl ControlMode {
    pub const fn label(self) -> &'static str {
        match self {
            ControlMode::Goose3C => "GOOSE 3C",
            ControlMode::Bulldozer => "BULLDOZER",
            ControlMode::FreeEdit => "FREE EDIT",
        }
    }
}

/// 4-D terrain summary emitted by the `System 1.5 / RUA` exteroception bridge.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct UnifiedHudTerrainSummary {
    pub ahead_max_step_m: f32,
    pub ahead_min_drop_m: f32,
    pub slope_deg: f32,
    pub extero_valid: bool,
}

/// Live display state pushed into the unified HUD by the host application.
#[derive(Resource, Debug, Clone, PartialEq)]
pub struct UnifiedHudState {
    pub visible: bool,
    pub show_telemetry_card: bool,
    pub height_scan_gizmos: bool,
    pub paused: bool,
    pub control_mode: ControlMode,
    pub active_skill: String,
    pub gait_state: String,
    pub speed_mps: f32,
    pub up_z: f32,
    pub com_height_m: f32,
    pub variant_label: String,
    pub perception_label: String,
    pub palette_label: String,
    pub macro_step_ms: f32,
    pub micro_step_ms: f32,
    pub fps: f32,
    pub terrain: UnifiedHudTerrainSummary,
    pub action_goal_status: String,
    pub derate_level: String,
    pub all_safe: bool,
    pub standup_retry_count: u32,
    pub unstick_reflex_active: bool,
}

impl Default for UnifiedHudState {
    fn default() -> Self {
        Self {
            visible: true,
            show_telemetry_card: true,
            height_scan_gizmos: false,
            paused: false,
            control_mode: ControlMode::Goose3C,
            active_skill: "locomotion".into(),
            gait_state: "STAND_HOLD".into(),
            speed_mps: 0.0,
            up_z: 1.0,
            com_height_m: 0.32,
            variant_label: "light".into(),
            perception_label: "PERCEPTIVE".into(),
            palette_label: "cream".into(),
            macro_step_ms: 0.0,
            micro_step_ms: 0.0,
            fps: 0.0,
            terrain: UnifiedHudTerrainSummary::default(),
            action_goal_status: "idle".into(),
            derate_level: "nominal".into(),
            all_safe: true,
            standup_retry_count: 0,
            unstick_reflex_active: false,
        }
    }
}

/// Configuration for HUD hotkey handling. Note: `Space` is intentionally never bound.
#[derive(Resource, Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnifiedHudConfig {
    pub handle_f1_f2: bool,
}

impl Default for UnifiedHudConfig {
    fn default() -> Self {
        Self { handle_f1_f2: true }
    }
}

#[derive(Component)]
struct UnifiedHudRoot;
#[derive(Component)]
struct PrimaryHudPanel;
#[derive(Component)]
struct PrimaryHudText;
#[derive(Component)]
struct TelemetryCardPanel;
#[derive(Component)]
struct TelemetryBodyText;
#[derive(Component)]
struct TelemetryToggleButton;
#[derive(Component)]
struct TelemetryToggleLabel;
#[derive(Component)]
struct PauseBannerPanel;
#[derive(Component)]
struct StuckRetryBadgePanel;
#[derive(Component)]
struct StuckRetryBadgeText;
#[derive(Component)]
struct KeybindStripPanel;

/// Bevy `0.20.1` plugin rendering the unified sandbox HUD overlay.
pub struct UnifiedHudPlugin;

impl Plugin for UnifiedHudPlugin {
    fn build(&self, app: &mut App) {
        if !app.is_plugin_added::<ButtonPlugin>() {
            app.add_plugins(ButtonPlugin);
        }
        app.init_resource::<UnifiedHudState>()
            .init_resource::<UnifiedHudConfig>()
            .add_systems(Startup, setup_unified_hud)
            .add_systems(
                Update,
                (
                    handle_hud_inputs,
                    refresh_unified_hud.after(handle_hud_inputs),
                ),
            )
            .add_systems(PostUpdate, attach_to_window_camera);
    }
}

/// Format the `STUCK_RETRY #N` badge text when the stuck-recovery reflex is active or retried.
pub fn format_stuck_retry_badge(state: &UnifiedHudState) -> Option<String> {
    if state.unstick_reflex_active || state.standup_retry_count > 0 {
        let display_n = if state.unstick_reflex_active {
            state.standup_retry_count.saturating_add(1)
        } else {
            state.standup_retry_count
        };
        Some(format!("STUCK_RETRY #{display_n}"))
    } else {
        None
    }
}

/// Format the top-left compact telemetry readout string.
pub fn format_primary_hud(state: &UnifiedHudState) -> String {
    let scan_tag = if state.height_scan_gizmos { "ON" } else { "OFF" };
    let retry_suffix = format_stuck_retry_badge(state)
        .map(|b| format!(" | {b}"))
        .unwrap_or_default();
    format!(
        "[Tab] {}\nSkill: {} | Gait: {}{}\nSpeed: {:.2} m/s | up_z: {:.3} | CoM: {:.3} m\nModel: {} | {} | Palette: {} | Scan: {}\nMacro 50Hz {:.2} ms | Micro 200Hz {:.2} ms | FPS {:.0}",
        state.control_mode.label(),
        shortened(&state.active_skill, 40),
        shortened(&state.gait_state, 40),
        retry_suffix,
        state.speed_mps,
        state.up_z,
        state.com_height_m,
        shortened(&state.variant_label, 24),
        shortened(&state.perception_label, 24),
        shortened(&state.palette_label, 24),
        scan_tag,
        state.macro_step_ms,
        state.micro_step_ms,
        state.fps,
    )
}

/// Format the collapsible top-right `System 1.5 / RUA` telemetry card body.
pub fn format_telemetry_card(state: &UnifiedHudState) -> String {
    format!(
        "ahead_max_step_m: {:+.3} m\nahead_min_drop_m: {:+.3} m\nslope_deg: {:+.1} deg\nextero_valid: {}\nActionGoalStatus: {}\nDerateLevel: {}\nall_safe: {}",
        state.terrain.ahead_max_step_m,
        state.terrain.ahead_min_drop_m,
        state.terrain.slope_deg,
        state.terrain.extero_valid,
        shortened(&state.action_goal_status, 48),
        shortened(&state.derate_level, 32),
        state.all_safe,
    )
}

fn setup_unified_hud(
    mut commands: Commands,
    assets: Res<AssetServer>,
    state: Res<UnifiedHudState>,
) {
    let font: Handle<Font> = assets.load("third_party/fonts/noto_sans_cjk_regular.otf");
    let mono_small = TextFont {
        font: font.clone().into(),
        font_size: FontSize::Px(13.5),
        ..default()
    };
    let header_font = TextFont {
        font: font.clone().into(),
        font_size: FontSize::Px(14.5),
        ..default()
    };
    let banner_font = TextFont {
        font: font.clone().into(),
        font_size: FontSize::Px(26.0),
        ..default()
    };
    let strip_font = TextFont {
        font: font.into(),
        font_size: FontSize::Px(12.5),
        ..default()
    };

    let root = commands
        .spawn((
            UnifiedHudRoot,
            Node {
                position_type: PositionType::Absolute,
                top: px(0),
                bottom: px(0),
                left: px(0),
                right: px(0),
                ..default()
            },
            Visibility::Visible,
        ))
        .id();

    // Top-left compact HUD card.
    let primary_panel = commands
        .spawn((
            PrimaryHudPanel,
            Node {
                position_type: PositionType::Absolute,
                top: px(14),
                left: px(14),
                padding: UiRect::axes(px(12), px(9)),
                border: px(1).all(),
                ..default()
            },
            BackgroundColor(Color::srgba(0.04, 0.06, 0.08, 0.84)),
            BorderColor::from(Color::srgba(0.35, 0.52, 0.62, 0.65)),
            if state.visible {
                Visibility::Inherited
            } else {
                Visibility::Hidden
            },
        ))
        .id();
    let primary_text = commands
        .spawn((
            PrimaryHudText,
            Text::new(format_primary_hud(&state)),
            TextLayout {
                linebreak: LineBreak::NoWrap,
                ..default()
            },
            mono_small.clone(),
            TextColor(Color::srgb(0.92, 0.96, 0.98)),
        ))
        .id();
    commands.entity(primary_panel).add_child(primary_text);

    // Top-right collapsible System 1.5 / RUA telemetry card.
    let telemetry_panel = commands
        .spawn((
            TelemetryCardPanel,
            Node {
                position_type: PositionType::Absolute,
                top: px(14),
                right: px(14),
                min_width: px(250),
                padding: UiRect::axes(px(12), px(9)),
                row_gap: px(6),
                flex_direction: FlexDirection::Column,
                border: px(1).all(),
                ..default()
            },
            BackgroundColor(Color::srgba(0.04, 0.06, 0.08, 0.84)),
            BorderColor::from(Color::srgba(0.45, 0.60, 0.48, 0.65)),
            if state.visible {
                Visibility::Inherited
            } else {
                Visibility::Hidden
            },
        ))
        .id();
    let header_row = commands
        .spawn(Node {
            justify_content: JustifyContent::SpaceBetween,
            align_items: AlignItems::Center,
            column_gap: px(12),
            ..default()
        })
        .id();
    let header_title = commands
        .spawn((
            Text::new("System 1.5 / RUA"),
            header_font.clone(),
            TextColor(Color::srgb(0.84, 0.95, 0.86)),
        ))
        .id();
    let toggle_btn = commands
        .spawn((
            UiButton,
            TelemetryToggleButton,
            Node {
                padding: UiRect::axes(px(8), px(2)),
                ..default()
            },
            BackgroundColor(Color::srgb(0.14, 0.22, 0.26)),
        ))
        .id();
    let toggle_label = commands
        .spawn((
            TelemetryToggleLabel,
            Text::new(if state.show_telemetry_card { "−" } else { "+" }),
            mono_small.clone(),
            TextColor(Color::WHITE),
        ))
        .id();
    commands.entity(toggle_btn).add_child(toggle_label);
    commands
        .entity(header_row)
        .add_children(&[header_title, toggle_btn]);

    let telemetry_body = commands
        .spawn((
            TelemetryBodyText,
            Text::new(format_telemetry_card(&state)),
            TextLayout {
                linebreak: LineBreak::NoWrap,
                ..default()
            },
            mono_small,
            TextColor(Color::srgb(0.86, 0.92, 0.88)),
            if state.show_telemetry_card {
                Visibility::Inherited
            } else {
                Visibility::Hidden
            },
        ))
        .id();
    commands
        .entity(telemetry_panel)
        .add_children(&[header_row, telemetry_body]);

    // Centered pause banner (strictly P, never Space).
    let pause_banner = commands
        .spawn((
            PauseBannerPanel,
            Node {
                position_type: PositionType::Absolute,
                top: percent(42),
                left: percent(28),
                right: percent(28),
                padding: UiRect::axes(px(22), px(14)),
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                border: px(2).all(),
                ..default()
            },
            BackgroundColor(Color::srgba(0.14, 0.08, 0.02, 0.92)),
            BorderColor::from(Color::srgb(0.96, 0.72, 0.22)),
            if state.paused {
                Visibility::Visible
            } else {
                Visibility::Hidden
            },
        ))
        .id();
    let pause_text = commands
        .spawn((
            Text::new(PAUSED_BANNER_TEXT),
            banner_font,
            TextColor(Color::srgb(1.0, 0.92, 0.70)),
        ))
        .id();
    commands.entity(pause_banner).add_child(pause_text);

    // Top-center stuck-recovery retry badge.
    let retry_badge_str = format_stuck_retry_badge(&state);
    let retry_badge_panel = commands
        .spawn((
            StuckRetryBadgePanel,
            Node {
                position_type: PositionType::Absolute,
                top: px(14),
                left: percent(42),
                right: percent(42),
                padding: UiRect::axes(px(14), px(7)),
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                border: px(2).all(),
                ..default()
            },
            BackgroundColor(Color::srgba(0.32, 0.08, 0.04, 0.92)),
            BorderColor::from(Color::srgb(1.0, 0.45, 0.14)),
            if state.visible && retry_badge_str.is_some() {
                Visibility::Visible
            } else {
                Visibility::Hidden
            },
        ))
        .id();
    let retry_badge_text = commands
        .spawn((
            StuckRetryBadgeText,
            Text::new(retry_badge_str.unwrap_or_default()),
            header_font,
            TextColor(Color::srgb(1.0, 0.88, 0.72)),
        ))
        .id();
    commands.entity(retry_badge_panel).add_child(retry_badge_text);

    // Bottom compact keybind strip.
    let strip = commands
        .spawn((
            KeybindStripPanel,
            Node {
                position_type: PositionType::Absolute,
                bottom: px(10),
                left: px(14),
                right: px(14),
                padding: UiRect::axes(px(12), px(6)),
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                border: px(1).all(),
                ..default()
            },
            BackgroundColor(Color::srgba(0.03, 0.05, 0.07, 0.78)),
            BorderColor::from(Color::srgba(0.32, 0.42, 0.50, 0.50)),
            if state.visible {
                Visibility::Inherited
            } else {
                Visibility::Hidden
            },
        ))
        .id();
    let strip_text = commands
        .spawn((
            Text::new(KEYBIND_STRIP_TEXT),
            strip_font,
            TextColor(Color::srgb(0.84, 0.90, 0.94)),
        ))
        .id();
    commands.entity(strip).add_child(strip_text);

    commands
        .entity(root)
        .add_children(&[
            primary_panel,
            telemetry_panel,
            retry_badge_panel,
            pause_banner,
            strip,
        ]);
}

fn handle_hud_inputs(
    config: Res<UnifiedHudConfig>,
    keyboard: Res<ButtonInput<KeyCode>>,
    toggle_buttons: Query<(), (With<TelemetryToggleButton>, Added<Pressed>)>,
    mut state: ResMut<UnifiedHudState>,
) {
    if config.handle_f1_f2 {
        if keyboard.just_pressed(KeyCode::F1) {
            state.visible = !state.visible;
        }
        if keyboard.just_pressed(KeyCode::F2) {
            state.height_scan_gizmos = !state.height_scan_gizmos;
        }
    }
    if toggle_buttons.iter().next().is_some() {
        state.show_telemetry_card = !state.show_telemetry_card;
    }
}

#[allow(clippy::too_many_arguments)]
fn refresh_unified_hud(
    state: Res<UnifiedHudState>,
    mut chrome_panels: Query<
        &mut Visibility,
        (
            Or<(
                With<PrimaryHudPanel>,
                With<TelemetryCardPanel>,
                With<KeybindStripPanel>,
            )>,
            Without<TelemetryBodyText>,
            Without<PauseBannerPanel>,
            Without<StuckRetryBadgePanel>,
        ),
    >,
    mut primary_texts: Query<
        &mut Text,
        (
            With<PrimaryHudText>,
            Without<TelemetryBodyText>,
            Without<TelemetryToggleLabel>,
            Without<StuckRetryBadgeText>,
        ),
    >,
    mut telemetry_texts: Query<
        &mut Text,
        (
            With<TelemetryBodyText>,
            Without<PrimaryHudText>,
            Without<TelemetryToggleLabel>,
            Without<StuckRetryBadgeText>,
        ),
    >,
    mut telemetry_bodies: Query<
        &mut Visibility,
        (
            With<TelemetryBodyText>,
            Without<PrimaryHudPanel>,
            Without<TelemetryCardPanel>,
            Without<KeybindStripPanel>,
            Without<PauseBannerPanel>,
            Without<StuckRetryBadgePanel>,
        ),
    >,
    mut toggle_labels: Query<
        &mut Text,
        (
            With<TelemetryToggleLabel>,
            Without<PrimaryHudText>,
            Without<TelemetryBodyText>,
            Without<StuckRetryBadgeText>,
        ),
    >,
    mut retry_badge_panels: Query<
        &mut Visibility,
        (
            With<StuckRetryBadgePanel>,
            Without<PrimaryHudPanel>,
            Without<TelemetryCardPanel>,
            Without<KeybindStripPanel>,
            Without<TelemetryBodyText>,
            Without<PauseBannerPanel>,
        ),
    >,
    mut retry_badge_texts: Query<
        &mut Text,
        (
            With<StuckRetryBadgeText>,
            Without<PrimaryHudText>,
            Without<TelemetryBodyText>,
            Without<TelemetryToggleLabel>,
        ),
    >,
    mut pause_banners: Query<
        &mut Visibility,
        (
            With<PauseBannerPanel>,
            Without<PrimaryHudPanel>,
            Without<TelemetryCardPanel>,
            Without<KeybindStripPanel>,
            Without<TelemetryBodyText>,
            Without<StuckRetryBadgePanel>,
        ),
    >,
) {
    if !state.is_changed() {
        return;
    }
    let chrome_vis = if state.visible {
        Visibility::Inherited
    } else {
        Visibility::Hidden
    };
    for mut vis in &mut chrome_panels {
        *vis = chrome_vis;
    }
    let primary_str = format_primary_hud(&state);
    for mut text in &mut primary_texts {
        text.0 = primary_str.clone();
    }
    let telemetry_str = format_telemetry_card(&state);
    for mut text in &mut telemetry_texts {
        text.0 = telemetry_str.clone();
    }
    let body_vis = if state.show_telemetry_card {
        Visibility::Inherited
    } else {
        Visibility::Hidden
    };
    for mut vis in &mut telemetry_bodies {
        *vis = body_vis;
    }
    let toggle_glyph = if state.show_telemetry_card { "−" } else { "+" };
    for mut label in &mut toggle_labels {
        label.0 = toggle_glyph.into();
    }
    let badge_text = format_stuck_retry_badge(&state);
    let badge_vis = if state.visible && badge_text.is_some() {
        Visibility::Visible
    } else {
        Visibility::Hidden
    };
    for mut vis in &mut retry_badge_panels {
        *vis = badge_vis;
    }
    if let Some(txt) = badge_text {
        for mut label in &mut retry_badge_texts {
            label.0 = txt.clone();
        }
    }
    // Pause banner stays visible whenever paused (even if F1 hides compact panels).
    let pause_vis = if state.paused {
        Visibility::Visible
    } else {
        Visibility::Hidden
    };
    for mut vis in &mut pause_banners {
        *vis = pause_vis;
    }
}

fn attach_to_window_camera(
    mut commands: Commands,
    roots: Query<Entity, (With<UnifiedHudRoot>, Without<UiTargetCamera>)>,
    cameras: Query<(Entity, &RenderTarget, &Camera)>,
) {
    let main = cameras
        .iter()
        .filter(|(_, target, camera)| camera.is_active && matches!(target, RenderTarget::Window(_)))
        .max_by_key(|(_, _, camera)| camera.order)
        .map(|(entity, _, _)| entity);
    if let Some(camera) = main {
        for root in &roots {
            commands.entity(root).insert(UiTargetCamera(camera));
        }
    }
}

fn shortened(value: &str, max_characters: usize) -> String {
    value.chars().take(max_characters).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pause_banner_uses_p_and_never_space() {
        assert_eq!(PAUSED_BANNER_TEXT, "PAUSED — Press P to Resume");
        assert!(!PAUSED_BANNER_TEXT.to_ascii_lowercase().contains("space"));
        assert!(!KEYBIND_STRIP_TEXT.to_ascii_lowercase().contains("space"));
        for required in [
            "F1",
            "F2",
            "Tab",
            "W/S/A/D/Q/E",
            "Shift+W",
            "C",
            "F StandUp",
            "X Stumble",
            "Shift+X Knockdown",
            "G",
            "7",
            "P",
            "R",
            "V",
        ] {
            assert!(
                KEYBIND_STRIP_TEXT.contains(required),
                "missing keybind `{required}` in `{KEYBIND_STRIP_TEXT}`"
            );
        }
    }

    #[test]
    fn format_primary_and_telemetry_include_all_required_fields() {
        let mut s = UnifiedHudState::default();
        s.control_mode = ControlMode::Bulldozer;
        s.active_skill = "loco_manip".into();
        s.gait_state = "RUN_DECEL".into();
        s.speed_mps = 0.72;
        s.up_z = 0.994;
        s.com_height_m = 0.318;
        s.variant_label = "heavy".into();
        s.perception_label = "BLIND".into();
        s.palette_label = "graphite".into();
        s.macro_step_ms = 0.42;
        s.micro_step_ms = 0.18;
        s.fps = 60.0;
        s.height_scan_gizmos = true;
        s.terrain = UnifiedHudTerrainSummary {
            ahead_max_step_m: 0.125,
            ahead_min_drop_m: -0.045,
            slope_deg: 7.5,
            extero_valid: true,
        };
        s.action_goal_status = "executing".into();
        s.derate_level = "caution".into();
        s.all_safe = false;

        let p = format_primary_hud(&s);
        for needle in [
            "[Tab] BULLDOZER",
            "loco_manip",
            "RUN_DECEL",
            "0.72 m/s",
            "0.994",
            "0.318 m",
            "heavy",
            "BLIND",
            "graphite",
            "Scan: ON",
            "Macro 50Hz 0.42 ms",
            "Micro 200Hz 0.18 ms",
            "FPS 60",
        ] {
            assert!(p.contains(needle), "missing `{needle}` in:\n{p}");
        }

        let t = format_telemetry_card(&s);
        for needle in [
            "ahead_max_step_m: +0.125 m",
            "ahead_min_drop_m: -0.045 m",
            "slope_deg: +7.5 deg",
            "extero_valid: true",
            "ActionGoalStatus: executing",
            "DerateLevel: caution",
            "all_safe: false",
        ] {
            assert!(t.contains(needle), "missing `{needle}` in:\n{t}");
        }
    }

    #[test]
    fn control_mode_labels_and_f1_f2_hotkeys_work_without_space() {
        assert_eq!(ControlMode::Goose3C.label(), "GOOSE 3C");
        assert_eq!(ControlMode::Bulldozer.label(), "BULLDOZER");
        assert_eq!(ControlMode::FreeEdit.label(), "FREE EDIT");

        let mut app = App::new();
        app.init_resource::<UnifiedHudState>();
        app.init_resource::<UnifiedHudConfig>();
        let mut keys = ButtonInput::<KeyCode>::default();
        keys.press(KeyCode::F1);
        keys.press(KeyCode::F2);
        keys.press(KeyCode::Space);
        app.insert_resource(keys);
        app.add_systems(Update, handle_hud_inputs);
        app.update();

        let state = app.world().resource::<UnifiedHudState>();
        assert!(!state.visible);
        assert!(state.height_scan_gizmos);
        assert!(!state.paused, "Space must never toggle pause");
    }

    #[test]
    fn stuck_retry_badge_formats_active_and_retried_counts() {
        let mut s = UnifiedHudState::default();
        assert_eq!(format_stuck_retry_badge(&s), None);
        s.unstick_reflex_active = true;
        s.standup_retry_count = 0;
        assert_eq!(format_stuck_retry_badge(&s).as_deref(), Some("STUCK_RETRY #1"));
        assert!(format_primary_hud(&s).contains("STUCK_RETRY #1"));
        s.unstick_reflex_active = false;
        s.standup_retry_count = 2;
        assert_eq!(format_stuck_retry_badge(&s).as_deref(), Some("STUCK_RETRY #2"));
    }
}
