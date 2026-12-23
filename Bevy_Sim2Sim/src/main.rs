//! Game startup and CLI assembly; optional verification remains in dev_tools.

mod goose_app;

use std::{
    path::PathBuf,
    process::ExitCode,
    time::{Duration, Instant},
};

use bevy::{app::AppExit, prelude::*};
use rendering_minigame::{
    StationCameraControl, StationLabelBakeStatus, StationRenderHealth, StationScene, StationView,
    StationVisualPlugin, install_station_render_health, validate_render_asset_root,
};

#[derive(Default)]
struct Arguments {
    scene: Option<String>,
    robot: Option<String>,
    headless: bool,
    verify: bool,
    output: Option<PathBuf>,
    capture: Option<PathBuf>,
    frames: Option<u32>,
    g1_config: Option<PathBuf>,
    g1_ticks: Option<u32>,
    view: StationView,
    variant: Option<String>,
    topology: Option<String>,
    auto_exit_s: Option<f32>,
    screenshot: Option<PathBuf>,
    record_dir: Option<PathBuf>,
    record_fps: Option<f32>,
    no_gpu_grains: bool,
    demo_earthworks: bool,
    demo_recovery: bool,
    demo_course: Option<String>,
    locomotion_onnx: Option<PathBuf>,
    standup_onnx: Option<PathBuf>,
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("Bevy_Sim2Sim failed: {error}");
            ExitCode::from(2)
        }
    }
}

fn run() -> Result<(), String> {
    let Some(arguments) = parse_arguments(std::env::args().skip(1))? else {
        return Ok(());
    };
    if matches!(
        arguments.scene.as_deref(),
        Some(
            "g1_camera_diagnostic"
                | "g1_static_visual_grasp_diagnostic"
                | "g1_static_visual_transfer_diagnostic"
                | "g1_static_visual_transfer_auxiliary_diagnostic"
                | "g1_static_visual_transfer_placement_diagnostic"
                | "g1_static_memory_place_diagnostic"
                | "g1_static_memory_place_observe_diagnostic"
                | "g1_static_unheld_regrasp_diagnostic"
                | "g1_static_pregrasp_diagnostic"
                | "g1_static_observed_grasp_diagnostic"
                | "g1_static_observed_place_diagnostic"
                | "g1_mobile_wait_grasp_diagnostic"
                | "g1_mobile_continuous_release_diagnostic"
                | "g1_task_lab"
                | "g1_mobile_carry_diagnostic"
                | "g1_station_mobile_carry_diagnostic"
                | "g1_station_mobile_release_diagnostic"
                | "g1_mobile_assist_diagnostic"
                | "g1_mobile_scan_diagnostic"
                | "g1_mobile_target_view_diagnostic"
                | "g1_mobile_target_approach_diagnostic"
                | "g1_mobile_target_raise_view_diagnostic"
                | "g1_mobile_target_memory_view_diagnostic"
                | "g1_mobile_target_restored_view_diagnostic"
                | "g1_mobile_auxiliary_view_diagnostic"
                | "g1_mobile_auxiliary_approach_diagnostic"
                | "g1_mobile_auxiliary_release_diagnostic"
        )
    ) {
        if arguments.robot.as_deref() != Some("g1")
            || arguments.headless
            || arguments.verify
            || arguments.capture.is_some()
            || arguments.frames.is_some()
        {
            return Err("G1 development scenes require --robot g1, --g1-config and --output; headless/verify/preview capture flags do not apply".into());
        }
        return capture_g1_diagnostic(arguments);
    }
    if arguments.g1_config.is_some() || arguments.g1_ticks.is_some() {
        return Err("G1 diagnostic options require an explicit G1 development scene".into());
    }
    let robot = arguments.robot.as_deref().unwrap_or("none");
    if robot == "goose" {
        if arguments.headless || arguments.verify || arguments.capture.is_some() || arguments.frames.is_some() {
            return Err("goose interactive mode does not accept --headless/--verify/--capture/--frames (use --auto-exit-s / --screenshot)".into());
        }
        let scene = match arguments.scene.as_deref().unwrap_or("jolt_playground") {
            "jolt_playground" => goose_app::GooseSceneKind::JoltPlayground,
            "windpass_earthworks" => goose_app::GooseSceneKind::WindpassEarthworks,
            other => return Err(format!("unknown goose scene '{other}' (expected jolt_playground or windpass_earthworks)")),
        };
        let variant = match arguments.variant.as_deref().unwrap_or("light") {
            "light" => robot_minigame::goose::GooseVariant::Light,
            "heavy" => robot_minigame::goose::GooseVariant::Heavy,
            other => return Err(format!("unknown --variant '{other}' (expected light or heavy)")),
        };
        let topology = match arguments.topology.as_deref().unwrap_or("nested") {
            "nested" => jolt_physics_minigame::PhysicsTopology::NestedMultiRate,
            "single" => jolt_physics_minigame::PhysicsTopology::SingleWorld,
            other => return Err(format!("unknown --topology '{other}' (expected nested or single)")),
        };
        let demo_course = match arguments.demo_course.as_deref() {
            None => None,
            Some("ramp") => Some(goose_app::DemoCourseMode::Ramp),
            Some("stairs") => Some(goose_app::DemoCourseMode::Stairs),
            Some("gaps") => Some(goose_app::DemoCourseMode::Gaps),
            Some("sprint_brake") => Some(goose_app::DemoCourseMode::SprintBrake),
            Some(other) => {
                return Err(format!(
                    "unknown --demo-course '{other}' (expected ramp, stairs, gaps, or sprint_brake)"
                ));
            }
        };
        return goose_app::run_goose_app(goose_app::GooseAppConfig {
            scene,
            variant,
            topology,
            gpu_grains: !arguments.no_gpu_grains,
            demo_earthworks: arguments.demo_earthworks,
            demo_recovery: arguments.demo_recovery,
            demo_course,
            locomotion_onnx: arguments.locomotion_onnx,
            standup_onnx: arguments.standup_onnx,
            auto_exit_s: arguments.auto_exit_s,
            screenshot: arguments.screenshot,
            record_dir: arguments.record_dir,
            record_fps: arguments.record_fps.unwrap_or(15.0),
        });
    }
    if robot != "none" {
        return Err(format!(
            "real robot mode '{robot}' has no qualified body/policy integration yet; foundation verification cannot substitute for it"
        ));
    }
    let default_scene = if arguments.headless {
        "foundation"
    } else {
        "science_station_preview"
    };
    let scene = arguments.scene.as_deref().unwrap_or(default_scene);
    if arguments.verify {
        if !arguments.headless || scene != "foundation" {
            return Err(
                "this verification phase requires --headless --scene foundation --robot none"
                    .into(),
            );
        }
        if arguments.capture.is_some() || arguments.frames.is_some() {
            return Err(
                "render capture options cannot be used with foundation verification".into(),
            );
        }
        return verify(
            arguments
                .output
                .unwrap_or_else(|| ".scratch/foundation".into()),
        );
    }
    if arguments.output.is_some() {
        return Err("--output currently requires --verify".into());
    }
    if arguments.headless {
        return Err("headless runtime has no qualified policy; use --verify for the explicitly scoped foundation fixture".into());
    }
    if scene != "science_station_preview" {
        return Err(format!(
            "scene '{scene}' has not been implemented/qualified"
        ));
    }
    eprintln!(
        "Starting science-station visual preview; robot behavior and physics qualification are unavailable."
    );
    if arguments.capture.is_some() || arguments.frames.is_some() {
        return capture_preview(arguments);
    }
    let asset_root = validate_render_asset_root(&rendering_minigame::default_asset_root())?;
    let scene = StationScene::load(&asset_root)?;
    let mut app = App::new();
    app.insert_resource(bevy::winit::WinitSettings::continuous())
        .insert_resource(scene)
        .insert_resource(StationCameraControl {
            view: arguments.view,
            ..default()
        })
        .add_plugins(
            DefaultPlugins
                .set(AssetPlugin {
                    file_path: asset_root.to_string_lossy().into_owned(),
                    ..default()
                })
                .set(WindowPlugin {
                    primary_window: Some(Window {
                        title: "Bevy Science Station — visual preview (no robot)".into(),
                        resolution: (1920, 1080).into(),
                        present_mode: bevy::window::PresentMode::AutoNoVsync,
                        ..default()
                    }),
                    ..default()
                }),
        )
        .add_plugins(StationVisualPlugin);
    let health = install_station_render_health(&mut app)?;
    let labels = app.world().resource::<StationLabelBakeStatus>().clone();
    app.insert_resource(WindowLifecycle {
        started: Instant::now(),
        frames: 0,
        first_error_frame: None,
    })
    .add_systems(Update, check_window_health);
    let exit = app.run();
    let status = health.snapshot();
    if let Some(error) = status.error {
        return Err(error);
    }
    if !status.ready || !labels.is_ready() {
        return Err(
            "Renderer exited before required station assets and pipelines were ready".into(),
        );
    }
    match exit {
        AppExit::Success => Ok(()),
        AppExit::Error(code) => Err(format!("Station window exited with error {code}")),
    }
}

#[cfg(feature = "dev_tools")]
fn capture_g1_diagnostic(arguments: Arguments) -> Result<(), String> {
    let interactive = arguments.scene.as_deref() == Some("g1_task_lab");
    let mobile_carry = arguments.scene.as_deref() == Some("g1_mobile_carry_diagnostic");
    let station_mobile_carry =
        arguments.scene.as_deref() == Some("g1_station_mobile_carry_diagnostic");
    let station_mobile_release =
        arguments.scene.as_deref() == Some("g1_station_mobile_release_diagnostic");
    let mobile_assist = arguments.scene.as_deref() == Some("g1_mobile_assist_diagnostic");
    let mobile_scan = arguments.scene.as_deref() == Some("g1_mobile_scan_diagnostic");
    let mobile_target_view = arguments.scene.as_deref() == Some("g1_mobile_target_view_diagnostic");
    let mobile_target_approach =
        arguments.scene.as_deref() == Some("g1_mobile_target_approach_diagnostic");
    let mobile_target_raise_view =
        arguments.scene.as_deref() == Some("g1_mobile_target_raise_view_diagnostic");
    let mobile_target_memory_view =
        arguments.scene.as_deref() == Some("g1_mobile_target_memory_view_diagnostic");
    let mobile_target_restored_view =
        arguments.scene.as_deref() == Some("g1_mobile_target_restored_view_diagnostic");
    let mobile_auxiliary_view =
        arguments.scene.as_deref() == Some("g1_mobile_auxiliary_view_diagnostic");
    let mobile_auxiliary_approach =
        arguments.scene.as_deref() == Some("g1_mobile_auxiliary_approach_diagnostic");
    let mobile_auxiliary_release =
        arguments.scene.as_deref() == Some("g1_mobile_auxiliary_release_diagnostic");
    if interactive && arguments.g1_ticks.is_some() {
        return Err(
            "g1_task_lab admits UI intentions; --g1-ticks automatic execution is forbidden".into(),
        );
    }
    let path = arguments.g1_config.ok_or("--g1-config is required")?;
    let output = arguments
        .output
        .ok_or("--output must name a new directory")?;
    let options = dev_tools_minigame::g1_capture::G1CaptureOptions {
        output,
        ticks: arguments.g1_ticks.unwrap_or(0),
        timeout: Duration::from_secs(
            if mobile_carry
                || station_mobile_carry
                || station_mobile_release
                || mobile_assist
                || mobile_scan
                || mobile_target_view
                || mobile_target_approach
                || mobile_target_raise_view
                || mobile_target_memory_view
                || mobile_target_restored_view
                || mobile_auxiliary_view
                || mobile_auxiliary_approach
                || mobile_auxiliary_release
                || arguments.scene.as_deref() == Some("g1_mobile_continuous_release_diagnostic")
            {
                120
            } else {
                75
            },
        ),
    };
    let receipt = if arguments.scene.as_deref() == Some("g1_static_observed_place_diagnostic") {
        dev_tools_minigame::g1_capture::run_static_observed_place_from_file(&path, options)
    } else if arguments.scene.as_deref() == Some("g1_static_observed_grasp_diagnostic") {
        dev_tools_minigame::g1_capture::run_static_observed_grasp_from_file(&path, options)
    } else if arguments.scene.as_deref() == Some("g1_static_pregrasp_diagnostic") {
        dev_tools_minigame::g1_capture::run_static_pregrasp_from_file(&path, options)
    } else if arguments.scene.as_deref() == Some("g1_static_unheld_regrasp_diagnostic") {
        dev_tools_minigame::g1_capture::run_static_unheld_regrasp_from_file(&path, options)
    } else if arguments.scene.as_deref() == Some("g1_static_memory_place_observe_diagnostic") {
        dev_tools_minigame::g1_capture::run_static_memory_place_observe_from_file(&path, options)
    } else if arguments.scene.as_deref() == Some("g1_static_memory_place_diagnostic") {
        dev_tools_minigame::g1_capture::run_static_memory_place_from_file(&path, options)
    } else if arguments.scene.as_deref() == Some("g1_static_visual_transfer_placement_diagnostic") {
        dev_tools_minigame::g1_capture::run_static_visual_transfer_placement_from_file(
            &path, options,
        )
    } else if arguments.scene.as_deref() == Some("g1_static_visual_transfer_auxiliary_diagnostic") {
        dev_tools_minigame::g1_capture::run_static_visual_transfer_auxiliary_from_file(
            &path, options,
        )
    } else if arguments.scene.as_deref() == Some("g1_static_visual_transfer_diagnostic") {
        dev_tools_minigame::g1_capture::run_static_visual_transfer_from_file(&path, options)
    } else if arguments.scene.as_deref() == Some("g1_static_visual_grasp_diagnostic") {
        dev_tools_minigame::g1_capture::run_static_visual_grasp_from_file(&path, options)
    } else if interactive {
        dev_tools_minigame::g1_capture::run_task_lab_from_file(&path, options)
    } else if arguments.scene.as_deref() == Some("g1_mobile_wait_grasp_diagnostic") {
        dev_tools_minigame::g1_capture::run_mobile_wait_grasp_from_file(&path, options)
    } else if arguments.scene.as_deref() == Some("g1_mobile_continuous_release_diagnostic") {
        dev_tools_minigame::g1_capture::run_mobile_continuous_release_from_file(&path, options)
    } else if station_mobile_carry {
        dev_tools_minigame::g1_capture::run_station_mobile_carry_from_file(&path, options)
    } else if station_mobile_release {
        dev_tools_minigame::g1_capture::run_station_mobile_release_from_file(&path, options)
    } else if mobile_carry {
        dev_tools_minigame::g1_capture::run_mobile_carry_from_file(&path, options)
    } else if mobile_auxiliary_release {
        dev_tools_minigame::g1_capture::run_mobile_auxiliary_release_from_file(&path, options)
    } else if mobile_auxiliary_approach {
        dev_tools_minigame::g1_capture::run_mobile_auxiliary_approach_from_file(&path, options)
    } else if mobile_auxiliary_view {
        dev_tools_minigame::g1_capture::run_mobile_auxiliary_view_from_file(&path, options)
    } else if mobile_target_restored_view {
        dev_tools_minigame::g1_capture::run_mobile_target_restored_view_from_file(&path, options)
    } else if mobile_target_memory_view {
        dev_tools_minigame::g1_capture::run_mobile_target_memory_view_from_file(&path, options)
    } else if mobile_target_raise_view {
        dev_tools_minigame::g1_capture::run_mobile_target_raise_view_from_file(&path, options)
    } else if mobile_target_approach {
        dev_tools_minigame::g1_capture::run_mobile_target_approach_from_file(&path, options)
    } else if mobile_target_view {
        dev_tools_minigame::g1_capture::run_mobile_target_view_from_file(&path, options)
    } else if mobile_scan {
        dev_tools_minigame::g1_capture::run_mobile_scan_from_file(&path, options)
    } else if mobile_assist {
        dev_tools_minigame::g1_capture::run_mobile_assist_from_file(&path, options)
    } else {
        dev_tools_minigame::g1_capture::run_capture_from_file(&path, options)
    }?;
    if interactive {
        println!(
            "native_task_lab window_closed=true, integrations={}, task_qualified=false",
            receipt.actual_integrations
        );
        return Ok(());
    }
    println!(
        "native_camera_diagnostic capture={}, integrations={}, body_policy_calls={}, live_vla_calls={}, task_qualified={}",
        receipt.capture_succeeded,
        receipt.actual_integrations,
        receipt.actual_model_attempts,
        receipt.live_policy_inference_calls,
        receipt.task_qualified,
    );
    Ok(())
}

#[cfg(not(feature = "dev_tools"))]
fn capture_g1_diagnostic(_arguments: Arguments) -> Result<(), String> {
    Err("G1 camera diagnostic requires the non-default Cargo feature 'dev_tools'".into())
}

#[derive(Resource)]
struct WindowLifecycle {
    started: Instant,
    frames: u32,
    first_error_frame: Option<u32>,
}

fn check_window_health(
    health: Res<StationRenderHealth>,
    labels: Res<StationLabelBakeStatus>,
    mut lifecycle: ResMut<WindowLifecycle>,
    mut exit: MessageWriter<AppExit>,
) {
    lifecycle.frames += 1;
    let status = health.snapshot();
    if let Some(error) = status.error {
        let frame = lifecycle.frames;
        if lifecycle.first_error_frame.is_none() {
            error!("{error}");
        }
        let first = *lifecycle.first_error_frame.get_or_insert(frame);
        if (frame - first >= 8 && status.pending == 0) || frame - first >= 180 {
            exit.write(AppExit::error());
        }
    } else if (!status.ready || !labels.is_ready())
        && lifecycle.started.elapsed() > Duration::from_secs(60)
    {
        error!("Station assets and pipelines did not become ready within 60 seconds");
        exit.write(AppExit::error());
    }
}

#[cfg(feature = "dev_tools")]
fn capture_preview(arguments: Arguments) -> Result<(), String> {
    dev_tools_minigame::visual_preview::run_preview_with_options(
        dev_tools_minigame::visual_preview::PreviewOptions {
            capture_path: arguments.capture,
            frames: arguments.frames,
            view: arguments.view,
        },
    )
}

#[cfg(not(feature = "dev_tools"))]
fn capture_preview(_arguments: Arguments) -> Result<(), String> {
    Err("preview capture and frame limits require the non-default Cargo feature 'dev_tools'".into())
}

#[cfg(feature = "dev_tools")]
fn verify(output: PathBuf) -> Result<(), String> {
    let report =
        dev_tools_minigame::verify_foundation(&output).map_err(|error| error.to_string())?;
    println!(
        "foundation_only passed: physics_steps={}, control_boundaries={}, inference_count={}; report={}",
        report.physics_steps,
        report.control_boundaries,
        report.inference_count,
        output.join("summary.json").display(),
    );
    Ok(())
}

#[cfg(not(feature = "dev_tools"))]
fn verify(_output: PathBuf) -> Result<(), String> {
    Err("verification requires the non-default Cargo feature 'dev_tools'".into())
}

fn parse_arguments(args: impl Iterator<Item = String>) -> Result<Option<Arguments>, String> {
    let mut args = args.peekable();
    let mut options = Arguments::default();
    while let Some(argument) = args.next() {
        let mut value = || {
            args.next()
                .filter(|value| !value.starts_with("--"))
                .ok_or_else(|| format!("{argument} needs a value"))
        };
        match argument.as_str() {
            "--help" | "-h" => {
                println!(
                    "Bevy_Sim2Sim foundation and station preview\n\
                     --scene NAME    foundation, science_station_preview, g1_camera_diagnostic, g1_static_visual_grasp_diagnostic, g1_static_visual_transfer_diagnostic, g1_static_visual_transfer_auxiliary_diagnostic, g1_static_visual_transfer_placement_diagnostic, g1_static_memory_place_diagnostic, g1_static_memory_place_observe_diagnostic, g1_static_unheld_regrasp_diagnostic, g1_static_pregrasp_diagnostic, g1_static_observed_grasp_diagnostic, g1_static_observed_place_diagnostic, g1_task_lab, g1_mobile_wait_grasp_diagnostic, g1_mobile_continuous_release_diagnostic, g1_mobile_carry_diagnostic, g1_station_mobile_carry_diagnostic, g1_station_mobile_release_diagnostic, g1_mobile_assist_diagnostic g1_mobile_scan_diagnostic g1_mobile_target_view_diagnostic, g1_mobile_target_approach_diagnostic or g1_mobile_target_raise_view_diagnostic or g1_mobile_target_memory_view_diagnostic or g1_mobile_target_restored_view_diagnostic or g1_mobile_auxiliary_view_diagnostic or g1_mobile_auxiliary_approach_diagnostic or g1_mobile_auxiliary_release_diagnostic\n\
                     --robot NAME    none, g1 (diagnostic), or goose (unified Bevy 0.20 + Jolt 5.6 world)\n\
                     --variant NAME  light or heavy (for --robot goose)\n\
                     --topology NAME nested (50/200 Hz) or single (for --robot goose)\n\
                     --gpu-grains    enable M3 wgpu 30 GPU XPBD loose grains (default ON for goose)\n\
                     --no-gpu-grains disable GPU grains (fall back to M2 CPU berm heave)\n\
                     --demo-earthworks run scripted 6 s bulldozer trench + GPU clods + Goose walk showcase\n\
                     --demo-recovery   run scripted 12.5 s walk -> Shift+X knockdown -> autonomous recovery showcase\n\
                     --auto-exit-s S exit unified goose window after S seconds\n\
                     --screenshot P  save PNG screenshot from unified goose window\n\
                     --record-dir P  save PNG frame sequence from unified goose window\n\
                     --record-fps F  frame capture rate for --record-dir (default 15.0)\n\
                     --headless      run without a window\n\
                     --verify        scoped foundation check (requires dev_tools feature)\n\
                     --output PATH   verification or G1 diagnostic directory\n\
                     --g1-config PATH  frozen G1 camera diagnostic JSON (requires dev_tools)\n\
                     --g1-ticks N    camera 0..400 (standing max150); mobile waited grasp1000; mobile carry1000/1500; assisted carry maximum2050; station carry2300; station RGB bin release3300\n\
                     --capture PATH  preview screenshot file (requires dev_tools)\n\
                     --frames N      exit preview after N displayed frames (requires dev_tools)\n\
                     --view NAME     arrival, overview, towers, samples, berth, hills, follow"
                );
                return Ok(None);
            }
            "--scene" => options.scene = Some(value()?),
            "--robot" => options.robot = Some(value()?),
            "--headless" => options.headless = true,
            "--verify" => options.verify = true,
            "--output" => options.output = Some(value()?.into()),
            "--capture" => options.capture = Some(value()?.into()),
            "--frames" => {
                let frames = value()?
                    .parse::<u32>()
                    .map_err(|_| "--frames needs a positive integer")?;
                if frames == 0 {
                    return Err("--frames must be positive".into());
                }
                options.frames = Some(frames);
            }
            "--g1-config" => options.g1_config = Some(value()?.into()),
            "--g1-ticks" => {
                let ticks = value()?
                    .parse::<u32>()
                    .map_err(|_| "--g1-ticks requires a nonnegative integer")?;
                if ticks > 3300 {
                    return Err("--g1-ticks must be at most3300 before scene validation".into());
                }
                options.g1_ticks = Some(ticks);
            }
            "--view" => {
                options.view = match value()?.as_str() {
                    "arrival" => StationView::Arrival,
                    "overview" => StationView::Overview,
                    "towers" => StationView::Towers,
                    "samples" => StationView::Samples,
                    "berth" => StationView::Berth,
                    "hills" => StationView::Hills,
                    "follow" => StationView::Follow,
                    value => return Err(format!("unknown station view '{value}'")),
                };
            }
            "--variant" => options.variant = Some(value()?),
            "--topology" => options.topology = Some(value()?),
            "--gpu-grains" => options.no_gpu_grains = false,
            "--no-gpu-grains" => options.no_gpu_grains = true,
            "--demo-earthworks" => options.demo_earthworks = true,
            "--demo-recovery" => options.demo_recovery = true,
            "--demo-course" => options.demo_course = Some(value()?),
            "--locomotion-onnx" => options.locomotion_onnx = Some(value()?.into()),
            "--standup-onnx" => options.standup_onnx = Some(value()?.into()),
            "--auto-exit-s" => {
                let s = value()?
                    .parse::<f32>()
                    .map_err(|_| "--auto-exit-s needs a positive finite number")?;
                if !s.is_finite() || s <= 0.0 {
                    return Err("--auto-exit-s must be positive and finite".into());
                }
                options.auto_exit_s = Some(s);
            }
            "--screenshot" => options.screenshot = Some(value()?.into()),
            "--record-dir" => options.record_dir = Some(value()?.into()),
            "--record-fps" => {
                let fps = value()?
                    .parse::<f32>()
                    .map_err(|_| "--record-fps needs a positive finite number")?;
                if !fps.is_finite() || fps <= 0.0 {
                    return Err("--record-fps must be positive and finite".into());
                }
                options.record_fps = Some(fps);
            }
            value => return Err(format!("unknown argument '{value}'")),
        }
    }
    if options.scene.as_deref() == Some("g1_static_observed_place_diagnostic")
        && options.g1_ticks != Some(1100)
    {
        return Err("observed placement requires --g1-ticks1100 as its finite maximum".into());
    }
    if options.scene.as_deref() == Some("g1_static_observed_grasp_diagnostic")
        && options.g1_ticks != Some(400)
    {
        return Err("observed grasp requires --g1-ticks400 as its finite maximum".into());
    }
    if options.scene.as_deref() == Some("g1_static_pregrasp_diagnostic")
        && options.g1_ticks != Some(100)
    {
        return Err("pregrasp perception requires exactly100Ticks".into());
    }
    if options.scene.as_deref() == Some("g1_static_unheld_regrasp_diagnostic")
        && options.g1_ticks != Some(230)
    {
        return Err("finite unheld regrasp requires exactly230Ticks".into());
    }
    if options.scene.as_deref() == Some("g1_static_memory_place_observe_diagnostic")
        && options.g1_ticks != Some(840)
    {
        return Err(
            "static memory place observe requires its exact840Tick diagnostic budget".into(),
        );
    }
    if options.scene.as_deref() == Some("g1_static_memory_place_diagnostic")
        && options.g1_ticks != Some(715)
    {
        return Err("static memory place requires its exact715Tick diagnostic budget".into());
    }
    if matches!(
        options.scene.as_deref(),
        Some(
            "g1_static_visual_transfer_diagnostic"
                | "g1_static_visual_transfer_auxiliary_diagnostic"
                | "g1_static_visual_transfer_placement_diagnostic"
        )
    ) {
        if options.g1_ticks != Some(390) {
            return Err("static visual transfer requires --g1-ticks390 (140original startup/grasp +250classical transfer)".into());
        }
    } else if options.scene.as_deref() == Some("g1_static_visual_grasp_diagnostic") {
        if options.g1_ticks != Some(140) {
            return Err("static visual grasp requires exactly60startup+80original action Ticks (--g1-ticks140)".into());
        }
    } else if options.scene.as_deref() == Some("g1_mobile_carry_diagnostic") {
        if !matches!(options.g1_ticks, Some(1000 | 1500)) {
            return Err("mobile carry scene requires --g1-ticks1000 or1500".into());
        }
    } else if options.scene.as_deref() == Some("g1_station_mobile_carry_diagnostic") {
        if options.g1_ticks != Some(2300) {
            return Err(
                "station mobile carry requires --g1-ticks2300 as its finite maximum".into(),
            );
        }
    } else if options.scene.as_deref() == Some("g1_station_mobile_release_diagnostic") {
        if options.g1_ticks != Some(3300) {
            return Err(
                "station mobile release requires --g1-ticks3300 as its finite maximum".into(),
            );
        }
    } else if options.scene.as_deref() == Some("g1_mobile_wait_grasp_diagnostic") {
        if options.g1_ticks != Some(1000) {
            return Err("mobile waited grasp requires --g1-ticks1000 as its finite maximum".into());
        }
    } else if options.scene.as_deref() == Some("g1_mobile_assist_diagnostic") {
        if options.g1_ticks != Some(2050) {
            return Err("mobile assist scene requires --g1-ticks2050 as its finite maximum".into());
        }
    } else if matches!(
        options.scene.as_deref(),
        Some("g1_mobile_scan_diagnostic" | "g1_mobile_auxiliary_view_diagnostic")
    ) {
        if options.g1_ticks != Some(1050) {
            return Err("mobile scan scene requires --g1-ticks1050 as its finite maximum".into());
        }
    } else if matches!(
        options.scene.as_deref(),
        Some(
            "g1_mobile_target_approach_diagnostic"
                | "g1_mobile_target_raise_view_diagnostic"
                | "g1_mobile_target_memory_view_diagnostic"
                | "g1_mobile_target_restored_view_diagnostic"
                | "g1_mobile_auxiliary_approach_diagnostic"
                | "g1_mobile_auxiliary_release_diagnostic"
                | "g1_mobile_continuous_release_diagnostic"
        )
    ) {
        if options.g1_ticks != Some(3150) {
            return Err(
                "mobile target approach requires --g1-ticks3150 as its finite maximum".into(),
            );
        }
    } else if options.scene.as_deref() == Some("g1_mobile_target_view_diagnostic") {
        if options.g1_ticks != Some(1300) {
            return Err("mobile target view requires --g1-ticks1300 as its finite maximum".into());
        }
    } else if matches!(
        options.scene.as_deref(),
        Some(
            "g1_static_memory_place_diagnostic"
                | "g1_static_memory_place_observe_diagnostic"
                | "g1_static_unheld_regrasp_diagnostic"
                | "g1_static_observed_place_diagnostic"
        )
    ) {
        // Its exact715/840Tick admission is checked above; ordinary scenes retain400.
    } else if options.g1_ticks.is_some_and(|ticks| ticks > 400) {
        return Err(
            "--g1-ticks must be at most400 outside the explicit mobile development scenes".into(),
        );
    }
    Ok(Some(options))
}

#[cfg(test)]
mod tests {
    #[test]
    fn station_release_requires_its_own_exact_budget_and_does_not_widen_other_entries() {
        for args in [
            [
                "--scene",
                "g1_station_mobile_release_diagnostic",
                "--g1-ticks",
                "3300",
            ],
            [
                "--g1-ticks",
                "3300",
                "--scene",
                "g1_station_mobile_release_diagnostic",
            ],
        ] {
            assert!(super::parse_arguments(args.into_iter().map(String::from)).is_ok());
        }
        for scene in [
            "g1_station_mobile_carry_diagnostic",
            "g1_camera_diagnostic",
            "g1_mobile_auxiliary_release_diagnostic",
        ] {
            assert!(
                super::parse_arguments(
                    ["--scene", scene, "--g1-ticks", "3300"]
                        .into_iter()
                        .map(String::from)
                )
                .is_err()
            );
        }
        for ticks in ["0", "200", "2300", "3150", "3299", "3301"] {
            assert!(
                super::parse_arguments(
                    [
                        "--scene",
                        "g1_station_mobile_release_diagnostic",
                        "--g1-ticks",
                        ticks
                    ]
                    .into_iter()
                    .map(String::from)
                )
                .is_err()
            );
        }
    }

    #[test]
    fn station_carry_has_a_separate_exact_maximum_in_both_argument_orders() {
        for args in [
            [
                "--scene",
                "g1_station_mobile_carry_diagnostic",
                "--g1-ticks",
                "2300",
            ],
            [
                "--g1-ticks",
                "2300",
                "--scene",
                "g1_station_mobile_carry_diagnostic",
            ],
        ] {
            assert!(super::parse_arguments(args.into_iter().map(String::from)).is_ok());
        }
        for ticks in ["0", "200", "2050", "2299", "2301", "3150"] {
            assert!(
                super::parse_arguments(
                    [
                        "--scene",
                        "g1_station_mobile_carry_diagnostic",
                        "--g1-ticks",
                        ticks,
                    ]
                    .into_iter()
                    .map(String::from)
                )
                .is_err()
            );
        }
    }

    #[test]
    fn observed_place_keeps_a_separate_exact_maximum() {
        assert!(
            super::parse_arguments(
                [
                    "--scene",
                    "g1_static_observed_place_diagnostic",
                    "--g1-ticks",
                    "1100"
                ]
                .map(str::to_owned)
                .into_iter()
            )
            .is_ok()
        );
        for ticks in ["400", "1046", "1101"] {
            assert!(
                super::parse_arguments(
                    [
                        "--scene",
                        "g1_static_observed_place_diagnostic",
                        "--g1-ticks",
                        ticks
                    ]
                    .map(str::to_owned)
                    .into_iter()
                )
                .is_err()
            );
        }
    }
    #[test]
    fn observed_grasp_has_a_distinct_finite_maximum() {
        assert!(
            super::parse_arguments(
                [
                    "--scene",
                    "g1_static_observed_grasp_diagnostic",
                    "--g1-ticks",
                    "400"
                ]
                .map(str::to_owned)
                .into_iter()
            )
            .is_ok()
        );
        for ticks in ["100", "345", "401"] {
            assert!(
                super::parse_arguments(
                    [
                        "--scene",
                        "g1_static_observed_grasp_diagnostic",
                        "--g1-ticks",
                        ticks
                    ]
                    .map(str::to_owned)
                    .into_iter()
                )
                .is_err()
            );
        }
    }
    #[test]
    fn pregrasp_perception_keeps_its_exact_one_chunk_budget() {
        assert!(
            super::parse_arguments(
                [
                    "--scene",
                    "g1_static_pregrasp_diagnostic",
                    "--g1-ticks",
                    "100"
                ]
                .map(str::to_owned)
                .into_iter()
            )
            .is_ok()
        );
        for ticks in ["60", "101", "140", "230"] {
            assert!(
                super::parse_arguments(
                    [
                        "--scene",
                        "g1_static_pregrasp_diagnostic",
                        "--g1-ticks",
                        ticks
                    ]
                    .map(str::to_owned)
                    .into_iter()
                )
                .is_err()
            );
        }
    }
    #[test]
    fn unheld_regrasp_has_a_distinct_exact_finite_budget() {
        assert!(
            super::parse_arguments(
                [
                    "--scene",
                    "g1_static_unheld_regrasp_diagnostic",
                    "--g1-ticks",
                    "230"
                ]
                .map(str::to_owned)
                .into_iter()
            )
            .is_ok()
        );
        for ticks in ["140", "190", "231", "840"] {
            assert!(
                super::parse_arguments(
                    [
                        "--scene",
                        "g1_static_unheld_regrasp_diagnostic",
                        "--g1-ticks",
                        ticks
                    ]
                    .map(str::to_owned)
                    .into_iter()
                )
                .is_err()
            );
        }
    }
    #[test]
    fn auxiliary_release_requires_its_fixed_finite_budget() {
        for ticks in ["1050", "2050", "3151"] {
            assert!(
                super::parse_arguments(
                    [
                        "--scene",
                        "g1_mobile_auxiliary_release_diagnostic",
                        "--g1-ticks",
                        ticks
                    ]
                    .into_iter()
                    .map(str::to_owned)
                )
                .is_err()
            );
        }
        assert!(
            super::parse_arguments(
                [
                    "--scene",
                    "g1_mobile_auxiliary_release_diagnostic",
                    "--g1-ticks",
                    "3150"
                ]
                .into_iter()
                .map(str::to_owned)
            )
            .is_ok()
        );
    }
    #[test]
    fn auxiliary_approach_cannot_escape_its_fixed_budget() {
        for ticks in ["1050", "1300", "2050", "3151"] {
            assert!(
                super::parse_arguments(
                    [
                        "--scene",
                        "g1_mobile_auxiliary_approach_diagnostic",
                        "--g1-ticks",
                        ticks
                    ]
                    .into_iter()
                    .map(str::to_owned)
                )
                .is_err()
            );
        }
        assert!(
            super::parse_arguments(
                [
                    "--g1-ticks",
                    "3150",
                    "--scene",
                    "g1_mobile_auxiliary_approach_diagnostic"
                ]
                .into_iter()
                .map(str::to_owned)
            )
            .is_ok()
        );
    }
    #[test]
    fn auxiliary_view_keeps_the_scan_budget() {
        for ticks in ["1051", "1300", "2050", "3150"] {
            assert!(
                super::parse_arguments(
                    [
                        "--g1-ticks",
                        ticks,
                        "--scene",
                        "g1_mobile_auxiliary_view_diagnostic"
                    ]
                    .into_iter()
                    .map(str::to_owned)
                )
                .is_err()
            );
        }
        assert!(
            super::parse_arguments(
                [
                    "--scene",
                    "g1_mobile_auxiliary_view_diagnostic",
                    "--g1-ticks",
                    "1050"
                ]
                .into_iter()
                .map(str::to_owned)
            )
            .is_ok()
        );
    }
    #[test]
    fn restored_view_keeps_the_bounded_development_budget() {
        for ticks in ["1300", "2050", "3151"] {
            assert!(
                super::parse_arguments(
                    [
                        "--scene",
                        "g1_mobile_target_restored_view_diagnostic",
                        "--g1-ticks",
                        ticks
                    ]
                    .into_iter()
                    .map(str::to_owned)
                )
                .is_err()
            );
        }
        assert!(
            super::parse_arguments(
                [
                    "--scene",
                    "g1_mobile_target_restored_view_diagnostic",
                    "--g1-ticks",
                    "3150"
                ]
                .into_iter()
                .map(str::to_owned)
            )
            .is_ok()
        );
    }
    #[test]
    fn target_memory_scene_cannot_widen_other_scene_budgets() {
        for ticks in ["1300", "2050", "3151"] {
            assert!(
                super::parse_arguments(
                    [
                        "--scene",
                        "g1_mobile_target_memory_view_diagnostic",
                        "--g1-ticks",
                        ticks
                    ]
                    .into_iter()
                    .map(str::to_owned)
                )
                .is_err()
            );
        }
        assert!(
            super::parse_arguments(
                [
                    "--scene",
                    "g1_mobile_target_memory_view_diagnostic",
                    "--g1-ticks",
                    "3150"
                ]
                .into_iter()
                .map(str::to_owned)
            )
            .is_ok()
        );
    }
    #[test]
    fn raised_camera_scene_has_only_its_explicit_bounded_budget() {
        for ticks in ["1300", "2050", "3151"] {
            assert!(
                super::parse_arguments(
                    [
                        "--scene",
                        "g1_mobile_target_raise_view_diagnostic",
                        "--g1-ticks",
                        ticks
                    ]
                    .into_iter()
                    .map(str::to_owned)
                )
                .is_err()
            );
        }
        assert!(
            super::parse_arguments(
                [
                    "--scene",
                    "g1_mobile_target_raise_view_diagnostic",
                    "--g1-ticks",
                    "3150"
                ]
                .into_iter()
                .map(str::to_owned)
            )
            .is_ok()
        );
    }
    #[test]
    fn visual_approach_budget_does_not_widen_other_scenes() {
        for args in [
            [
                "--scene",
                "g1_mobile_target_approach_diagnostic",
                "--g1-ticks",
                "3150",
            ],
            [
                "--g1-ticks",
                "3150",
                "--scene",
                "g1_mobile_target_approach_diagnostic",
            ],
        ] {
            assert!(super::parse_arguments(args.into_iter().map(str::to_owned)).is_ok());
        }
        for scene in [
            "g1_mobile_target_view_diagnostic",
            "g1_mobile_scan_diagnostic",
            "g1_mobile_assist_diagnostic",
            "g1_camera_diagnostic",
        ] {
            assert!(
                super::parse_arguments(
                    ["--scene", scene, "--g1-ticks", "3150"]
                        .into_iter()
                        .map(str::to_owned)
                )
                .is_err()
            );
        }
        assert!(
            super::parse_arguments(
                [
                    "--scene",
                    "g1_mobile_target_approach_diagnostic",
                    "--g1-ticks",
                    "3151"
                ]
                .into_iter()
                .map(str::to_owned)
            )
            .is_err()
        );
    }
    #[test]
    fn target_view_budget_cannot_escape_to_scan_or_carry() {
        assert!(
            super::parse_arguments(
                [
                    "--g1-ticks",
                    "1300",
                    "--scene",
                    "g1_mobile_target_view_diagnostic"
                ]
                .into_iter()
                .map(str::to_owned)
            )
            .is_ok()
        );
        for scene in [
            "g1_camera_diagnostic",
            "g1_mobile_scan_diagnostic",
            "g1_mobile_assist_diagnostic",
        ] {
            assert!(
                super::parse_arguments(
                    ["--scene", scene, "--g1-ticks", "1300"]
                        .into_iter()
                        .map(str::to_owned)
                )
                .is_err()
            );
        }
    }
    #[test]
    fn scan_has_a_separate_turn_only_budget() {
        assert!(
            super::parse_arguments(
                ["--scene", "g1_mobile_scan_diagnostic", "--g1-ticks", "1050"]
                    .into_iter()
                    .map(str::to_owned)
            )
            .is_ok()
        );
        for scene in [
            "g1_camera_diagnostic",
            "g1_mobile_assist_diagnostic",
            "g1_mobile_carry_diagnostic",
        ] {
            assert!(
                super::parse_arguments(
                    ["--g1-ticks", "1050", "--scene", scene]
                        .into_iter()
                        .map(str::to_owned)
                )
                .is_err()
            );
        }
        assert!(
            super::parse_arguments(
                ["--scene", "g1_mobile_scan_diagnostic", "--g1-ticks", "2050"]
                    .into_iter()
                    .map(str::to_owned)
            )
            .is_err()
        );
    }
    #[test]
    fn mobile_assist_admits_only_its_separate_maximum_in_either_argument_order() {
        for args in [
            [
                "--g1-ticks",
                "2050",
                "--scene",
                "g1_mobile_assist_diagnostic",
            ],
            [
                "--scene",
                "g1_mobile_assist_diagnostic",
                "--g1-ticks",
                "2050",
            ],
        ] {
            assert!(super::parse_arguments(args.into_iter().map(str::to_owned)).is_ok());
        }
        for ticks in ["0", "200", "400", "1000", "1500", "2051"] {
            assert!(
                super::parse_arguments(
                    [
                        "--scene",
                        "g1_mobile_assist_diagnostic",
                        "--g1-ticks",
                        ticks
                    ]
                    .into_iter()
                    .map(str::to_owned)
                )
                .is_err()
            );
        }
    }
    use super::*;

    #[test]
    fn cli_rejects_missing_values_and_unknown_options() {
        assert!(parse_arguments(["--robot".to_owned()].into_iter()).is_err());
        assert!(parse_arguments(["--unknown".to_owned()].into_iter()).is_err());
        assert!(parse_arguments(["--frames".to_owned(), "0".to_owned()].into_iter()).is_err());
    }

    #[test]
    fn continuous_mobile_release_keeps_its_own_finite_budget() {
        assert!(
            parse_arguments(
                [
                    "--scene",
                    "g1_mobile_continuous_release_diagnostic",
                    "--g1-ticks",
                    "3150"
                ]
                .map(str::to_owned)
                .into_iter()
            )
            .is_ok()
        );
        for ticks in ["200", "1000", "3151"] {
            assert!(
                parse_arguments(
                    [
                        "--scene",
                        "g1_mobile_continuous_release_diagnostic",
                        "--g1-ticks",
                        ticks
                    ]
                    .map(str::to_owned)
                    .into_iter()
                )
                .is_err()
            );
        }
    }
    #[test]
    fn waited_mobile_grasp_is_an_explicit_finite_scene() {
        assert!(
            parse_arguments(
                [
                    "--scene",
                    "g1_mobile_wait_grasp_diagnostic",
                    "--g1-ticks",
                    "1000"
                ]
                .map(str::to_owned)
                .into_iter()
            )
            .is_ok()
        );
        for ticks in ["200", "999", "1001", "3150"] {
            assert!(
                parse_arguments(
                    [
                        "--scene",
                        "g1_mobile_wait_grasp_diagnostic",
                        "--g1-ticks",
                        ticks
                    ]
                    .map(str::to_owned)
                    .into_iter()
                )
                .is_err()
            );
        }
    }

    #[test]
    fn static_visual_grasp_has_its_distinct_exact_tick_budget() {
        let parse = |ticks: &str| {
            parse_arguments(
                [
                    "--scene",
                    "g1_static_visual_grasp_diagnostic",
                    "--g1-ticks",
                    ticks,
                ]
                .map(str::to_owned)
                .into_iter(),
            )
        };
        assert!(parse("140").is_ok());
        for ticks in ["0", "60", "80", "139", "141", "380"] {
            assert!(parse(ticks).is_err());
        }
    }
    #[test]
    fn static_visual_transfer_requires_its_distinct_exact_budget() {
        for scene in [
            "g1_static_visual_transfer_diagnostic",
            "g1_static_visual_transfer_auxiliary_diagnostic",
            "g1_static_visual_transfer_placement_diagnostic",
        ] {
            let parse = |ticks: &str| {
                parse_arguments(
                    ["--scene", scene, "--g1-ticks", ticks]
                        .map(str::to_owned)
                        .into_iter(),
                )
            };
            assert!(parse("390").is_ok());
            for ticks in ["0", "60", "140", "380", "389", "391"] {
                assert!(parse(ticks).is_err());
            }
        }
    }

    #[test]
    fn memory_static_placement_budget_stays_in_its_own_scene() {
        for args in [
            [
                "--scene",
                "g1_static_memory_place_diagnostic",
                "--g1-ticks",
                "715",
            ],
            [
                "--g1-ticks",
                "715",
                "--scene",
                "g1_static_memory_place_diagnostic",
            ],
        ] {
            assert!(parse_arguments(args.map(str::to_owned).into_iter()).is_ok());
        }
        for ticks in ["0", "140", "390", "714", "716"] {
            assert!(
                parse_arguments(
                    [
                        "--scene",
                        "g1_static_memory_place_diagnostic",
                        "--g1-ticks",
                        ticks
                    ]
                    .map(str::to_owned)
                    .into_iter()
                )
                .is_err()
            );
        }
        for scene in [
            "g1_camera_diagnostic",
            "g1_static_visual_transfer_diagnostic",
            "g1_task_lab",
        ] {
            assert!(
                parse_arguments(
                    ["--scene", scene, "--g1-ticks", "715"]
                        .map(str::to_owned)
                        .into_iter()
                )
                .is_err()
            );
        }
    }

    #[test]
    fn static_observation_withdrawal_has_a_separate_exact_budget() {
        assert!(
            parse_arguments(
                [
                    "--scene",
                    "g1_static_memory_place_observe_diagnostic",
                    "--g1-ticks",
                    "840"
                ]
                .map(str::to_owned)
                .into_iter()
            )
            .is_ok()
        );
        for ticks in ["715", "839", "841"] {
            assert!(
                parse_arguments(
                    [
                        "--scene",
                        "g1_static_memory_place_observe_diagnostic",
                        "--g1-ticks",
                        ticks
                    ]
                    .map(str::to_owned)
                    .into_iter()
                )
                .is_err()
            );
        }
        assert!(
            parse_arguments(
                [
                    "--scene",
                    "g1_static_memory_place_diagnostic",
                    "--g1-ticks",
                    "840"
                ]
                .map(str::to_owned)
                .into_iter()
            )
            .is_err()
        );
    }

    #[test]
    fn longer_mobile_budget_cannot_escape_its_scene_or_depend_on_argument_order() {
        for ticks in ["1000", "1500"] {
            for args in [
                ["--g1-ticks", ticks, "--scene", "g1_mobile_carry_diagnostic"],
                ["--scene", "g1_mobile_carry_diagnostic", "--g1-ticks", ticks],
            ] {
                assert_eq!(
                    parse_arguments(args.map(str::to_owned).into_iter())
                        .unwrap()
                        .unwrap()
                        .g1_ticks,
                    Some(ticks.parse().unwrap())
                );
            }
        }
        for args in [
            ["--scene", "g1_camera_diagnostic", "--g1-ticks", "1000"],
            ["--scene", "g1_task_lab", "--g1-ticks", "1000"],
            [
                "--scene",
                "g1_mobile_carry_diagnostic",
                "--g1-ticks",
                "1001",
            ],
            ["--scene", "g1_mobile_carry_diagnostic", "--g1-ticks", "400"],
        ] {
            assert!(parse_arguments(args.map(str::to_owned).into_iter()).is_err());
        }
    }

    #[test]
    fn goose_cli_defaults_gpu_grains_on_and_accepts_opt_out() {
        let def = super::parse_arguments(
            ["--robot", "goose", "--scene", "jolt_playground"]
                .into_iter()
                .map(String::from),
        )
        .unwrap()
        .unwrap();
        assert!(!def.no_gpu_grains, "GPU grains must default ON for --robot goose");

        let on = super::parse_arguments(
            [
                "--robot",
                "goose",
                "--scene",
                "windpass_earthworks",
                "--gpu-grains",
                "--variant",
                "heavy",
                "--topology",
                "single",
            ]
            .into_iter()
            .map(String::from),
        )
        .unwrap()
        .unwrap();
        assert!(!on.no_gpu_grains);
        assert_eq!(on.variant.as_deref(), Some("heavy"));
        assert_eq!(on.topology.as_deref(), Some("single"));

        let off = super::parse_arguments(
            [
                "--robot",
                "goose",
                "--scene",
                "jolt_playground",
                "--no-gpu-grains",
                "--demo-earthworks",
            ]
            .into_iter()
            .map(String::from),
        )
        .unwrap()
        .unwrap();
        assert!(off.no_gpu_grains);
        assert!(off.demo_earthworks);
        assert!(!def.demo_earthworks);
    }
}
