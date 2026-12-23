"""End-to-end Colab GPU runner for Phase 1B Goose V3 12-Terrain Perceptive Locomotion."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex

from ..abi import v3_artifacts_root
from ..common.colab_runner import run_colab_v3_job
from ..common.ppo_v3 import V3_PPO_ARCHS
from .task import LOCO_ACTION_GAIN, LOCO_KNEE_BEND, LOCO_PHASE_HZ

LOCO_COLAB_PIPELINE_STAGES: tuple[str, ...] = ("legacy", "oracle_teacher", "student_dagger", "teacher_student")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--worker", default="loco_v3")
    ap.add_argument("--run-name", default="loco_v3_s7")
    ap.add_argument("--stage", choices=("train", "polish"), default="train")
    ap.add_argument("--pipeline-stage", choices=LOCO_COLAB_PIPELINE_STAGES, default="legacy")
    ap.add_argument("--arch", choices=V3_PPO_ARCHS, default="perceptive_conv2d")
    ap.add_argument("--parallel-lanes", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--tiers", nargs="+", default=["G4", "H100", "A100", "L4", "T4"])
    ap.add_argument("--num-envs", type=int, default=4096)
    ap.add_argument("--t4-num-envs", type=int, default=2048)
    ap.add_argument("--updates", type=int, default=1200)
    ap.add_argument("--t4-updates", type=int, default=1000)
    ap.add_argument("--teacher-updates", type=int, default=1000)
    ap.add_argument("--student-updates", type=int, default=800)
    ap.add_argument("--num-mini-batches", type=int, default=4)
    ap.add_argument("--max-micro-batch", type=int, default=4096)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--eval-seed", type=int, default=9001)
    ap.add_argument("--eval-workers", type=int, default=6)
    ap.add_argument("--action-gain", type=float, default=LOCO_ACTION_GAIN)
    ap.add_argument("--knee-bend", type=float, default=LOCO_KNEE_BEND)
    ap.add_argument("--phase-hz", type=float, default=LOCO_PHASE_HZ)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--init-weights", type=Path, default=None)
    ap.add_argument("--teacher-ckpt", type=Path, default=None)
    ap.add_argument("--dagger-coef-start", type=float, default=None)
    ap.add_argument("--dagger-coef-end", type=float, default=None)
    ap.add_argument("--dagger-decay-updates", type=int, default=200)
    ap.add_argument("--critic-warmup", type=int, default=None)
    ap.add_argument("--init-curr-level", type=float, default=None)
    ap.add_argument("--init-std", type=float, default=None)
    ap.add_argument("--min-std", type=float, default=None)
    ap.add_argument("--max-std", type=float, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--episode-s", type=float, default=12.0)
    ap.add_argument("--blind-dropout", type=float, default=None)
    ap.add_argument("--height-noise-std", type=float, default=None)
    ap.add_argument("--patch-mask-prob", type=float, default=None)
    ap.add_argument("--actor-scan-init-scale", type=float, default=None)
    ap.add_argument("--actor-scan-weight-decay", type=float, default=1e-4)
    ap.add_argument("--use-symmetry", action="store_true")
    ap.add_argument("--symmetry-coeff", type=float, default=0.20)
    ap.add_argument("--max-runtime-s", type=float, default=6300.0)
    ap.add_argument("--render-videos", action="store_true")
    ap.add_argument("--output-dir", type=Path, default=None)
    return ap


def build_loco_colab_cmds(args: argparse.Namespace) -> tuple[dict[str, Path], list[str]]:
    """Build local upload manifest & shell commands for standalone or chained Teacher->Student Colab run."""
    local_inputs: dict[str, Path] = {}
    if args.resume is not None and args.init_weights is not None:
        raise ValueError("Specify at most one of --resume or --init-weights")
    if args.resume is not None:
        local_inputs["resume.pt"] = args.resume
    if args.init_weights is not None:
        local_inputs["init_weights.pt"] = args.init_weights
    if args.teacher_ckpt is not None:
        local_inputs["teacher_ckpt.pt"] = args.teacher_ckpt

    shared_flags = [
        f"--episode-s {float(args.episode_s)}",
        f"--action-gain {float(args.action_gain)}",
        f"--knee-bend {float(args.knee_bend)}",
        f"--phase-hz {float(args.phase_hz)}",
        f"--num-mini-batches {int(args.num_mini_batches)}",
        f"--max-micro-batch {int(args.max_micro_batch)}",
    ]
    if args.no_amp:
        shared_flags.append("--no-amp")
    if args.parallel_lanes is True:
        shared_flags.append("--parallel-lanes")
    elif args.parallel_lanes is False:
        shared_flags.append("--no-parallel-lanes")
    if args.init_curr_level is not None:
        shared_flags.append(f"--init-curr-level {float(args.init_curr_level)}")
    if args.min_std is not None:
        shared_flags.append(f"--min-std {float(args.min_std)}")
    if args.actor_scan_init_scale is not None:
        shared_flags.append(f"--actor-scan-init-scale {float(args.actor_scan_init_scale)}")
    if args.use_symmetry:
        shared_flags.append("--use-symmetry")
        shared_flags.append(f"--symmetry-coeff {float(args.symmetry_coeff)}")
    shared_str = " ".join(shared_flags)

    opt_flags: list[str] = []
    if args.init_std is not None:
        opt_flags.append(f"--init-std {float(args.init_std)}")
    if args.max_std is not None:
        opt_flags.append(f"--max-std {float(args.max_std)}")
    if args.lr is not None:
        opt_flags.append(f"--lr {float(args.lr)}")
    common_str = " ".join(s for s in (shared_str, " ".join(opt_flags)) if s)

    dagger_flags = [f"--dagger-decay-updates {int(args.dagger_decay_updates)}"]
    if args.dagger_coef_start is not None:
        dagger_flags.append(f"--dagger-coef-start {float(args.dagger_coef_start)}")
    if args.dagger_coef_end is not None:
        dagger_flags.append(f"--dagger-coef-end {float(args.dagger_coef_end)}")
    if args.blind_dropout is not None:
        dagger_flags.append(f"--blind-dropout {float(args.blind_dropout)}")
    if args.height_noise_std is not None:
        dagger_flags.append(f"--height-noise-std {float(args.height_noise_std)}")
    if args.patch_mask_prob is not None:
        dagger_flags.append(f"--patch-mask-prob {float(args.patch_mask_prob)}")
    dagger_str = " ".join(dagger_flags)

    select_py = """
import json, shutil
from pathlib import Path
out = Path('/content/v3_out')
def score(eval_p: Path):
    if not eval_p.is_file():
        return (-1.0, -1.0, -999.0)
    d = json.loads(eval_p.read_text())['overall']
    return (float(d.get('strict_pass_rate', 0.0)), float(d.get('functional_pass_rate', 0.0)), -float(d.get('mean_vel_rmse_mps', 9.9)))
s_fin = score(out / 'eval_final.json')
s_best = score(out / 'eval_best.json')
use_best = (out / 'best_actor.onnx').is_file() and s_best > s_fin
winner_onnx = out / ('best_actor.onnx' if use_best else 'actor.onnx')
winner_policy = out / ('best_policy_v3.json' if use_best else 'policy_v3.json')
winner_eval = out / ('eval_best.json' if use_best else 'eval_final.json')
for src, dst in [(winner_onnx, out / 'locomotion_v3.onnx'), (winner_policy, out / 'policy_v3.json'), (winner_eval, out / 'eval_locomotion_v3.json')]:
    if src.is_file() and src.resolve() != dst.resolve():
        shutil.copyfile(src, dst)
print(json.dumps({'winner': winner_onnx.name, 'score_best': s_best, 'score_final': s_fin}, indent=2))
"""

    provisional_py = """
import shutil
from pathlib import Path
out = Path('/content/v3_out')
use_best = __ALLOW_BEST__ and (out / 'best_actor.onnx').is_file()
src_onnx = out / ('best_actor.onnx' if use_best else 'actor.onnx')
src_pol = out / ('best_policy_v3.json' if use_best else 'policy_v3.json')
for src, dst in [(src_onnx, out / 'locomotion_v3.onnx'), (src_pol, out / 'policy_v3.json')]:
    if src.is_file() and src.resolve() != dst.resolve():
        shutil.copyfile(src, dst)
print(f'[PROVISIONAL-CANDIDATE] copied {src_onnx.name} -> locomotion_v3.onnx (48-trial CPU eval deferred to local host)')
""".replace("__ALLOW_BEST__", "False" if args.stage == "polish" else "True")

    cmds = [
        f'NUM_ENVS={int(args.num_envs)}; UPDATES={int(args.updates)}',
        f'if [ "${{V3_ACTIVE_TIER:-}}" = "T4" ]; then if [ {int(args.t4_num_envs)} -lt "$NUM_ENVS" ]; then NUM_ENVS={int(args.t4_num_envs)}; fi; if [ {int(args.t4_updates)} -lt "$UPDATES" ]; then UPDATES={int(args.t4_updates)}; fi; fi',
        f'EVAL_W=$(nproc || echo 2); if [ "$EVAL_W" -gt {int(args.eval_workers)} ]; then EVAL_W={int(args.eval_workers)}; fi',
        'echo "[COLAB-SIZING] tier=${V3_ACTIVE_TIER:-unknown} num_envs=$NUM_ENVS updates=$UPDATES eval_workers=$EVAL_W"',
    ]

    if args.pipeline_stage == "teacher_student":
        teacher_flags = [shared_str, "--actor-scan-weight-decay 0.0", "--blind-dropout 0.0"]
        if args.init_weights is not None:
            t_cw = int(args.critic_warmup) if args.critic_warmup is not None else 20
            t_init_std = float(args.init_std) if args.init_std is not None else 0.13
            t_min_std = float(args.min_std) if args.min_std is not None else 0.040
            t_max_std = float(args.max_std) if args.max_std is not None else 0.24
            t_lr = float(args.lr) if args.lr is not None else 2.2e-4
            teacher_flags.extend(
                [
                    "--init-weights /content/v3_in/init_weights.pt",
                    f"--critic-warmup {t_cw}",
                    f"--init-std {t_init_std}",
                    f"--max-std {t_max_std}",
                    f"--lr {t_lr}",
                ]
            )
            if args.min_std is None:
                teacher_flags.append(f"--min-std {t_min_std}")
        else:
            if args.critic_warmup is not None and int(args.critic_warmup) > 0:
                teacher_flags.append(f"--critic-warmup {int(args.critic_warmup)}")
            if opt_flags:
                teacher_flags.extend(opt_flags)
        teacher_str = " ".join(s for s in teacher_flags if s)

        student_flags = [
            shared_str,
            "--actor-scan-weight-decay 0.0",
            f"--dagger-coef-start {float(args.dagger_coef_start) if args.dagger_coef_start is not None else 1.0}",
            f"--dagger-coef-end {float(args.dagger_coef_end) if args.dagger_coef_end is not None else 0.0}",
            f"--dagger-decay-updates {int(args.dagger_decay_updates)}",
            f"--blind-dropout {float(args.blind_dropout) if args.blind_dropout is not None else 0.15}",
        ]
        if args.height_noise_std is not None:
            student_flags.append(f"--height-noise-std {float(args.height_noise_std)}")
        if args.patch_mask_prob is not None:
            student_flags.append(f"--patch-mask-prob {float(args.patch_mask_prob)}")
        student_str = " ".join(s for s in student_flags if s)

        cmds.extend(
            [
                f'TEACHER_UPDATES={int(args.teacher_updates)}; STUDENT_UPDATES={int(args.student_updates)}',
                'echo "[PIPELINE] Stage 1/2: Locomotion Oracle Teacher (foothold_conv2d, 4-lane parallel)"',
                f'"$V3_PYTHON" -u -m experiments.goose_v03_ppo.v3.locomotion.train --output "$V3_OUT/teacher" --stage {shlex.quote(args.stage)} --pipeline-stage oracle_teacher --arch foothold_conv2d --num-envs "$NUM_ENVS" --updates "$TEACHER_UPDATES" --seed {int(args.seed)} {teacher_str}',
                'TEACHER_CKPT="$V3_OUT/teacher/best_resume.pt"; if [ ! -f "$TEACHER_CKPT" ]; then TEACHER_CKPT="$V3_OUT/teacher/resume.pt"; fi',
                'echo "[PIPELINE] Stage 2/2: Locomotion Student DAgger+PPO from $TEACHER_CKPT"',
                f'"$V3_PYTHON" -u -m experiments.goose_v03_ppo.v3.locomotion.train --output "$V3_OUT" --stage {shlex.quote(args.stage)} --pipeline-stage student_dagger --arch foothold_conv2d --teacher-ckpt "$TEACHER_CKPT" --num-envs "$NUM_ENVS" --updates "$STUDENT_UPDATES" --seed {int(args.seed)} {student_str}',
            ]
        )
    else:
        extra_train = [
            f"--pipeline-stage {shlex.quote(args.pipeline_stage)}",
            f"--arch {shlex.quote(args.arch)}",
            f"--actor-scan-weight-decay {float(args.actor_scan_weight_decay)}",
            common_str,
            dagger_str,
        ]
        if args.resume is not None:
            extra_train.append("--resume /content/v3_in/resume.pt")
        if args.init_weights is not None:
            extra_train.append("--init-weights /content/v3_in/init_weights.pt")
        if args.teacher_ckpt is not None:
            extra_train.append("--teacher-ckpt /content/v3_in/teacher_ckpt.pt")
        if args.critic_warmup is not None and int(args.critic_warmup) > 0:
            extra_train.append(f"--critic-warmup {int(args.critic_warmup)}")
        extra_str = " ".join(s for s in extra_train if s)
        cmds.append(
            f'"$V3_PYTHON" -u -m experiments.goose_v03_ppo.v3.locomotion.train --output "$V3_OUT" --stage {shlex.quote(args.stage)} --num-envs "$NUM_ENVS" --updates "$UPDATES" --seed {int(args.seed)} {extra_str}'
        )

    cmds.extend(
        [
            'if [ -f "$V3_OUT/actor.onnx" ]; then "$V3_PYTHON" -u -m experiments.goose_v03_ppo.v3.common.ppo_v3 --measure-extero "$V3_OUT/actor.onnx" --mode locomotion --vx 0.45 --out "$V3_OUT/extero_sensitivity_final.json"; fi',
            'if [ -f "$V3_OUT/best_actor.onnx" ]; then "$V3_PYTHON" -u -m experiments.goose_v03_ppo.v3.common.ppo_v3 --measure-extero "$V3_OUT/best_actor.onnx" --mode locomotion --vx 0.45 --out "$V3_OUT/extero_sensitivity_best.json"; fi',
            f'if [ "$EVAL_W" -ge 4 ]; then "$V3_PYTHON" -u -m experiments.goose_v03_ppo.v3.locomotion.eval --onnx "$V3_OUT/actor.onnx" --out "$V3_OUT/eval_final.json" --seed {int(args.eval_seed)} --workers "$EVAL_W"; if [ -f "$V3_OUT/best_actor.onnx" ] && ! cmp -s "$V3_OUT/best_actor.onnx" "$V3_OUT/actor.onnx"; then "$V3_PYTHON" -u -m experiments.goose_v03_ppo.v3.locomotion.eval --onnx "$V3_OUT/best_actor.onnx" --out "$V3_OUT/eval_best.json" --seed {int(args.eval_seed)} --workers "$EVAL_W"; fi; "$V3_PYTHON" -c {shlex.quote(select_py)}; else "$V3_PYTHON" -c {shlex.quote(provisional_py)}; fi',
            'if [ -f "$V3_OUT/locomotion_v3.onnx" ]; then "$V3_PYTHON" -u -m experiments.goose_v03_ppo.v3.common.ppo_v3 --measure-extero "$V3_OUT/locomotion_v3.onnx" --mode locomotion --vx 0.45 --out "$V3_OUT/extero_sensitivity.json"; fi',
        ]
    )
    if args.render_videos:
        cmds.append(
            f'"$V3_PYTHON" -u -m experiments.goose_v03_ppo.v3.locomotion.eval --onnx "$V3_OUT/locomotion_v3.onnx" --out "$V3_OUT/videos_summary.json" --seed {int(args.eval_seed)} --workers "$EVAL_W" --videos-only --media-dir "$V3_OUT/videos"'
        )
    return local_inputs, cmds


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    out_dir = args.output_dir or (v3_artifacts_root() / "locomotion" / args.run_name)
    local_inputs, cmds = build_loco_colab_cmds(args)

    res = run_colab_v3_job(
        args.worker,
        cmds,
        out_dir,
        tiers=args.tiers,
        local_inputs=local_inputs or None,
        max_runtime_s=float(args.max_runtime_s),
        enable_egl=bool(args.render_videos),
        stop_all_sessions=False,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
