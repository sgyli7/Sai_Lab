"""End-to-end Colab GPU runner for Phase 1A Goose V3 HoST 12-Terrain StandUp."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex

from ..abi import v3_artifacts_root
from ..common.colab_runner import run_colab_v3_job


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--worker", default="standup_v3")
    ap.add_argument("--run-name", default="host_v3_s1")
    ap.add_argument("--stage", choices=("train", "polish"), default="train")
    ap.add_argument("--tiers", nargs="+", default=["L4", "A100", "G4", "T4"])
    ap.add_argument("--num-envs", type=int, default=4096)
    ap.add_argument("--t4-num-envs", type=int, default=2048)
    ap.add_argument("--updates", type=int, default=1500)
    ap.add_argument("--t4-updates", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--eval-seed", type=int, default=9001)
    ap.add_argument("--eval-workers", type=int, default=8)
    ap.add_argument("--max-pull-n", type=float, default=85.0)
    ap.add_argument("--action-gain", type=float, default=0.28)
    ap.add_argument("--init-weights", type=Path, default=None)
    ap.add_argument("--critic-warmup", type=int, default=0)
    ap.add_argument("--init-curr-level", type=float, default=0.0)
    ap.add_argument("--disable-pull", action="store_true")
    ap.add_argument("--fixtures", type=Path, default=None)
    ap.add_argument("--init-std", type=float, default=None)
    ap.add_argument("--min-std", type=float, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--episode-s", type=float, default=10.0)
    ap.add_argument("--actor-scan-init-scale", type=float, default=0.05)
    ap.add_argument("--actor-scan-weight-decay", type=float, default=1e-4)
    ap.add_argument("--use-symmetry", action="store_true")
    ap.add_argument("--symmetry-coeff", type=float, default=0.25)
    ap.add_argument("--max-runtime-s", type=float, default=5400.0)
    ap.add_argument("--render-videos", action="store_true")
    ap.add_argument("--output-dir", type=Path, default=None)
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    out_dir = args.output_dir or (v3_artifacts_root() / "standup" / args.run_name)

    local_inputs: dict[str, Path] = {}
    if args.fixtures is not None:
        local_inputs["standup_fixtures_v3.npz"] = args.fixtures
    if args.init_weights is not None:
        local_inputs["init_weights.pt"] = args.init_weights

    fix_arg = "/content/v3_in/standup_fixtures_v3.npz" if args.fixtures is not None else "$V3_OUT/standup_fixtures_v3.npz"
    extra_train = []
    if args.init_weights is not None:
        extra_train.append("--init-weights /content/v3_in/init_weights.pt")
    if int(args.critic_warmup) > 0:
        extra_train.append(f"--critic-warmup {int(args.critic_warmup)}")
    if float(args.init_curr_level) > 0.0:
        extra_train.append(f"--init-curr-level {float(args.init_curr_level)}")
    if args.disable_pull:
        extra_train.append("--disable-pull")
    if args.init_std is not None:
        extra_train.append(f"--init-std {float(args.init_std)}")
    if args.min_std is not None:
        extra_train.append(f"--min-std {float(args.min_std)}")
    if args.lr is not None:
        extra_train.append(f"--lr {float(args.lr)}")
    extra_train.append(f"--episode-s {float(args.episode_s)}")
    if args.actor_scan_init_scale is not None:
        extra_train.append(f"--actor-scan-init-scale {float(args.actor_scan_init_scale)}")
    if float(args.actor_scan_weight_decay) > 0.0:
        extra_train.append(f"--actor-scan-weight-decay {float(args.actor_scan_weight_decay)}")
    if args.use_symmetry:
        extra_train.append("--use-symmetry")
        extra_train.append(f"--symmetry-coeff {float(args.symmetry_coeff)}")
    extra_str = " ".join(extra_train)

    select_py = """
import hashlib, json, shutil
from pathlib import Path
out = Path('/content/v3_out')
def score(eval_p: Path):
    if not eval_p.is_file():
        return (-1.0, -1.0, -999.0)
    d = json.loads(eval_p.read_text())['overall']
    return (float(d.get('strict_pass_rate', 0.0)), float(d.get('functional_stand_rate', 0.0)), float(d.get('hb_ok_rate', 0.0)))
s_fin = score(out / 'eval_final.json')
s_best = score(out / 'eval_best.json')
use_best = (out / 'best_actor.onnx').is_file() and s_best > s_fin
winner_onnx = out / ('best_actor.onnx' if use_best else 'actor.onnx')
winner_policy = out / ('best_policy_v3.json' if use_best else 'policy_v3.json')
winner_eval = out / ('eval_best.json' if use_best else 'eval_final.json')
for src, dst in [(winner_onnx, out / 'standup_v3.onnx'), (winner_policy, out / 'policy_v3.json'), (winner_eval, out / 'eval_standup_v3.json')]:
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
for src, dst in [(src_onnx, out / 'standup_v3.onnx'), (src_pol, out / 'policy_v3.json')]:
    if src.is_file() and src.resolve() != dst.resolve():
        shutil.copyfile(src, dst)
print(f'[PROVISIONAL-CANDIDATE] copied {src_onnx.name} -> standup_v3.onnx (240-trial CPU eval deferred to local host)')
""".replace("__ALLOW_BEST__", "False" if args.stage == "polish" else "True")

    cmds = [
        f'NUM_ENVS={int(args.num_envs)}; UPDATES={int(args.updates)}',
        f'if [ "${{V3_ACTIVE_TIER:-}}" = "T4" ]; then if [ {int(args.t4_num_envs)} -lt "$NUM_ENVS" ]; then NUM_ENVS={int(args.t4_num_envs)}; fi; if [ {int(args.t4_updates)} -lt "$UPDATES" ]; then UPDATES={int(args.t4_updates)}; fi; fi',
        f'EVAL_W=$(nproc || echo 2); if [ "$EVAL_W" -gt {int(args.eval_workers)} ]; then EVAL_W={int(args.eval_workers)}; fi',
        'echo "[COLAB-SIZING] tier=${V3_ACTIVE_TIER:-unknown} num_envs=$NUM_ENVS updates=$UPDATES eval_workers=$EVAL_W"',
        f'if [ ! -f {fix_arg} ]; then "$V3_PYTHON" -u -m experiments.goose_v03_ppo.v3.standup.fixtures --out {fix_arg} --seed {int(args.seed)} --workers "$EVAL_W"; fi',
        f'"$V3_PYTHON" -u -m experiments.goose_v03_ppo.v3.standup.train --output "$V3_OUT" --fixtures {fix_arg} --stage {shlex.quote(args.stage)} --num-envs "$NUM_ENVS" --updates "$UPDATES" --seed {int(args.seed)} --max-pull-n {float(args.max_pull_n)} --action-gain {float(args.action_gain)} --fixture-workers "$EVAL_W" {extra_str}',
        f'if [ "$EVAL_W" -ge 4 ]; then "$V3_PYTHON" -u -m experiments.goose_v03_ppo.v3.standup.eval --onnx "$V3_OUT/actor.onnx" --out "$V3_OUT/eval_final.json" --seed {int(args.eval_seed)} --workers "$EVAL_W"; if [ -f "$V3_OUT/best_actor.onnx" ] && ! cmp -s "$V3_OUT/best_actor.onnx" "$V3_OUT/actor.onnx"; then "$V3_PYTHON" -u -m experiments.goose_v03_ppo.v3.standup.eval --onnx "$V3_OUT/best_actor.onnx" --out "$V3_OUT/eval_best.json" --seed {int(args.eval_seed)} --workers "$EVAL_W"; fi; "$V3_PYTHON" -c {shlex.quote(select_py)}; else "$V3_PYTHON" -c {shlex.quote(provisional_py)}; fi',
    ]
    if args.render_videos:
        cmds.append(
            f'"$V3_PYTHON" -u -m experiments.goose_v03_ppo.v3.standup.eval --onnx "$V3_OUT/standup_v3.onnx" --out "$V3_OUT/videos_summary.json" --seed {int(args.eval_seed)} --workers "$EVAL_W" --videos-only --media-dir "$V3_OUT/videos"'
        )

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
