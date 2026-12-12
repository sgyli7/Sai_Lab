"""Regression checks for real terrain and commanded-segment selection."""

from copy import deepcopy
import json

from .round1 import Round, assess_reports, candidate_key, score, warm_start_eligible


FLAT_TERRAIN = [("stand", None), ("walk", None), ("walk", "heldout-mild-0")]


def report(mode, scene="flat", *, passes=True, upright=1., speed=(.4, 0.), whole_speed=0.):
    data = {
        "mode": mode,
        "scene": {"id": scene},
        "sample_count": 2000,
        "safety": {"pass": True},
        "diagnostics": {"forward_m_s": whole_speed, "lateral_m_s": 0.,
                        "min_torso_upright": upright, "max_forbidden_force_n": 0.},
        mode: {"pass": passes},
        "stop": {"pass": True},
    }
    if mode == "walk" and speed is not None:
        data["walk"]["actual_velocity_m_s"] = list(speed)
    if mode == "walk":
        data["walk"]["walking_support"] = {"pass": True}
    if mode == "run":
        data["run"].update(sustained_flight=True, speed_m_s=.70)
    if scene != "flat":
        data["rough_supported_physics_steps_during_motion"] = 400
    return data


def test_rough_participates_and_worst_walk_precedes_stand():
    good_stand = report("stand")
    poor_stand = report("stand", passes=False, upright=.985)
    flat = report("walk")
    weak_rough = report("walk", "heldout-mild-0", passes=False, speed=(.1, .02))
    better_rough = report("walk", "heldout-mild-0", speed=(.35, 0.))
    weak = assess_reports("walk", FLAT_TERRAIN, [good_stand, flat, weak_rough])
    better = assess_reports("walk", FLAT_TERRAIN, [poor_stand, flat, better_rough])

    assert not weak["development_screen"]  # Flat stand and walk both pass.
    assert not better["development_screen"]  # Stand still participates.
    assert candidate_key(better) > candidate_key(weak)
    assert better["behavior_progress"] > weak["behavior_progress"]
    assert assess_reports("walk", FLAT_TERRAIN, [good_stand, flat, better_rough])["development_screen"]


def test_walk_rank_uses_command_velocity_and_refuses_missing_data():
    better = report("walk", speed=(.39, .005), whole_speed=.03)
    worse = report("walk", speed=(.1, .10), whole_speed=.40)
    missed = report("walk", speed=None, whole_speed=.40)
    assert score(better)[1] > score(worse)[1]
    assert score(missed) == (False, None)
    missing_pair = assess_reports("walk", FLAT_TERRAIN, [
        report("stand"), better, report("walk", "heldout-mild-0", speed=None)])
    assert not missing_pair["selection_eligible"]
    aligned = report("walk", speed=(.39, 0.))
    assert score(aligned)[1] > score(better)[1]


def test_restore_old_active_lineage_from_reports_without_rewriting_history(tmp_path):
    def saved(update, walking_speed):
        paths = []
        for index, (mode, scene) in enumerate(FLAT_TERRAIN):
            path = tmp_path / f"{update}_{index}.json"
            path.write_text(json.dumps(report(mode, scene or "flat", passes=False, speed=(walking_speed, 0.))))
            paths.append(str(path))
        return dict(stage="walk", update=update, checkpoint=str(tmp_path / f"update_{update:06d}.pt"),
                    reports=paths, development_screen=False, rank=[[True], [True], [True]])

    previous = saved(25, .10)
    later = saved(125, .35)
    run = Round.__new__(Round)
    run.state = {"history": [previous, later]}
    run.terrain = {"evaluate": "heldout-mild-0"}
    run.directory = lambda stage: tmp_path
    untouched = deepcopy(run.state["history"])
    record = {"best": previous, "behavior_progress": [[999]], "stale": 2}
    run.restore_ranking("walk", ("stand", "walk"), record)
    assert record["best"]["update"] == 125
    assert record["stale"] == 0
    assert run.state["history"] == untouched


def test_missing_gait_and_rough_load_evidence_do_not_promote(tmp_path):
    walking = report("walk", "heldout-mild-0")
    assert score(walking)[0]
    walking["rough_supported_physics_steps_during_motion"] = 0
    assert not score(walking)[0]
    del walking["rough_supported_physics_steps_during_motion"]
    gate, rank = score(walking)
    assert not gate and rank is not None
    old = report("walk")
    del old["walk"]["walking_support"]
    assert score(old) == (False, score(report("walk"))[1])
    path = tmp_path / "old_report.json"
    path.write_text(json.dumps(old))
    assert not warm_start_eligible({"reports": [str(path)], "development_screen": True,
                                    "rank": [[True]]}, allow_safe_regression=True)

    running = report("run")
    assert score(running)[0]
    running["run"]["sustained_flight"] = False
    assert not score(running)[0]
    del running["run"]["sustained_flight"]
    assert score(running) == (False, score(report("run"))[1])
