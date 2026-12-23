#!/usr/bin/env python3
import fcntl, json, os, pathlib, subprocess, sys

lock_p = pathlib.Path("/tmp/r3e_fix.lock")
ok_p = pathlib.Path("/tmp/standup_fixtures_r3e.ok")
fail_p = pathlib.Path("/tmp/standup_fixtures_r3e.fail")
npz_p = pathlib.Path("/tmp/standup_fixtures_r3e.npz")
json_p = pathlib.Path("/tmp/standup_fixtures_r3e.json")

with open(lock_p, "w") as lf:
    fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
    if fail_p.is_file():
        print("[FIXTURES-R3E] FAILED PREVIOUSLY", flush=True)
        sys.exit(3)
    if not ok_p.is_file():
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        rc = subprocess.call(
            [sys.executable, "-u", "-m", "experiments.goose_v03_ppo.v3.standup.fixtures",
             "--out", str(npz_p), "--variant", "r3e", "--seed", "17", "--workers", "4"],
            env=env,
        )
        if rc != 0 or not json_p.is_file():
            fail_p.write_text(f"rc={rc}\n")
            print(f"[FIXTURES-R3E] GEN FAILED rc={rc}", flush=True)
            sys.exit(rc or 1)
        d = json.loads(json_p.read_text())
        bc = d.get("by_category", {})
        print("[FIXTURES-R3E] by_category =", json.dumps(bc, sort_keys=True), flush=True)
        v = bc.get("slope_15deg_wide", 0)
        n = int(v["count"]) if isinstance(v, dict) else int(v)
        print(f"[FIXTURES-R3E] slope_15deg_wide={n} (gate >= 250)", flush=True)
        if n < 250:
            fail_p.write_text(f"slope_15deg_wide={n} < 250\n")
            sys.exit(3)
        ok_p.write_text(f"slope_15deg_wide={n}\n")
    else:
        print("[FIXTURES-R3E] Reusing verified /tmp/standup_fixtures_r3e.npz:", ok_p.read_text().strip(), flush=True)
