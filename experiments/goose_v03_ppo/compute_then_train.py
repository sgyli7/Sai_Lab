"""Run the bounded sampling benchmark once under the training line's GPU lease."""

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic


TRAINER = 'experiments.goose_v03_ppo.v02_velocity_baseline'


def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def record(path, payload):
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    with temporary.open('w') as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def benchmark(directory, checkpoint):
    run = directory.resolve()
    audit = run.parent/'compute_100m_audit'
    script = audit/'run_between_segments.sh'
    first_receipt = audit/'segment_benchmark.json'
    small = first_receipt.is_file()
    tag = 'segment_small' if small else 'segment'
    receipt = audit/f'{tag}_benchmark.json'
    budget_s = 360.
    variant_limit = 175
    if small:
        prior = json.loads(first_receipt.read_text())
        tests = prior.get('tests', [])
        if (not prior.get('same_training_checkpoint') or len(tests) != 2
                or not any('12 GiB device occupancy-delta guard reached' in Path(t['log']).read_text()
                           for t in tests if t['exit_code'])):
            return
        budget_s = min(155., 355.-sum(t['elapsed_s'] for t in tests))
        variant_limit = 75
        if budget_s < 35.:
            return
    release = json.loads((run/'policy.json').read_text())
    cp = checkpoint.resolve()
    actor = run/release['actor']
    if (cp != run/release['checkpoint'] or digest(cp) != release['checkpoint_sha256']
            or digest(actor) != release['actor_sha256']):
        raise ValueError('Benchmark expects the published checkpoint on the continuation command')
    try:
        with (audit/f'{tag}_benchmark.claim').open('x') as claim:
            claim.write(f'{now()} {cp.name}\n')
    except FileExistsError:
        return
    result = {'started':now(), 'worlds':[256,512] if small else [1024,2048,4096],
              'budget_s':budget_s, 'checkpoint':cp.name, 'checkpoint_sha256':release['checkpoint_sha256'],
              'actor':actor.name, 'actor_sha256':release['actor_sha256'], 'tests':[],
              'scope':'Dynamic flat physics comparison only. The control policy and training buffers are untouched.'}
    record(receipt,result)
    deadline = monotonic() + budget_s
    for series in ('gpu-upstream','gpu-plane'):
        budget = min(variant_limit, int(deadline-monotonic())-8)
        if budget <= 0:
            break
        unit = f'goose-r3-compute-{series}-{os.getpid()}'
        log = audit/f'{tag}_{series}.log'
        size_env = ['R3_AUDIT_WORLDS=256 512','R3_AUDIT_CONTACT=0'] if small else []
        command = ['systemd-run','--user','--wait','--collect',f'--unit={unit}',
                   f'--working-directory={Path.cwd()}', '--property=MemoryHigh=10G',
                   '--property=MemoryMax=12G','--property=MemorySwapMax=0',
                   '--property=CPUQuota=200%','--property=OOMPolicy=stop',
                   f'--property=RuntimeMaxSec={budget}','--property=TimeoutStopSec=3',
                   f'--property=StandardOutput=append:{log}',f'--property=StandardError=append:{log}',
                   '/usr/bin/env','-u','CUDA_VISIBLE_DEVICES','R3_AUDIT_BOUNDED=1',*size_env,
                   '/bin/bash',str(script),series]
        start = monotonic()
        try:
            job = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 timeout=budget+5)
            code, outcome = job.returncode, job.stdout[-1200:]
        except subprocess.TimeoutExpired:
            subprocess.run(['systemctl','--user','stop',unit],timeout=8,check=False)
            code, outcome = 124, 'Benchmark reached its wall-clock limit'
        result['tests'].append({'variant':series,'exit_code':code,'elapsed_s':monotonic()-start,
                                'systemd_result':outcome,'log':str(log)})
        record(receipt,result)
    result['finished'] = now()
    result['same_training_checkpoint'] = (digest(cp)==release['checkpoint_sha256']
                                          and digest(actor)==release['actor_sha256'])
    record(receipt,result)


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--resume',type=Path)
    args,_ = parser.parse_known_args()
    if args.resume is not None:
        try:
            benchmark(args.output,args.resume)
        except Exception as error:
            # An optional measurement has no authority over the PPO job.
            print(f'Compute benchmark ended: {type(error).__name__}: {error}',flush=True)
    os.execv(sys.executable,[sys.executable,'-u','-m',TRAINER,*sys.argv[1:]])


if __name__ == '__main__':
    main()
