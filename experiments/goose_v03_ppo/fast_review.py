"""Bounded, restartable CPU-only development review of published fast checkpoints."""
from __future__ import annotations
import fcntl, hashlib, json, os, signal, subprocess, sys, time, traceback
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'Bevy_Sim2Sim/artifacts/goose_v03r3_ppo_20261202'
FAST=BASE/'fast_gpu_20261203'; OUT=FAST/'native_dev'
REFERENCE=BASE/'direct_ppo_20261202/v02_walk_method_r3'

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def write(path,data):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n');os.replace(temp,path)

def publication(kind,n):
    folder=FAST/kind;name=f'{n:05d}';receipt=folder/f'policy_{name}.json'
    if not receipt.exists():return None
    try:
        r=json.loads(receipt.read_text()); actor=folder/r['actor'];pt=folder/r['checkpoint']
        if r['checkpoint_update']!=n or not actor.is_file() or not pt.is_file() or sha(actor)!=r['actor_sha256'] or sha(pt)!=r['checkpoint_sha256']:raise ValueError('publication identity mismatch')
        return {'update':n,'onnx_path':str(actor.resolve()),'onnx_sha256':r['actor_sha256'],
                'pt_path':str(pt.resolve()),'pt_sha256':r['checkpoint_sha256'],
                'receipt_path':str(receipt.resolve()),'receipt_sha256':sha(receipt)}
    except Exception as e:
        print('INVALID_PUBLICATION',kind,n,repr(e),flush=True);return None

def baseline():
    actor=REFERENCE/'actor_01300.onnx';pt=REFERENCE/'update_01300.pt';receipt=REFERENCE/'policy_01300.json'
    r=json.loads(receipt.read_text())
    if sha(actor)!=r['actor_sha256'] or sha(pt)!=r['checkpoint_sha256']:raise ValueError('baseline hash mismatch')
    return {'update':1300,'onnx_path':str(actor.resolve()),'onnx_sha256':sha(actor),'pt_path':str(pt.resolve()),'pt_sha256':sha(pt),'receipt_path':str(receipt.resolve()),'receipt_sha256':sha(receipt),'source':'q1300_baseline'}

def campaign_status():
    path=FAST/'campaign_state.json'
    try:
        value=json.loads(path.read_text())
        return value.get('status') or (value.get('event') or {}).get('status')
    except (OSError,ValueError,AttributeError):return None

def evaluate(label,kind,actor,profile='quick',walk=None,case=None,scene=None):
    folder=OUT/label
    if (folder/'summary.json').is_file():
        summary=json.loads((folder/'summary.json').read_text())
        key='walk' if kind=='walk' else 'run'
        if summary['actors'][key]['sha256']!=actor['onnx_sha256']:raise ValueError('existing evaluation actor changed')
        return folder/'summary.json'
    # A failed/interrupted attempt remains inspectable; never overwrite it.
    if folder.exists():
        folder.rename(OUT/(label+'_interrupted_'+str(time.time_ns())))
    cmd=[sys.executable,'-m','experiments.goose_v03_ppo.fast_native_eval',f'--{kind}-actor',actor['onnx_path'],'--out',str(folder),'--profile',profile,'--workers','2']
    if kind=='run' and walk:cmd+=['--walk-actor',walk['onnx_path'],'--only','run']
    if case:cmd+=['--cases',case]
    if scene:cmd+=['--scenes',scene]
    if profile=='quick' and 'q00025' in label:cmd+=['--media']
    print('BEGIN',label,flush=True)
    proc=subprocess.Popen(cmd,cwd=ROOT,start_new_session=True)
    began=time.monotonic()
    while proc.poll() is None:
        status=campaign_status()
        if (OUT/'STOP_REVIEW').exists() or status in ('paused','failed') or time.monotonic()-began>1500:
            os.killpg(proc.pid,signal.SIGTERM)
            try: proc.wait(timeout=10)
            except subprocess.TimeoutExpired: os.killpg(proc.pid,signal.SIGKILL);proc.wait()
            raise RuntimeError(f'evaluation interrupted: {label} status={status}')
        time.sleep(2)
    if proc.returncode or not (folder/'summary.json').exists():raise RuntimeError(f'evaluation failed: {label} exit={proc.returncode}')
    print('DONE',label,flush=True)
    return folder/'summary.json'

def score(path, reference):
    x=json.loads(path.read_text()); b=json.loads(reference.read_text())
    by=lambda data:{r['command']:r for r in data['cases']}
    rows=by(x); base=by(b)
    if len(rows)!=6 or set(rows)!=set(base) or any(r.get('error') or not r.get('trace_sha256') or 'motion' not in r or 'stop' not in r or 'safety' not in r for r in rows.values()):raise ValueError('incomplete quick evidence')
    safe=sum(r['safety']['pass'] for r in rows.values()); base_safe=sum(r['safety']['pass'] for r in base.values())
    if safe<base_safe:
        return False,(-1,-1,-1e9,-1e9),{'safety_passed':safe,'baseline_safety_passed':base_safe,'eligible':False,'reason':'physical safety below baseline; incomplete phases are not speed scores'}
    r=rows['forward_04']; motion=r['motion']; contacts=motion.get('walking_support') or {}
    feet={event['foot'] for event in contacts.get('events',[])}
    v=motion.get('steady_command_frame_xy_m_s')
    bv=base['forward_04']['motion'].get('steady_command_frame_xy_m_s')
    eligible=bool(safe>=base_safe and feet=={'left','right'} and v is not None and bv is not None and abs(v[0]-.4)<=abs(bv[0]-.4)+.05)
    errors=[]
    for row in rows.values():
        m=row['motion']; linear=m.get('linear_error_m_s'); angular=m.get('angular_error_rad_s')
        if linear is None or angular is None:raise ValueError('missing tracking error')
        errors.extend((max(0.,linear/.05-1.), max(0.,angular/.10-1.)))
    rank=(sum(r['pass'] for r in rows.values()),sum(r['stop']['pass'] for r in rows.values()),-max(errors),-sum(errors)/len(errors))
    return eligible,rank,{'safety_passed':safe,'baseline_safety_passed':base_safe,'forward_04_contacts':sorted(feet),'forward_04_command_frame_m_s':v,'baseline_forward_04_command_frame_m_s':bv,'formal_forward_04_error_limit_m_s':.05,'rank':rank}

def selection_row(pub,path,reason,details):
    return {'checkpoint':pub['pt_path'],'actor':pub['onnx_path'],'checkpoint_sha256':pub['pt_sha256'],
            'actor_sha256':pub['onnx_sha256'],'native_report':str(path.resolve()),'skill':'walk',
            'reason':reason,'publication_receipt':pub['receipt_path'],'publication_receipt_sha256':pub['receipt_sha256'],
            'update':pub['update'],'comparison':details,'scope':'development quick selection; not qualification'}

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'fast_review.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    started=time.monotonic();last_progress=started
    ref=baseline();ref_path=evaluate('review_baseline_q1300_v2','walk',ref)
    _,best_rank,details=score(ref_path,ref_path)
    selection=selection_row(ref,ref_path,'verified q1300 development baseline',details)
    if (OUT/'selection.json').exists():
        old=json.loads((OUT/'selection.json').read_text())
        if old.get('actor') and Path(old['actor']).is_file() and sha(Path(old['actor']))==old['actor_sha256'] and Path(old['native_report']).is_file():
            ok,rank,_=score(Path(old['native_report']),ref_path)
            if ok and rank>=best_rank: selection,best_rank=old,rank
    write(OUT/'selection.json',selection)
    failed=set()
    while time.monotonic()-started<10800 and time.monotonic()-last_progress<2700:
        if (OUT/'STOP_REVIEW').exists():print('STOP_REQUESTED',flush=True);break
        progress=False
        for kind in ('walk','run'):
            for n in [25,50,100]+[n for n in range(25,326,25) if n not in (25,50,100)]:
                if campaign_status() in ('paused','failed') or (OUT/'STOP_REVIEW').exists():break
                pub=publication(kind,n)
                if pub is None:continue
                label=f'review_{kind}_q{n:05d}_v2_quick';marker=OUT/(label+'.done.json')
                if label in failed:continue
                if marker.exists() and json.loads(marker.read_text()).get('scored'):
                    if kind=='walk':
                        stored=json.loads(marker.read_text()); oldpath=Path(stored['summary_path'])
                        eligible,rank,details=score(oldpath,ref_path)
                        if eligible and rank>best_rank:
                            selection=selection_row(pub,oldpath,'eligible and improved quick ranking versus incumbent',details);best_rank=rank;write(OUT/'selection.json',selection)
                    continue
                try:
                    path=evaluate(label,kind,pub,walk={'onnx_path':selection['actor']} if kind=='run' else None)
                    report=json.loads(path.read_text());required=6 if kind=='walk' else 4
                    if len(report['cases'])!=required or any('error' in r or 'safety' not in r for r in report['cases']):raise ValueError('incomplete or erroneous review; not scored')
                    details={}
                    if kind=='walk':
                        eligible,rank,details=score(path,ref_path)
                        if eligible and rank>best_rank:
                            selection=selection_row(pub,path,'eligible and improved quick ranking versus incumbent',details);best_rank=rank
                    write(marker,{'publication':pub,'summary_path':str(path),'comparison':details,'scored':True,'scope':'development'})
                    write(OUT/'selection.json',selection);progress=True;last_progress=time.monotonic()
                    print('RECEIPT',kind,n,str(path),flush=True)
                except Exception as exc:
                    write(OUT/(label+'.error.json'),{'error':str(exc),'traceback':traceback.format_exc()});print('REVIEW_ERROR',label,repr(exc),flush=True)
                    # Failures are not scores; retry only after service restart.
                    write(marker,{'error':str(exc),'scored':False,'publication':pub});failed.add(label)
            # Both walk and run are independent development screens.
        baseline_full=OUT/'review_walk_q00100_v2_full.done.json'
        walk_final=(OUT/'review_walk_q00325_v2_quick.done.json').exists() and json.loads((OUT/'review_walk_q00325_v2_quick.done.json').read_text()).get('scored')
        chosen_n=selection['update'] if walk_final else 100
        full_n=100 if not baseline_full.exists() else chosen_n
        full_marker=OUT/f'review_walk_q{full_n:05d}_v2_full.done.json'
        pub=(ref if full_n==1300 else publication('walk',full_n))
        pending=any(publication(k,n) and not (OUT/f'review_{k}_q{n:05d}_v2_quick.done.json').exists() for k in ('walk','run') for n in range(25,326,25))
        if pub and not pending and campaign_status() not in ('paused','failed') and not full_marker.exists():
            chunks=[(case,scene) for case in ('light_cold','light_hot','heavy_cold','heavy_hot') for scene in ('flat','train-mild-0','train-moderate-0')]
            for case,scene in chunks:
                label=f'review_walk_q{full_n:05d}_full_{case}_{scene}'
                marker=OUT/(label+'.done.json')
                if marker.exists() and json.loads(marker.read_text()).get('scored'):continue
                if label in failed:break
                try:
                    path=evaluate(label,'walk',pub,profile='full',case=case,scene=scene)
                    report=json.loads(path.read_text())
                    if len(report['cases'])!=6 or any('error' in r or 'safety' not in r for r in report['cases']):raise ValueError('incomplete development chunk')
                    write(marker,{'publication':pub,'summary_path':str(path),'scored':True});last_progress=time.monotonic();progress=True
                except Exception as exc:
                    write(OUT/(label+'.error.json'),{'publication':pub,'error':str(exc),'scored':False});print('FULL_ERROR',repr(exc),flush=True);failed.add(label)
                break
            else:
                reports=[json.loads((OUT/f'review_walk_q{full_n:05d}_full_{case}_{scene}/summary.json').read_text()) for case,scene in chunks]
                rows=[row for report in reports for row in report['cases']]
                path=OUT/f'review_walk_q{full_n:05d}_v2_full_summary.json'
                write(path,{'scope':'72 independent original-stand development screens; not qualification','actor':pub,'cases':rows,'attempted':len(rows),'passed':sum(row['pass'] for row in rows)})
                write(full_marker,{'publication':pub,'summary_path':str(path),'scored':True});last_progress=time.monotonic();progress=True
        status=campaign_status()
        if status in ('paused','failed') or (status in ('complete','budget_complete') and (not pub or full_marker.exists() or any(x.startswith(f'review_walk_q{full_n:05d}_full_') for x in failed))):print('CAMPAIGN_STOP',status,flush=True);break
        if all((OUT/f'review_{k}_q00325_v2_quick.done.json').exists() and json.loads((OUT/f'review_{k}_q00325_v2_quick.done.json').read_text()).get('scored') for k in ('walk','run')) and (not pub or full_marker.exists() or any(x.startswith(f'review_walk_q{full_n:05d}_full_') for x in failed)):print('BOTH_325_REVIEWED',flush=True);break
        if not progress:time.sleep(15)
    print('REVIEW_STOPPED',flush=True)

if __name__=='__main__':main()
