"""Render two evaluated hop arcs from the original 5 ms contact trace, without interpolation."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .plant import PHYSICS_DT, XML_SHA, digest, write_json
from .terrain import load_terrain_model

WIDTH, HEIGHT = 448, 336
COLORS = ((50, 190, 236), (250, 147, 65))


def select_events(report):
    events = [e for e in report['hop_events'] if not e.get('duplicate_support_pair', False)]
    streaks, streak = [], []
    gap = report['limits']['max_interhop_gap_s']
    for e in events:
        if streak and (not e['pass'] or e['air_start_s'] - streak[-1]['air_start_s'] > gap):
            streaks.append(streak); streak = []
        if e['pass']:
            streak.append(e)
    if streak:
        streaks.append(streak)
    longest = max(streaks, key=len, default=[])
    if len(longest) >= 2:
        return longest[:2], 'first two accepted events within longest consecutive accepted streak', len(longest)
    accepted = [e for e in events if e['pass']]
    if len(accepted) < 2:
        raise ValueError('At least two individually accepted hop events are required')
    return accepted[:2], 'first two individually accepted events; intervening hops may not pass', len(longest)


def render(case, output, slowdown=8):
    case, output = Path(case), Path(output)
    report_path, trace_path = case/'metrics.json', case/'trace.npz'
    report = json.loads(report_path.read_text())
    chosen, selection, streak_len = select_events(report)
    mass, scene = report['mass'], report['scene']
    if report.get('official_robot_xml_sha256') != XML_SHA[mass]:
        raise ValueError('Report official robot XML identity differs from current pinned model')
    with np.load(trace_path, allow_pickle=False) as a:
        t = a['contact_time']; poses = a['pre_qpos']; force = a['foot_force']; clearance = a['clearance']
        if not (len(t) == len(poses) == len(force) == len(clearance)):
            raise ValueError('Trace solve input pose and contact channels are not aligned')
        if len(t) < 2 or not np.allclose(np.diff(t), PHYSICS_DT, atol=1e-8, rtol=0):
            raise ValueError('Expected a continuous native 5 ms contact trace')
        start = chosen[0]['double_support_before_s'] - .20
        end = chosen[-1]['double_support_after_s'] + .16
        lo = max(0, int(np.searchsorted(t, start, side='left')))
        hi = min(len(t), int(np.searchsorted(t, end, side='right')))
        t, poses, force, clearance = (x[lo:hi].copy() for x in (t, poses, force, clearance))
    model = load_terrain_model(mass, scene)
    if scene != 'flat':
        model.stat.extent = 1.4
    model.vis.map.znear = .002
    count = 0
    for g in range(model.ngeom):
        body = model.body(int(model.geom_bodyid[g])).name or ''
        name = model.geom(g).name or ''
        if not model.geom_bodyid[g] or name.startswith('vis_'):
            continue
        count += 1
        model.geom_group[g] = 3
        if 'ankle' in body:
            model.geom_rgba[g] = [*[v/255 for v in COLORS[0 if body.startswith('left') else 1]], 1.]
        else:
            model.geom_rgba[g] = (.34, .40, .48, 1.)
    if count != 45:
        raise ValueError(f'Expected 45 official robot collision geoms, got {count}')
    options = mujoco.MjvOption(); options.geomgroup[:] = 0; options.geomgroup[[0, 3]] = 1
    cameras = []
    for az in (90, 143):
        camera = mujoco.MjvCamera(); camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.azimuth, camera.elevation, camera.distance = az, -8, .70
        cameras.append(camera)
    data = mujoco.MjData(model)
    feet = [model.site(f'{side}_foot_center').id for side in ('left', 'right')]
    renderer = mujoco.Renderer(model, height=HEIGHT, width=WIDTH)
    font = ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', 17)
    output.mkdir(parents=True, exist_ok=True)
    video = output/f'feet_native_200hz_{slowdown}xslow.mp4'
    fps = round(1/(PHYSICS_DT*slowdown))
    command = ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
               '-s', f'{2*WIDTH}x{HEIGHT+94}', '-r', str(fps), '-i', '-', '-an', '-c:v', 'libx264',
               '-pix_fmt', 'yuv420p', '-preset', 'veryfast', '-crf', '17', '-threads', '1', str(video)]
    encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
    first_jump = (t >= chosen[0]['air_start_s']-1e-8) & (t <= chosen[0]['air_end_sample_s']+1e-8)
    cover_time = float(t[np.argmax(np.where(first_jump, clearance.min(axis=1), -np.inf))])
    overall = '全段连续前跳达标' if report['pass'] else '全段连续前跳未达标'
    if report.get('fall'):
        overall = '整段回放中发生跌倒'
    try:
        for time, pose, load, gap in zip(t, poses, force, clearance, strict=True):
            data.qpos[:] = pose; mujoco.mj_forward(model, data)
            mid = data.site_xpos[feet].mean(axis=0); panels = []
            for camera in cameras:
                camera.lookat[:] = [mid[0], mid[1], .08]
                renderer.update_scene(data, camera=camera, scene_option=options)
                panels.append(renderer.render().copy())
            image = Image.new('RGB', (2*WIDTH, HEIGHT+94), (11, 20, 29))
            image.paste(Image.fromarray(np.concatenate(panels, axis=1)), (0, 55))
            draw = ImageDraw.Draw(image)
            in_air = bool((load <= .5).all() and (gap > 0).all())
            status = '双脚腾空' if in_air else ('双脚受力' if (load > .5).all() else '起跳或落地过渡')
            selected_air = any(e['air_start_s']-1e-8 <= time <= e['air_end_sample_s']+1e-8 for e in chosen)
            draw.text((12, 6), f'每帧 5 毫秒  |  {slowdown} 倍慢放  |  仿真 {time:.3f} 秒  |  {overall}', font=font, fill=(230, 242, 249))
            draw.text((12, 30), f'{status}  |  这一次向前跳已达标' if selected_air else status,
                      font=font, fill=(97, 240, 183) if in_air else (197, 210, 224))
            for side, x in enumerate((12, WIDTH+12)):
                draw.text((x, HEIGHT+64), f'{"左" if side == 0 else "右"}脚 受力 {load[side]:7.2f} N  净空 {gap[side]*1000:+6.2f} mm',
                          font=font, fill=COLORS[side])
            if time == cover_time:
                image.save(output/'flight_closeup.jpg', quality=94)
            encoder.stdin.write(image.tobytes())
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError('ffmpeg could not encode video')
    finally:
        renderer.close()
        if encoder.poll() is None:
            encoder.kill(); encoder.wait()
    probe = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(video), '-f', 'null', '-', '-progress', 'pipe:1', '-nostats'], capture_output=True, text=True, check=True)
    decoded = [int(line.split('=', 1)[1]) for line in probe.stdout.splitlines() if line.startswith('frame=')]
    if not decoded or decoded[-1] != len(t):
        raise ValueError('Decoded frame count differs from native source sample count')
    receipt = {'source_metrics': str(report_path.resolve()), 'metrics_sha256': digest(report_path),
               'source_trace': str(trace_path.resolve()), 'trace_sha256': digest(trace_path),
               'official_robot_xml_sha256': XML_SHA[mass], 'mass': mass, 'scene': scene,
               'source_case_pass': report['pass'], 'selection_method': selection,
               'longest_consecutive_accepted_count': streak_len, 'selected_events': chosen,
               'native_interval_s': [float(t[0]), float(t[-1]+PHYSICS_DT)],
               'sample_indices_half_open': [lo, hi], 'pose_sha256': hashlib.sha256(poses.tobytes()).hexdigest(),
               'native_dt_s': PHYSICS_DT, 'display_fps': fps, 'slowdown_factor': slowdown,
               'cover_time_s': cover_time,
               'decoded_frames': decoded[-1], 'video_duration_s': decoded[-1]/fps,
               'video_sha256': digest(video), 'robot_collision_geom_count': count,
               'frame_semantics': 'One frame per native solve: pre_qpos and same solve foot_force and signed clearance. No interpolation, resimulation, or dropped samples.'}
    write_json(output/'closeup_receipt.json', receipt)
    print(json.dumps(receipt, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', type=Path, required=True, help='Completed hop_eval case containing metrics.json and trace.npz')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--slowdown', type=int, choices=(4, 8), default=8)
    args = parser.parse_args(); render(args.case, args.output, args.slowdown)


if __name__ == '__main__':
    main()
