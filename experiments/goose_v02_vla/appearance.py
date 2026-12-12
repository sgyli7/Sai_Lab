"""Attach the source007 v7 theme as non-colliding, massless MuJoCo visuals."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

THEME = Path('/home/ethan/Projects/Sai_Rotbots/artifacts/goose_v0_2/virtual_theme_20261115_revision_007/goose_theme_source007_v7')
SOURCE = Path(__file__).resolve().parents[2] / 'Bevy_Sim2Sim/artifacts/goose_v02_source007_training_handoff_20261110/bundle'


def insert_appearance(xml_root: ET.Element, bundle: Path | None = None) -> int:
    """Attach theme parts to matching source body frames, preserving local pose.

    Theme materials use the sky palette; MuJoCo's renderer is not a PBR material
    implementation. Asset identities and the original source model are checked.
    """
    del bundle
    manifest = json.loads((THEME / 'theme_manifest.json').read_text())
    digest = hashlib.sha256((SOURCE / 'robot.xml').read_bytes()).hexdigest()
    if digest != manifest['physics']['model_sha256']:
        raise ValueError('theme source physics identity mismatch')
    source = ET.parse(SOURCE / 'robot.xml').getroot()
    source_bodies = {b.get('name'): b for b in source.findall('.//body')}
    targets = {b.get('name'): b for b in xml_root.findall('.//body')}
    # Local body frames must agree with the original source007; torso root pose
    # may be positioned by the scene and therefore is intentionally exempt.
    for name, body in source_bodies.items():
        if name not in targets:
            raise ValueError(f'missing theme owner body: {name}')
        if name != 'torso':
            for key, default in (('pos','0 0 0'), ('quat','1 0 0 0')):
                left = [float(x) for x in body.get(key,default).split()]
                right = [float(x) for x in targets[name].get(key,default).split()]
                if len(left) != len(right) or any(abs(a-b)>1e-9 for a,b in zip(left,right)):
                    raise ValueError(f'theme body frame mismatch: {name} {key}')
    asset = xml_root.find('asset')
    if asset is None:
        asset = ET.Element('asset'); xml_root.insert(0, asset)
    palette = manifest['variants'][manifest['default_variant']]['materials']
    meshes = {}
    for i, part in enumerate(manifest['parts']):
        file = THEME / part['mesh']
        if part['mesh'] not in meshes:
            if hashlib.sha256(file.read_bytes()).hexdigest() != part['mesh_sha256']:
                raise ValueError(f'theme mesh checksum mismatch: {file}')
            mesh_name = f'theme_mesh_{len(meshes)}'
            ET.SubElement(asset, 'mesh', {'name': mesh_name, 'file': str(file), 'maxhullvert': '-1'})
            meshes[part['mesh']] = mesh_name
        color = palette[part['material_role']]['srgb']
        ET.SubElement(targets[part['owner']], 'geom', {
            'name': f'theme_part_{i}', 'type':'mesh', 'mesh': meshes[part['mesh']],
            'pos': ' '.join(map(str,part['local_position_m'])),
            'quat': ' '.join(map(str,part['local_quaternion_wxyz'])),
            'rgba': ' '.join(map(str,color)), 'contype':'0', 'conaffinity':'0',
            'mass':'0', 'group':'2'})
    return len(manifest['parts'])
