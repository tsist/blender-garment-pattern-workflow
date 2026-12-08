"""Horizontal measurements on an evaluated avatar, in garment world millimetres."""

import keyword
from copy import deepcopy
from dataclasses import dataclass
from functools import cached_property
from unicodedata import normalize

import bpy
from bpy.app.handlers import persistent
import numpy as np

from . import api, avatar_reference, expressions, live_cloth, section_geometry


@dataclass
class _Mesh:
    key: tuple
    vertices: np.ndarray
    triangles: np.ndarray
    signature: str
    low: np.ndarray
    high: np.ndarray
    epsilon: float

    @cached_property
    def connections(self):
        """Dual-graph links and the Z interval of each shared edge, independent of any station."""
        ends = np.roll(self.triangles, -1, axis=1)
        low_id = np.minimum(self.triangles, ends).ravel().astype(np.int64)
        high_id = np.maximum(self.triangles, ends).ravel()
        keys = low_id * len(self.vertices) + high_id
        order = np.argsort(keys)
        paired = keys[order[:-1]] == keys[order[1:]]
        side, opposite = order[:-1][paired], order[1:][paired]
        za = self.vertices[low_id[side], 2]
        zb = self.vertices[high_id[side], 2]
        return (side // 3, opposite // 3, np.minimum(za, zb), np.maximum(za, zb))

    def section(self, pick, *, include_source=False, ambiguity_mm=0.):
        z = pick[2]
        subset = self.triangles[(self.low <= z + self.epsilon) & (self.high >= z - self.epsilon)]
        if not len(subset):
            raise ValueError('该高度未与人台相交。')
        return section_geometry.horizontal_loop(self.vertices, subset, pick, include_source=include_source,
                                                ambiguity_mm=ambiguity_mm)


_mesh = None


@persistent
def clear_preview(*_):
    global _mesh
    _mesh = None


@persistent
def dependency_update(scene, depsgraph):
    # This includes dependent rigs, drivers, shape keys, Geometry Nodes and pose changes.
    # Discarding on unrelated evaluated changes is conservative and leaves commit independent.
    if _mesh is not None and _mesh.key[0] == scene.session_uid and next(iter(depsgraph.updates), None) is not None:
        clear_preview()


def _geometry(scene, reference, *, fresh):
    global _mesh
    try:
        if reference is None or scene.objects.get(reference.name) != reference:
            raise ValueError('人台已移除或不在当前场景，请重新选择人台。')
        if reference.mode == 'EDIT':
            raise ValueError('请先完成人台网格编辑并切回对象模式，再量取截面。')
        selected = getattr(getattr(scene, 'gpw_place', None), 'reference', None)
        if selected is not None and selected != reference:
            raise ValueError('当前人台与量测对象不一致，请重新选择并预览。')
        layer = bpy.context.view_layer if bpy.context.scene == scene else scene.view_layers[0]
        with bpy.context.temp_override(scene=scene, view_layer=layer):
            graph = bpy.context.evaluated_depsgraph_get()
            key = (scene.session_uid, layer.as_pointer(), graph.as_pointer(), reference.session_uid, scene.frame_current_final)
            if not fresh and _mesh is not None and _mesh.key == key:
                return _mesh
            matrix, points, triangles, digest = avatar_reference.evaluated_mesh(scene, reference)
    except ReferenceError as exc:
        raise ValueError('原人台已移除，请重新选择人台并预览。') from exc
    world_mm = (points @ matrix[:3, :3].T + matrix[:3, 3]) * 1000.
    if not np.isfinite(world_mm).all():
        raise ValueError('人台含有无效世界坐标，请修复人台后重新量取。')
    z = world_mm[:, 2][triangles]
    mesh = _Mesh(key, world_mm, triangles, digest.hex(), z.min(axis=1), z.max(axis=1),
                 16 * float(np.spacing(np.max(np.abs(z)))))
    if dependency_update in bpy.app.handlers.depsgraph_update_post:
        _mesh = mesh
    return mesh


def _nearest(section, anchor, *, unique=False):
    loop = np.asarray(section['points_mm'], dtype=float)
    start = loop[:, :2]
    edge = np.roll(start, -1, axis=0) - start
    delta = np.asarray(anchor[:2]) - start
    squared_lengths = np.einsum('ij,ij->i', edge, edge)
    along = np.einsum('ij,ij->i', delta, edge)
    fractions = np.clip(np.divide(along, squared_lengths, out=np.zeros_like(along), where=squared_lengths > 0), 0., 1.)
    locations = start + fractions[:, None] * edge
    distances = np.linalg.norm(locations - anchor[:2], axis=1)
    i = np.argmin(distances)
    if unique:
        tied = locations[np.abs(distances-distances[i]) <= 1e-8]
        if np.any(np.linalg.norm(tied-locations[i], axis=1) > .0001):
            raise ValueError('指定高度上有多个等距落点，请重新选择锚点或高度。')
    return [*map(float, locations[i]), float(loop[i, 2])], float(distances[i])


def _check_continuation(mesh, start_height, end_height, origin, destination):
    # Follow shared edges strictly inside the slab. A connection through shoulders
    # or the crotch outside the selected height interval cannot connect two limbs.
    low, high = sorted((start_height, end_height))
    face_ids = np.flatnonzero((mesh.high > low) & (mesh.low < high))
    if not len(face_ids):
        raise ValueError('两个高度间没有连续的人台表面。')
    face_a, face_b, edge_low, edge_high = mesh.connections
    inner = (edge_high > low) & (edge_low < high)
    a, b = face_a[inner], face_b[inner]
    labels = np.arange(len(mesh.triangles))
    while True:
        left, right = labels[a], labels[b]
        differs = left != right
        if not np.any(differs):
            break
        left, right = left[differs], right[differs]
        np.minimum.at(labels, np.maximum(left, right), np.minimum(left, right))
        labels = labels[labels]
    first, second, third = mesh.triangles[face_ids].T
    def contains(vertex):
        return (first == vertex) | (second == vertex) | (third == vertex)
    def components(edge):
        u, v = edge
        mask = contains(u)
        if u != v:
            mask &= contains(v)
        return set(labels[face_ids[mask]].tolist())
    common = components(origin['source_edge']) & components(destination['source_edge'])
    if len(common) != 1:
        raise ValueError('指定高度落在另一肢体、独立外壳或断开的表面，请换高度或重新拾取。')
    for edge in (*origin['other_edges'], *destination['other_edges']):
        if common.intersection(components(edge)):
            raise ValueError('两个高度间截面发生分叉或汇合，无法唯一跟随原部位，请在目标部位重新拾取。')


def _observation(scene, reference, pick, *, height=None, expected_geometry=None, fresh=False):
    mesh = _geometry(scene, reference, fresh=fresh)
    if expected_geometry is not None and expected_geometry != mesh.signature:
        raise ValueError('人台求值几何或世界变换已改变，请重新预览。')
    try:
        x, y, z = pick
        anchor = [expressions.number(v) for v in (x, y, z)]
    except (TypeError, ValueError) as exc:
        raise ValueError('请选择一个有效的人台表面点，世界坐标使用三个有限毫米数。') from exc
    section = mesh.section(anchor, include_source=height is not None)
    _, distance = _nearest(section, anchor)
    # Viewport ray hits are single precision in Blender world units. Never
    # interpret an arbitrary point inside or outside the ring as a surface hit.
    tolerance_mm = min(.1, max(.01, 4. * float(np.spacing(np.float32(max(1., *map(abs, anchor)))))))
    if distance > tolerance_mm:
        raise ValueError('拾取点未落在人台截线上，请点击人台表面或检查世界毫米坐标。')
    evidence = {}
    target = anchor
    if height is not None:
        height = expressions.number(height)
        evidence = {'verified_surface_pick_mm': anchor, 'requested_height_mm': height}
        if height != anchor[2]:
            dest = mesh.section([*anchor[:2], height], include_source=True, ambiguity_mm=.0001)
            _check_continuation(mesh, anchor[2], height, section, dest)
            section = dest
        target, _ = _nearest(section, anchor, unique=True)
    return {
        'type': 'HORIZONTAL_CIRCUMFERENCE', 'unit': 'mm', 'coordinate_space': 'WORLD',
        'reference_name': reference.name, 'geometry_signature': mesh.signature,
        'pick_mm': target, 'points_mm': [list(point) for point in section['points_mm']],
        'length_mm': section['length_mm'], **evidence,
    }


def preview(scene, reference, pick_world_mm):
    """Observe one closed section without changing the document or collision settings."""
    observation = _observation(scene, reference, pick_world_mm)
    return _proof(scene, reference, observation)


def preview_at_height(scene, reference, verified_surface_pick_mm, height_mm):
    """Follow the picked surface to an explicit world-Z height, retaining both positions."""
    height = expressions.number(height_mm)
    observation = _observation(scene, reference, verified_surface_pick_mm, height=height)
    return _proof(scene, reference, observation)


def _proof(scene, reference, observation):
    raw, _ = api._entry(scene)
    selected = getattr(getattr(scene, 'gpw_place', None), 'reference', None)
    return dict(observation, revision=raw['revision'], document_signature=api._signature(raw),
                scene_uid=scene.session_uid, reference_uid=reference.session_uid,
                selected_reference_uid=selected.session_uid if selected else None)


def _name(value):
    if (not isinstance(value, str) or not value.isidentifier() or keyword.iskeyword(value)
            or normalize('NFKC', value) != value):
        raise ValueError('请用可作为纸样公式变量的名称，如「腰围」或 waist。')
    expressions.parameters({value: 1.})
    return value


def stage(scene, raw, action):
    """Validate against live geometry inside the same transaction that re-evaluates paper."""
    if not isinstance(action, dict) or set(action) != {'preview', 'name', 'replace'}:
        raise ValueError('人台围度请求无效，请重新预览。')
    name = _name(action['name'])
    replace = action['replace']
    if not isinstance(replace, bool):
        raise ValueError('替换同名量测须明确选择。')
    proof = action['preview']
    if not isinstance(proof, dict) or not isinstance(proof.get('reference_name'), str):
        raise ValueError('请先从当前人台预览截面。')
    reference = scene.objects.get(proof['reference_name'])
    if reference is None or reference.session_uid != proof.get('reference_uid') or scene.session_uid != proof.get('scene_uid'):
        raise ValueError('人台或场景已更换，请重新预览。')
    selected = getattr(getattr(scene, 'gpw_place', None), 'reference', None)
    if (selected.session_uid if selected else None) != proof.get('selected_reference_uid'):
        raise ValueError('已换选人台，请重新预览。')
    if ('requested_height_mm' in proof) != ('verified_surface_pick_mm' in proof):
        raise ValueError('指定高度的原始拾取依据不完整，请重新预览。')
    height = expressions.number(proof['requested_height_mm']) if 'requested_height_mm' in proof else None
    observation = _observation(scene, reference, proof.get('verified_surface_pick_mm', proof.get('pick_mm')),
                               height=height, expected_geometry=proof.get('geometry_signature'), fresh=True)
    if any(observation[key] != proof.get(key) for key in observation):
        raise ValueError('人台几何或截面读数已改变，请重新预览。')
    params = raw['params']
    prior = raw['body_measurements'].get(name)
    # The original receipt permits an immediate retry after a lost response.
    receipt = api._signature([name, replace, proof.get('document_signature'), proof.get('revision'),
                              proof.get('scene_uid'), proof.get('reference_uid'), proof.get('selected_reference_uid'),
                              observation])
    if (prior and prior.get('receipt') == receipt and raw['revision'] == proof['revision'] + 1
            and params.get(name) == prior['length_mm']):
        return name, prior
    if raw['revision'] != proof.get('revision') or api._signature(raw) != proof.get('document_signature'):
        raise ValueError('预览之后纸样已经改变，请重新预览截面。')
    if live_cloth.state(scene) == live_cloth.RUNNING:
        raise ValueError('请先暂停模拟，再确认会驱动纸样的量体尺寸。')
    if prior is None and name in params:
        raise ValueError(f'尺寸「{name}」已有数值或公式，请使用新的量测名称。')
    if prior is not None:
        if not replace:
            raise ValueError(f'已有同名量测「{name}」，请明确选择替换。')
        if params.get(name) != prior['length_mm']:
            raise ValueError(f'尺寸「{name}」已被手动修改，请使用新的量测名称。')
    return name, dict(observation, name=name, receipt=receipt)


def commit(scene, reference, preview, name, *, actor='agent', replace=False):
    """Confirm a measured parameter and its evidence in a single paper revision."""
    try:
        if (reference is None or not isinstance(preview, dict)
                or reference.session_uid != preview.get('reference_uid')
                or reference.name != preview.get('reference_name')):
            raise ValueError('确认的人台与预览不一致，请重新预览。')
    except ReferenceError as exc:
        raise ValueError('人台已移除，请重新选择并预览。') from exc
    action = {'preview': preview, 'name': name, 'replace': replace}
    result = api.commit(scene, {'body_section': action}, actor=actor)
    return dict(result, measurement=deepcopy(api.view(scene)['body_measurements'][name]))
