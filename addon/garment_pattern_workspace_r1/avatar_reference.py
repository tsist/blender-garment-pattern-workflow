"""The selected reference as actually evaluated on the authoring scene's view layer."""
from dataclasses import dataclass
from hashlib import blake2b
import math

import bpy
from bpy.app.handlers import persistent
import numpy as np

from . import api, piece_mesh


_changes = {}


@persistent
def geometry_changed(scene, depsgraph):
    uid = scene.session_uid
    if uid not in _changes:
        return
    for update in depsgraph.updates:
        source = update.id.original
        if (update.is_updated_geometry or update.is_updated_transform) and not source.get('gpw_live_cloth_owner'):
            _changes[uid] += 1
            break


def _validate(scene, obj):
    if obj is None or obj.type != 'MESH' or scene.objects.get(obj.name) != obj:
        raise ValueError('请先选择当前场景中的一个网格作为碰撞参考物。')
    if obj.get(piece_mesh.PIECE_ID) or obj.get('gpw_live_cloth_owner'):
        raise ValueError('生成的裁片网格不能作为人台。')


def configure(scene, reference, *, enabled=True, clearance_mm=2., actor='agent'):
    """Configure the same reference, switch and millimetre field shown in the right viewport."""
    if actor not in ('ui', 'agent') or (actor == 'agent' and api.is_edit_locked(scene)):
        raise ValueError('请结束人工编辑后再由脚本设置人台碰撞。')
    if not isinstance(enabled, bool) or isinstance(clearance_mm, bool) or not math.isfinite(clearance_mm) or not .1 <= clearance_mm <= 20.:
        raise ValueError('请使用碰撞开关和 0.1 至 20 mm 的有限留距。')
    if reference is not None or enabled:
        _validate(scene, reference)
    settings = scene.gpw_place
    settings.reference = reference
    settings.avatar_clearance_mm = clearance_mm
    settings.avatar_collision_enabled = enabled
    scene.update_tag()
    if not bpy.app.background and bpy.ops.ed.undo_push.poll():
        bpy.ops.ed.undo_push(message='服装打板 · 人台碰撞')
    return dict(reference=reference.name if reference else None, enabled=enabled, clearance_mm=clearance_mm)


@dataclass
class Snapshot:
    signature: tuple
    surface: object
    checked_revision: int


def unchanged(scene, saved):
    """Flush pending edits before comparing; re-hash only after scene geometry updates."""
    settings = getattr(scene, 'gpw_place', None)
    if settings is None or not settings.avatar_collision_enabled:
        return saved is None
    ref = settings.reference
    if saved is None or ref is None or saved.signature[:2] != (ref.session_uid, settings.avatar_clearance_mm):
        return False
    if bpy.context.scene == scene:
        bpy.context.evaluated_depsgraph_get()
        rev = _changes.get(scene.session_uid)
        if rev is not None and rev == saved.checked_revision:
            return True
    if capture(scene, signature_only=True) != saved.signature:
        return False
    saved.checked_revision = _changes.get(scene.session_uid, -1)
    return True


class MotionTopology:
    """Keep the starting triangles while Blender deforms the same polygon loops."""

    def __init__(self, triangles):
        self.triangles = triangles
        self.loops = None
        self.owners = None

    def fixed_triangles(self, mesh, points, evaluated):
        polygon_spans = np.empty((2, len(mesh.polygons)), dtype=np.int32)
        mesh.polygons.foreach_get('loop_start', polygon_spans[0])
        mesh.polygons.foreach_get('loop_total', polygon_spans[1])
        vertex_loops = np.empty(len(mesh.loops), dtype=np.int32)
        mesh.loops.foreach_get('vertex_index', vertex_loops)
        if self.loops is None:
            if not np.array_equal(evaluated, self.triangles):
                raise ValueError('动作首帧与碰撞人台的三角索引不一致。')
            self.loops = polygon_spans, vertex_loops
            self.owners = np.empty(len(evaluated), dtype=np.int32)
            mesh.loop_triangles.foreach_get('polygon_index', self.owners)
            return self.triangles
        if not all(np.array_equal(a, b) for a, b in zip(self.loops, (polygon_spans, vertex_loops), strict=True)):
            raise ValueError('动作中人台的多边形或顶点顺序已改变。')
        if not np.array_equal(evaluated, self.triangles):
            owners = np.empty(len(evaluated), dtype=np.int32)
            mesh.loop_triangles.foreach_get('polygon_index', owners)
            if not np.array_equal(owners, self.owners):
                raise ValueError('动作中人台的碰撞三角面归属已改变。')
            changed = np.any(evaluated != self.triangles, axis=1)
            faces = owners[changed]
            if np.any(polygon_spans[1, faces] != 4):
                raise ValueError('动作中只有四边面允许沿用首帧的三角划分。')
            normals = np.empty((len(mesh.polygons), 3), dtype=np.float32)
            mesh.polygons.foreach_get('normal', normals.ravel())
            a, b, c = points[self.triangles[changed]].astype(float).transpose(1, 0, 2)
            alignment = np.einsum('ij,ij->i', np.cross(b - a, c - a), normals[faces])
            if not np.all(alignment > 0.):
                raise ValueError('动作中人台有四边面翻折或塌陷，首帧三角划分已失效。')
        return self.triangles


def evaluated_mesh(scene, obj, *, motion_topology=None):
    """Read one coherent snapshot of the evaluated local mesh and world transform."""
    _validate(scene, obj)
    layer = bpy.context.view_layer if bpy.context.scene == scene else scene.view_layers[0]
    with bpy.context.temp_override(scene=scene, view_layer=layer):
        evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        mesh = evaluated.data
        mesh.calc_loop_triangles()
        points = np.empty((len(mesh.vertices), 3), dtype=np.float32)
        triangles = np.empty((len(mesh.loop_triangles), 3), dtype=np.int32)
        if not len(triangles):
            raise ValueError('参考物没有可用于碰撞的三角面。')
        mesh.vertices.foreach_get('co', points.ravel())
        mesh.loop_triangles.foreach_get('vertices', triangles.ravel())
        if motion_topology is not None:
            triangles = motion_topology.fixed_triangles(mesh, points, triangles)
        matrix = np.array(evaluated.matrix_world, dtype=float, order='C')
    digest = blake2b(digest_size=16)
    for array in (matrix, points, triangles):
        digest.update(array)
    return matrix, points, triangles, digest.digest()


def capture(scene, *, signature_only=False):
    """Hash evaluated coordinates and topology; display visibility is independent."""
    settings = getattr(scene, 'gpw_place', None)
    if settings is None or not settings.avatar_collision_enabled:
        return None
    obj = scene.gpw_place.reference
    matrix, points, triangles, digest = evaluated_mesh(scene, obj)
    clearance = scene.gpw_place.avatar_clearance_mm
    signature = (obj.session_uid, clearance, digest)
    if signature_only:
        return signature
    from .avatar_surface import Surface
    world = np.einsum('ij,kj->ki', matrix[:3,:3], points) + matrix[:3,3]
    if not np.isfinite(world).all():
        raise ValueError('人台包含无效的世界坐标，无法开始碰撞。')
    surface = Surface(world, triangles, clearance)
    return Snapshot(signature, surface, _changes.setdefault(scene.session_uid, 0))
