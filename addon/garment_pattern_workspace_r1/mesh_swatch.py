"""Restart the marked test swatch with a fresh native Cloth solve."""

from array import array
from math import isfinite

import bpy
from bpy.props import EnumProperty

from . import api, piece_mesh, workspace


MARKER = 'gpw_mesh_swatch'
PIECE = 'swatch'
OBJECT = '夹具 · 固定左边'
MODIFIER = '实际布料求解'
PIN = '固定左边'
_PRESETS = {'COARSE': 15.0, 'FINE': 5.0}
_registered = []


def solver_object(scene):
    return scene.objects.get(OBJECT) if scene is not None and scene.get(MARKER) == 1 else None


def _cleanup_mesh(mesh):
    if mesh is not None and not mesh.users:
        bpy.data.meshes.remove(mesh)


def _fixture(scene):
    obj = solver_object(scene)
    if obj is None or obj.type != 'MESH' or obj.library is not None or obj.data.library is not None:
        raise ValueError('找不到可编辑的「夹具 · 固定左边」，原场景没有更改。')
    if len(obj.users_scene) != 1 or scene not in obj.users_scene:
        raise ValueError('此夹具被多个场景共用，请先使用独立的小样副本。')
    references = bpy.data.user_map(subset=[obj]).get(obj, set())
    if any(not isinstance(user, (bpy.types.Collection, bpy.types.Scene)) for user in references):
        raise ValueError('夹具被其他数据引用，已保留原对象。')
    modifier = obj.modifiers.get(MODIFIER)
    if modifier is None or modifier.type != 'CLOTH' or len(obj.modifiers) != 1:
        raise ValueError('夹具须保留原来的单个「实际布料求解」布料修改器。')
    if any(group.name != PIN for group in obj.vertex_groups):
        raise ValueError('夹具增加了额外顶点组，切换拓扑前请保留带这些组的副本。')
    if len(obj.data.materials) > 1:
        raise ValueError('夹具已有多个材质槽，请保留材质分区后再操作。')
    for prop in modifier.settings.bl_rna.properties:
        field = prop.identifier
        if field.startswith('vertex_group_') and getattr(modifier.settings, field) not in {'', PIN}:
            raise ValueError('布料设置引用了无法在新拓扑上重建的顶点组。')
    return obj, modifier


def _copy_rna(source, target, *, omit=()):
    for prop in source.bl_rna.properties:
        name = prop.identifier
        if prop.is_readonly or prop.type == 'COLLECTION' or name in omit:
            continue
        value = getattr(source, name)
        setattr(target, name, tuple(value) if getattr(prop, 'is_array', False) else value)


def _pins(mesh):
    rest = mesh.attributes.get(piece_mesh.REST_ATTRIBUTE)
    if rest is None or rest.domain != 'POINT' or rest.data_type != 'FLOAT_VECTOR':
        raise ValueError('网格缺少点域纸样坐标，无法重建固定边。')
    coords = array('f', [0.0]) * (3 * len(mesh.vertices))
    rest.data.foreach_get('vector', coords)
    if not all(isfinite(value) for value in coords):
        raise ValueError('网格含无效纸样坐标。')
    pinned = [index for index, x in enumerate(coords[::3]) if abs(x) <= .0001]
    if len(pinned) < 2 or len(pinned) >= len(mesh.vertices):
        raise ValueError('纸样 x=0 没有可用固定边，已保留原夹具。')
    return pinned


def _candidate(old, previous_modifier, source):
    pinned = _pins(source.data)
    obj = old.copy()
    mesh = None
    try:
        mesh = source.data.copy()
        mesh.name = '夹具求解网格'
        if old.data.materials:
            mesh.materials.clear()
            mesh.materials.append(old.data.materials[0])
        obj.data = mesh
        obj.vertex_groups.clear()
        obj.matrix_world = source.matrix_world.copy()
        obj.modifiers.clear()
        candidate = obj.modifiers.new(MODIFIER, 'CLOTH')
        _copy_rna(previous_modifier.settings, candidate.settings, omit={'vertex_group_mass'})
        _copy_rna(previous_modifier.settings.effector_weights, candidate.settings.effector_weights)
        _copy_rna(previous_modifier.collision_settings, candidate.collision_settings)
        _copy_rna(previous_modifier, candidate, omit={'name'})
        fixed = obj.vertex_groups.new(name=PIN)
        fixed.add(pinned, 1.0, 'REPLACE')
        candidate.settings.vertex_group_mass = fixed.name
        cache, prior_cache = candidate.point_cache, previous_modifier.point_cache
        cache.frame_start = prior_cache.frame_start
        cache.frame_end = prior_cache.frame_end
        cache.frame_step = prior_cache.frame_step
        cache.use_disk_cache = False
        cache.use_external = False
        if cache.is_baked:
            raise ValueError('新布料缓存未能重置。')
        return obj
    except Exception:
        bpy.data.objects.remove(obj, do_unlink=True)
        _cleanup_mesh(mesh)
        raise


class _SourceCheckpoint:
    """Hold the original managed datablock until the independent solver is accepted."""

    def __init__(self, scene):
        self.scene = scene
        self.keys = {key: scene.get(key) for key in (piece_mesh.SCENE_KEY, piece_mesh.REQUESTS_KEY)}
        self.original = piece_mesh.object_for(scene, PIECE)
        mesh = self.original.data if self.original is not None and self.original.type == 'MESH' else None
        self.pointer = mesh.as_pointer() if mesh is not None else None
        self.backup = mesh.copy() if mesh is not None else None

    def restore(self):
        current = piece_mesh.object_for(self.scene, PIECE)
        if self.original is None and current is not None:
            mesh = current.data
            bpy.data.objects.remove(current, do_unlink=True)
            _cleanup_mesh(mesh)
        elif current is not None and self.backup is not None:
            if self.original.data.as_pointer() != self.pointer:
                updated = self.original.data
                self.original.data = self.backup
                _cleanup_mesh(updated)
            else:
                coords = array('f', [0.0]) * (3 * len(self.backup.vertices))
                self.backup.vertices.foreach_get('co', coords)
                self.original.data.vertices.foreach_set('co', coords)
                self.original.data.update()
            self.original.update_tag()
        for key, value in self.keys.items():
            if value is None:
                if key in self.scene:
                    del self.scene[key]
            elif self.scene.get(key) != value:
                self.scene[key] = value

    def close(self):
        _cleanup_mesh(self.backup)


def _exchange(context, old, new):
    scene = context.scene
    layer = context.view_layer
    old_mesh = old.data
    prev_selected, prev_active, prev_hide = old.select_get(view_layer=layer), layer.objects.active == old, old.hide_get(view_layer=layer)
    previous_name = old.name
    for collection in old.users_collection:
        collection.objects.link(new)
    layer.update()
    new.hide_set(prev_hide, view_layer=layer)
    new.select_set(prev_selected, view_layer=layer)
    if prev_active:
        layer.objects.active = new
    if context.screen and context.screen.is_animation_playing and bpy.ops.screen.animation_cancel.poll():
        bpy.ops.screen.animation_cancel(restore_frame=False)
    old.name = '布料夹具 · 待替换'
    new.name = previous_name
    try:
        scene.frame_set(new.modifiers[MODIFIER].point_cache.frame_start)
    except Exception:
        new.name = '布料夹具 · 未提交'
        old.name = previous_name
        if prev_active:
            layer.objects.active = old
        raise
    bpy.data.objects.remove(old, do_unlink=True)
    _cleanup_mesh(old_mesh)


def rebuild(context, preset):
    """Create an independent solver and start it at the latest confirmed drape pose."""
    from . import canvas, placement_ui

    scene = context.scene
    if preset not in _PRESETS:
        raise ValueError('请选择粗 15 mm 或细 5 mm。')
    original, modifier = _fixture(scene)
    if canvas.has_draft(context) or placement_ui.pending(context):
        raise ValueError('请先完成或取消未提交的纸样编辑或摆位试验。')
    if PIECE not in api.view(scene)['pieces']:
        raise ValueError('试验裁片 swatch 已失效。')
    if not scene.frame_start <= modifier.point_cache.frame_start <= scene.frame_end:
        raise ValueError('原布料缓存首帧不在场景播放范围内。')
    frame, subframe = scene.frame_current, scene.frame_subframe
    before = _SourceCheckpoint(scene)
    candidate = None
    try:
        generated, = api.generate_meshes(scene, [PIECE], _PRESETS[preset], actor='ui', push_undo=False)
        source, = api.prepare_for_simulation(scene, [PIECE], actor='ui', push_undo=False)
        if source != generated:
            raise ValueError('受管网格与模拟准备结果不一致。')
        candidate = _candidate(original, modifier, source)
        _exchange(context, original, candidate)
    except Exception:
        if candidate is not None:
            mesh = candidate.data
            bpy.data.objects.remove(candidate, do_unlink=True)
            _cleanup_mesh(mesh)
        before.restore()
        if (scene.frame_current, scene.frame_subframe) != (frame, subframe):
            scene.frame_set(frame, subframe=subframe)
        raise
    finally:
        before.close()
    canvas.redraw(context)
    return candidate


def solve_to_frame_16(context):
    scene = context.scene
    obj = solver_object(scene)
    cloth = obj.modifiers.get(MODIFIER) if obj is not None else None
    if cloth is None or cloth.type != 'CLOTH':
        raise ValueError('试验夹具没有原生布料求解。')
    start = max(scene.frame_start, cloth.point_cache.frame_start)
    if not start <= 16 <= min(scene.frame_end, cloth.point_cache.frame_end):
        raise ValueError('第 16 帧不在原生布料缓存和场景播放范围内。')
    if context.screen and context.screen.is_animation_playing and bpy.ops.screen.animation_cancel.poll():
        bpy.ops.screen.animation_cancel(restore_frame=False)
    for frame in range(start, 17):
        scene.frame_set(frame)
        context.view_layer.update()
    return obj


class GPW_OT_mesh_swatch_rebuild(bpy.types.Operator):
    bl_idname = 'gpw.mesh_swatch_rebuild'
    bl_label = '重建布片试验'
    bl_description = '按当前面料参数重建标准测试布片用于快速验算垂坠特性'
    bl_options = {'INTERNAL', 'UNDO'}

    preset: EnumProperty(items=(('COARSE', '粗 15 mm', ''), ('FINE', '细 5 mm', '')),
                         default='FINE', options={'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        return context.scene is not None and context.scene.get(MARKER) == 1

    def execute(self, context):
        try:
            rebuilt = rebuild(context, self.preset)
        except (ValueError, RuntimeError, ReferenceError, TypeError, AttributeError) as error:
            self.report({'WARNING'}, str(error))
            return {'CANCELLED'}
        self.report({'INFO'}, f'已重新准备 {len(rebuilt.data.polygons)} 个三角面，回到布料缓存首帧')
        return {'FINISHED'}


class GPW_OT_mesh_swatch_solve(bpy.types.Operator):
    bl_idname = 'gpw.mesh_swatch_solve'
    bl_label = '算到第 16 帧'
    bl_description = '将测试布片模拟推进至第 16 帧以观察软硬垂感'
    bl_options = {'INTERNAL'}

    @classmethod
    def poll(cls, context):
        return GPW_OT_mesh_swatch_rebuild.poll(context)

    def execute(self, context):
        try:
            solve_to_frame_16(context)
        except (ValueError, RuntimeError) as error:
            self.report({'WARNING'}, str(error))
            return {'CANCELLED'}
        return {'FINISHED'}


class GPW_PT_mesh_swatch(bpy.types.Panel):
    bl_idname = 'GPW_PT_mesh_swatch'
    bl_label = '布片重算试验'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = '服装打板'
    bl_order = -2

    @classmethod
    def poll(cls, context):
        return GPW_OT_mesh_swatch_rebuild.poll(context)

    def draw(self, context):
        layout = self.layout
        if workspace.role(context):
            layout.label(text='在 Layout 播放查看下垂。')
        running = solver_object(context.scene)
        if running is not None:
            spacing = piece_mesh.status(context.scene, PIECE)['spacing_mm']
            layout.label(text=f'{spacing:g} mm · {len(running.data.polygons)} 三角面')
        row = layout.row(align=True)
        row.operator(GPW_OT_mesh_swatch_rebuild.bl_idname, text='切到粗网 15 mm').preset = 'COARSE'
        row.operator(GPW_OT_mesh_swatch_rebuild.bl_idname, text='切到细网 5 mm').preset = 'FINE'
        layout.operator(GPW_OT_mesh_swatch_solve.bl_idname, icon='PLAY')


def register():
    try:
        for cls in (GPW_OT_mesh_swatch_rebuild, GPW_OT_mesh_swatch_solve, GPW_PT_mesh_swatch):
            bpy.utils.register_class(cls)
            _registered.append(cls)
    except Exception:
        unregister()
        raise


def unregister():
    while _registered:
        bpy.utils.unregister_class(_registered.pop())
