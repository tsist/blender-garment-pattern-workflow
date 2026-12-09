"""Production pattern exchange in local paper millimetres."""
import os
from pathlib import Path
import tempfile

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, StringProperty
from bpy_extras.io_utils import ExportHelper, ImportHelper

from . import api, mirror_ui, workspace


def write(
    scene,
    filepath,
    piece_ids,
    *,
    overwrite,
    expected_revision,
    simplify_tol_mm=0.08,
    size_label="M",
    world_2d_layout=False,
):
    from . import production_dxf, production_geometry

    raw, document = api._entry(scene)
    if expected_revision is not None and document['revision'] != expected_revision:
        raise ValueError('选取文件期间纸样已修改，请重新打开导出并核对裁片。')
    if not filepath or Path(filepath).suffix.lower() != '.dxf':
        raise ValueError('请选择扩展名为 .dxf 的文件。')
    target = Path(bpy.path.abspath(os.fspath(filepath))).absolute()
    if target.exists() and not overwrite:
        raise FileExistsError(f'文件已存在，请另取文件名或确认替换：{target.name}')
    if piece_ids is not None:
        piece_ids = [piece_ids] if isinstance(piece_ids, str) else list(piece_ids)
    production_geometry.validate_source(raw, piece_ids)
    pieces = production_geometry.build(document, piece_ids)
    if not pieces:
        raise ValueError('没有可导出的裁片。')
    for piece in pieces:
        src = document['pieces'].get(piece['id'])
        if src and 'layout' in src:
            piece['layout'] = list(src['layout'])
    data = production_dxf.encode(
        pieces,
        simplify_tol_mm=float(simplify_tol_mm),
        size_label=str(size_label or "M"),
        world_2d_layout=bool(world_2d_layout),
    )
    # Keep an existing drawing intact when formatting or saving fails.
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, suffix='.tmp', prefix='.gpw-', delete=False) as f:
            temp = Path(f.name)
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        if overwrite:
            os.replace(temp, target)
        elif os.name == 'nt':
            os.rename(temp, target)
        else:
            os.link(temp, target)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    return {'file': str(target), 'unit': 'mm', 'revision': document['revision'],
            'pieces': [piece['id'] for piece in pieces],
            'without_grain': [piece['name'] for piece in pieces if not piece.get('grain_set', True)]}


class GPW_OT_export_paper_dxf(bpy.types.Operator, ExportHelper):
    bl_idname = 'gpw.export_paper_dxf'
    bl_label = '导出足尺纸样'
    bl_description = '把净样、裁线和制作记号按 1∶1 毫米导出为 DXF，每片独立成块'
    filename_ext = '.dxf'
    filter_glob: StringProperty(default='*.dxf', options={'HIDDEN'})
    check_existing: BoolProperty(default=True, options={'HIDDEN'})
    scope: EnumProperty(name='导出范围', items=[
        ('ALL', '整件服装', '包含本工程的全部裁片，包括当前隐藏的片'),
        ('ACTIVE', '当前裁片', '仅导出打开窗口时选中的裁片')], default='ALL', options={'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        return bool(context.scene and context.scene.get(api.DOCUMENT_KEY))

    def invoke(self, context, event):
        if workspace._has_pending(context) or mirror_ui.current(context):
            self.report({'WARNING'}, '请先完成或取消当前预览，再导出已确认的纸样。')
            return {'CANCELLED'}
        doc = api.view(context.scene)
        if not doc['pieces']:
            self.report({'WARNING'}, '请先创建要导出的裁片。')
            return {'CANCELLED'}
        self._revision = doc['revision']
        self._scene_uid = context.scene.session_uid
        self._piece = context.scene.gpw_ui.active_id
        if not self.filepath:
            source = Path(bpy.data.filepath) if bpy.data.filepath else None
            self.filepath = str(source.with_name(source.stem+'-制作纸样.dxf') if source else Path.home()/'制作纸样.dxf')
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def draw(self, context):
        layout = self.layout
        pieces = api.view(context.scene)['pieces']
        layout.prop(self, 'scope', expand=True)
        if self.scope == 'ALL':
            detail = f'共 {len(pieces)} 片，含隐藏裁片'
        else:
            selected = pieces.get(getattr(self, '_piece', context.scene.gpw_ui.active_id))
            detail = selected['name'] if selected else '请返回二维画布选中一片'
        layout.label(text=detail)
        layout.label(text='毫米 · 1∶1 · 附 100 mm 校准尺')

    def execute(self, context):
        scene = context.scene
        try:
            if getattr(self, '_scene_uid', scene.session_uid) != scene.session_uid:
                raise ValueError('当前服装工程已切换，请重新打开导出。')
            if workspace._has_pending(context) or mirror_ui.current(context):
                raise ValueError('请先完成或取消当前预览，再导出已确认的纸样。')
            ids = None
            if self.scope == 'ACTIVE':
                pid = getattr(self, '_piece', scene.gpw_ui.active_id)
                if pid not in api.view(scene)['pieces']:
                    raise ValueError('请先在二维画布选中要导出的裁片。')
                ids = [pid]
            result = api.export_pattern_dxf(scene, self.filepath, ids,
                        overwrite=self.options.is_invoke, expected_revision=getattr(self, '_revision', None))
        except (ValueError, KeyError, OSError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        message = f'已导出 {len(result["pieces"])} 片 · {Path(result["file"]).name}'
        if result['without_grain']:
            message += f'（{len(result["without_grain"])} 片未设布纹）'
        self.report({'INFO'}, message)
        return {'FINISHED'}


def _prepare_materials_for_obj(export_objs):
    """Sync BSDF Base Color/Roughness defaults and temporarily detach procedural-only links (B-01).

    Blender's Wavefront OBJ exporter writes `Kd 0.8 0.8 0.8` whenever Principled BSDF Base Color
    is linked to a procedural Mix/Wave/Noise node tree instead of an Image Texture. Detaching
    non-image links during export while keeping the exact true dye RGBA in Base Color.default_value
    makes Blender emit the exact calibrated Kd/Pr in the companion .mtl, then restores all links.
    """
    from . import fabric_materials

    detached: list[tuple] = []
    synced_mats: list[str] = []
    seen = set()
    for ob in export_objs:
        mesh = getattr(ob, "data", None)
        if mesh is None:
            continue
        for mat in getattr(mesh, "materials", ()):
            if mat is None or mat.as_pointer() in seen:
                continue
            seen.add(mat.as_pointer())
            if not mat.use_nodes or mat.node_tree is None:
                continue
            nt = mat.node_tree
            bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bsdf is None:
                continue

            # Resolve true linear base color from GPW metadata or diffuse_color.
            true_rgba = None
            ca_hex = mat.get("gpw_color_a")
            cb_hex = mat.get("gpw_color_b")
            if ca_hex and cb_hex:
                try:
                    ca = fabric_materials.hex_rgba(str(ca_hex))
                    cb = fabric_materials.hex_rgba(str(cb_hex))
                    true_rgba = (0.5 * (ca[0] + cb[0]), 0.5 * (ca[1] + cb[1]), 0.5 * (ca[2] + cb[2]), 1.0)
                except Exception:
                    true_rgba = None
            if true_rgba is None:
                dc = tuple(float(v) for v in mat.diffuse_color)
                if len(dc) >= 3 and (abs(dc[0] - 0.8) > 1e-3 or abs(dc[1] - 0.8) > 1e-3 or abs(dc[2] - 0.8) > 1e-3):
                    true_rgba = (dc[0], dc[1], dc[2], dc[3] if len(dc) > 3 else 1.0)

            base_sock = bsdf.inputs.get("Base Color")
            if base_sock is not None:
                if true_rgba is not None:
                    base_sock.default_value = true_rgba
                    synced_mats.append(mat.name)
                if base_sock.is_linked:
                    has_img = any(lk.from_node.type == "TEX_IMAGE" for lk in base_sock.links)
                    if not has_img:
                        for lk in list(base_sock.links):
                            detached.append((nt, lk.from_socket, lk.to_socket))
                            nt.links.remove(lk)

            rough_sock = bsdf.inputs.get("Roughness")
            if rough_sock is not None and rough_sock.is_linked:
                has_img = any(lk.from_node.type == "TEX_IMAGE" for lk in rough_sock.links)
                if not has_img:
                    rough_sock.default_value = float(getattr(mat, "roughness", 0.84))
                    for lk in list(rough_sock.links):
                        detached.append((nt, lk.from_socket, lk.to_socket))
                        nt.links.remove(lk)
    return detached, synced_mats


def export_review_mesh(
    scene,
    filepath,
    *,
    fmt: str = "OBJ",
    include_thickness: bool = True,
    include_hardware: bool = True,
    pack_uv_01: bool = False,
) -> dict:
    """Export a multi-material thick garment review mesh (OBJ or FBX) cleanly for downstream DCC/rendering."""
    from . import precise_tryon, thickness as thk

    review = scene.get(precise_tryon.STATIC_RESULT) or scene.get(precise_tryon.RESULT) or scene
    cloth = next((o for o in review.objects if o.type == "MESH" and o.name.startswith("精算布面")), None)
    if cloth is None:
        raise ValueError("当前场景缺少已发布的「精算布面」，请先完成静立试穿。")

    target = Path(bpy.path.abspath(os.fspath(filepath))).absolute()
    target.parent.mkdir(parents=True, exist_ok=True)
    fmt_u = str(fmt).upper().lstrip(".")
    if fmt_u not in ("OBJ", "FBX"):
        raise ValueError("仅支持导出 OBJ 或 FBX 格式。")

    # Select cloth + optional hardware/topstitch objects cleanly inside review scene
    export_objs = [cloth]
    if include_hardware:
        for o in review.objects:
            if o.type == "MESH" and o.name.startswith(("纽扣 ·", "拉链 ·", "明线 ·")):
                export_objs.append(o)

    prev_thick_states = []
    for mod in cloth.modifiers:
        if mod.type == "SOLIDIFY":
            prev_thick_states.append((mod, mod.show_viewport))
            mod.show_viewport = bool(include_thickness)

    prev_active_uv = None
    if pack_uv_01:
        thk.pack_uv_01_layer(cloth.data, make_active_render=False)
        prev_active_uv = cloth.data.uv_layers.active
        packed = cloth.data.uv_layers.get("UVMap_Packed01")
        if packed is not None:
            cloth.data.uv_layers.active = packed

    detached_links = []
    synced_mats = []
    try:
        if fmt_u == "OBJ":
            detached_links, synced_mats = _prepare_materials_for_obj(export_objs)
        with bpy.context.temp_override(scene=review, view_layer=review.view_layers[0]):
            review.frame_set(review.frame_end)
            for o in review.objects:
                o.select_set(False)
            for o in export_objs:
                o.select_set(True)
            review.view_layers[0].objects.active = cloth
            if fmt_u == "OBJ":
                bpy.ops.wm.obj_export(
                    filepath=str(target),
                    export_selected_objects=True,
                    apply_modifiers=True,
                    export_uv=True,
                    export_normals=True,
                    export_materials=True,
                )
            else:
                bpy.ops.export_scene.fbx(
                    filepath=str(target),
                    use_selection=True,
                    use_mesh_modifiers=True,
                    add_leaf_bones=False,
                    path_mode="AUTO",
                )
    finally:
        for nt, from_sock, to_sock in detached_links:
            try:
                nt.links.new(from_sock, to_sock)
            except Exception:
                pass
        for mod, st in prev_thick_states:
            mod.show_viewport = st
        if prev_active_uv is not None:
            cloth.data.uv_layers.active = prev_active_uv

    return {
        "file": str(target),
        "format": fmt_u,
        "bytes": target.stat().st_size if target.exists() else 0,
        "objects_exported": [o.name for o in export_objs],
        "include_thickness": bool(include_thickness),
        "pack_uv_01": bool(pack_uv_01),
        "mtl_synced_materials": synced_mats,
    }


class GPW_OT_import_paper_dxf(bpy.types.Operator, ImportHelper):
    bl_idname = 'gpw.import_paper_dxf'
    bl_label = '导入 AAMA 足尺纸样 (.dxf)'
    bl_description = '导入 Style3D / CLO / 服装 CAD 导出的 AAMA/ASTM 标准 DXF 纸样并还原为可编辑裁片'
    filename_ext = '.dxf'
    filter_glob: StringProperty(default='*.dxf', options={'HIDDEN'})
    clear_existing: BoolProperty(name='清空当前裁片', default=False)
    spacing_mm: FloatProperty(name='初始粒子间距 (mm)', default=10.0, min=4.0, max=25.0)

    def execute(self, context):
        from . import production_dxf_import
        try:
            res = production_dxf_import.import_dxf_to_scene(
                context.scene,
                self.filepath,
                clear_existing=self.clear_existing,
                generate_meshes=True,
                spacing_mm=self.spacing_mm,
                actor='ui',
            )
        except (ValueError, OSError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        self.report({'INFO'}, f'已导入 {res["pieces_imported"]} 片纸样（轮廓误差 ≤ {res["max_contour_error_mm"]:.3f} mm）')
        return {'FINISHED'}


def menu_export(self, context):
    self.layout.operator(GPW_OT_export_paper_dxf.bl_idname, text='足尺服装纸样 (.dxf)')


def menu_import(self, context):
    self.layout.operator(GPW_OT_import_paper_dxf.bl_idname, text='足尺服装纸样 (.dxf)')


def register():
    bpy.utils.register_class(GPW_OT_export_paper_dxf)
    bpy.utils.register_class(GPW_OT_import_paper_dxf)
    bpy.types.TOPBAR_MT_file_export.append(menu_export)
    bpy.types.TOPBAR_MT_file_import.append(menu_import)


def unregister():
    bpy.types.TOPBAR_MT_file_import.remove(menu_import)
    bpy.types.TOPBAR_MT_file_export.remove(menu_export)
    bpy.utils.unregister_class(GPW_OT_import_paper_dxf)
    bpy.utils.unregister_class(GPW_OT_export_paper_dxf)
