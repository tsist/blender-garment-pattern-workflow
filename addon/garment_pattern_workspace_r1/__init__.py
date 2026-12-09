"""Blender add-on for authoring editable millimetre sewing patterns."""
import sys

# Preserve backward-compatible `import garment_pattern_workspace_r1` when loaded as a
# Blender 5.3 native extension (`bl_ext.user_default.garment_pattern_workspace_r1`).
sys.modules.setdefault("garment_pattern_workspace_r1", sys.modules[__name__])

VERSION = (0, 40, 0)

bl_info = {
    'name': '服装打板工作台',
    'author': 'Blender AI',
    'version': VERSION,
    'blender': (5, 3, 0),
    'location': '顶部菜单栏 · 进入服装打板工作区 / 3D 视图侧边栏 · 服装打板',
    'description': '商业成衣制版与 Pure-Warp NeDO GPU 试衣工作台：28款物理织纹PBR面料、零重力先缝合与自动防弹、ISO量体与松量复测、全自动人体包裹摆位与贴边外移、三维立体明线/拉链/扣件与厚边、AAMA DXF双向互通',
    'category': '3D View',
}


def _ordered_modules():
    from . import fitting_save_ui, garment_diagnosis, garment_measure, pattern_tools_2d, production_export, joint_arrangement_ui
    from . import allowance_ui, craft_ui, dart_ui, fastener_objects, fastener_ui, panel_layers_ui, pleat_ui
    from . import body_section_ui, cut_ui, design_reference_ui, internal_ui, mirror_ui, surface_pen_controls
    from . import api, avatar_ui, canvas, grain_ui, live_cloth, mesh_swatch, mesh_ui, notch_ui, notice, piece_mesh, pin_ui, seam_ui, simulation_controls, undo_guard, workspace, worn_grab
    return (
        undo_guard, notice,
        api, canvas, design_reference_ui, workspace, piece_mesh, mesh_ui, mesh_swatch,
        live_cloth, seam_ui, pin_ui, simulation_controls, avatar_ui, grain_ui, notch_ui,
        internal_ui, cut_ui, surface_pen_controls, mirror_ui, body_section_ui,
        garment_measure, pattern_tools_2d, dart_ui, pleat_ui, allowance_ui,
        panel_layers_ui, craft_ui, fastener_objects, fastener_ui, fitting_save_ui,
        production_export, joint_arrangement_ui, garment_diagnosis, worn_grab,
    )


def _extra_operator_modules():
    from . import automatic_fit, cloth_grab_ui, gpu_playback, limb_ui, panels, placement_ui
    from . import spatial_actions, spatial_inspect, spatial_select, spatial_surface, spatial_toolbar
    return (
        automatic_fit, cloth_grab_ui, gpu_playback, limb_ui, panels, placement_ui,
        spatial_actions, spatial_inspect, spatial_select, spatial_surface, spatial_toolbar,
    )


def register():
    from . import notice, undo_guard

    modules = _ordered_modules()
    all_op_modules = modules + _extra_operator_modules()
    # Install undo boundary protection & cursor notice wrappers BEFORE any class is registered.
    undo_guard.install(all_op_modules)
    notice.install(all_op_modules)

    registered = []
    try:
        for module in modules:
            module.register()
            registered.append(module)
    except Exception:
        for module in reversed(registered):
            module.unregister()
        raise


def unregister():
    try:
        from . import solver_backend
        solver_backend.shutdown_resident_batch()
    except Exception:
        pass
    for module in reversed(_ordered_modules()):
        module.unregister()
