"""Blender add-on for authoring editable millimetre sewing patterns."""

bl_info = {
    'name': '服装打板工作台',
    'author': 'Blender AI',
    'version': (0, 30, 0),
    'blender': (5, 3, 0),
    'location': '顶部菜单栏 · 进入服装打板工作区 / 3D 视图侧边栏 · 服装打板',
    'description': '商业成衣制版工作台：24款物理与1:1织纹PBR面料库、非破坏性厚边、可开合3D拉链与程序化3D明线、三角肌装袖与表布生里布、A转I姿审样、AAMA DXF双向导入导出',
    'category': '3D View',
}


def register():
    from . import fitting_save_ui, production_export, joint_arrangement_ui
    from . import allowance_ui, craft_ui, dart_ui, fastener_objects, fastener_ui, panel_layers_ui, pleat_ui
    from . import body_section_ui, cut_ui, design_reference_ui, internal_ui, mirror_ui, surface_pen_controls
    from . import api, avatar_ui, canvas, grain_ui, live_cloth, mesh_swatch, mesh_ui, notch_ui, piece_mesh, pin_ui, seam_ui, simulation_controls, workspace, worn_grab
    registered = []
    try:
        for module in (api, canvas, design_reference_ui, workspace, piece_mesh, mesh_ui, mesh_swatch, live_cloth, seam_ui, pin_ui, simulation_controls, avatar_ui, grain_ui, notch_ui, internal_ui, cut_ui, surface_pen_controls, mirror_ui, body_section_ui, dart_ui, pleat_ui, allowance_ui, panel_layers_ui, craft_ui, fastener_objects, fastener_ui, fitting_save_ui, production_export, joint_arrangement_ui, worn_grab):
            module.register()
            registered.append(module)
    except Exception:
        for module in reversed(registered):
            module.unregister()
        raise


def unregister():
    from . import fitting_save_ui, production_export, joint_arrangement_ui
    from . import allowance_ui, craft_ui, dart_ui, fastener_objects, fastener_ui, panel_layers_ui, pleat_ui
    from . import body_section_ui, cut_ui, design_reference_ui, internal_ui, mirror_ui, surface_pen_controls
    from . import api, avatar_ui, canvas, grain_ui, live_cloth, mesh_swatch, mesh_ui, notch_ui, piece_mesh, pin_ui, seam_ui, simulation_controls, workspace, worn_grab
    for module in (worn_grab, joint_arrangement_ui, production_export, fitting_save_ui, fastener_ui, fastener_objects, craft_ui, panel_layers_ui, allowance_ui, pleat_ui, dart_ui, body_section_ui, mirror_ui, surface_pen_controls, cut_ui, internal_ui, notch_ui, grain_ui, avatar_ui, simulation_controls, pin_ui, seam_ui, live_cloth, mesh_swatch, mesh_ui, piece_mesh, workspace, design_reference_ui, canvas, api):
        module.unregister()
