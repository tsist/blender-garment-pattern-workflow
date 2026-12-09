"""Unit tests: Chinese AAMA DXF round-trip, B-01 OBJ/MTL Kd, B-02 clean naming, B-03 zipper shader,
B-04 auto dark topstitch, Strengthen current-drape dihedral invariant, and 4-state lifecycle."""
from __future__ import annotations

from pathlib import Path
import tempfile

import bpy
import numpy as np


def run_tests() -> dict:
    from garment_pattern_workspace_r1 import (
        api,
        fabric_materials,
        fastener_objects,
        panels,
        piece_mesh,
        precise_tryon,
        production_dxf_import,
        production_export,
        topstitch,
    )
    from garment_pattern_workspace_r1.backends import fabric_data

    results = {}
    sc = bpy.data.scenes.new("UT_Export_Backlog")
    try:
        # 1. Chinese AAMA DXF export + re-import round-trip
        doc = api.view(sc)
        rect = {
            "id": "front_cn", "name": "前衣片_中号",
            "points": [
                {"id": "p0", "x": 0.0, "y": 0.0},
                {"id": "p1", "x": 240.0, "y": 0.0},
                {"id": "p2", "x": 240.0, "y": 380.0},
                {"id": "p3", "x": 0.0, "y": 380.0},
            ],
            "edges": [
                {"id": "e0", "kind": "LINE"},
                {"id": "e1", "kind": "LINE"},
                {"id": "e2", "kind": "LINE"},
                {"id": "e3", "kind": "LINE"},
            ],
        }
        api.commit(sc, {"expected_revision": doc["revision"], "put": [rect]})
        with tempfile.TemporaryDirectory() as td:
            dxf_path = Path(td) / "中文纸样测试.dxf"
            exp = production_export.write(sc, str(dxf_path), None, overwrite=True, expected_revision=None)
            assert dxf_path.is_file() and dxf_path.stat().st_size > 200
            sc_imp = bpy.data.scenes.new("UT_DXF_Import")
            try:
                imp = production_dxf_import.import_dxf_to_scene(
                    sc_imp, str(dxf_path), clear_existing=True, generate_meshes=False,
                )
                assert imp["pieces_imported"] == 1
                assert imp["max_contour_error_mm"] < 0.25
                results["dxf_chinese_roundtrip"] = f"PASS (err={imp['max_contour_error_mm']:.4f} mm)"
            finally:
                bpy.data.scenes.remove(sc_imp)

        # 2. B-01 OBJ/MTL true dye Kd (not 0.8 gray) + procedural node link restored
        mat_navy = fabric_materials.make_fabric_material("UT_Navy", color_hex="#1B2A4A", pattern="twill", roughness=0.78)
        bsdf = next(n for n in mat_navy.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        rev_sc = bpy.data.scenes.new(sc.name + " · 静立试穿")
        rev_sc[precise_tryon.SOURCE] = sc
        me = bpy.data.meshes.new("精算布面")
        me.from_pydata([(0, 0, 0), (0.2, 0, 0), (0.2, 0.2, 0), (0, 0.2, 0)], [], [(0, 1, 2, 3)])
        me.materials.append(mat_navy)
        ob = bpy.data.objects.new("精算布面", me)
        rev_sc.collection.objects.link(ob)
        sc[precise_tryon.STATIC_RESULT] = rev_sc
        with tempfile.TemporaryDirectory() as td:
            obj_p = Path(td) / "b01_check.obj"
            production_export.export_review_mesh(sc, str(obj_p), fmt="OBJ", include_thickness=False)
            mtl = obj_p.with_suffix(".mtl").read_text(encoding="utf-8")
            kd_lines = [ln.strip() for ln in mtl.splitlines() if ln.strip().startswith("Kd ")]
            assert kd_lines
            kd = [float(x) for x in kd_lines[0].split()[1:4]]
            assert not all(abs(v - 0.8) < 0.02 for v in kd), f"B-01 Kd fell back to 0.8: {kd}"
            assert kd[2] > kd[0] and kd[0] < 0.15
            assert bsdf.inputs["Base Color"].is_linked, "B-01 failed to restore Base Color link"
            results["b01_obj_mtl_kd"] = f"PASS (Kd={[round(v, 4) for v in kd]})"

        # 3. B-02 repeated static + coexisting motion review zero .001 suffixes
        for _ in range(3):
            precise_tryon._cleanup_stale_review_scenes(sc, static=True)
            r_s = bpy.data.scenes.new(sc.name + " · 静立试穿")
            r_s[precise_tryon.SOURCE] = sc
            m_s = bpy.data.meshes.new("精算布面")
            o_s = bpy.data.objects.new("精算布面", m_s)
            r_s.collection.objects.link(o_s)
            sc[precise_tryon.STATIC_RESULT] = r_s
            assert o_s.name == "精算布面", f"B-02 static suffix: {o_s.name}"
        precise_tryon._cleanup_stale_review_scenes(sc, static=False)
        r_m = bpy.data.scenes.new(sc.name + " · 精算动作")
        r_m[precise_tryon.SOURCE] = sc
        m_m = bpy.data.meshes.new("精算布面 · 动作")
        o_m = bpy.data.objects.new("精算布面 · 动作", m_m)
        r_m.collection.objects.link(o_m)
        sc[precise_tryon.RESULT] = r_m
        assert o_m.name == "精算布面 · 动作", f"B-02 motion suffix: {o_m.name}"
        results["b02_clean_review_names"] = "PASS (zero .00x suffixes)"

        # 4. B-03 calibrated zipper shader
        zmat = fastener_objects._zipper_metal_material()
        zbsdf = next(n for n in zmat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        assert abs(zbsdf.inputs["Metallic"].default_value - 0.28) < 1e-3
        assert abs(zbsdf.inputs["Roughness"].default_value - 0.43) < 1e-3
        results["b03_zipper_shader"] = "PASS (metallic=0.28, roughness=0.43)"

        # 5. B-04 default 0.28 mm topstitch + AUTO darker thread color
        piece_mesh.sync(sc, ["front_cn"], spacing_mm=20.0)
        pobj = piece_mesh.object_for(sc, "front_cn")
        pobj.data.materials.clear()
        pobj.data.materials.append(mat_navy)
        doc = api.view(sc)
        val = topstitch._validate_topstitch(doc, {"id": "ts_ut", "piece": "front_cn", "edge_id": "e0"})
        assert abs(val["thread_radius_mm"] - 0.28) < 1e-6 and val["color_hex"] == "AUTO"
        eff_hex = topstitch.resolve_thread_color_hex(sc, doc, "front_cn", val["color_hex"])
        rr, rg, rb = int(eff_hex[1:3], 16), int(eff_hex[3:5], 16), int(eff_hex[5:7], 16)
        assert rb > rr and max(rr, rg, rb) < 80, f"B-04 unexpected auto dark thread color: {eff_hex}"
        results["b04_topstitch_auto_dark"] = f"PASS (r=0.28 mm, color={eff_hex})"

        # 6. 4-state garment lifecycle
        c1, _ = panels.garment_lifecycle_state(sc, api.view(sc))
        assert c1 == "TRYON"
        precise_tryon._cleanup_stale_review_scenes(sc, static=True)
        precise_tryon._cleanup_stale_review_scenes(sc, static=False)
        c2, _ = panels.garment_lifecycle_state(sc, api.view(sc))
        assert c2 == "FLAT"
        results["lifecycle_4state"] = f"PASS ({c1} -> {c2})"

        # 7. Strengthen current-drape dihedral rest-angle invariant (pure Warp check via subprocess)
        from garment_pattern_workspace_r1 import gpu_playback
        import json, os, subprocess
        py, extra_pp = gpu_playback.runtime_spec()
        assert py is not None
        backends_dir = Path(fabric_data.__file__).resolve().parent
        probe_code = (
            "import json, math, sys, numpy as np\n"
            f"sys.path.insert(0, {str(backends_dir)!r})\n"
            "import fabric_data, nedo_solver\n"
            "rest_xy = np.array([[0.0,0.0],[0.1,0.0],[0.1,0.1],[0.0,0.1]], dtype=np.float32)\n"
            "# Fold triangle (0,1,2) vs (0,2,3) by ~45 deg around diagonal (0,2)\n"
            "x0 = np.array([[0.0,0.0,1.0],[0.1,0.0,1.0],[0.1,0.1,1.0],[0.03,0.07,1.05]], dtype=np.float32)\n"
            "tri = np.array([[0,1,2],[0,2,3]], dtype=np.int32)\n"
            "data = dict(\n"
            "    x0_m=x0, rest_xy_m=rest_xy, tri=tri,\n"
            "    piece_id=np.zeros(4, dtype=np.int32), piece_names=np.array(['p0']),\n"
            "    grain_xy=np.array([[1.0, 0.0]], dtype=np.float32),\n"
            "    piece_strengthened=np.array([1], dtype=np.int32),\n"
            "    station_seam=np.zeros(0, dtype=np.int32), seam_names=np.array([], dtype='<U1'),\n"
            "    station_a_idx=np.zeros((0,2), dtype=np.int32), station_a_w=np.zeros((0,2), dtype=np.float32),\n"
            "    station_b_idx=np.zeros((0,2), dtype=np.int32), station_b_w=np.zeros((0,2), dtype=np.float32),\n"
            "    pin_idx=np.zeros((0,3), dtype=np.int32), pin_w=np.zeros((0,3), dtype=np.float32),\n"
            "    pin_target_m=np.zeros((0,3), dtype=np.float32),\n"
            "    body_x_m=np.zeros((0,3), dtype=np.float32), body_tri=np.zeros((0,3), dtype=np.int32),\n"
            "    density_kg_m2=np.array(0.2, dtype=np.float32),\n"
            ")\n"
            "mat = {'density_kg_m2': 0.2, 'relative_compliance': {k: 1.0 for k in fabric_data.COMPLIANCES}, "
            "'model_baselines': {'extension': 200.0, 'shear': 80.0, 'bend': 1e-4}}\n"
            "s = nedo_solver.PureWarpNeDOSolver(data, material=mat, preset='interactive')\n"
            "rest_ang = float(np.abs(s.rest_ang_wp.numpy()).max())\n"
            "print('STRENGTHEN_ANG ' + json.dumps({'max_abs_rest_angle_rad': rest_ang}))\n"
        )
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONNOUSERSITE="1")
        env.pop("PYTHONHOME", None)
        env.pop("PYTHONPATH", None)
        if extra_pp:
            env["PYTHONPATH"] = extra_pp
        proc = subprocess.run(
            [str(py), "-B", "-c", probe_code],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=90, env=env,
        )
        assert proc.returncode == 0, f"Strengthen probe failed: {proc.stderr[-400:]}"
        line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("STRENGTHEN_ANG ")), None)
        assert line is not None, f"Missing STRENGTHEN_ANG line: {proc.stdout[-400:]}"
        ang = float(json.loads(line[len("STRENGTHEN_ANG "):])["max_abs_rest_angle_rad"])
        assert ang > 0.20, f"Strengthen rest angle collapsed to flat ({ang:.4f} rad) instead of locking draped dihedral!"
        results["strengthen_current_drape_rest"] = f"PASS (locked_dihedral={ang:.3f} rad)"
    finally:
        precise_tryon._cleanup_stale_review_scenes(sc, static=True)
        precise_tryon._cleanup_stale_review_scenes(sc, static=False)
        for ob in list(sc.objects):
            me = ob.data
            bpy.data.objects.remove(ob, do_unlink=True)
            if me and me.users == 0:
                bpy.data.meshes.remove(me)
        bpy.data.scenes.remove(sc)

    return results
