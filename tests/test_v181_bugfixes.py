"""Synthetic CI regression tests for v1.8.1 bug fixes (no game files required):

Bug 1: BeamNG v1.5 materials with translucent: true and translucentBlendOp: "None" (no alphaTest)
       must render solid (Alpha 1.0, unlinked, not BLENDED) while still respecting doubleSided,
       alphaTest clipping, PreMulAlpha, missing translucentBlendOp, glass fallback, and upper-layer
       opacity masks.
Bug 2: When a needed .dae file is unticked in execute_beamng_import(), meshes existing only in
       unticked files are reported separately from "missing" in the summary, warnings, and report
       text block (using resolved slot/part labels, never hardcoded).
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def find_blender5() -> str:
    env_b = os.environ.get("BLENDER_5X")
    if env_b and os.path.exists(env_b):
        return env_b
    for cand in (
        r"C:\Program Files\Blender Foundation\Blender 5.0\blender.exe",
        os.path.join(REPO_ROOT, ".tools", "blender-5.3.0-windows-x64", "blender.exe"),
        os.path.join(REPO_ROOT, ".tools", "blender-5.0.1-linux-x64", "blender"),
        os.path.join(REPO_ROOT, ".tools", "blender-5.3.0-linux-x64", "blender"),
    ):
        if os.path.exists(cand):
            return cand
    raise FileNotFoundError("Could not locate Blender 5.x binary (set BLENDER_5X)")


WORKER = r'''
import json
import os
import struct
import sys
import zipfile
import zlib

import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
repo_root, tmpdir = argv[0], argv[1]
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

import io_scene_collada
from io_scene_collada.beamng import picker as bng_picker
from io_scene_collada.beamng.picker import execute_beamng_import

io_scene_collada.register()


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_png_rgba(rgba=(200, 100, 50, 128), size=2):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    row = b"\x00" + bytes(rgba) * size
    raw = row * size
    ihdr = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    idat = zlib.compress(raw)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


def make_dae(objs):
    """objs: list of (name, mat_name)"""
    geoms, nodes = [], []
    mats = sorted({m for _n, m in objs})
    for idx, (name, mat_name) in enumerate(objs):
        gid = f"{name}-mesh"
        tx = float(idx)
        geoms.append(f"""<geometry id="{gid}" name="{name}"><mesh>
          <source id="{gid}-p"><float_array id="{gid}-pa" count="9">0 0 0 0.5 0 0 0 0.5 0</float_array>
            <technique_common><accessor source="#{gid}-pa" count="3" stride="3"><param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/></accessor></technique_common>
          </source>
          <source id="{gid}-uv"><float_array id="{gid}-uva" count="6">0 0 1 0 0 1</float_array>
            <technique_common><accessor source="#{gid}-uva" count="3" stride="2"><param name="S" type="float"/><param name="T" type="float"/></accessor></technique_common>
          </source>
          <vertices id="{gid}-v"><input semantic="POSITION" source="#{gid}-p"/></vertices>
          <triangles material="{mat_name}-material" count="1">
            <input semantic="VERTEX" source="#{gid}-v" offset="0"/>
            <input semantic="TEXCOORD" source="#{gid}-uv" offset="1" set="0"/>
            <p>0 0 1 1 2 2</p>
          </triangles>
        </mesh></geometry>""")
        nodes.append(
            f'<node id="{name}" name="{name}">'
            f'<matrix>1 0 0 {tx} 0 1 0 0 0 0 1 0 0 0 0 1</matrix>'
            f'<instance_geometry url="#{gid}"><bind_material><technique_common>'
            f'<instance_material symbol="{mat_name}-material" target="#{mat_name}-material"/>'
            f'</technique_common></bind_material></instance_geometry></node>'
        )
    effs = "".join(
        f'<effect id="{m}-effect"><profile_COMMON><technique sid="common"><lambert>'
        f'<diffuse><color>0.5 0.5 0.5 1</color></diffuse></lambert></technique></profile_COMMON></effect>'
        for m in mats
    )
    mlib = "".join(
        f'<material id="{m}-material" name="{m}"><instance_effect url="#{m}-effect"/></material>'
        for m in mats
    )
    return f"""<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <asset><up_axis>Z_UP</up_axis></asset>
  <library_effects>{effs}</library_effects>
  <library_materials>{mlib}</library_materials>
  <library_geometries>{''.join(geoms)}</library_geometries>
  <library_visual_scenes><visual_scene id="Scene">{''.join(nodes)}</visual_scene></library_visual_scenes>
  <scene><instance_visual_scene url="#Scene"/></scene>
</COLLADA>"""


def find_layer_bsdf(ma, label="Layer 0"):
    nt = ma.node_tree
    for n in nt.nodes:
        if n.type == "BSDF_PRINCIPLED" and n.label == label:
            return n
    return next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")


def run_bug1():
    reset()
    alpha_png = make_png_rgba((180, 120, 80, 128))
    mask_png = make_png_rgba((255, 255, 255, 128))
    mats_json = json.dumps({
        "mat_none_solid": {
            "name": "mat_none_solid",
            "mapTo": "mat_none_solid",
            "version": 1.5,
            "translucent": True,
            "translucentBlendOp": "None",
            "Stages": [{"baseColorMap": "/vehicles/b1veh/alpha.png"}],
        },
        "mat_none_lower_ds": {
            "name": "mat_none_lower_ds",
            "mapTo": "mat_none_lower_ds",
            "version": 1.5,
            "translucent": True,
            "doubleSided": True,
            "Stages": [{"baseColorMap": "/vehicles/b1veh/alpha.png", "translucentBlendOp": "none"}],
        },
        "mat_none_multilayer": {
            "name": "mat_none_multilayer",
            "mapTo": "mat_none_multilayer",
            "version": 1.5,
            "activeLayers": 2,
            "translucent": True,
            "translucentBlendOp": "None",
            "Stages": [
                {"baseColorMap": "/vehicles/b1veh/alpha.png"},
                {"baseColorMap": "/vehicles/b1veh/mask.png"},
            ],
        },
        "mat_none_alphatest": {
            "name": "mat_none_alphatest",
            "mapTo": "mat_none_alphatest",
            "version": 1.5,
            "translucent": True,
            "translucentBlendOp": "None",
            "alphaTest": True,
            "alphaRef": 127,
            "Stages": [{"baseColorMap": "/vehicles/b1veh/alpha.png"}],
        },
        "mat_premul": {
            "name": "mat_premul",
            "mapTo": "mat_premul",
            "version": 1.5,
            "translucent": True,
            "translucentBlendOp": "PreMulAlpha",
            "Stages": [{"baseColorMap": "/vehicles/b1veh/alpha.png"}],
        },
        "mat_missing_key": {
            "name": "mat_missing_key",
            "mapTo": "mat_missing_key",
            "version": 1.5,
            "translucent": True,
            "Stages": [{"baseColorMap": "/vehicles/b1veh/alpha.png"}],
        },
        "mat_missing_glass": {
            "name": "mat_missing_glass",
            "mapTo": "mat_missing_glass",
            "version": 1.5,
            "translucent": True,
            "Stages": [{"baseColorFactor": [0.8, 0.9, 1.0, 1.0]}],
        },
        "mat_add_mode": {
            "name": "mat_add_mode",
            "mapTo": "mat_add_mode",
            "version": 1.5,
            "translucent": True,
            "translucentBlendOp": "AddAlpha",
            "Stages": [{"baseColorMap": "/vehicles/b1veh/alpha.png"}],
        },
    })
    jbeam = json.dumps({
        "b1_main": {
            "slotType": "main",
            "flexbodies": [
                ["mesh", "[group]:", "nonFlexMaterials"],
                ["m_none_solid", ["g"]],
                ["m_none_lower_ds", ["g"]],
                ["m_none_multi", ["g"]],
                ["m_none_at", ["g"]],
                ["m_premul", ["g"]],
                ["m_missing", ["g"]],
                ["m_glass", ["g"]],
                ["m_add", ["g"]],
            ],
        }
    })
    dae = make_dae([
        ("m_none_solid", "mat_none_solid"),
        ("m_none_lower_ds", "mat_none_lower_ds"),
        ("m_none_multi", "mat_none_multilayer"),
        ("m_none_at", "mat_none_alphatest"),
        ("m_premul", "mat_premul"),
        ("m_missing", "mat_missing_key"),
        ("m_glass", "mat_missing_glass"),
        ("m_add", "mat_add_mode"),
    ])
    zp = os.path.join(tmpdir, "b1veh.zip")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("vehicles/b1veh/b1veh.dae", dae)
        zf.writestr("vehicles/b1veh/b1veh.jbeam", jbeam)
        zf.writestr("vehicles/b1veh/main.materials.json", mats_json)
        zf.writestr("vehicles/b1veh/alpha.png", alpha_png)
        zf.writestr("vehicles/b1veh/mask.png", mask_png)
        zf.writestr("vehicles/b1veh/base.pc", json.dumps({"format": 2, "parts": {}}))

    # PBR mode
    ok, _s, warns, errs = execute_beamng_import(
        bpy.context, filepath=zp, beamng_config="base", beamng_parts_mode="CONFIG",
        use_common=False, beamng_materials="PBR",
    )
    assert ok and not errs, (errs, warns)

    # 1. translucent + "None" -> solid
    m_solid = bpy.data.objects["m_none_solid"].material_slots[0].material
    bsdf_solid = find_layer_bsdf(m_solid, "Layer 0")
    assert not bsdf_solid.inputs["Alpha"].is_linked, "translucent+None must not link Alpha"
    assert abs(bsdf_solid.inputs["Alpha"].default_value - 1.0) < 1e-6
    assert m_solid.surface_render_method != "BLENDED", f"Expected non-BLENDED, got {m_solid.surface_render_method}"

    # 1b. stage-0 lowercase "none" + doubleSided -> solid, backface culling disabled
    m_ds = bpy.data.objects["m_none_lower_ds"].material_slots[0].material
    bsdf_ds = find_layer_bsdf(m_ds, "Layer 0")
    assert not bsdf_ds.inputs["Alpha"].is_linked, "stage0 translucent+none must not link Alpha"
    assert abs(bsdf_ds.inputs["Alpha"].default_value - 1.0) < 1e-6
    assert m_ds.surface_render_method != "BLENDED"
    assert m_ds.use_backface_culling is False, "doubleSided must still disable backface culling"

    # 2. multi-layer: layer 0 stays solid, layer 1 still uses opacity as Mix Shader mask
    m_multi = bpy.data.objects["m_none_multi"].material_slots[0].material
    bsdf_l0 = find_layer_bsdf(m_multi, "Layer 0")
    assert not bsdf_l0.inputs["Alpha"].is_linked, "Layer 0 must stay solid"
    assert abs(bsdf_l0.inputs["Alpha"].default_value - 1.0) < 1e-6
    assert m_multi.surface_render_method != "BLENDED"
    mix_sh = next(n for n in m_multi.node_tree.nodes if n.type == "MIX_SHADER")
    assert mix_sh.inputs["Fac"].is_linked, "Upper layer must still wire opacity as layer mask"

    # 3. translucent + "None" + alphaTest -> clipped (DITHERED + GREATER_THAN)
    m_at = bpy.data.objects["m_none_at"].material_slots[0].material
    bsdf_at = find_layer_bsdf(m_at, "Layer 0")
    assert m_at.surface_render_method == "DITHERED", m_at.surface_render_method
    assert bsdf_at.inputs["Alpha"].is_linked
    src_node = bsdf_at.inputs["Alpha"].links[0].from_node
    assert src_node.type == "MATH" and src_node.operation == "GREATER_THAN", src_node

    # 4. translucent + PreMulAlpha -> BLENDED
    m_pm = bpy.data.objects["m_premul"].material_slots[0].material
    bsdf_pm = find_layer_bsdf(m_pm, "Layer 0")
    assert m_pm.surface_render_method == "BLENDED", m_pm.surface_render_method
    assert bsdf_pm.inputs["Alpha"].is_linked

    # 5. translucent + missing key -> unchanged (BLENDED + linked Alpha)
    m_miss = bpy.data.objects["m_missing"].material_slots[0].material
    bsdf_miss = find_layer_bsdf(m_miss, "Layer 0")
    assert m_miss.surface_render_method == "BLENDED", m_miss.surface_render_method
    assert bsdf_miss.inputs["Alpha"].is_linked

    # 5b. glass fallback unchanged when translucentBlendOp is missing
    m_gl = bpy.data.objects["m_glass"].material_slots[0].material
    bsdf_gl = find_layer_bsdf(m_gl, "Layer 0")
    assert m_gl.surface_render_method == "BLENDED", m_gl.surface_render_method
    assert abs(bsdf_gl.inputs["Alpha"].default_value - 0.35) < 1e-4

    # 5c. AddAlpha mode keeps current BLENDED behaviour
    m_add = bpy.data.objects["m_add"].material_slots[0].material
    bsdf_add = find_layer_bsdf(m_add, "Layer 0")
    assert m_add.surface_render_method == "BLENDED", m_add.surface_render_method
    assert bsdf_add.inputs["Alpha"].is_linked

    # 6. BASE_COLOR mode also stays solid
    reset()
    ok_bc, _s_bc, warns_bc, errs_bc = execute_beamng_import(
        bpy.context, filepath=zp, beamng_config="base", beamng_parts_mode="CONFIG",
        use_common=False, beamng_materials="BASE_COLOR",
    )
    assert ok_bc and not errs_bc, (errs_bc, warns_bc)
    m_bc = bpy.data.objects["m_none_solid"].material_slots[0].material
    bsdf_bc = next(n for n in m_bc.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    assert not bsdf_bc.inputs["Alpha"].is_linked
    assert abs(bsdf_bc.inputs["Alpha"].default_value - 1.0) < 1e-6
    assert m_bc.surface_render_method != "BLENDED"
    print("  PASS bug1_translucent_blend_op_none")


def run_bug2():
    jbeam = json.dumps({
        "tveh_main": {
            "slotType": "main",
            "slots": [
                ["type", "default", "description"],
                ["tveh_engine", "tveh_eng_std", "Engine"],
                ["tveh_susp", "tveh_susp_std", "Front Suspension"],
                ["tveh_rad", "tveh_rad_std", "Radiator"],
                ["tveh_exh", "tveh_exh_std", "Exhaust"],
                ["tveh_misc", "tveh_misc_std", ""],
            ],
            "flexbodies": [
                ["mesh", "[group]:", "nonFlexMaterials"],
                ["body_shell", ["g"]],
                ["shared_bracket", ["g"]],
            ],
        },
        "tveh_eng_std": {
            "slotType": "tveh_engine",
            "slots": [
                ["type", "default", "description"],
                ["tveh_intake", "tveh_intake_std", "Intake"],
                ["tveh_trans", "tveh_trans_std", "Transmission"],
            ],
            "flexbodies": [
                ["mesh", "[group]:", "nonFlexMaterials"],
                ["eng_block", ["g"]],
            ],
        },
        "tveh_intake_std": {
            "slotType": "tveh_intake",
            "flexbodies": [
                ["mesh", "[group]:", "nonFlexMaterials"],
                ["int_pipe1", ["g"]],
                ["int_pipe2", ["g"]],
                ["int_pipe3", ["g"]],
                ["int_pipe4", ["g"]],
            ],
        },
        "tveh_trans_std": {
            "slotType": "tveh_trans",
            "flexbodies": [
                ["mesh", "[group]:", "nonFlexMaterials"],
                ["trans_case", ["g"]],
            ],
        },
        "tveh_susp_std": {
            "slotType": "tveh_susp",
            "flexbodies": [
                ["mesh", "[group]:", "nonFlexMaterials"],
                ["susp_arm_l", ["g"]],
                ["susp_arm_r", ["g"]],
                ["susp_hub", ["g"]],
            ],
        },
        "tveh_rad_std": {
            "slotType": "tveh_rad",
            "flexbodies": [
                ["mesh", "[group]:", "nonFlexMaterials"],
                ["rad_core", ["g"]],
                ["rad_fan", ["g"]],
            ],
        },
        "tveh_exh_std": {
            "slotType": "tveh_exh",
            "flexbodies": [
                ["mesh", "[group]:", "nonFlexMaterials"],
                ["exh_pipe", ["g"]],
            ],
        },
        "tveh_misc_std": {
            "slotType": "tveh_misc",
            "flexbodies": [
                ["mesh", "[group]:", "nonFlexMaterials"],
                ["misc_clip", ["g"]],
            ],
        },
    })
    body_dae = make_dae([("body_shell", "mat_m"), ("shared_bracket", "mat_m")])
    drive_dae = make_dae([
        ("shared_bracket", "mat_m"),
        ("eng_block", "mat_m"),
        ("int_pipe1", "mat_m"),
        ("int_pipe2", "mat_m"),
        ("int_pipe3", "mat_m"),
        ("int_pipe4", "mat_m"),
        ("trans_case", "mat_m"),
        ("susp_arm_l", "mat_m"),
        ("susp_arm_r", "mat_m"),
        ("susp_hub", "mat_m"),
        ("rad_core", "mat_m"),
        ("rad_fan", "mat_m"),
        ("exh_pipe", "mat_m"),
    ])
    misc_dae = make_dae([("misc_clip", "mat_m")])
    zp = os.path.join(tmpdir, "tveh.zip")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("vehicles/tveh/body.dae", body_dae)
        zf.writestr("vehicles/tveh/drivetrain.dae", drive_dae)
        zf.writestr("vehicles/tveh/misc.dae", misc_dae)
        zf.writestr("vehicles/tveh/tveh.jbeam", jbeam)
        zf.writestr("vehicles/tveh/base.pc", json.dumps({"format": 2, "parts": {}}))

    # Case A: drivetrain.dae unticked (body.dae and misc.dae ticked)
    # Intake (4) + Transmission (1) roll up into Engine (1) => Engine=6, Front Suspension=3, Radiator=2, Exhaust=1
    reset()
    ok, summary, warns, errs = execute_beamng_import(
        bpy.context, filepath=zp, beamng_config="base", beamng_parts_mode="CONFIG",
        archive_models="vehicles/tveh/body.dae;vehicles/tveh/misc.dae",
        use_common=False, beamng_materials="BASE_COLOR",
    )
    assert ok and not errs, (errs, warns)
    assert "0 missing" in summary, summary
    expected_msg = "12 meshes skipped: drivetrain.dae is unticked (Engine, Front Suspension, Radiator, ...)"
    assert expected_msg in summary, summary
    assert any(expected_msg in w for w in warns), warns
    report_txt = bpy.data.texts["BeamNG import \u2013 tveh base"].as_string()
    assert "drivetrain.dae" in report_txt and "eng_block" in report_txt and "susp_arm_l" in report_txt, report_txt
    assert "shared_bracket" not in report_txt.split("Skipped meshes from unticked")[1], report_txt
    # Skipped line must appear ONCE in the report text block (not duplicated in Warnings)
    assert report_txt.count(expected_msg) == 1, f"Expected once in report, got {report_txt.count(expected_msg)}:\n{report_txt}"

    # Case B: unticked file whose mesh has empty slot_description -> falls back to part_name (never empty "()")
    reset()
    ok_b, summary_b, warns_b, errs_b = execute_beamng_import(
        bpy.context, filepath=zp, beamng_config="base", beamng_parts_mode="CONFIG",
        archive_models="vehicles/tveh/body.dae;vehicles/tveh/drivetrain.dae",
        use_common=False, beamng_materials="BASE_COLOR",
    )
    assert ok_b and not errs_b, (errs_b, warns_b)
    assert "0 missing" in summary_b, summary_b
    assert "1 mesh skipped: misc.dae is unticked" in summary_b, summary_b
    assert "()" not in summary_b, summary_b

    # Case C: all needed .dae files ticked -> no skipped unticked message or report section
    reset()
    ok_c, summary_c, warns_c, errs_c = execute_beamng_import(
        bpy.context, filepath=zp, beamng_config="base", beamng_parts_mode="CONFIG",
        archive_models="vehicles/tveh/body.dae;vehicles/tveh/drivetrain.dae;vehicles/tveh/misc.dae",
        use_common=False, beamng_materials="BASE_COLOR",
    )
    assert ok_c and not errs_c, (errs_c, warns_c)
    assert "0 missing" in summary_c and "unticked" not in summary_c, summary_c
    assert not any("unticked" in w for w in warns_c), warns_c
    report_c = bpy.data.texts["BeamNG import \u2013 tveh base"].as_string()
    assert "unticked" not in report_c, report_c

    # Case D: Picker dialog alert row logic (.dae & .cdae, toggles live, hidden in ALL / no-config)
    class _Item:
        def __init__(self, path, used_by_config, selected):
            self.path = path
            self.display_name = os.path.basename(path)
            self.used_by_config = used_by_config
            self.selected = selected

    m_body = _Item("vehicles/tveh/body.dae", True, True)
    m_drive = _Item("vehicles/tveh/drivetrain.dae", True, False)
    m_opt = _Item("vehicles/tveh/extra.dae", False, False)
    models = [m_body, m_drive, m_opt]

    # Unticked used_by_config file -> warning shown in CONFIG & CONFIG_PLUS_HIDDEN
    w1 = bng_picker._picker_unticked_warning(models, "vehicles/tveh/base.pc", "CONFIG")
    assert w1 == "drivetrain.dae is unticked but this config needs it. Parts will be missing.", w1
    w1b = bng_picker._picker_unticked_warning(models, "vehicles/tveh/base.pc", "CONFIG_PLUS_HIDDEN")
    assert w1b == w1

    # Re-ticking makes warning disappear
    m_drive.selected = True
    assert bng_picker._picker_unticked_warning(models, "vehicles/tveh/base.pc", "CONFIG") == ""

    # Unticking again re-shows it; hidden in ALL ("Everything") and no-config modes
    m_drive.selected = False
    assert bng_picker._picker_unticked_warning(models, "vehicles/tveh/base.pc", "ALL") == ""
    assert bng_picker._picker_unticked_warning(models, bng_picker._NO_CONFIG_ID, "CONFIG") == ""

    # Works identically for .cdae filenames and multiple unticked files
    c_items = [
        _Item("vehicles/tveh/body.cdae", True, False),
        _Item("vehicles/tveh/drivetrain.cdae", True, False),
    ]
    w2 = bng_picker._picker_unticked_warning(c_items, "vehicles/tveh/base.pc", "CONFIG")
    assert "body.cdae" in w2 and "drivetrain.cdae" in w2 and "Parts will be missing." in w2, w2

    # Exercise WM_OT_collada_beamng_picker.draw() alert row directly with a mock UILayout
    class _FakeRow:
        def __init__(self, labels_out):
            self.alert = False
            self._labels = labels_out
        def label(self, text="", icon="NONE"):
            self._labels.append((self.alert, icon, text))
        def prop(self, *a, **kw):
            pass
        def operator(self, *a, **kw):
            return type("_Op", (), {})()
        def row(self, *a, **kw):
            return _FakeRow(self._labels)
        def box(self):
            return _FakeRow(self._labels)
        def template_list(self, *a, **kw):
            pass

    class _FakePickerOp:
        filepath = zp
        vehicle_name = "tveh"
        config_path = "vehicles/tveh/base.pc"
        parts_mode = "CONFIG"
        common_status = "not found"
        models = [m_body, m_drive]
        def __init__(self, labels_out):
            self.layout = _FakeRow(labels_out)

    labels_unticked = []
    bng_picker.WM_OT_collada_beamng_picker.draw(_FakePickerOp(labels_unticked), bpy.context)
    alert_rows = [(a, ic, txt) for (a, ic, txt) in labels_unticked if a]
    assert len(alert_rows) == 1 and alert_rows[0][1] == "ERROR" and "drivetrain.dae" in alert_rows[0][2], alert_rows

    m_drive.selected = True
    labels_ticked = []
    bng_picker.WM_OT_collada_beamng_picker.draw(_FakePickerOp(labels_ticked), bpy.context)
    assert not any(a for (a, _ic, _txt) in labels_ticked), labels_ticked

    print("  PASS bug2_unticked_dae_skipped_reporting")


def run_codex_fixes():
    import math
    from io_scene_collada.beamng.expr import eval_modifier_expr
    from io_scene_collada.beamng.parts import PartDef, MeshRef, NodeDef
    from io_scene_collada.beamng.resolve import (
        PcConfig,
        ResolvedLight,
        ResolvedNode,
        _eval_node_transform_opts,
        compute_prop_placement_pure,
        resolve_config,
    )
    from io_scene_collada.beamng.picker import _create_beamng_light_objects
    from io_scene_collada.importer import scene as scene_mod
    from io_scene_collada.import_collada import DocumentImporter, ImportSettings

    # 1. Huge integer (10**400) / non-finite float overflow guards in beamng/resolve.py & expr.py
    huge = 10 ** 400
    val_em, w_em = eval_modifier_expr(huge, {}, {})
    assert val_em is None and w_em is not None, (val_em, w_em)

    nodes_by_id = {
        "n0": ResolvedNode(id="n0", pos=(0.0, 0.0, 0.0), part_name="p", slot_path="main", groups=("g",)),
        "nx": ResolvedNode(id="nx", pos=(1.0, 0.0, 0.0), part_name="p", slot_path="main", groups=("g",)),
        "ny": ResolvedNode(id="ny", pos=(0.0, 1.0, 0.0), part_name="p", slot_path="main", groups=("g",)),
    }
    prop_warns = []
    pl = compute_prop_placement_pure(
        {
            "idRef:": "n0", "idX:": "nx", "idY:": "ny",
            "baseTranslation": {"x": huge, "y": 0.0, "z": 0.0},
            "min": huge,
            "offset": huge,
        },
        {},
        nodes_by_id,
        {},
        {},
        warnings=prop_warns,
    )
    assert pl is not None and all(math.isfinite(c) for c in pl.pos), pl
    assert len(prop_warns) >= 3, f"Expected overflow warnings for baseTranslation/min/offset, got {prop_warns}"

    nt_warns = []
    _r, offs, _m, _ig = _eval_node_transform_opts(
        {"nodeOffset": {"x": huge, "y": 1.0, "z": float("inf")}},
        {},
        {},
        nt_warns,
    )
    assert offs[0] == (0.0, 1.0, 0.0), offs
    assert len(nt_warns) >= 2, f"Expected overflow/non-finite warnings, got {nt_warns}"

    # Light prop with huge brightness & non-finite range
    pdef = PartDef(
        name="p_main",
        file="p.jbeam",
        slot_types=["main"],
        nodes=[
            NodeDef(id="n0", x=0.0, y=0.0, z=0.0, groups=("g",)),
            NodeDef(id="nx", x=1.0, y=0.0, z=0.0, groups=("g",)),
            NodeDef(id="ny", x=0.0, y=1.0, z=0.0, groups=("g",)),
        ],
        light_props=[
            MeshRef(
                mesh="SPOTLIGHT",
                is_expr=False,
                kind="light",
                raw_row={
                    "idRef:": "n0", "idX:": "nx", "idY:": "ny",
                    "lightBrightness": huge,
                    "lightRange": float("inf"),
                },
            ),
        ],
    )
    pc = PcConfig(path="base.pc", fmt=2, model="p", main_part_name="p_main", main_part_path="/", by_name={"main": "p_main"})
    r_cfg = resolve_config(pc, {"p_main": pdef}, {})
    assert len(r_cfg.lights) == 1
    assert math.isfinite(r_cfg.lights[0].brightness) and r_cfg.lights[0].brightness == 1.0
    assert math.isfinite(r_cfg.lights[0].range_m) and r_cfg.lights[0].range_m == 10.0
    assert len(r_cfg.warnings) >= 2, f"Expected light overflow warnings, got {r_cfg.warnings}"
    print("  PASS codex1_overflow_float")

    # 2. MAX_IMPORTED_OBJECTS enforced before every created object (single node with many instances)
    reset()
    inst_geoms_xml = "\n".join(f'        <instance_geometry url="#g0"/>' for _ in range(25))
    dae_cap = f"""<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <asset><up_axis>Z_UP</up_axis></asset>
  <library_cameras>
    <camera id="c0"><optics><technique_common><perspective><xfov>45</xfov><znear>0.1</znear><zfar>100</zfar></perspective></technique_common></optics></camera>
  </library_cameras>
  <library_lights>
    <light id="l0"><technique_common><point><color>1 1 1</color></point></technique_common></light>
  </library_lights>
  <library_geometries>
    <geometry id="g0" name="g0"><mesh>
      <source id="g0-p"><float_array id="g0-pa" count="9">0 0 0 1 0 0 0 1 0</float_array>
        <technique_common><accessor source="#g0-pa" count="3" stride="3"><param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/></accessor></technique_common>
      </source>
      <vertices id="g0-v"><input semantic="POSITION" source="#g0-p"/></vertices>
      <triangles count="1"><input semantic="VERTEX" source="#g0-v" offset="0"/><p>0 1 2</p></triangles>
    </mesh></geometry>
  </library_geometries>
  <library_visual_scenes>
    <visual_scene id="Scene">
      <node id="BigNode" name="BigNode" type="NODE">
{inst_geoms_xml}
        <instance_camera url="#c0"/>
        <instance_light url="#l0"/>
      </node>
      <node id="EmptyAfterCap" name="EmptyAfterCap" type="NODE"/>
    </visual_scene>
  </library_visual_scenes>
  <scene><instance_visual_scene url="#Scene"/></scene>
</COLLADA>"""
    cap_path = os.path.join(tmpdir, "cap_multi_inst.dae")
    with open(cap_path, "w", encoding="utf-8") as f:
        f.write(dae_cap)
    old_cap = scene_mod.MAX_IMPORTED_OBJECTS
    try:
        scene_mod.MAX_IMPORTED_OBJECTS = 5
        imp = DocumentImporter(bpy.context, ImportSettings(filepath=cap_path))
        imp.import_document()
        assert len(bpy.data.objects) == 5, f"Expected exactly 5 objects under cap=5, got {len(bpy.data.objects)}"
        cap_warns = [w for w in imp.warnings if "Reached object limit" in w]
        assert len(cap_warns) == 1, f"Expected cap warning once, got {cap_warns}"
    finally:
        scene_mod.MAX_IMPORTED_OBJECTS = old_cap
    print("  PASS codex2_object_cap_per_instance")

    # 3 & 4. Light range_m -> cutoff_distance and brightness 0 / dim without floor=1.0
    reset()
    root_coll = bpy.data.collections.new("LightTest")
    bpy.context.scene.collection.children.link(root_coll)
    ident = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    lights_in = [
        ResolvedLight(kind="SPOT", func="headlight", part_name="p", slot_path="s", pos=(0.0, 0.0, 0.0), rot_mat3=ident, range_m=25.0, brightness=2.0),
        ResolvedLight(kind="SPOT", func="zero", part_name="p", slot_path="s", pos=(0.0, 0.0, 0.0), rot_mat3=ident, range_m=0.0, brightness=0.0),
        ResolvedLight(kind="POINT", func="dim", part_name="p", slot_path="s", pos=(0.0, 0.0, 0.0), rot_mat3=ident, range_m=-3.0, brightness=0.01),
        ResolvedLight(kind="POINT", func="infrange", part_name="p", slot_path="s", pos=(0.0, 0.0, 0.0), rot_mat3=ident, range_m=float("inf"), brightness=0.005),
    ]
    n_created = _create_beamng_light_objects(root_coll, lights_in)
    assert n_created == 4, n_created
    by_func = {o.get("beamng_func"): o.data for o in bpy.data.objects if o.type == "LIGHT"}
    assert by_func["headlight"].use_custom_distance is True
    assert abs(by_func["headlight"].cutoff_distance - 25.0) < 1e-4
    assert abs(by_func["headlight"].energy - 100.0) < 1e-4

    assert by_func["zero"].use_custom_distance is False
    assert abs(by_func["zero"].energy - 0.0) < 1e-6, f"Zero brightness must give 0 energy, got {by_func['zero'].energy}"

    assert by_func["dim"].use_custom_distance is False
    assert abs(by_func["dim"].energy - 0.5) < 1e-6, f"Dim brightness 0.01 must give 0.5 energy, got {by_func['dim'].energy}"

    assert by_func["infrange"].use_custom_distance is False
    assert abs(by_func["infrange"].energy - 0.25) < 1e-6, f"Dim brightness 0.005 must give 0.25 energy, got {by_func['infrange'].energy}"
    print("  PASS codex3_and_4_light_range_and_brightness")


mode = argv[2] if len(argv) > 2 else "all"
if mode in ("all", "bug1"):
    run_bug1()
if mode in ("all", "bug2"):
    run_bug2()
if mode in ("all", "codex"):
    run_codex_fixes()
print("ALL V1.8.1 BUGFIX TESTS PASSED")
'''


def main() -> int:
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    blender = find_blender5()
    with tempfile.TemporaryDirectory() as tmpdir:
        worker_path = os.path.join(tmpdir, "worker.py")
        with open(worker_path, "w", encoding="utf-8") as f:
            f.write(WORKER)
        res = subprocess.run(
            [blender, "--background", "--factory-startup", "--python", worker_path, "--", REPO_ROOT, tmpdir, mode],
            capture_output=True,
            text=True,
        )
        print(res.stdout)
        if res.returncode != 0 or "ALL V1.8.1 BUGFIX TESTS PASSED" not in res.stdout:
            print(res.stderr, file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
