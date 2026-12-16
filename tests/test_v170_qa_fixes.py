# SPDX-FileCopyrightText: 2026 Blender5-Collada Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Regression tests for all 11 v1.7 WIP QA findings (H1-H3, M1-M5, L1-L3).

Run inside Blender 5.0+:
    blender -b --python-exit-code 1 --python tests/test_v170_qa_fixes.py
"""

from __future__ import annotations

import glob
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import zipfile
import zlib

try:
    import bpy
    from mathutils import Euler, Matrix
except ImportError:
    _repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    _tools = os.path.join(_repo, ".tools")
    _b5 = os.environ.get("BLENDER_5X")
    if not (_b5 and os.path.exists(_b5)):
        _hits = []
        for _pat in (
            os.path.join(_tools, "blender-5.*", "blender.exe"),
            os.path.join(_tools, "blender-5.*", "blender"),
        ):
            _hits.extend(sorted(glob.glob(_pat)))
        _b5 = _hits[-1] if _hits else shutil.which("blender")
    if not _b5:
        raise RuntimeError("Blender 5.x executable not found; set BLENDER_5X")
    raise SystemExit(
        subprocess.call([_b5, "-b", "--python-exit-code", "1", "--python", os.path.abspath(__file__)])
    )

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import io_scene_collada  # noqa: E402
from io_scene_collada.beamng import overlay as bng_overlay  # noqa: E402
from io_scene_collada.beamng import skins_ui as bng_skins_ui  # noqa: E402
from io_scene_collada.beamng.check import run_beamng_checks  # noqa: E402
from io_scene_collada.beamng.expr import eval_modifier_expr, eval_slot_var_expr  # noqa: E402
from io_scene_collada.beamng.parts import PartIndex  # noqa: E402
from io_scene_collada.beamng.picker import _infer_instance_side_tag, execute_beamng_import  # noqa: E402
from io_scene_collada.beamng.resolve import ResolvedMesh, parse_pc, resolve_config  # noqa: E402
from io_scene_collada.beamng.tools_ui import (  # noqa: E402
    jbeam_prs_to_matrix,
    matrix_has_shear,
    matrix_to_jbeam_prs,
)

io_scene_collada.register()


def reset() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _make_png(rgba: tuple[int, int, int, int]) -> bytes:
    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    w, h = 4, 4
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    raw = b"".join(b"\x00" + bytes(rgba) * w for _ in range(h))
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw)) + _chunk(b"IEND", b"")


tmpdir = tempfile.mkdtemp(prefix="b5c_v170_qa_")

# ===========================================================================
# H1: Re-exporting linked duplicates preserves per-object materialOverride
#     in BOTH .dae and .cdae round-trips.
# ===========================================================================
reset()
base = bpy.data.materials.new("disc_brake")
fl = bpy.data.materials.new("disc_brake_FL")
fr = bpy.data.materials.new("disc_brake_FR")
bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=0.15, depth=0.03)
ob_a = bpy.context.object
ob_a.name = "disc_a"
ob_a.data.materials.append(base)
ob_b = bpy.data.objects.new("disc_b", ob_a.data)
ob_c = bpy.data.objects.new("disc_c", ob_a.data)
bpy.context.scene.collection.objects.link(ob_b)
bpy.context.scene.collection.objects.link(ob_c)
ob_b.location.x = -1.5
ob_c.location.y = 1.5
ob_a.material_slots[0].link = "OBJECT"
ob_a.material_slots[0].material = fl
ob_b.material_slots[0].link = "OBJECT"
ob_b.material_slots[0].material = fr

h1_dae = os.path.join(tmpdir, "h1_discs.dae")
h1_cdae = os.path.join(tmpdir, "h1_discs.cdae")
assert bpy.ops.wm.collada_export(filepath=h1_dae) == {"FINISHED"}
assert bpy.ops.export_scene.beamng_cdae(filepath=h1_cdae) == {"FINISHED"}

# Verify .dae round-trip keeps distinct FL / FR / base materials on every linked duplicate
reset()
assert bpy.ops.wm.collada_import(filepath=h1_dae) == {"FINISHED"}
by_nm_dae = {
    o.name: [o.material_slots[i].material.name if o.material_slots[i].material else None for i in {p.material_index for p in o.data.polygons}]
    for o in bpy.data.objects
    if o.type == "MESH"
}
assert by_nm_dae["disc_a"] == ["disc_brake_FL"], by_nm_dae
assert by_nm_dae["disc_b"] == ["disc_brake_FR"], by_nm_dae
assert by_nm_dae["disc_c"] == ["disc_brake"], by_nm_dae

# Verify .cdae round-trip keeps distinct FL / FR / base materials too
reset()
assert bpy.ops.import_scene.beamng_cdae(filepath=h1_cdae) == {"FINISHED"}
by_nm_cdae = {
    o.name: [o.material_slots[i].material.name if o.material_slots[i].material else None for i in {p.material_index for p in o.data.polygons}]
    for o in bpy.data.objects
    if o.type == "MESH"
}
assert by_nm_cdae["disc_a"] == ["disc_brake_FL"], by_nm_cdae
assert by_nm_cdae["disc_b"] == ["disc_brake_FR"], by_nm_cdae
assert by_nm_cdae["disc_c"] == ["disc_brake"], by_nm_cdae
print("  PASS H1_linked_duplicate_material_override_dae_and_cdae")


# ===========================================================================
# H2: Exported node names honor beamng_dae_name (stripping " [FL]" suffixes),
#     disambiguate collisions within an export set, and BeamNG Check detects
#     clashes on the exported name.
# ===========================================================================
reset()
me_disc = bpy.data.meshes.new("brake_disc_plain")
me_disc.from_pydata([(0, 0, 0), (0.1, 0, 0), (0, 0.1, 0)], [], [(0, 1, 2)])
me_disc.materials.append(bpy.data.materials.new("disc_mat"))

ob_fl = bpy.data.objects.new("brake_disc_plain [FL]", me_disc)
ob_fl["beamng_dae_name"] = "brake_disc_plain"
ob_fl["beamng_part"] = "test_brake"
ob_fl["beamng_placed"] = True
ob_fl["beamng_at_origin"] = True
bpy.context.scene.collection.objects.link(ob_fl)

# Single instance export -> writes exact "brake_disc_plain" node name in both .dae and .cdae
h2_single_dae = os.path.join(tmpdir, "h2_single.dae")
h2_single_cdae = os.path.join(tmpdir, "h2_single.cdae")
assert bpy.ops.wm.collada_export(filepath=h2_single_dae) == {"FINISHED"}
assert bpy.ops.export_scene.beamng_cdae(filepath=h2_single_cdae) == {"FINISHED"}
with open(h2_single_dae, encoding="utf-8") as fh:
    dae_nodes = re.findall(r'<node id="[^"]*" name="([^"]*)"', fh.read())
assert dae_nodes == ["brake_disc_plain"], dae_nodes

reset()
assert bpy.ops.import_scene.beamng_cdae(filepath=h2_single_cdae) == {"FINISHED"}
assert [o.name for o in bpy.data.objects if o.type == "MESH"] == ["brake_disc_plain"]

# Two origin-snapped duplicates mapping to the same beamng_dae_name -> BeamNG Check flags name_clash!
reset()
me_t = bpy.data.meshes.new("tire_01a_16x8_29")
me_t.from_pydata([(0, 0, 0), (0.1, 0, 0), (0, 0.1, 0)], [], [(0, 1, 2)])
me_t.materials.append(bpy.data.materials.new("tire_mat"))
t1 = bpy.data.objects.new("tire_01a_16x8_29 [FL]", me_t)
t2 = bpy.data.objects.new("tire_01a_16x8_29 [FR]", me_t)
for ob_t in (t1, t2):
    ob_t["beamng_dae_name"] = "tire_01a_16x8_29"
    ob_t["beamng_part"] = "tire_part"
    ob_t["beamng_placed"] = True
    ob_t["beamng_at_origin"] = True
    bpy.context.scene.collection.objects.link(ob_t)

findings_h2 = run_beamng_checks([t1, t2])
f_ids_h2 = {f.check_id for f in findings_h2}
assert "name_clash" in f_ids_h2, f"Expected name_clash on duplicate origin tires, got {f_ids_h2}"
assert "lod_suffix" not in f_ids_h2, f"JBeam-referenced tire_01a_16x8_29 should not trigger lod_suffix: {f_ids_h2}"

# Exporting both duplicates keeps the first as 'tire_01a_16x8_29' and disambiguates the second
h2_dup_dae = os.path.join(tmpdir, "h2_dup.dae")
assert bpy.ops.wm.collada_export(filepath=h2_dup_dae) == {"FINISHED"}
with open(h2_dup_dae, encoding="utf-8") as fh:
    dup_nodes = re.findall(r'<node id="[^"]*" name="([^"]*)"', fh.read())
assert "tire_01a_16x8_29" in dup_nodes and len(set(dup_nodes)) == 2, dup_nodes
print("  PASS H2_exported_dae_names_and_check_clash")


# ===========================================================================
# H3: wm.collada_beamng_import_part honors parent slot nodeOffset, vehicle
#     resolved vars/components, groups, and $= expression meshes.
# ===========================================================================
reset()
# Build a minimal valid DAE with two meshes: 'wheel_alloy' and 'expr_badge_sport'
bpy.ops.mesh.primitive_cube_add(size=0.2)
bpy.context.object.name = "wheel_alloy"
bpy.ops.mesh.primitive_cube_add(size=0.1)
bpy.context.object.name = "expr_badge_sport"
h3_dae = os.path.join(tmpdir, "h3_veh.dae")
assert bpy.ops.wm.collada_export(filepath=h3_dae) == {"FINISHED"}
with open(h3_dae, "rb") as fh:
    h3_dae_bytes = fh.read()

h3_jbeam = json.dumps({
    "h3_main": {
        "slotType": "main",
        "variables": [
            ["name", "type", "unit", "category", "default", "min", "max", "title", "description"],
            ["$trackoffset_F", "range", "+m", "Wheels", 0.0, -0.1, 0.1, "Track Offset", ""],
        ],
        "components": {"trim": {"badge": "sport"}},
        "slots": [
            ["type", "default", "description"],
            ["h3_hub_F", "h3_hub_F_std", "Front Hub"],
        ],
    },
    "h3_hub_F_std": {
        "slotType": "h3_hub_F",
        "slots": [
            ["type", "default", "description"],
            ["wheel_F_6", "", "Front Wheels", {
                "nodeOffset": {"x": "$=$trackoffset_F+0.31", "y": -1.463, "z": 0.46},
                "variables": {"$side_grp": "wheel_FL"},
            }],
        ],
        "flexbodies": [
            ["mesh", "[group]:", "nonFlexMaterials"],
            ["wheel_alloy", ["hub_grp"]],
        ],
    },
    "h3_wheel_16x7_F": {
        "slotType": "wheel_F_6",
        "flexbodies": [
            ["mesh", "[group]:", "nonFlexMaterials"],
            ["wheel_alloy", ["$side_grp", "wheelhub_FL"], [], {"pos": {"x": 0.541, "y": 0.0, "z": 0.0}}],
            ["wheel_alloy", ["wheel_FR", "wheelhub_FR"], [], {"pos": {"x": -0.541, "y": 0.0, "z": 0.0}}],
            ["$='expr_badge_'..$components.trim.badge", ["badge_grp"]],
        ],
    },
})
h3_pc = json.dumps({
    "format": 2,
    "parts": {"h3_hub_F": "h3_hub_F_std"},
    "vars": {"$trackoffset_F": 0.05},
})
h3_zip = os.path.join(tmpdir, "h3_veh.zip")
with zipfile.ZipFile(h3_zip, "w", zipfile.ZIP_DEFLATED) as zf:
    zf.writestr("vehicles/h3_veh/h3_veh.dae", h3_dae_bytes)
    zf.writestr("vehicles/h3_veh/h3_veh.jbeam", h3_jbeam)
    zf.writestr("vehicles/h3_veh/base.pc", h3_pc)

reset()
ok, _s, _w, errs = execute_beamng_import(
    bpy.context, filepath=h3_zip, beamng_config="base", beamng_parts_mode="CONFIG",
    use_common=False, beamng_materials="BASE_COLOR",
)
assert ok and not errs, errs
assert bpy.ops.wm.collada_beamng_import_part(
    filepath=h3_zip,
    part_name="h3_wheel_16x7_F",
    slot_path="/h3_hub_F/wheel_F_6/",
    parent_collection="h3_hub_F_std",
    config_name="base",
    use_common=False,
    beamng_materials="BASE_COLOR",
) == {"FINISHED"}

part_coll = bpy.data.collections["h3_wheel_16x7_F"]
imp_obs = list(part_coll.objects)
# Expect 2 wheels at (+-0.901, -1.463, 0.46) since 0.541 + (0.05 + 0.31) = 0.901, plus 1 $= expression badge!
wheel_obs = [o for o in imp_obs if o.get("beamng_dae_name") == "wheel_alloy"]
badge_obs = [o for o in imp_obs if o.get("beamng_dae_name") == "expr_badge_sport"]
assert len(wheel_obs) == 2, [o.name for o in imp_obs]
assert len(badge_obs) == 1, f"Expected $= expression mesh to import, got {[o.name for o in imp_obs]}"
xs = sorted(round(o.matrix_world.translation.x, 3) for o in wheel_obs)
ys = [round(o.matrix_world.translation.y, 3) for o in wheel_obs]
zs = [round(o.matrix_world.translation.z, 3) for o in wheel_obs]
assert xs == [-0.901, 0.901], f"Wrong wheel X (missing slot nodeOffset/vars?): {xs}"
assert ys == [-1.463, -1.463] and zs == [0.46, 0.46], (ys, zs)
fl_w = next(o for o in wheel_obs if o.matrix_world.translation.x > 0)
assert json.loads(fl_w["beamng_groups"]) == ["wheel_FL", "wheelhub_FL"], fl_w.get("beamng_groups")
print("  PASS H3_import_part_slot_offset_vars_groups_and_expr")


# ===========================================================================
# M1: Skin & Paint UI never leaks Vehicle A's values onto Vehicle B
# ===========================================================================
reset()
sc = bpy.context.scene


def _mkveh(name, paints):
    c = bpy.data.collections.new(name)
    sc.collection.children.link(c)
    c["beamng_vehicle"] = name
    c["beamng_source_path"] = "/x.zip"
    c["beamng_config"] = "cfg"
    c["beamng_paints"] = json.dumps([[*p, 0.5, 0.5, 0.5, 0.05] for p in paints])
    ob = bpy.data.objects.new(name + "_body", bpy.data.meshes.new(name))
    c.objects.link(ob)
    return c, ob


veh_a, ob_va = _mkveh("vehA", [(1, 0, 0), (0, 1, 0), (0, 0, 1)])
veh_b, ob_vb = _mkveh("vehB", [(1, 1, 1), (0.2, 0.2, 0.2), (0.5, 0.5, 0)])
bpy.context.view_layer.objects.active = ob_va
bng_skins_ui.sync_skin_ui_from_collection(sc, veh_a)
assert sc.collada_beamng_ui_target == "vehA"

# User selects vehB and tweaks Paint 1 before syncing UI -> must sync to B and NOT overwrite B with A's Paints 2/3!
bpy.context.view_layer.objects.active = ob_vb
sc.collada_beamng_paint1_color = (0.9, 0.4, 0.1)
paints_b_after = json.loads(veh_b["beamng_paints"])
assert [round(v, 2) for v in paints_b_after[1][:3]] == [0.2, 0.2, 0.2], f"VehA leaked Paint 2 onto VehB: {paints_b_after}"
assert [round(v, 2) for v in paints_b_after[2][:3]] == [0.5, 0.5, 0.0], f"VehA leaked Paint 3 onto VehB: {paints_b_after}"
assert sc.collada_beamng_ui_target == "vehB"
# Now that UI is synced to vehB, editing Paint 1 updates ONLY Paint 1 on vehB
sc.collada_beamng_paint1_color = (0.9, 0.4, 0.1)
paints_b_final = json.loads(veh_b["beamng_paints"])
assert [round(v, 2) for v in paints_b_final[0][:3]] == [0.9, 0.4, 0.1], paints_b_final
assert [round(v, 2) for v in paints_b_final[1][:3]] == [0.2, 0.2, 0.2], paints_b_final
print("  PASS M1_skin_paint_ui_no_cross_vehicle_leak")


# ===========================================================================
# M2: Slots with maxRecursion expand cleanly without cycle warnings and
#     advance self-referential slot variables ($prefix = $= $prefix + 1).
# ===========================================================================
bollard_jbeam = json.dumps({
    "roadblock": {
        "slotType": "main",
        "variables": [
            ["name", "type", "unit", "category", "default", "min", "max", "title", "description"],
            ["$bollard_spacing", "range", "m", "Bollards", 1.5, 0.9, 2.5, "Spacing", ""],
        ],
        "slots2": [
            ["name", "allowTypes", "denyTypes", "default", "description"],
            ["bollard", ["bollard"], [], "bollard", "Bollard", {"variables": {"$prefix": 1}}],
        ],
    },
    "bollard": {
        "slotType": "bollard",
        "slots2": [
            ["name", "allowTypes", "denyTypes", "default", "description"],
            ["bollard2", ["bollard"], [], "", "Next Bollard", {
                "maxRecursion": 4,
                "nodeMove": {"x": "$= ($prefix-1) * $bollard_spacing", "y": 0, "z": 0},
                "variables": {"$prefix": "$= $prefix + 1", "$prefixPretty": "$= 'c'..($prefix + 1)"},
            }],
        ],
        "flexbodies": [
            ["mesh", "[group]:", "nonFlexMaterials"],
            ["bollard_pole", ["pole"]],
        ],
    },
})
pc_5 = json.dumps({
    "format": 2,
    "parts": {
        "/bollard/": "bollard",
        "/bollard/bollard2/": "bollard",
        "/bollard/bollard2/bollard2/": "bollard",
        "/bollard/bollard2/bollard2/bollard2/": "bollard",
        "/bollard/bollard2/bollard2/bollard2/bollard2/": "bollard",
    },
})
idx_m2 = PartIndex()
idx_m2.add_jbeam_text(bollard_jbeam, "vehicles/bollard/bollard.jbeam")
res_m2 = resolve_config(parse_pc(pc_5, "vehicles/bollard/5_closed.pc"), idx_m2.parts, {}, own_meshes={"bollard_pole"})
assert res_m2.cycles == 0, f"Unexpected cycles: {res_m2.warnings}"
poles = [m for m in res_m2.meshes if m.name == "bollard_pole"]
assert len(poles) == 5, f"Expected 5 bollards, got {len(poles)}"
pole_xs = sorted(round(m.placement_pos[0], 3) for m in poles)
assert pole_xs == [0.0, 1.5, 3.0, 4.5, 6.0], f"Wrong bollard X spacing: {pole_xs}"
# Also confirm true cycle WITHOUT maxRecursion is still caught!
cycle_jbeam = json.dumps({
    "cyc_a": {"slotType": "main", "slots": [["type", "default", "description"], ["s_b", "cyc_b", "B"]]},
    "cyc_b": {"slotType": "s_b", "slots": [["type", "default", "description"], ["s_a", "cyc_a", "A"]]},
})
idx_cyc = PartIndex()
idx_cyc.add_jbeam_text(cycle_jbeam, "cyc.jbeam")
res_cyc = resolve_config(parse_pc("{}", "cyc.pc"), idx_cyc.parts, {})
assert res_cyc.cycles == 1, f"Expected 1 cycle without maxRecursion, got {res_cyc.cycles}"
print("  PASS M2_max_recursion_slots_and_cycle_guard")


# ===========================================================================
# M3: JBeam overlay survives File > Open / New and add-on re-registration
# ===========================================================================
reset()
assert bng_overlay._on_load_post in bpy.app.handlers.load_post, "load_post handler dropped on factory reset!"
c_ov = bpy.data.collections.new("veh_ov")
bpy.context.scene.collection.children.link(c_ov)
c_ov[bng_overlay.JBEAM_NODES_PROP] = json.dumps([["n1", 0, 0, 0, "p"], ["n2", 1, 0, 0, "p"]])
bpy.context.scene.collada_beamng_show_nodes = True
ov_blend = os.path.join(tmpdir, "m3_ov.blend")
bpy.ops.wm.save_as_mainfile(filepath=ov_blend)
bpy.ops.wm.open_mainfile(filepath=ov_blend)
assert bpy.context.scene.collada_beamng_show_nodes is True
assert bng_overlay._DRAW_HANDLER_3D is not None, "Overlay 3D draw handler missing after open_mainfile!"
io_scene_collada.unregister()
assert bng_overlay._DRAW_HANDLER_3D is None
io_scene_collada.register()
assert bng_overlay._DRAW_HANDLER_3D is not None, "Overlay 3D draw handler missing after re-register!"
bpy.context.scene.collada_beamng_show_nodes = False
print("  PASS M3_overlay_persistent_handlers_and_reregister")


# ===========================================================================
# M4: Expression evaluator math functions (sin/cos/rad/sqrt/square/pi) & '^'
# ===========================================================================
v_m4 = {"$trampoline_size": 2.0, "$occupant_camPitch": 10.0}
n1, w1 = eval_modifier_expr("$=($trampoline_size*0.5*(3^(1/2)))", v_m4, {})
assert w1 is None and n1 is not None and abs(n1 - math.sqrt(3.0)) < 1e-6, (n1, w1)
# Lua '^' precedence: -2^2 == -4, 2^3^2 == 512, 2^-3 == 0.125
assert eval_modifier_expr("$= -2^2", {}, {})[0] == -4.0
assert eval_modifier_expr("$= 2^3^2", {}, {})[0] == 512.0
assert eval_modifier_expr("$= 2^-3", {}, {})[0] == 0.125
# Occupant expression from stock common/passengers/occupant_generic.jbeam
n2, w2 = eval_modifier_expr("$= 0.03 - 0.2024 * sin(rad(17.53 + clamp($occupant_camPitch or 0, -30, 30)))", v_m4, {})
expected_n2 = 0.03 - 0.2024 * math.sin(math.radians(17.53 + 10.0))
assert w2 is None and n2 is not None and abs(n2 - expected_n2) < 1e-6, (n2, w2)
assert abs(eval_modifier_expr("$= cos(pi) + sqrt(16) + square(3) + deg(pi/2)", {}, {})[0] - (-1.0 + 4.0 + 9.0 + 90.0)) < 1e-6
assert eval_slot_var_expr("$= 'c'..(1 + 1)", {}, {}) == "c2"
print("  PASS M4_expr_math_functions_and_power")


# ===========================================================================
# M5: Skin switching reuses existing packed archive images (0 orphan growth)
# ===========================================================================
reset()
bpy.ops.mesh.primitive_cube_add(size=1.0)
ob_m5 = bpy.context.object
ob_m5.name = "m5_body"
ob_m5.data.materials.append(bpy.data.materials.new("m5_mat"))
m5_dae = os.path.join(tmpdir, "m5_car.dae")
assert bpy.ops.wm.collada_export(filepath=m5_dae) == {"FINISHED"}
with open(m5_dae, "rb") as fh:
    m5_dae_bytes = fh.read()

m5_mats = json.dumps({
    "m5_mat": {
        "name": "m5_mat",
        "mapTo": "m5_mat",
        "version": 1.5,
        "Stages": [{"baseColorMap": "base.png"}],
    },
    "m5_mat.skin.red": {
        "name": "m5_mat.skin.red",
        "mapTo": "m5_mat",
        "version": 1.5,
        "Stages": [{"baseColorMap": "base.png"}, {"baseColorMap": "red.png"}],
    },
    "m5_mat.skin.blue": {
        "name": "m5_mat.skin.blue",
        "mapTo": "m5_mat",
        "version": 1.5,
        "Stages": [{"baseColorMap": "base.png"}, {"baseColorMap": "blue.png"}],
    },
})
m5_jbeam = json.dumps({
    "m5_main": {
        "slotType": "main",
        "slots": [["type", "default", "description"], ["paint_design", "", "Paint Design"]],
        "flexbodies": [["mesh", "[group]:", "nonFlexMaterials"], ["m5_body", ["body"]]],
    },
    "m5_skin_red": {"slotType": "paint_design", "globalSkin": "red", "information": {"name": "Red"}},
    "m5_skin_blue": {"slotType": "paint_design", "globalSkin": "blue", "information": {"name": "Blue"}},
})
m5_zip = os.path.join(tmpdir, "m5_car.zip")
with zipfile.ZipFile(m5_zip, "w", zipfile.ZIP_DEFLATED) as zf:
    zf.writestr("vehicles/m5_car/m5_car.dae", m5_dae_bytes)
    zf.writestr("vehicles/m5_car/main.materials.json", m5_mats)
    zf.writestr("vehicles/m5_car/m5_car.jbeam", m5_jbeam)
    zf.writestr("vehicles/m5_car/base.pc", json.dumps({"format": 2, "parts": {}}))
    zf.writestr("vehicles/m5_car/base.png", _make_png((200, 200, 200, 255)))
    zf.writestr("vehicles/m5_car/red.png", _make_png((220, 40, 40, 255)))
    zf.writestr("vehicles/m5_car/blue.png", _make_png((40, 80, 220, 255)))

reset()
ok, _s, _w, errs = execute_beamng_import(
    bpy.context, filepath=m5_zip, beamng_config="base", beamng_parts_mode="CONFIG",
    use_common=False, beamng_materials="PBR",
)
assert ok and not errs, errs
root_m5 = next(c for c in bpy.data.collections if c.get("beamng_vehicle"))
for sk in ({"skin": "red"}, {"skin": "blue"}, {}, {"skin": "red"}, {"skin": "blue"}, {}):
    bng_skins_ui.apply_skins_to_vehicle_collection(root_m5, sk)
# At most 3 distinct images (base.png, red.png, blue.png) — ZERO duplicates like base.png.001!
img_names = sorted(i.name for i in bpy.data.images)
assert len(bpy.data.images) <= 3, f"Image cache leaked duplicates across skin switches: {img_names}"
assert not any(nm.endswith(".001") for nm in img_names), img_names
print("  PASS M5_skin_switch_reuses_packed_images")


# ===========================================================================
# L1: Copy JBeam detects shear and emits clean single-axis mirror (-1, 1, 1)
# ===========================================================================
t_mat = Matrix.Translation((0.8, -1.4, 0.45))
sheared = t_mat @ Matrix.Diagonal((2.0, 1.0, 1.0, 1.0)) @ Euler((0.0, 0.0, 0.6)).to_matrix().to_4x4()
assert matrix_has_shear(sheared) is True, "Expected shear detection on non-uniform scale * rotation"
pure_trs = t_mat @ Euler((0.2, -0.3, 0.6), "ZXY").to_matrix().to_4x4() @ Matrix.Diagonal((2.0, 0.5, 1.5, 1.0))
assert matrix_has_shear(pure_trs) is False, "Pure T*R*S should not trigger shear"

mirror_x = t_mat @ Matrix.Diagonal((-1.0, 1.0, 1.0, 1.0))
assert matrix_has_shear(mirror_x) is False
mp, mr, ms = matrix_to_jbeam_prs(mirror_x)
assert mr == (0.0, 0.0, 0.0), f"Expected clean (0,0,0) rot for X mirror, got {mr}"
assert ms == (-1.0, 1.0, 1.0), f"Expected clean (-1,1,1) scale for X mirror, got {ms}"
rebuilt = jbeam_prs_to_matrix(mp, mr, ms)
max_diff = max(abs(rebuilt[r][c] - mirror_x[r][c]) for r in range(4) for c in range(4))
assert max_diff < 1e-4, max_diff
print("  PASS L1_copy_jbeam_shear_detection_and_mirror")


# ===========================================================================
# L2: BeamNG Check accepts stock uppercase suffixes & untouched orig_matrix
# ===========================================================================
reset()
me_l2 = bpy.data.meshes.new("pickup_headlight_R")
me_l2.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
me_l2.materials.append(bpy.data.materials.new("hl_mat"))
ob_l2 = bpy.data.objects.new("pickup_headlight_R", me_l2)
ob_l2.rotation_euler = (0.3, 0.0, 0.0)
bpy.context.scene.collection.objects.link(ob_l2)
bpy.context.view_layer.update()
ob_l2["beamng_orig_matrix"] = [float(ob_l2.matrix_world[r][c]) for r in range(4) for c in range(4)]
ob_l2["beamng_dae_name"] = "pickup_headlight_R"
ob_l2["beamng_part"] = "pickup_headlight_R"

l2_findings = run_beamng_checks([ob_l2])
l2_ids = {f.check_id for f in l2_findings}
assert "name_convention" not in l2_ids, f"Stock _R suffix should be valid: {l2_ids}"
assert "unapplied_transform" not in l2_ids, f"Untouched stock orig_matrix should not flag unapplied_transform: {l2_ids}"
# Modifying rotation after import SHOULD flag unapplied_transform
ob_l2.rotation_euler = (0.8, 0.0, 0.0)
bpy.context.view_layer.update()
l2_mod_ids = {f.check_id for f in run_beamng_checks([ob_l2])}
assert "unapplied_transform" in l2_mod_ids, f"Modified transform should flag unapplied_transform: {l2_mod_ids}"
print("  PASS L2_beamng_check_stock_suffixes_and_orig_matrix")


# ===========================================================================
# L3: Spare tire at X=0 is labelled [Spare], never [R]
# ===========================================================================
insts_l3 = [
    ResolvedMesh(name="tire_01a_16x8_29", kind="flex", part_name="tire_F_16x8", slot_path="/wheel_F/tire_F/", slot_description="", placement_pos=(0.85, -1.46, 0.46), has_placement_transform=True),
    ResolvedMesh(name="tire_01a_16x8_29", kind="flex", part_name="tire_F_16x8", slot_path="/wheel_F/tire_F/", slot_description="", placement_pos=(-0.85, -1.46, 0.46), has_placement_transform=True),
    ResolvedMesh(name="tire_01a_16x8_29", kind="flex", part_name="tire_R_16x8", slot_path="/wheel_R/tire_R/", slot_description="", placement_pos=(0.85, 1.54, 0.46), has_placement_transform=True),
    ResolvedMesh(name="tire_01a_16x8_29", kind="flex", part_name="tire_R_16x8", slot_path="/wheel_R/tire_R/", slot_description="", placement_pos=(-0.85, 1.54, 0.46), has_placement_transform=True),
    ResolvedMesh(name="tire_01a_16x8_29", kind="flex", part_name="pickup_sparetire", slot_path="/pickup_frame/pickup_sparewheel/pickup_sparetire/", slot_description="", groups=("spare_tire",), placement_pos=(0.0, 2.1, 0.45), has_placement_transform=True),
]
tags_l3 = [_infer_instance_side_tag(rm, insts_l3) for rm in insts_l3]
assert tags_l3 == ["FL", "FR", "RL", "RR", "Spare"], f"Expected ['FL','FR','RL','RR','Spare'], got {tags_l3}"
# Also test a centered non-spare part with _R in slot path at x=0 -> must NOT get [R]!
rm_center = ResolvedMesh(name="bumper_bracket", kind="flex", part_name="bumper_R_center", slot_path="/bumper_R/", slot_description="", placement_pos=(0.0, 2.0, 0.5), has_placement_transform=True)
assert _infer_instance_side_tag(rm_center, [rm_center, insts_l3[0]]) == "", _infer_instance_side_tag(rm_center, [rm_center, insts_l3[0]])
print("  PASS L3_spare_tire_and_centered_side_tag")


# ===========================================================================
# Props placement (idRef/idX/idY + baseTranslation/baseTranslationGlobal +
# baseRotation + unit scale) & FlexMesh non-zero .dae node translation (-orig_t)
# ===========================================================================
reset()
bpy.ops.mesh.primitive_cube_add(size=10.0)  # 10 cm mesh with 0.01 scale (like us_semi_engine_fan)
ob_fan = bpy.context.object
ob_fan.name = "test_engine_fan"
ob_fan.location = (0.0, -3.68, 1.18)
ob_fan.scale = (0.01, 0.01, 0.01)

bpy.ops.mesh.primitive_cube_add(size=0.1)
ob_visor = bpy.context.object
ob_visor.name = "test_sunvisor"
ob_visor.location = (0.0, 0.0, 0.0)

bpy.ops.mesh.primitive_cube_add(size=0.1)
ob_orphan = bpy.context.object
ob_orphan.name = "test_orphan_prop"

bpy.ops.mesh.primitive_cube_add(size=0.1)
ob_wig = bpy.context.object
ob_wig.name = "test_wigwag_arm"
ob_wig.location = (-0.132, -1.75, 2.561)

p_dae = os.path.join(tmpdir, "prop_flex_veh.dae")
assert bpy.ops.wm.collada_export(filepath=p_dae) == {"FINISHED"}
with open(p_dae, "rb") as fh:
    p_dae_bytes = fh.read()

p_jbeam = json.dumps({
    "pf_main": {
        "slotType": "main",
        "slots": [
            ["type", "default", "description"],
            ["pf_engine", "pf_engine_i6", "Engine", {"nodeMove": {"x": 0.0, "y": 1.13, "z": 0.0}}],
        ],
        "nodes": [
            ["id", "posX", "posY", "posZ"],
            {"group": "cab"},
            ["rf1", 0.0, -1.98, 2.64],
            ["rf1l", 0.43, -1.98, 2.64],
            ["rf2", 0.0, -1.54, 2.64],
        ],
        "flexbodies": [
            ["mesh", "[group]:", "nonFlexMaterials"],
            # Torque3D FlexMesh quirk: pos = 2*orig_t places mesh at orig_t (-0.130, -1.748, 2.561)
            ["test_wigwag_arm", ["cab"], [], {"pos": {"x": -0.262, "y": -3.498, "z": 5.122}, "rot": {"x": 0, "y": 0, "z": 0}, "scale": {"x": 1, "y": 1, "z": 1}}],
        ],
        "props": [
            ["func", "mesh", "idRef:", "idX:", "idY:", "baseRotation", "rotation", "translation", "min", "max", "offset", "multiplier"],
            ["nop", "test_sunvisor", "rf1", "rf1l", "rf2", {"x": 0, "y": 0, "z": 0}, {"x": 0, "y": 0, "z": 0}, {"x": 0, "y": 0, "z": 0}, 0, 1, 0, 1, {"baseTranslationGlobal": {"x": 0.66, "y": -1.8, "z": 2.55}, "baseRotationGlobal": {"x": 0, "y": 0, "z": 0}}],
            ["nop", "test_orphan_prop", "missing_ref", "missing_x", "missing_y", {"x": 0, "y": 0, "z": 0}, {"x": 0, "y": 0, "z": 0}, {"x": 0, "y": 0, "z": 0}, 0, 1, 0, 1, {"baseTranslation": {"x": 0.1, "y": 0.2, "z": 0.3}}],
        ],
    },
    "pf_engine_i6": {
        "slotType": "pf_engine",
        "nodes": [
            ["id", "posX", "posY", "posZ"],
            ["en2r", -0.24, -2.33, 0.40],
            ["en2l", 0.24, -2.33, 0.40],
            ["en4r", -0.24, -2.33, 1.46],
        ],
        "props": [
            ["func", "mesh", "idRef:", "idX:", "idY:", "baseRotation", "rotation", "translation", "min", "max", "offset", "multiplier"],
            ["rpmspin", "test_engine_fan", "en2r", "en2l", "en4r", {"x": 180, "y": 0, "z": 0}, {"x": 0, "y": 1, "z": 0}, {"x": 0, "y": 0, "z": 0}, -360, 360, 0, 1, {"baseTranslation": {"x": 0.24, "y": 0.71, "z": -1.39}}],
        ],
    },
})
p_zip = os.path.join(tmpdir, "prop_flex_veh.zip")
with zipfile.ZipFile(p_zip, "w", zipfile.ZIP_DEFLATED) as zf:
    zf.writestr("vehicles/pf_veh/pf_veh.dae", p_dae_bytes)
    zf.writestr("vehicles/pf_veh/pf_veh.jbeam", p_jbeam)
    zf.writestr("vehicles/pf_veh/base.pc", json.dumps({"format": 2, "parts": {}}))

reset()
ok_p, _sp, _wp, errs_p = execute_beamng_import(
    bpy.context, filepath=p_zip, beamng_config="base", beamng_parts_mode="CONFIG",
    use_common=False, beamng_materials="BASE_COLOR",
)
assert ok_p and not errs_p, errs_p
bpy.context.view_layer.update()

from io_scene_collada.beamng import picker

fan_ob = bpy.data.objects["test_engine_fan"]
vis_ob = bpy.data.objects["test_sunvisor"]
root_pf = next(c for c in bpy.data.collections if c.get("beamng_vehicle"))
np_pf = next((c for c in root_pf.children if c.name == "Needs placement"), None)
# Prop rest-pose placement is 1.8 scope; these values are the current output, not yet verified against the game.
if picker.PLACE_PROPS:
    # 1. Engine fan shifted back by +1.13m (nodeMove) into engine bay, preserving 0.01 cm unit scale
    assert fan_ob.get("beamng_placed") is True
    fan_loc = fan_ob.matrix_world.translation
    assert abs(fan_loc.x - 0.0) < 0.01 and abs(fan_loc.y - (-2.59)) < 0.01 and abs(fan_loc.z - 1.11) < 0.01, fan_loc
    assert all(abs(s - 0.01) < 1e-4 for s in fan_ob.matrix_world.to_scale()), fan_ob.matrix_world.to_scale()
    assert not any(c.name == "Needs placement" for c in fan_ob.users_collection)

    # 2. Global-translated sunvisor placed at exact global coords
    assert vis_ob.get("beamng_placed") is True
    vis_loc = vis_ob.matrix_world.translation
    assert abs(vis_loc.x - 0.66) < 0.01 and abs(vis_loc.y - (-1.8)) < 0.01 and abs(vis_loc.z - 2.55) < 0.01, vis_loc
else:
    assert not fan_ob.get("beamng_placed")
    fan_loc = fan_ob.matrix_world.translation
    assert abs(fan_loc.x - 0.0) < 0.01 and abs(fan_loc.y - (-3.68)) < 0.01 and abs(fan_loc.z - 1.18) < 0.01, fan_loc
    assert np_pf is not None and fan_ob in list(np_pf.all_objects)

    assert not vis_ob.get("beamng_placed")
    vis_loc = vis_ob.matrix_world.translation
    assert abs(vis_loc.x - 0.0) < 0.01 and abs(vis_loc.y - 0.0) < 0.01 and abs(vis_loc.z - 0.0) < 0.01, vis_loc
    assert np_pf is not None and vis_ob in list(np_pf.all_objects)

# 3. Prop with missing ref nodes falls back cleanly to Needs placement
orp_ob = bpy.data.objects["test_orphan_prop"]
assert not orp_ob.get("beamng_placed")
assert np_pf is not None and orp_ob in list(np_pf.all_objects)

# 4. Wigwag flexbody with non-zero .dae node translation lands at (-0.130, -1.748, 2.561) and snaps back to Origin cleanly!
wig_ob = bpy.data.objects["test_wigwag_arm"]
wig_loc = wig_ob.matrix_world.translation
assert abs(wig_loc.x - (-0.130)) < 0.01 and abs(wig_loc.y - (-1.748)) < 0.01 and abs(wig_loc.z - 2.561) < 0.01, wig_loc
bpy.context.view_layer.objects.active = wig_ob
for o in bpy.data.objects:
    o.select_set(o == wig_ob)
assert bpy.ops.wm.collada_beamng_toggle_placement(mode="ORIGIN") == {"FINISHED"}
assert abs(wig_ob.matrix_world.translation.x - (-0.132)) < 0.005 and abs(wig_ob.matrix_world.translation.z - 2.561) < 0.005
print("  PASS PROP_PLACEMENT_AND_FLEXMESH_NONZERO_ORIG_T")

io_scene_collada.unregister()
print("ALL v1.7 QA + PROP PLACEMENT REGRESSION TESTS PASSED!")
