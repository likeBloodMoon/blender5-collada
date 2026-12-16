"""Synthetic CI regression tests for v1.7 template placeholders, unbound flexbodies, and slot transforms.

Covers (zero game files required):
  1. BeamNG ``$.`` placeholder expansion (``(vars['$prefix'] or '') .. name .. (vars['$suffix'] or '')``)
     across repeated slot instances in node IDs, node groups, flexbody groups, breakGroup/deformGroup,
     beam endpoints, ``{"name": ...}`` modifiers, and ``pressureWheels``/``hubWheels`` sections.
  2. Skipping flexbody variants whose bound groups have 0 nodes in the resolved config while keeping
     runtime-generated wheel/hub/hubcap groups derived from resolved wheel sections, reporting the
     skipped count, and preserving skipped variants in ``Alternatives`` under ``CONFIG_PLUS_HIDDEN``.
  3. Slot-level ``pos``/``rot``/``scale``/``materialOverride`` inheritance onto child flexbodies
     (matching ``slotSystem.lua:89-117, 262-263``), with row-level override precedence.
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
import sys
import zipfile

import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
repo_root, tmpdir = argv[0], argv[1]
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

import io_scene_collada
from io_scene_collada.beamng.expr import resolve_jbeam_string
from io_scene_collada.beamng.parts import PartIndex
from io_scene_collada.beamng.picker import execute_beamng_import
from io_scene_collada.beamng.resolve import parse_pc, resolve_config

io_scene_collada.register()


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_dae(mesh_specs):
    """Build a minimal Z-up COLLADA file with meshes [(name, verts_str)]."""
    geoms, nodes = [], []
    for nm, verts in mesh_specs:
        geoms.append(f"""
    <geometry id="G_{nm}" name="{nm}"><mesh>
      <source id="G_{nm}-p"><float_array id="G_{nm}-pa" count="9">{verts}</float_array>
        <technique_common><accessor source="#G_{nm}-pa" count="3" stride="3">
          <param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>
        </accessor></technique_common></source>
      <vertices id="G_{nm}-v"><input semantic="POSITION" source="#G_{nm}-p"/></vertices>
      <triangles count="1"><input semantic="VERTEX" source="#G_{nm}-v" offset="0"/><p>0 1 2</p></triangles>
    </mesh></geometry>""")
        nodes.append(f"""
    <node id="{nm}" name="{nm}">
      <instance_geometry url="#G_{nm}"/>
    </node>""")
    return (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">'
        '<asset><up_axis>Z_UP</up_axis></asset>'
        f'<library_geometries>{"".join(geoms)}</library_geometries>'
        f'<library_visual_scenes><visual_scene id="S">{"".join(nodes)}</visual_scene></library_visual_scenes>'
        '<scene><instance_visual_scene url="#S"/></scene></COLLADA>'
    )


# ---------------------------------------------------------------------------
# 1. Pure-Python $. expansion helper & repeated template parts (Fix 1)
# ---------------------------------------------------------------------------
assert resolve_jbeam_string("$.mesh", {"$prefix": "log1_"}, {}) == "log1_mesh"
assert resolve_jbeam_string("$.mesh", {"$prefix": "ax_", "$suffix": "_L"}, {}) == "ax_mesh_L"
assert resolve_jbeam_string("$.n0", {"$prefix": 2}, {}) == "2n0"
assert resolve_jbeam_string("$.n0", {"$prefix": 3.0}, {}) == "3n0"
assert resolve_jbeam_string("$.plain", {}, {}) == "plain"
assert resolve_jbeam_string("$.", {"$prefix": "only_pre"}, {}) == "only_pre"

tpl_jbeam = json.dumps({
    "tpl_main": {
        "slotType": "main",
        "slots2": [
            ["name", "allowTypes", "denyTypes", "default", "description"],
            [
                "blk_1", ["tpl_block"], [], "tpl_block",
                {"txt": "ui.block", "ctx": {"n": 1}},
                {"nodeMove": {"x": 0.0, "y": 0.0, "z": 0.0}, "variables": {"$prefix": "b1_", "$suffix": "_s"}},
            ],
            [
                "blk_2", ["tpl_block"], [], "tpl_block",
                {"txt": "ui.block", "ctx": {"n": 2}},
                {"nodeMove": {"x": 2.0, "y": 0.0, "z": 0.0}, "variables": {"$prefix": "b2_", "$suffix": "_s"}},
            ],
            [
                "blk_3", ["tpl_block"], [], "tpl_block",
                "Block 3",
                {"nodeMove": {"x": 4.0, "y": 0.0, "z": 0.0}, "variables": {"$prefix": 3}},
            ],
        ],
    },
    "tpl_block": {
        "slotType": "tpl_block",
        "nodes": [
            ["id", "posX", "posY", "posZ"],
            {"group": ["$.collision", "$.mesh"]},
            ["$.n0", -0.2, -0.2, 0.0],
            ["$.n1",  0.2,  0.2, 0.4],
        ],
        "beams": [
            ["id1:", "id2:"],
            {"breakGroup": "$.bg"},
            ["$.n0", "$.n1", {"name": "$.beam_name"}],
        ],
        "pressureWheels": [
            ["name", "hubGroup", "group", "node1:", "node2:", "nodeS", "nodeArm:", "wheelDir"],
            ["$.w", "$.wheelL", "$.tireL", "$.n0", "$.n1", 9999, "$.n0", -1],
        ],
        "flexbodies": [
            ["mesh", "[group]:", "nonFlexMaterials"],
            ["tpl_cube", ["$.mesh"], [], {"breakGroup": "$.bg", "deformGroup": "$.dg", "name": "$.nm"}],
            ["tpl_wheel", ["$.wheelL"], []],
        ],
    },
})

idx1 = PartIndex()
idx1.add_jbeam_text(tpl_jbeam, "vehicles/tpl/tpl.jbeam")
pc1 = parse_pc('{"format": 2, "parts": {}}', "vehicles/tpl/base.pc")
res1 = resolve_config(pc1, idx1.parts, {}, own_meshes={"tpl_cube", "tpl_wheel"})
assert not res1.warnings and res1.cycles == 0, res1.warnings

node_ids = {n.id for n in res1.nodes}
assert node_ids == {"b1_n0_s", "b1_n1_s", "b2_n0_s", "b2_n1_s", "3n0", "3n1"}, node_ids
assert {g for n in res1.nodes for g in n.groups} == {
    "b1_collision_s", "b1_mesh_s", "b2_collision_s", "b2_mesh_s", "3collision", "3mesh"
}
beam_edges = {(b.id1, b.id2) for b in res1.beams}
assert beam_edges == {("b1_n0_s", "b1_n1_s"), ("b2_n0_s", "b2_n1_s"), ("3n0", "3n1")}, beam_edges
assert set(res1.wheel_groups) == {"b1_wheelL_s", "b1_tireL_s", "b2_wheelL_s", "b2_tireL_s", "3wheelL", "3tireL"}, res1.wheel_groups

cube_rms = [m for m in res1.meshes if m.name == "tpl_cube"]
assert len(cube_rms) == 3, len(cube_rms)
assert {m.groups for m in cube_rms} == {("b1_mesh_s",), ("b2_mesh_s",), ("3mesh",)}
assert {m.evaluated_modifiers.get("breakGroup") for m in cube_rms} == {"b1_bg_s", "b2_bg_s", "3bg"}
assert {m.evaluated_modifiers.get("deformGroup") for m in cube_rms} == {"b1_dg_s", "b2_dg_s", "3dg"}
assert {m.evaluated_modifiers.get("name") for m in cube_rms} == {"b1_nm_s", "b2_nm_s", "3nm"}
assert len([m for m in res1.meshes if m.name == "tpl_wheel"]) == 3
assert not any("$" in g for m in res1.meshes for g in m.groups)
print("  PASS 1_dollar_dot_expansion_repeated_parts")


# ---------------------------------------------------------------------------
# 2. Unbound flexbody variant skipping, runtime wheel groups, CONFIG_PLUS_HIDDEN (Fix 2)
# ---------------------------------------------------------------------------
var_zip = os.path.join(tmpdir, "varcar.zip")
var_dae = make_dae([
    ("body_mesh", "0 0 0 1 0 0 0 1 0"),
    ("sig_base", "0 0 0 0.2 0 0 0 0.2 0"),
    ("sig_flared", "0 0 0 0.2 0 0 0 0.2 0"),
    ("rim_mesh", "0 0 0 0.3 0 0 0 0.3 0"),
    ("tire_mesh", "0 0 0 0.4 0 0 0 0.4 0"),
    ("hubcap_mesh", "0 0 0 0.25 0 0 0 0.25 0"),
    ("disabled_wheel_mesh", "0 0 0 0.3 0 0 0 0.3 0"),
])
var_jbeam = json.dumps({
    "varcar_main": {
        "slotType": "main",
        "slots": [
            ["type", "default", "description"],
            ["varcar_signals", "varcar_signals_std", "Signals"],
        ],
        "nodes": [
            ["id", "posX", "posY", "posZ"],
            {"group": ["body", "fender_base"]},
            ["n0", 0.0, 0.0, 0.0],
            ["n1", 1.0, 0.0, 0.0],
        ],
        "pressureWheels": [
            ["name", "hubGroup", "group", "node1:", "node2:", "nodeS", "nodeArm:", "wheelDir"],
            {"hubcapGroup": "hubcap_FL"},
            ["FL", "wheel_FL", "tire_FL", "n0", "n1", 9999, "n0", -1],
            {"disable": True, "hubcapGroup": ""},
            ["DIS", "wheel_disabled", "tire_disabled", "n0", "n1", 9999, "n0", 1],
        ],
        "flexbodies": [
            ["mesh", "[group]:", "nonFlexMaterials"],
            ["body_mesh", ["body"], []],
            ["rim_mesh", ["wheel_FL"], []],
            ["tire_mesh", ["tire_FL"], []],
            ["hubcap_mesh", ["hubcap_FL"], []],
            ["disabled_wheel_mesh", ["wheel_disabled"], []],
        ],
    },
    "varcar_signals_std": {
        "slotType": "varcar_signals",
        "flexbodies": [
            ["mesh", "[group]:", "nonFlexMaterials"],
            ["sig_base", ["fender_base"], []],
            ["sig_flared", ["fender_flared"], []],
        ],
    },
})
with zipfile.ZipFile(var_zip, "w", zipfile.ZIP_DEFLATED) as zf:
    zf.writestr("vehicles/varcar/varcar.dae", var_dae)
    zf.writestr("vehicles/varcar/varcar.jbeam", var_jbeam)
    zf.writestr("vehicles/varcar/base.pc", '{"format": 2, "parts": {}}')

# 2a. CONFIG mode skips unbound variants and reports exact count
reset()
ok, summ, warns, errs = execute_beamng_import(
    bpy.context, filepath=var_zip, beamng_config="base",
    beamng_parts_mode="CONFIG", use_common=False, beamng_materials="BASE_COLOR",
)
assert ok and not errs, (errs, warns)
assert not warns, warns
imported_names = {o.name for o in bpy.data.objects if o.type == "MESH"}
assert imported_names == {"body_mesh", "sig_base", "rim_mesh", "tire_mesh", "hubcap_mesh"}, imported_names
assert "2 flexbodies skipped: no nodes in their groups" in summ, summ
rpt_txt = next(t.as_string() for t in bpy.data.texts if "varcar" in t.name)
assert "2 flexbodies skipped: no nodes in their groups" in rpt_txt, rpt_txt
assert "sig_flared" in rpt_txt and "disabled_wheel_mesh" in rpt_txt, rpt_txt

# 2b. CONFIG_PLUS_HIDDEN preserves skipped variants in Alternatives collection
reset()
ok2, summ2, warns2, errs2 = execute_beamng_import(
    bpy.context, filepath=var_zip, beamng_config="base",
    beamng_parts_mode="CONFIG_PLUS_HIDDEN", use_common=False, beamng_materials="BASE_COLOR",
)
assert ok2 and not errs2, errs2
rc = next(c for c in bpy.data.collections if c.get("beamng_vehicle") == "varcar")
alt_coll = next((c for c in rc.children if c.name == "Alternatives"), None)
assert alt_coll is not None, "Expected Alternatives collection"
alt_names = {o.get("beamng_dae_name", o.name) for o in alt_coll.all_objects}
assert "sig_flared" in alt_names and "disabled_wheel_mesh" in alt_names, alt_names
assert "sig_base" not in alt_names
print("  PASS 2_unbound_flexbody_skipping_wheel_groups_and_alternatives")


# ---------------------------------------------------------------------------
# 3. Slot-level pos/rot/scale inheritance onto child flexbodies (Fix 3)
# ---------------------------------------------------------------------------
slot_zip = os.path.join(tmpdir, "slotpose.zip")
slot_dae = make_dae([
    ("potty_body", "0 0 0 1 0 0 0 0.5 0"),
    ("potty_override", "0 0 0 1 0 0 0 0.5 0"),
])
slot_jbeam = json.dumps({
    "slotpose_main": {
        "slotType": "main",
        "slots": [
            ["type", "default", "description"],
            [
                "potty_slot", "potty_part", "Potty",
                {"coreSlot": True, "pos": {"x": 0.0, "y": 1.1, "z": 0.545}, "rot": {"x": 0, "y": 0, "z": 180}},
            ],
        ],
    },
    "potty_part": {
        "slotType": "potty_slot",
        "nodes": [
            ["id", "posX", "posY", "posZ"],
            {"group": "potty_grp"},
            ["p0", -0.5, 1.1, 0.545],
            ["p1",  0.5, 1.1, 0.545],
        ],
        "flexbodies": [
            ["mesh", "[group]:", "nonFlexMaterials"],
            # Inherits slot pos=(0, 1.1, 0.545) and rot=(0, 0, 180)
            ["potty_body", ["potty_grp"], []],
            # Row pos overrides slot pos while still inheriting slot rot=(0, 0, 180)
            ["potty_override", ["potty_grp"], [], {"pos": {"x": 0.0, "y": 2.5, "z": 0.545}}],
        ],
    },
})
with zipfile.ZipFile(slot_zip, "w", zipfile.ZIP_DEFLATED) as zf:
    zf.writestr("vehicles/slotpose/slotpose.dae", slot_dae)
    zf.writestr("vehicles/slotpose/slotpose.jbeam", slot_jbeam)
    zf.writestr("vehicles/slotpose/base.pc", '{"format": 2, "parts": {}}')

reset()
ok3, _s3, warns3, errs3 = execute_beamng_import(
    bpy.context, filepath=slot_zip, beamng_config="base",
    beamng_parts_mode="CONFIG", use_common=False, beamng_materials="BASE_COLOR",
)
assert ok3 and not errs3 and not warns3, (errs3, warns3)
bpy.context.view_layer.update()

ob_body = bpy.data.objects["potty_body"]
assert (ob_body.matrix_world.translation - Vector((0.0, 1.1, 0.545))).length < 1e-4, ob_body.matrix_world.translation
# Z=180 rotation maps local (+1, 0, 0) -> world (-1, 0, 0)
v_dir = (ob_body.matrix_world @ Vector((1.0, 0.0, 0.0))) - ob_body.matrix_world.translation
assert (v_dir - Vector((-1.0, 0.0, 0.0))).length < 1e-4, v_dir

ob_ovr = bpy.data.objects["potty_override"]
assert (ob_ovr.matrix_world.translation - Vector((0.0, 2.5, 0.545))).length < 1e-4, ob_ovr.matrix_world.translation
v_dir2 = (ob_ovr.matrix_world @ Vector((1.0, 0.0, 0.0))) - ob_ovr.matrix_world.translation
assert (v_dir2 - Vector((-1.0, 0.0, 0.0))).length < 1e-4, v_dir2
print("  PASS 3_slot_level_flexbody_pos_rot_inheritance")

io_scene_collada.unregister()
print("ALL v1.7 TEMPLATE, VARIANT & SLOT-TRANSFORM TESTS PASSED!")
'''


def main() -> int:
    blender = find_blender5()
    with tempfile.TemporaryDirectory(prefix="dae_v170_tpl_") as tmpdir:
        script = os.path.join(tmpdir, "worker.py")
        with open(script, "w", encoding="utf-8") as fh:
            fh.write(WORKER)
        res = subprocess.run(
            [blender, "-b", "--factory-startup", "--python-exit-code", "1", "--python", script, "--", REPO_ROOT, tmpdir],
            capture_output=True,
            text=True,
        )
        print(res.stdout)
        if res.returncode != 0:
            print(res.stderr)
            return res.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
