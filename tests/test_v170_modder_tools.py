#!/usr/bin/env python3
"""Stress tests for 1.7 Modder Refinements (CI-safe, synthetic fixtures).

Covers:
  1. 100 randomized + adversarial (negative scale, gimbal lock, non-identity orig_mat)
     round-trip tests for matrix_to_jbeam_prs <-> jbeam_prs_to_matrix.
  2. Outliner side/slot naming ([FR], [FL], [RR], [RL]) for linked duplicates while
     keeping single-instance names exact and tagging beamng_dae_name.
  3. BeamNG Check 1.7-awareness: zero false unapplied_transform / naming / clash warnings
     on JBeam-placed flexbodies, helpful INFO export hint when placed, clears when at Origin,
     still catches real user unapplied transforms.
  4. Origin <-> In-Game placement toggle (preserves user tweaks!) & Copy JBeam Transform
     (both modifier dict and full flexbody row JSON).
  5. Upgraded JBeam Overlay: beams wireframe parsing/dedup/disable, bound [group]: metadata,
     multi-vehicle beam index offsetting, excluded collection filtering, and toggle lifecycle.
"""

from __future__ import annotations

import glob
import os
import shutil
import subprocess
import sys
import tempfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS_DIR = os.path.join(REPO_ROOT, ".tools")


def find_blender5() -> str:
    env = os.environ.get("BLENDER_5X")
    if env and os.path.exists(env):
        return env
    for pat in (
        os.path.join(TOOLS_DIR, "blender-5.*", "blender.exe"),
        os.path.join(TOOLS_DIR, "blender-5.*", "blender"),
    ):
        hits = sorted(glob.glob(pat))
        if hits:
            return hits[-1]
    which = shutil.which("blender")
    if which:
        return which
    raise RuntimeError("Blender 5.x executable not found; set BLENDER_5X")


WORKER = r"""
import json
import math
import os
import random
import sys
import zipfile
import bpy
from mathutils import Euler, Matrix, Vector

repo_root, tmpdir = sys.argv[-2], sys.argv[-1]
sys.path.insert(0, repo_root)
import io_scene_collada
io_scene_collada.register()

from io_scene_collada.beamng.check import run_beamng_checks
from io_scene_collada.beamng.overlay import (
    JBEAM_BEAM_COUNT_PROP,
    JBEAM_BEAMS_PROP,
    collect_scene_jbeam_data,
)
from io_scene_collada.beamng.picker import execute_beamng_import
from io_scene_collada.beamng.tools_ui import (
    AT_ORIGIN_PROP,
    format_jbeam_transform,
    get_last_copied_jbeam_transform,
    get_object_jbeam_prs,
    jbeam_prs_to_matrix,
    matrix_to_jbeam_prs,
)


def reset():
    bpy.ops.wm.read_homefile(use_empty=True)


def max_mat_diff(a, b):
    return max(abs(a[i][j] - b[i][j]) for i in range(4) for j in range(4))


# --- 1. 100-case randomized + adversarial JBeam PRS round-trip stress test ---
rng = random.Random(20261210)
adversarial = [
    ((0.728, -1.25, 0.288), (0.0, 0.0, 180.0), (1.0, 1.0, 1.0)),
    ((0.0, 0.904, 1.475), (70.0, 0.0, 90.0), (0.8, 1.0, 1.0)),
    ((0.33, 0.7, 1.38), (-10.0, 9.0, 0.0), (1.0, 1.0, 1.0)),
    ((-0.5, 1.2, 0.4), (90.0, 25.0, -40.0), (1.2, 0.8, 1.5)),   # gimbal lock +90
    ((0.5, -1.2, 0.4), (-90.0, -35.0, 60.0), (0.9, 1.1, 0.7)),  # gimbal lock -90
    ((1.0, 2.0, 3.0), (35.0, -20.0, 145.0), (-1.0, 1.0, 1.0)),  # mirrored negative scale
    ((-0.8, 0.3, 0.9), (180.0, 0.0, 0.0), (0.8, 0.86, 0.86)),   # brake disc FL
]
for _ in range(93):
    p = (rng.uniform(-3.0, 3.0), rng.uniform(-3.0, 3.0), rng.uniform(-1.0, 3.0))
    r = (rng.uniform(-179.0, 179.0), rng.uniform(-179.0, 179.0), rng.uniform(-179.0, 179.0))
    s = (
        rng.choice([-1.0, 1.0]) * rng.uniform(0.3, 2.0),
        rng.uniform(0.3, 2.0),
        rng.uniform(0.3, 2.0),
    )
    adversarial.append((p, r, s))

for idx, (pos_in, rot_in, scl_in) in enumerate(adversarial):
    m_in = jbeam_prs_to_matrix(pos_in, rot_in, scl_in)
    p_out, r_out, s_out = matrix_to_jbeam_prs(m_in)
    m_out = jbeam_prs_to_matrix(p_out, r_out, s_out)
    diff = max_mat_diff(m_in, m_out)
    assert diff < 1e-3, f"Case {idx} failed: in={(pos_in, rot_in, scl_in)} out={(p_out, r_out, s_out)} diff={diff}"

    # Verify JSON formatting is strictly valid
    js_mod = json.loads(format_jbeam_transform(p_out, r_out, s_out))
    assert set(js_mod.keys()) == {"pos", "rot", "scale"}
    js_row = json.loads(format_jbeam_transform(p_out, r_out, s_out, mesh_name="test_m", groups=["g1"], as_flexbody_row=True))
    assert js_row[0] == "test_m" and js_row[1] == ["g1"] and isinstance(js_row[3], dict)

# Also verify non-identity orig_mat relative decomposition
orig_m = Matrix.Translation((0.1, -0.2, 0.3)) @ Euler((0.1, 0.2, 0.3), "XYZ").to_matrix().to_4x4()
flex_m = jbeam_prs_to_matrix((0.5, -1.0, 0.4), (25.0, -15.0, 60.0), (1.1, 0.9, 1.0))
world_m = flex_m @ orig_m
p_rel, r_rel, s_rel = matrix_to_jbeam_prs(world_m, orig_m)
assert max_mat_diff(jbeam_prs_to_matrix(p_rel, r_rel, s_rel) @ orig_m, world_m) < 1e-3
print("  PASS 1_100_case_jbeam_prs_stress_roundtrip")


# --- 2. Build synthetic vehicle archive with wheels, discs, beams, bound groups ---
def make_dae(specs):
    mats, geoms, nodes, effects = [], [], [], []
    seen = set()
    for nm, mat_nm, verts in specs:
        if mat_nm not in seen:
            seen.add(mat_nm)
            effects.append(
                f'<effect id="E_{mat_nm}"><profile_COMMON><technique sid="common"><lambert>'
                f'<diffuse><color>0.5 0.5 0.5 1</color></diffuse></lambert></technique></profile_COMMON></effect>'
            )
            mats.append(f'<material id="{mat_nm}" name="{mat_nm}"><instance_effect url="#E_{mat_nm}"/></material>')
        geoms.append(f'''
    <geometry id="G_{nm}" name="G_{nm}"><mesh>
      <source id="G_{nm}-p"><float_array id="G_{nm}-pa" count="9">{verts}</float_array>
        <technique_common><accessor source="#G_{nm}-pa" count="3" stride="3">
          <param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>
        </accessor></technique_common></source>
      <vertices id="G_{nm}-v"><input semantic="POSITION" source="#G_{nm}-p"/></vertices>
      <triangles material="{mat_nm}" count="1"><input semantic="VERTEX" source="#G_{nm}-v" offset="0"/><p>0 1 2</p></triangles>
    </mesh></geometry>''')
        nodes.append(f'''
    <node id="{nm}" name="{nm}">
      <instance_geometry url="#G_{nm}"><bind_material><technique_common>
        <instance_material symbol="{mat_nm}" target="#{mat_nm}"/>
      </technique_common></bind_material></instance_geometry>
    </node>''')
    return (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">'
        '<asset><up_axis>Z_UP</up_axis></asset>'
        f'<library_effects>{"".join(effects)}</library_effects>'
        f'<library_materials>{"".join(mats)}</library_materials>'
        f'<library_geometries>{"".join(geoms)}</library_geometries>'
        f'<library_visual_scenes><visual_scene id="S">{"".join(nodes)}</visual_scene></library_visual_scenes>'
        '<scene><instance_visual_scene url="#S"/></scene></COLLADA>'
    )


car_zip = os.path.join(tmpdir, "modcar.zip")
dae_txt = make_dae([
    ("modcar_body", "body_mat", "0 0 0 1 0 0 0 1 0"),
    ("modcar_wheel", "wheel_mat", "0 0 0 0.3 0 0 0 0 0.3"),
    ("modcar_disc", "disc_mat", "0 0 0 0.2 0 0 0 0.2 0"),
])
jbeam_txt = json.dumps({
    "modcar_main": {
        "slotType": "main",
        "slots": [
            ["type", "default", "description"],
            ["modcar_wheel_F", "modcar_wheel_F_std", "Front Wheels", {"nodeOffset": {"x": 0.25, "y": -1.25, "z": 0.3}}],
            ["modcar_wheel_R", "modcar_wheel_R_std", "Rear Wheels", {"nodeOffset": {"x": 0.25, "y": 1.25, "z": 0.3}}],
            ["modcar_brakes_F", "modcar_brakes_F_std", "Front Brakes"],
        ],
        "nodes": [
            ["id", "posX", "posY", "posZ"],
            {"group": ["body_grp", "hub_F"]},
            ["b0", -0.5, -1.0, 0.4],
            ["b1", 0.5, -1.0, 0.4],
            ["b2", 0.5, 1.0, 0.4],
            ["b3", -0.5, 1.0, 0.4],
        ],
        "beams": [
            ["id1:", "id2:"],
            ["b0", "b1"],
            ["b1", "b2"],
            ["b2", "b3"],
            ["b3", "b0"],
            ["b0", "b1"],  # duplicate undirected -> deduped
            ["b1", "b0"],  # reversed duplicate -> deduped
            ["b0", "b2", {"disable": True}],  # disabled -> skipped
            ["b0", "nonexistent_node"],  # missing node -> skipped
        ],
        "flexbodies": [
            ["mesh", "[group]:", "nonFlexMaterials"],
            ["modcar_body", ["body_grp"], []],
        ],
    },
    "modcar_wheel_F_std": {
        "slotType": "modcar_wheel_F",
        "nodes": [
            ["id", "posX", "posY", "posZ"],
            {"group": "wheel_FR"},
            ["wfr0", -0.45, 0.0, 0.0],
            ["wfr1", -0.55, 0.0, 0.0],
            {"group": "wheel_FL"},
            ["wfl0", 0.45, 0.0, 0.0],
            ["wfl1", 0.55, 0.0, 0.0],
        ],
        "beams": [
            ["id1:", "id2:"],
            ["wfr0", "wfr1"],
            ["wfl0", "wfl1"],
        ],
        "flexbodies": [
            ["mesh", "[group]:", "nonFlexMaterials"],
            ["modcar_wheel", ["wheel_FR"], [], {"pos": {"x": -0.5, "y": 0.0, "z": 0.0}, "rot": {"x": 0, "y": 0, "z": 180}, "scale": {"x": 1.0, "y": 1.0, "z": 1.0}}],
            ["modcar_wheel", ["wheel_FL"], [], {"pos": {"x": 0.5, "y": 0.0, "z": 0.0}, "rot": {"x": 0, "y": 0, "z": 0}, "scale": {"x": 1.0, "y": 1.0, "z": 1.0}}],
        ],
    },
    "modcar_wheel_R_std": {
        "slotType": "modcar_wheel_R",
        "pressureWheels": [
            ["name", "hubGroup", "group", "node1:", "node2:", "nodeS", "nodeArm:", "wheelDir"],
            ["RR", "wheel_RR", "tire_RR", "b0", "b1", 9999, "b2", 1],
            ["RL", "wheel_RL", "tire_RL", "b0", "b1", 9999, "b2", -1],
        ],
        "flexbodies": [
            ["mesh", "[group]:", "nonFlexMaterials"],
            ["modcar_wheel", ["wheel_RR"], [], {"pos": {"x": -0.5, "y": 0.0, "z": 0.0}, "rot": {"x": 0, "y": 0, "z": 180}, "scale": {"x": 1.0, "y": 1.0, "z": 1.0}}],
            ["modcar_wheel", ["wheel_RL"], [], {"pos": {"x": 0.5, "y": 0.0, "z": 0.0}, "rot": {"x": 0, "y": 0, "z": 0}, "scale": {"x": 1.0, "y": 1.0, "z": 1.0}}],
        ],
    },
    "modcar_brakes_F_std": {
        "slotType": "modcar_brakes_F",
        "flexbodies": [
            ["mesh", "[group]:", "nonFlexMaterials"],
            ["modcar_disc", ["hub_F"], [], {"pos": {"x": -0.72, "y": -1.25, "z": 0.3}, "rot": {"x": 0, "y": 0, "z": 0}, "scale": {"x": 0.8, "y": 0.9, "z": 0.9}, "materialOverride": [["disc_mat", "disc_FR"]]}],
            ["modcar_disc", ["hub_F"], [], {"pos": {"x": 0.72, "y": -1.25, "z": 0.3}, "rot": {"x": 180, "y": 0, "z": 0}, "scale": {"x": 0.8, "y": 0.9, "z": 0.9}, "materialOverride": [["disc_mat", "disc_FL"]]}],
        ],
    },
})
with zipfile.ZipFile(car_zip, "w", zipfile.ZIP_DEFLATED) as zf:
    zf.writestr("vehicles/modcar/modcar.dae", dae_txt)
    zf.writestr("vehicles/modcar/modcar.jbeam", jbeam_txt)
    zf.writestr("vehicles/modcar/base.pc", '{"format": 2, "parts": {}}')


# --- 3. Import & test Outliner naming, BeamNG Check 1.7-awareness, Toggle Placement, Copy Transform ---
reset()
ok, summ, warns, errs = execute_beamng_import(
    bpy.context, filepath=car_zip, beamng_config="base", beamng_parts_mode="CONFIG", use_common=False
)
assert ok and not errs, errs
bpy.context.view_layer.update()

# 3a. Outliner clarity: single instance exact name, linked duplicates tagged [FR]/[FL]/[RR]/[RL]
assert "modcar_body" in bpy.data.objects
wheel_names = sorted(o.name for o in bpy.data.objects if o.name.startswith("modcar_wheel"))
assert wheel_names == [
    "modcar_wheel [FL]",
    "modcar_wheel [FR]",
    "modcar_wheel [RL]",
    "modcar_wheel [RR]",
], wheel_names
disc_names = sorted(o.name for o in bpy.data.objects if o.name.startswith("modcar_disc"))
assert disc_names == ["modcar_disc [FL]", "modcar_disc [FR]"], disc_names
for wn in wheel_names:
    assert bpy.data.objects[wn].get("beamng_dae_name") == "modcar_wheel"
print("  PASS 2_outliner_side_slot_naming")

# 3b. BeamNG Check 1.7-awareness: zero false unapplied_transform / naming / clash on placed flexbodies!
findings = run_beamng_checks(bpy.context.scene.objects)
by_id = {f.check_id: f for f in findings}
assert "unapplied_transform" not in by_id, f"False unapplied_transform on placed wheels: {by_id}"
assert "naming_convention" not in by_id and "name_clash" not in by_id, f"False naming warning: {by_id}"
assert "jbeam_placed_export_hint" in by_id and len(by_id["jbeam_placed_export_hint"].objects) == 6, by_id

# Add a real user mesh with unapplied scale -> MUST still be caught!
me_u = bpy.data.meshes.new("user_part")
me_u.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
me_u.materials.append(bpy.data.materials["body_mat"])
ob_u = bpy.data.objects.new("user_part", me_u)
ob_u.scale = (2.0, 1.0, 1.0)
bpy.context.scene.collection.objects.link(ob_u)
f2 = {f.check_id: f for f in run_beamng_checks(bpy.context.scene.objects)}
assert "unapplied_transform" in f2 and f2["unapplied_transform"].objects == ["user_part"], f2
bpy.data.objects.remove(ob_u, do_unlink=True)
print("  PASS 3_beamng_check_17_awareness")

# 3c. Origin <-> In-Game placement toggle (preserves user tweaks!) & Copy JBeam Transform
w_fr = bpy.data.objects["modcar_wheel [FR]"]
for o in bpy.context.view_layer.objects:
    o.select_set(False)
w_fr.select_set(True)
bpy.context.view_layer.objects.active = w_fr

# User tweaks wheel FR position by +0.05 in X and +0.02 in Z
tweaked_loc = w_fr.matrix_world.translation + Vector((0.05, 0.0, 0.02))
w_fr.location = tweaked_loc
bpy.context.view_layer.update()

# Snap to Origin
res_o = bpy.ops.wm.collada_beamng_toggle_placement(mode="ORIGIN", all_in_vehicle=False)
assert "FINISHED" in res_o
assert w_fr.get(AT_ORIGIN_PROP) is True
assert w_fr.matrix_world.translation.length < 1e-5, w_fr.matrix_world.translation

# Copy JBeam Transform while at origin STILL copies the saved in-game tweaked transform!
res_cp = bpy.ops.wm.collada_beamng_copy_jbeam_transform(as_flexbody_row=True)
assert "FINISHED" in res_cp
clip_txt = bpy.context.window_manager.clipboard or get_last_copied_jbeam_transform()
row_clip = json.loads(clip_txt)
assert row_clip[0] == "modcar_wheel" and row_clip[1] == ["wheel_FR"], row_clip
assert abs(row_clip[3]["pos"]["x"] - (-0.70)) < 1e-3, row_clip[3]["pos"]
assert abs(row_clip[3]["pos"]["z"] - 0.32) < 1e-3, row_clip[3]["pos"]
assert row_clip[3]["rot"]["z"] == 180, row_clip[3]["rot"]

# Restore In-Game -> restores user's tweaked position!
res_i = bpy.ops.wm.collada_beamng_toggle_placement(mode="INGAME", all_in_vehicle=False)
assert "FINISHED" in res_i
assert w_fr.get(AT_ORIGIN_PROP) is False
assert (w_fr.matrix_world.translation - tweaked_loc).length < 1e-4

# Whole-vehicle snap to Origin clears jbeam_placed_export_hint!
res_all_o = bpy.ops.wm.collada_beamng_toggle_placement(mode="ORIGIN", all_in_vehicle=True)
assert "FINISHED" in res_all_o
f3 = {f.check_id: f for f in run_beamng_checks(bpy.context.scene.objects)}
assert "jbeam_placed_export_hint" not in f3, f3
# Restore whole vehicle back In-Game
res_all_i = bpy.ops.wm.collada_beamng_toggle_placement(mode="INGAME", all_in_vehicle=True)
assert "FINISHED" in res_all_i
print("  PASS 4_origin_ingame_toggle_and_copy_jbeam_transform")


# --- 4. Upgraded JBeam Overlay: beams, bound groups, multi-vehicle index offset ---
root_c1 = next(c for c in bpy.data.collections if c.get("beamng_vehicle") == "modcar")
assert root_c1.get(JBEAM_BEAM_COUNT_PROP) == 6, root_c1.get(JBEAM_BEAM_COUNT_PROP)  # 4 body + 2 wheel beams (dups/disabled/missing skipped)
nodes1, beams1 = collect_scene_jbeam_data(bpy.context.scene, bpy.context.view_layer)
assert len(nodes1) == 8 and len(beams1) == 6, (len(nodes1), len(beams1))
# Verify bound groups on nodes and objects
wfr_grps = json.loads(w_fr.get("beamng_groups"))
assert wfr_grps == ["wheel_FR"], wfr_grps
matched_wfr = [n for n in nodes1 if "wheel_FR" in n[3]]
assert len(matched_wfr) == 2, matched_wfr

# Import a SECOND copy of the vehicle and verify multi-vehicle beam index offsetting!
ok_2, _s2, _w2, errs_2 = execute_beamng_import(
    bpy.context, filepath=car_zip, beamng_config="base", beamng_parts_mode="CONFIG", use_common=False
)
assert ok_2 and not errs_2
nodes2, beams2 = collect_scene_jbeam_data(bpy.context.scene, bpy.context.view_layer)
assert len(nodes2) == 16 and len(beams2) == 12, (len(nodes2), len(beams2))
# Second vehicle's beams must reference indices >= 8!
assert any(i1 >= 8 and i2 >= 8 for i1, i2 in beams2), beams2

# Toggle beams-only overlay + bound_group_only cleanly
sc = bpy.context.scene
sc.collada_beamng_show_nodes = False
sc.collada_beamng_show_beams = True
sc.collada_beamng_bound_group_only = True
sc.collada_beamng_show_beams = False
print("  PASS 5_jbeam_overlay_beams_bound_groups_multivehicle")

io_scene_collada.unregister()
io_scene_collada.register()
print("ALL 1.7 MODDER TOOLS STRESS TESTS PASSED!")
"""


def main() -> int:
    blender = find_blender5()
    with tempfile.TemporaryDirectory(prefix="dae_v170_tools_") as tmpdir:
        script = os.path.join(tmpdir, "worker.py")
        with open(script, "w", encoding="utf-8") as f:
            f.write(WORKER)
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
