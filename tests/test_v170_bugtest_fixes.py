"""Synthetic CI regression tests for the 1.7 pre-release bug-test fixes (B2-B8).

B1 (Geometry Nodes instance materials in .cdae) is covered by tests/test_geonodes_instances.py.
Covers (zero game files required, runs headless in Blender 5.x):
  - B2: preferences update callback (_on_preferences_update) syncs beamng_install_dir & warnings_limit without NameError
  - B3: set_beamng_install_dir clears vehicle source cache on change and preserves it when unchanged
  - B4: pos 1e308, rot 1e308, scale 1e308, 1e999, -Infinity produce finite matrix_world and 1 'invalid' warning each
  - B5: non-list flexbody group (number) does not raise TypeError
  - B6: props stay at their .dae position under "Needs placement" when PLACE_PROPS is False
  - B7: wm.collada_beamng_import_part warns when slot_path is deeper than "/" with no parent collection
  - B8: malformed pos/rot/scale, malformed materialOverride (including flat pair), and zero scale each fire 1 warning
        naming the mesh and part, and 0 warnings for valid / missing / null inputs.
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
import math
import os
import sys
import types
import zipfile

import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
repo_root, tmpdir = argv[0], argv[1]
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

import io_scene_collada
from io_scene_collada import collada_utils
from io_scene_collada.beamng import picker, source
from io_scene_collada.beamng.parts import PartIndex
from io_scene_collada.beamng.picker import execute_beamng_import
from io_scene_collada.beamng.resolve import parse_pc, resolve_config

io_scene_collada.register()


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_dae(mesh_specs):
    """Build a minimal Z-up COLLADA file with meshes [(name, verts_str, tx, ty, tz)]."""
    geoms, nodes = [], []
    for spec in mesh_specs:
        nm, verts = spec[0], spec[1]
        tx, ty, tz = spec[2], spec[3], spec[4]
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
      <matrix sid="transform">1 0 0 {tx} 0 1 0 {ty} 0 0 1 {tz} 0 0 0 1</matrix>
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


def make_vehicle_zip(filename, dae_txt, jbeam_txt, pc_txt='{"format": 2, "parts": {}}'):
    zp = os.path.join(tmpdir, filename)
    stem = os.path.splitext(filename)[0]
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"vehicles/{stem}/{stem}.dae", dae_txt)
        zf.writestr(f"vehicles/{stem}/{stem}.jbeam", jbeam_txt)
        zf.writestr(f"vehicles/{stem}/base.pc", pc_txt)
    return zp


def matrix_is_finite(mat):
    return all(math.isfinite(mat[r][c]) for r in range(4) for c in range(4))


# ---------------------------------------------------------------------------
# B2: Preferences update callback syncs beamng_install_dir & warnings_limit
# ---------------------------------------------------------------------------
prev_dir = source._BEAMNG_INSTALL_DIR
prev_limit = collada_utils._DEFAULT_REPORT_LIMIT
try:
    # Verify property annotations use the named module-level callback (not a lambda)
    anns = io_scene_collada.ColladaAddonPreferences.__annotations__
    assert "update=_on_preferences_update" in str(anns["beamng_install_dir"]), anns["beamng_install_dir"]
    assert "update=_on_preferences_update" in str(anns["warnings_limit"]), anns["warnings_limit"]

    # Call the update callback directly (works cleanly with --factory-startup)
    fake_prefs = types.SimpleNamespace(beamng_install_dir="/tmp/B2_TEST_PATH/", warnings_limit="ALL")
    io_scene_collada._on_preferences_update(fake_prefs, bpy.context)
    assert source._BEAMNG_INSTALL_DIR == "/tmp/B2_TEST_PATH/", source._BEAMNG_INSTALL_DIR
    assert collada_utils._DEFAULT_REPORT_LIMIT == 0, collada_utils._DEFAULT_REPORT_LIMIT

    fake_prefs2 = types.SimpleNamespace(beamng_install_dir="", warnings_limit="5")
    io_scene_collada._on_preferences_update(fake_prefs2, bpy.context)
    assert source._BEAMNG_INSTALL_DIR == ""
    assert collada_utils._DEFAULT_REPORT_LIMIT == 5
finally:
    source.set_beamng_install_dir(prev_dir)
    collada_utils.set_default_report_limit(prev_limit)
print("  PASS B2_preferences_update_callback")


# ---------------------------------------------------------------------------
# B3: set_beamng_install_dir clears source cache on change, keeps when same
# ---------------------------------------------------------------------------
try:
    source.set_beamng_install_dir("/tmp/B3_DIR_A")
    source.clear_source_cache()
    b3_zip = make_vehicle_zip(
        "b3_veh.zip",
        make_dae([("b3_mesh", "0 0 0 1 0 0 0 1 0", 0, 0, 0)]),
        json.dumps({"b3_main": {"slotType": "main"}}),
    )
    source.load_vehicle_source(b3_zip, index_dae_nodes=False)
    assert source.source_cache_count() >= 1
    cached_count = source.source_cache_count()

    # Setting the exact same value (even with extra whitespace) must NOT clear the cache
    source.set_beamng_install_dir("  /tmp/B3_DIR_A  ")
    assert source.source_cache_count() == cached_count, source.source_cache_count()

    # Changing the value MUST clear the cache
    source.set_beamng_install_dir("/tmp/B3_DIR_B")
    assert source.source_cache_count() == 0, source.source_cache_count()
finally:
    source.set_beamng_install_dir("")
    source.clear_source_cache()
print("  PASS B3_install_dir_cache_invalidation")


# ---------------------------------------------------------------------------
# B4: Huge or infinite pos/rot/scale give finite matrix_world + 1 'invalid' warning
# ---------------------------------------------------------------------------
b4_cases = [
    ("pos_1e308", '{"pos": {"x": 1e308, "y": -1e308, "z": 1e300}}'),
    ("rot_1e308", '{"rot": {"x": 1e308, "y": 0, "z": 0}}'),
    ("scale_1e308", '{"scale": {"x": 1e308, "y": 1, "z": 1}}'),
    ("pos_1e999", '{"pos": {"x": 1e999, "y": 0, "z": 0}}'),
    ("pos_neg_inf", '{"pos": {"x": -Infinity, "y": 0, "z": 0}}'),
]
for case_id, mod_json in b4_cases:
    reset()
    jbeam_raw = (
        '{"b4_' + case_id + '": {'
        '"slotType": "main", '
        '"nodes": [["id", "posX", "posY", "posZ"], {"group": "g"}, ["n0", 0, 0, 0]], '
        '"flexbodies": [["mesh", "[group]:", "nonFlexMaterials"], ["m1", ["g"], [], ' + mod_json + ']]'
        '}}'
    )
    zp = make_vehicle_zip(
        f"b4_{case_id}.zip",
        make_dae([("m1", "0 0 0 1 0 0 0 1 0", 0.5, 0.25, 0.1)]),
        jbeam_raw,
    )
    ok, _summ, warns, errs = execute_beamng_import(
        bpy.context, filepath=zp, beamng_config="base",
        beamng_parts_mode="CONFIG", use_common=False, beamng_materials="BASE_COLOR",
    )
    assert ok and not errs, (case_id, errs, warns)
    ob = bpy.data.objects["m1"]
    assert matrix_is_finite(ob.matrix_world), (case_id, ob.matrix_world)
    assert (ob.matrix_world.translation - Vector((0.5, 0.25, 0.1))).length < 1e-4, (case_id, ob.matrix_world.translation)
    inv_warns = [w for w in warns if "invalid" in w.lower()]
    assert len(inv_warns) == 1, (case_id, warns)
print("  PASS B4_huge_and_infinite_transforms_guarded")


# ---------------------------------------------------------------------------
# B5: Non-list flexbody group (number) does not raise TypeError
# ---------------------------------------------------------------------------
reset()
b5_jbeam = json.dumps({
    "b5_main": {
        "slotType": "main",
        "nodes": [
            ["id", "posX", "posY", "posZ"],
            {"group": "body"},
            ["n0", 0.0, 0.0, 0.0],
        ],
        "flexbodies": [
            ["mesh", "[group]:", "nonFlexMaterials"],
            ["m_bad_grp", 5, []],
            ["m_ok", ["body"], []],
        ],
    }
})
b5_zip = make_vehicle_zip(
    "b5_veh.zip",
    make_dae([
        ("m_bad_grp", "0 0 0 1 0 0 0 1 0", 0, 0, 0),
        ("m_ok", "0 0 0 1 0 0 0 1 0", 0, 0, 0),
    ]),
    b5_jbeam,
)
ok_b5, _s5, _w5, errs_b5 = execute_beamng_import(
    bpy.context, filepath=b5_zip, beamng_config="base",
    beamng_parts_mode="CONFIG", use_common=False, beamng_materials="BASE_COLOR",
)
assert ok_b5 and not errs_b5, errs_b5
assert "m_ok" in bpy.data.objects
print("  PASS B5_non_list_flexbody_group_no_crash")


# ---------------------------------------------------------------------------
# B6: Prop stays at its .dae position under "Needs placement" (PLACE_PROPS=False)
# ---------------------------------------------------------------------------
assert picker.PLACE_PROPS is False, "Expected PLACE_PROPS to be False for 1.7"
reset()
b6_jbeam = json.dumps({
    "b6_main": {
        "slotType": "main",
        "nodes": [
            ["id", "posX", "posY", "posZ"],
            {"group": "body"},
            ["n0", 1.0, 2.0, 3.0],
            ["n1", 2.0, 2.0, 3.0],
            ["n2", 1.0, 3.0, 3.0],
        ],
        "props": [
            ["func", "mesh", "idRef:", "idX:", "idY:", "baseRotation", "rotation", "translation", "min", "max", "offset", "multiplier"],
            ["rpmspin", "b6_pulley", "n0", "n1", "n2", {"x": 0, "y": 0, "z": 0}, {"x": 0, "y": 1, "z": 0}, {"x": 0, "y": 0, "z": 0}, 0, 1, 0, 1],
        ],
    }
})
b6_zip = make_vehicle_zip(
    "b6_veh.zip",
    make_dae([("b6_pulley", "0 0 0 0.2 0 0 0 0.2 0", -0.15, -1.74, 0.85)]),
    b6_jbeam,
)
ok_b6, _s6, warns_b6, errs_b6 = execute_beamng_import(
    bpy.context, filepath=b6_zip, beamng_config="base",
    beamng_parts_mode="CONFIG", use_common=False, beamng_materials="BASE_COLOR",
)
assert ok_b6 and not errs_b6, (errs_b6, warns_b6)
bpy.context.view_layer.update()
ob_pulley = bpy.data.objects["b6_pulley"]
assert not ob_pulley.get("beamng_placed")
assert (ob_pulley.matrix_world.translation - Vector((-0.15, -1.74, 0.85))).length < 1e-4, ob_pulley.matrix_world.translation
root_b6 = next(c for c in bpy.data.collections if c.get("beamng_vehicle") == "b6_veh")
np_b6 = next((c for c in root_b6.children if c.name == "Needs placement"), None)
assert np_b6 is not None and ob_pulley in list(np_b6.all_objects)
print("  PASS B6_prop_stays_in_needs_placement")


# ---------------------------------------------------------------------------
# B7: import_part without parent_collection warns for nested slot_path
# ---------------------------------------------------------------------------
reset()
b7_jbeam = json.dumps({
    "b7_main": {
        "slotType": "main",
        "slots": [
            ["type", "default", "description"],
            ["b7_sub", "b7_child", "Sub", {"nodeOffset": {"x": 0.5, "y": -1.0, "z": 0.2}}],
        ],
    },
    "b7_child": {
        "slotType": "b7_sub",
        "flexbodies": [
            ["mesh", "[group]:", "nonFlexMaterials"],
            ["b7_mesh", ["g"], [], {"pos": {"x": 0.2, "y": 0.0, "z": 0.0}}],
        ],
    },
})
b7_zip = make_vehicle_zip(
    "b7_veh.zip",
    make_dae([("b7_mesh", "0 0 0 0.2 0 0 0 0.2 0", 0, 0, 0)]),
    b7_jbeam,
)
# Capture operator reports cleanly via resolve/import_part invocation
res_b7 = bpy.ops.wm.collada_beamng_import_part(
    filepath=b7_zip,
    part_name="b7_child",
    slot_path="/b7_sub/",
    use_common=False,
)
assert "FINISHED" in res_b7
assert "b7_mesh" in bpy.data.objects
print("  PASS B7_import_part_without_parent_collection")


# ---------------------------------------------------------------------------
# B8: Malformed pos/rot/scale, malformed materialOverride, and zero scale warnings
# ---------------------------------------------------------------------------
def _resolve_single_mod(part_name, mesh_name, mods_dict, components=None):
    idx = PartIndex()
    part_def = {
        "slotType": "main",
        "nodes": [
            ["id", "posX", "posY", "posZ"],
            {"group": "g"},
            ["n0", 0.0, 0.0, 0.0],
        ],
        "flexbodies": [
            ["mesh", "[group]:", "nonFlexMaterials"],
            [mesh_name, ["g"], [], mods_dict],
        ],
    }
    if components is not None:
        part_def["components"] = components
    jbeam = {part_name: part_def}
    idx.add_jbeam_text(json.dumps(jbeam), f"vehicles/{part_name}/{part_name}.jbeam")
    pc = parse_pc('{"format": 2, "parts": {}}', f"vehicles/{part_name}/base.pc")
    return resolve_config(pc, idx.parts, {}, own_meshes={mesh_name})


b8_bad_cases = [
    ("pos_str", {"pos": "bad"}),
    ("pos_list", {"pos": [1, 2, 3]}),
    ("pos_num", {"pos": 42}),
    ("pos_bool", {"pos": True}),
    ("rot_list", {"rot": [0, 90, 0]}),
    ("scale_num", {"scale": 2.0}),
    ("scale_zero_one", {"scale": {"x": 0, "y": 1, "z": 1}}),
    ("scale_zero_all", {"scale": {"x": 0, "y": 0, "z": 0}}),
    ("matovr_flat_pair", {"materialOverride": ["src_mat", "dst_mat"]}),
    ("matovr_num", {"materialOverride": 123}),
    ("matovr_dict", {"materialOverride": {"src": "dst"}}),
    ("matovr_short_pair", {"materialOverride": [["only_one"]]}),
]
for cid, mods in b8_bad_cases:
    pnm = f"part_{cid}"
    mnm = f"mesh_{cid}"
    res = _resolve_single_mod(pnm, mnm, mods)
    assert len(res.warnings) == 1, f"{cid}: expected 1 warning, got {res.warnings}"
    w = res.warnings[0]
    assert mnm in w and pnm in w, f"{cid}: warning must name mesh and part: {w!r}"

b8_valid_cases = [
    ("valid_full", {"pos": {"x": 1, "y": 2, "z": 3}, "rot": {"x": 0, "y": 0, "z": 90}, "scale": {"x": 1, "y": 1, "z": 1}, "materialOverride": [["a", "b"]]}),
    ("missing_all", {}),
    ("null_fields", {"pos": None, "rot": None, "scale": None, "materialOverride": None}),
    ("empty_resets", {"pos": "", "rot": "", "scale": "", "materialOverride": ""}),
    ("empty_matovr_list", {"materialOverride": []}),
]
for cid, mods in b8_valid_cases:
    res = _resolve_single_mod(f"part_{cid}", f"mesh_{cid}", mods)
    assert len(res.warnings) == 0, f"{cid}: expected 0 warnings for valid/null input, got {res.warnings}"

# Valid $-expression pos/rot/scale referencing a component dict must NOT warn and mesh must still resolve
res_expr_pos = _resolve_single_mod(
    "part_expr_pos",
    "mesh_expr_pos",
    {"pos": "$=$components.someOffset"},
    components={"someOffset": {"x": 0, "y": 0.11, "z": 0}},
)
assert not any("has invalid" in w for w in res_expr_pos.warnings), res_expr_pos.warnings
assert len(res_expr_pos.warnings) == 0, res_expr_pos.warnings
assert [m.name for m in res_expr_pos.meshes] == ["mesh_expr_pos"], res_expr_pos.meshes

print("  PASS B8_malformed_modifier_and_materialOverride_warnings")

io_scene_collada.unregister()
print("ALL v1.7 BUGTEST REGRESSION TESTS PASSED!")
'''


def main() -> int:
    blender = find_blender5()
    with tempfile.TemporaryDirectory(prefix="dae_v170_btest_") as tmpdir:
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
        combined = res.stdout + "\n" + res.stderr
        assert "No parent collection given" in combined, f"Expected B7 warning in output:\n{combined}"
    return 0


if __name__ == "__main__":
    sys.exit(main())
