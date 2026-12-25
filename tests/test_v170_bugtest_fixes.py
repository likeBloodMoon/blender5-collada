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
import struct
import sys
import types
import zipfile
import zlib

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
# B6: Prop placement respects PLACE_PROPS (1.8 enables placement while preserving in-place .dae coords)
# ---------------------------------------------------------------------------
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
assert (ob_pulley.matrix_world.translation - Vector((-0.15, -1.74, 0.85))).length < 1e-4, ob_pulley.matrix_world.translation
root_b6 = next(c for c in bpy.data.collections if c.get("beamng_vehicle") == "b6_veh")
np_b6 = next((c for c in root_b6.children if c.name == "Needs placement"), None)
if picker.PLACE_PROPS:
    assert ob_pulley.get("beamng_placed") is True
    assert np_b6 is None or ob_pulley not in list(np_b6.all_objects)
else:
    assert not ob_pulley.get("beamng_placed")
    assert np_b6 is not None and ob_pulley in list(np_b6.all_objects)
print("  PASS B6_prop_preserves_inplace_position")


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


# ---------------------------------------------------------------------------
# PR #82 review fixes:
#   (a, c) Archive image cache keyed by archive identity (same basename in
#          different dirs don't collide; same archive reuses image; no abs paths)
#   (b)    materialOverride resolves active skin variants before source_mat.copy()
# ---------------------------------------------------------------------------
def _make_png_bytes(r, g, b):
    def _chunk(tag, payload):
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    w, h = 2, 2
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    raw = b"".join(b"\x00" + bytes([r, g, b]) * w for _ in range(h))
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw))
        + _chunk(b"IEND", b"")
    )


def _make_mat_dae(mesh_name, mat_name):
    return (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">'
        '<asset><up_axis>Z_UP</up_axis></asset>'
        f'<library_effects><effect id="{mat_name}-fx"><profile_COMMON><technique sid="common">'
        '<lambert><diffuse><color>0.5 0.5 0.5 1</color></diffuse></lambert>'
        '</technique></profile_COMMON></effect></library_effects>'
        f'<library_materials><material id="{mat_name}" name="{mat_name}">'
        f'<instance_effect url="#{mat_name}-fx"/></material></library_materials>'
        f'<library_geometries><geometry id="G_{mesh_name}" name="{mesh_name}"><mesh>'
        f'<source id="G_{mesh_name}-p"><float_array id="G_{mesh_name}-pa" count="9">0 0 0 1 0 0 0 1 0</float_array>'
        f'<technique_common><accessor source="#G_{mesh_name}-pa" count="3" stride="3">'
        '<param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>'
        '</accessor></technique_common></source>'
        f'<source id="G_{mesh_name}-uv"><float_array id="G_{mesh_name}-uva" count="6">0 0 1 0 0 1</float_array>'
        f'<technique_common><accessor source="#G_{mesh_name}-uva" count="3" stride="2">'
        '<param name="S" type="float"/><param name="T" type="float"/>'
        '</accessor></technique_common></source>'
        f'<vertices id="G_{mesh_name}-v"><input semantic="POSITION" source="#G_{mesh_name}-p"/></vertices>'
        f'<triangles material="{mat_name}" count="1">'
        f'<input semantic="VERTEX" source="#G_{mesh_name}-v" offset="0"/>'
        f'<input semantic="TEXCOORD" source="#G_{mesh_name}-uv" offset="1" set="0"/>'
        '<p>0 0 1 1 2 2</p></triangles>'
        '</mesh></geometry></library_geometries>'
        f'<library_visual_scenes><visual_scene id="S"><node id="{mesh_name}" name="{mesh_name}">'
        f'<instance_geometry url="#G_{mesh_name}"><bind_material><technique_common>'
        f'<instance_material symbol="{mat_name}" target="#{mat_name}"/>'
        '</technique_common></bind_material></instance_geometry>'
        '</node></visual_scene></library_visual_scenes>'
        '<scene><instance_visual_scene url="#S"/></scene></COLLADA>'
    )


def _find_tex_image(mat):
    for nd in mat.node_tree.nodes:
        if nd.type == "TEX_IMAGE" and nd.image is not None:
            return nd.image
    return None


def _build_same_basename_zip(folder, png_bytes):
    os.makedirs(folder, exist_ok=True)
    zp = os.path.join(folder, "sameveh.zip")
    mats_json = json.dumps({
        "same_mat": {
            "name": "same_mat",
            "mapTo": "same_mat",
            "version": 1.5,
            "Stages": [{"baseColorMap": "/vehicles/sameveh/paint.png"}],
        }
    })
    jbeam = json.dumps({
        "sameveh_main": {
            "slotType": "main",
            "nodes": [["id", "posX", "posY", "posZ"], {"group": "g"}, ["n0", 0, 0, 0]],
            "flexbodies": [["mesh", "[group]:", "nonFlexMaterials"], ["body_m", ["g"], []]],
        }
    })
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("vehicles/sameveh/sameveh.dae", _make_mat_dae("body_m", "same_mat"))
        zf.writestr("vehicles/sameveh/sameveh.jbeam", jbeam)
        zf.writestr("vehicles/sameveh/main.materials.json", mats_json)
        zf.writestr("vehicles/sameveh/paint.png", png_bytes)
        zf.writestr("vehicles/sameveh/base.pc", '{"format": 2, "parts": {}}')
    return zp


# (a) & (c): Two archives with the same basename in different folders get separate images,
#            re-importing the same archive reuses its image, and no abs path leaks into props.
reset()
dir_a = os.path.join(tmpdir, "archive_dir_a")
dir_b = os.path.join(tmpdir, "archive_dir_b")
zip_a = _build_same_basename_zip(dir_a, _make_png_bytes(255, 0, 0))
zip_b = _build_same_basename_zip(dir_b, _make_png_bytes(0, 0, 255))

ok_a, _sa, wa, ea = execute_beamng_import(
    bpy.context, filepath=zip_a, beamng_config="base",
    beamng_parts_mode="CONFIG", use_common=False, beamng_materials="PBR",
)
assert ok_a and not ea, (ea, wa)
ob_a = next(o for o in bpy.data.objects if o.type == "MESH")
img_a = _find_tex_image(ob_a.material_slots[0].material)
assert img_a is not None, "Expected packed image from archive A"
px_a = list(img_a.pixels[:4])
assert px_a[0] > 0.9 and px_a[2] < 0.1, f"Expected red pixels from archive A, got {px_a}"

ok_b, _sb, wb, eb = execute_beamng_import(
    bpy.context, filepath=zip_b, beamng_config="base",
    beamng_parts_mode="CONFIG", use_common=False, beamng_materials="PBR",
)
assert ok_b and not eb, (eb, wb)
ob_b = next(o for o in bpy.data.objects if o.type == "MESH" and o is not ob_a)
img_b = _find_tex_image(ob_b.material_slots[0].material)
assert img_b is not None and img_b is not img_a, "Same-basename archives must not share one cached image"
px_b = list(img_b.pixels[:4])
assert px_b[2] > 0.9 and px_b[0] < 0.1, f"Expected blue pixels from archive B, got {px_b}"
# Archive A's image must still be red
assert list(img_a.pixels[:4])[0] > 0.9

# Importing archive A a second time MUST reuse img_a (still only 2 paint.png images total)
n_imgs_before = len([im for im in bpy.data.images if im.filepath == "//sameveh.zip/vehicles/sameveh/paint.png"])
assert n_imgs_before == 2, n_imgs_before
ok_a2, _sa2, wa2, ea2 = execute_beamng_import(
    bpy.context, filepath=zip_a, beamng_config="base",
    beamng_parts_mode="CONFIG", use_common=False, beamng_materials="PBR",
)
assert ok_a2 and not ea2, (ea2, wa2)
ob_a2 = next(o for o in bpy.data.objects if o.type == "MESH" and o not in (ob_a, ob_b))
img_a2 = _find_tex_image(ob_a2.material_slots[0].material)
assert img_a2 is img_a, "Re-importing the same archive must reuse its cached image"
n_imgs_after = len([im for im in bpy.data.images if im.filepath == "//sameveh.zip/vehicles/sameveh/paint.png"])
assert n_imgs_after == 2, n_imgs_after

# (c): No absolute path appears in any custom property (or filepath) of created images
norm_tmp = os.path.normcase(os.path.abspath(tmpdir))
for im in (img_a, img_b):
    aid = im.get("beamng_archive_id")
    assert isinstance(aid, str) and len(aid) == 16, aid
    assert im.filepath == "//sameveh.zip/vehicles/sameveh/paint.png", im.filepath
    for k in im.keys():
        val_s = str(im[k])
        assert not os.path.isabs(val_s), f"Absolute path leaked in image[{k!r}]={val_s!r}"
        assert norm_tmp not in os.path.normcase(val_s), f"Temp dir leaked in image[{k!r}]={val_s!r}"
        assert "archive_dir_" not in val_s, f"Folder name leaked in image[{k!r}]={val_s!r}"
print("  PASS PR82_archive_image_identity_and_no_path_leak")


# (b): materialOverride whose destination exists only as a skin variant
skin_zip = os.path.join(tmpdir, "skinovr.zip")
skin_mats = json.dumps({
    "base_mat": {
        "name": "base_mat",
        "mapTo": "base_mat",
        "version": 1.5,
        "Stages": [{"baseColorFactor": [0.2, 0.2, 0.2, 1.0]}],
    },
    "ovr_mat.skin.livery": {
        "name": "ovr_mat.skin.livery",
        "mapTo": "ovr_mat.skin.livery",
        "version": 1.5,
        "Stages": [{"baseColorFactor": [0.0, 0.9, 0.1, 1.0]}],
    },
})
skin_jbeam = json.dumps({
    "skinovr_main": {
        "slotType": "main",
        "slots": [
            ["type", "default", "description"],
            ["paint_design", "skinovr_skin_livery", "Paint Design"],
        ],
        "nodes": [["id", "posX", "posY", "posZ"], {"group": "g"}, ["n0", 0, 0, 0]],
        "flexbodies": [
            ["mesh", "[group]:", "nonFlexMaterials"],
            ["panel", ["g"], [], {"materialOverride": [["base_mat", "ovr_mat"]]}],
        ],
    },
    "skinovr_skin_livery": {
        "slotType": "paint_design",
        "globalSkin": "livery",
    },
})
with zipfile.ZipFile(skin_zip, "w", zipfile.ZIP_DEFLATED) as zf:
    zf.writestr("vehicles/skinovr/skinovr.dae", _make_mat_dae("panel", "base_mat"))
    zf.writestr("vehicles/skinovr/skinovr.jbeam", skin_jbeam)
    zf.writestr("vehicles/skinovr/main.materials.json", skin_mats)
    zf.writestr("vehicles/skinovr/with_skin.pc", '{"format": 2, "parts": {"paint_design": "skinovr_skin_livery"}}')
    zf.writestr("vehicles/skinovr/no_skin.pc", '{"format": 2, "parts": {"paint_design": ""}}')


def _bsdf_base_color(mat):
    bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    return tuple(bsdf.inputs["Base Color"].default_value[:3])


# With skin active: override resolves ovr_mat.skin.livery (green), NOT copy of base_mat (dark gray)
reset()
ok_sk, _ssk, wsk, esk = execute_beamng_import(
    bpy.context, filepath=skin_zip, beamng_config="with_skin",
    beamng_parts_mode="CONFIG", use_common=False, beamng_materials="PBR",
)
assert ok_sk and not esk, (esk, wsk)
ob_sk = bpy.data.objects["panel"]
mat_sk = ob_sk.material_slots[0].material
assert mat_sk is not None and mat_sk.name == "ovr_mat", mat_sk
assert mat_sk.get("beamng_active_skin_mat") == "ovr_mat.skin.livery", dict(mat_sk.items())
col_sk = _bsdf_base_color(mat_sk)
assert col_sk[1] > 0.7 and col_sk[0] < 0.05, f"Expected green skin-spec color, got {col_sk}"

# Without active skin: ovr_mat has no spec/tex/glow/skin -> falls back to source_mat.copy() (dark gray)
reset()
ok_ns, _sns, wns, ens = execute_beamng_import(
    bpy.context, filepath=skin_zip, beamng_config="no_skin",
    beamng_parts_mode="CONFIG", use_common=False, beamng_materials="PBR",
)
assert ok_ns and not ens, (ens, wns)
ob_ns = bpy.data.objects["panel"]
mat_ns = ob_ns.material_slots[0].material
assert mat_ns is not None and mat_ns.name == "ovr_mat", mat_ns
assert "beamng_active_skin_mat" not in mat_ns, dict(mat_ns.items())
col_ns = _bsdf_base_color(mat_ns)
assert all(abs(c - 0.2) < 0.02 for c in col_ns), f"Expected dark-gray fallback copy of base_mat (0.2), got {col_ns}"
print("  PASS PR82_override_material_skin_resolution_and_fallback")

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
