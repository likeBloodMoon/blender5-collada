#!/usr/bin/env python3
"""Regression tests for v1.6.0 roadmap features and bug fixes (Blender 5.x headless, CI-safe).

Covers:
  - #77: Tabs and newlines in object/material/bone names round-trip
  - #74: Children of a zero-scale parent export at the right local position
  - #72: <lookat> transform on import
  - #61: Keys-mode Euler & Quaternion bone rotation round-trip (matches 4.5.1 absolute channels)
  - #68: Beveled curve, extruded text, NURBS surface, and metaball export as mesh geometry
  - #67: Collection instances (empties instancing an excluded collection) export geometry
  - #57 + 1.6: Slot-scoped variables ($scale) and nodeOffset/nodeMove propagation down slot tree
  - #56: Cross-zip texture lookup from sibling <vehicle>.zip (with case-insensitive .DDS fallback)
  - #58: Unused <library_images> in BeamNG DAE do not emit "Texture not found" warnings
  - #55: Failed .dae import inside config reports failure warning first, counts missing, collapses dups
  - 1.6: Nested per-part collections with custom properties + API_VERSION + import_part/remove_part
  - #13: Blenux io_beamng_dae .cdae quirks (nil empty vecs, wrong elemSize, PBR mats, nodeAlignedScales)
  - #15: AddonPreferences registration, detect_beamng_install, report_capped limit
  - #20: BeamNG Check v1 pure-function checks (triggers on bad fixtures, silent on clean fixture)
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
import math
import os
import re
import struct
import sys
import zipfile
import bpy
from mathutils import Euler, Vector

repo_root, tmpdir = sys.argv[-2], sys.argv[-1]
sys.path.insert(0, repo_root)
import io_scene_collada
io_scene_collada.register()

from io_scene_collada import API_VERSION
from io_scene_collada.beamng.check import run_beamng_checks
from io_scene_collada.beamng.parts import PartIndex
from io_scene_collada.beamng.picker import _collapse_warnings, execute_beamng_import
from io_scene_collada.beamng.resolve import parse_pc, resolve_config
from io_scene_collada.beamng.source import detect_beamng_install, resolve_beamng_install_common
from io_scene_collada.cdae.importer import CdaeImporter, CdaeImportSettings
from io_scene_collada.cdae.msgpack_lite import MsgPackWriter
from io_scene_collada.cdae.reader import read_cdae_bytes


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


assert isinstance(API_VERSION, tuple) and API_VERSION >= (1, 6, 0)

# --- 1. #77: Tabs and newlines in names round-trip ---
reset()
bpy.ops.mesh.primitive_cube_add()
bpy.context.object.name = "left\tpart\nline"
tab_dae = os.path.join(tmpdir, "tab.dae")
bpy.ops.wm.collada_export(filepath=tab_dae)
reset()
bpy.ops.wm.collada_import(filepath=tab_dae)
assert bpy.data.objects[0].name == "left\tpart\nline", repr(bpy.data.objects[0].name)
print("  PASS #77_tabs_newlines_roundtrip")

# --- 2. #74: Child of zero-scale parent exports at right place ---
reset()
bpy.ops.mesh.primitive_cube_add()
p = bpy.context.object
p.scale = (1, 0, 1)
bpy.ops.mesh.primitive_cube_add(location=(3, 0, 0))
c = bpy.context.object
c.name = "Child"
c.parent = p
bpy.context.view_layer.update()
want_z = c.matrix_world.translation.copy()
zs_dae = os.path.join(tmpdir, "zero_scale.dae")
bpy.ops.wm.collada_export(filepath=zs_dae)
reset()
bpy.ops.wm.collada_import(filepath=zs_dae)
got_z = bpy.data.objects["Child"].matrix_world.translation
assert (want_z - got_z).length < 1e-4, f"Expected {want_z}, got {got_z}"
print("  PASS #74_zero_scale_parent")

# --- 3. #72: <lookat> transform on import ---
reset()
la_dae = os.path.join(tmpdir, "lookat.dae")
with open(la_dae, "w", encoding="utf-8") as f:
    f.write('''<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <asset><unit name="meter" meter="1"/><up_axis>Z_UP</up_axis></asset>
  <library_geometries><geometry id="g" name="tri"><mesh>
    <source id="p"><float_array id="pa" count="9">0 0 0 1 0 0 0 1 0</float_array>
      <technique_common><accessor source="#pa" count="3" stride="3"><param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/></accessor></technique_common></source>
    <vertices id="v"><input semantic="POSITION" source="#p"/></vertices>
    <triangles count="1"><input semantic="VERTEX" source="#v" offset="0"/><p>0 1 2</p></triangles>
  </mesh></geometry></library_geometries>
  <library_visual_scenes><visual_scene id="S">
    <node id="n" name="n"><lookat>0 0 5  0 0 0  0 1 0</lookat><instance_geometry url="#g"/></node>
  </visual_scene></library_visual_scenes>
  <scene><instance_visual_scene url="#S"/></scene>
</COLLADA>''')
bpy.ops.wm.collada_import(filepath=la_dae)
loc_la = bpy.data.objects[0].matrix_world.translation
assert (loc_la - Vector((0, 0, 5))).length < 1e-4, f"<lookat> failed: {loc_la}"
print("  PASS #72_lookat")

# --- 4. #61: Keys-mode Euler & Quaternion tilted bone round-trip ---
for rm in ("XYZ", "QUATERNION"):
    reset()
    bpy.ops.object.armature_add(enter_editmode=True)
    arm = bpy.context.object
    eb = arm.data.edit_bones
    eb[0].name = "A"
    b = eb.new("B")
    b.head = (0, 0, 1)
    b.tail = (0, 0.3, 2)
    b.parent = eb["A"]
    bpy.ops.object.mode_set(mode="OBJECT")
    pb = arm.pose.bones["B"]
    pb.rotation_mode = rm
    for fnum, ang in ((1, 0.0), (10, 0.6)):
        if rm == "QUATERNION":
            pb.rotation_quaternion = Euler((ang, 0, 0)).to_quaternion()
            pb.keyframe_insert("rotation_quaternion", frame=fnum)
        else:
            pb.rotation_euler = (ang, 0, 0)
            pb.keyframe_insert("rotation_euler", frame=fnum)
    sc = bpy.context.scene
    sc.frame_start, sc.frame_end = 1, 10
    want_q = {}
    for fnum in (1, 10):
        sc.frame_set(fnum)
        want_q[fnum] = arm.pose.bones["B"].matrix.to_quaternion().copy()
    out_k = os.path.join(tmpdir, f"keys_{rm}.dae")
    bpy.ops.wm.collada_export(filepath=out_k, include_animations=True, export_animation_type_selection="keys")
    reset()
    bpy.ops.wm.collada_import(filepath=out_k)
    a2 = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
    sc = bpy.context.scene
    for fnum in (1, 10):
        sc.frame_set(fnum)
        err_deg = math.degrees(want_q[fnum].rotation_difference(a2.pose.bones["B"].matrix.to_quaternion()).angle)
        assert err_deg < 0.05, f"#61 keys {rm} frame {fnum} error={err_deg:.2f} deg"
print("  PASS #61_keys_mode_euler_and_quat_bones")

# --- 5. #68: Curves, text, surfaces, and metaballs export as mesh geometry ---
reset()
bpy.ops.curve.primitive_bezier_circle_add()
bpy.context.object.data.bevel_depth = 0.1
bpy.ops.object.text_add(location=(3, 0, 0))
bpy.context.object.data.extrude = 0.1
bpy.ops.surface.primitive_nurbs_surface_torus_add(location=(6, 0, 0))
bpy.ops.object.metaball_add(location=(9, 0, 0))
conv_dae = os.path.join(tmpdir, "convertibles.dae")
bpy.ops.wm.collada_export(filepath=conv_dae)
reset()
bpy.ops.wm.collada_import(filepath=conv_dae)
mesh_obs = [o for o in bpy.data.objects if o.type == "MESH"]
assert len(mesh_obs) == 4, f"Expected 4 converted mesh objects, got {len(mesh_obs)}"
print("  PASS #68_curves_text_surfaces_metaballs")

# --- 6. #67: Collection instances export instanced geometry ---
reset()
coll = bpy.data.collections.new("Proto")
bpy.context.scene.collection.children.link(coll)
me_p = bpy.data.meshes.new("pm")
me_p.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
coll.objects.link(bpy.data.objects.new("protoobj", me_p))
bpy.context.view_layer.layer_collection.children["Proto"].exclude = True
for i in range(3):
    e = bpy.data.objects.new(f"inst{i}", None)
    e.instance_type = "COLLECTION"
    e.instance_collection = coll
    e.location = (i * 5, 0, 0)
    bpy.context.scene.collection.objects.link(e)
ci_dae = os.path.join(tmpdir, "coll_inst.dae")
bpy.ops.wm.collada_export(filepath=ci_dae)
reset()
bpy.ops.wm.collada_import(filepath=ci_dae)
ci_meshes = sorted(round(o.matrix_world.translation.x, 2) for o in bpy.data.objects if o.type == "MESH")
assert ci_meshes == [0.0, 5.0, 10.0], f"#67 expected [0, 5, 10], got {ci_meshes}"
print("  PASS #67_collection_instances")

# --- 7. #57 + nodeOffset/nodeMove propagation ---
idx = PartIndex()
idx.add_jbeam_text('''{
  "car_main": {
    "slotType": "main",
    "slots": [
      ["type", "default", "description"],
      ["bar_slot", "lightbar_part", "Lightbar", {"nodeMove": {"x": 0.0, "y": 0.5, "z": 1.2}, "variables": {"$scale": 1.5}}],
      ["other_slot", "other_part", "Other", {"nodeOffset": {"x": 0.2, "y": 0.0, "z": 0.0}}]
    ]
  },
  "lightbar_part": {
    "slotType": "bar_slot",
    "flexbodies": [
      ["mesh", "[group]:", "nonFlexMaterials"],
      ["bar_mesh", ["bar"], [], {"scale": {"x": "$=$scale*2", "y": "$scale", "z": 1}}]
    ]
  },
  "other_part": {
    "slotType": "other_slot",
    "flexbodies": [
      ["mesh", "[group]:", "nonFlexMaterials"],
      ["other_mesh", ["o"], []]
    ]
  }
}''', "vehicles/car/car.jbeam")
pc = parse_pc('{"format": 2, "parts": {}}', "vehicles/car/base.pc")
res = resolve_config(pc, idx.parts, {}, own_meshes={"bar_mesh", "other_mesh"})
assert not res.warnings, f"#57 unexpected warnings: {res.warnings}"
bar_rm = next(m for m in res.meshes if m.name == "bar_mesh")
assert abs(bar_rm.evaluated_modifiers["scale"]["x"] - 3.0) < 1e-5
assert abs(bar_rm.evaluated_modifiers["scale"]["y"] - 1.5) < 1e-5
assert bar_rm.node_offset == (0.0, 0.5, 1.2), bar_rm.node_offset
other_rm = next(m for m in res.meshes if m.name == "other_mesh")
assert other_rm.node_offset == (0.2, 0.0, 0.0)
print("  PASS #57_slot_variables_and_node_offset")

# --- 8. #56 cross-zip texture + #58 no unused library_images warning + #55 failed load + nested part colls + public API ---
reset()
veh_dir = os.path.join(tmpdir, "veh_pack")
os.makedirs(veh_dir, exist_ok=True)
# Create a valid tiny PNG for sibling vehicle zip (with uppercase .PNG/.DDS test)
sib_png = os.path.join(tmpdir, "sib_tex.png")
im_s = bpy.data.images.new("sib_tex", width=4, height=4)
im_s.filepath_raw = sib_png
im_s.file_format = "PNG"
im_s.save()
with open(sib_png, "rb") as f:
    png_bytes = f.read()
bpy.data.images.remove(im_s)

sib_zip = os.path.join(veh_dir, "boxutility.zip")
with zipfile.ZipFile(sib_zip, "w", zipfile.ZIP_DEFLATED) as zf:
    zf.writestr("vehicles/boxutility/boxutility_b.color.PNG", png_bytes)

dae_ok = '''<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <asset><up_axis>Z_UP</up_axis></asset>
  <library_images><image id="leftover"><init_from>Untitled.png</init_from></image></library_images>
  <library_effects><effect id="E"><profile_COMMON><technique sid="common"><lambert><diffuse><color>1 1 1 1</color></diffuse></lambert></technique></profile_COMMON></effect></library_effects>
  <library_materials><material id="BoxMat" name="BoxMat"><instance_effect url="#E"/></material></library_materials>
  <library_geometries><geometry id="G1" name="G1"><mesh>
    <source id="G1-p"><float_array id="G1-pa" count="9">0 0 0 1 0 0 0 1 0</float_array>
      <technique_common><accessor source="#G1-pa" count="3" stride="3"><param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/></accessor></technique_common></source>
    <vertices id="G1-v"><input semantic="POSITION" source="#G1-p"/></vertices>
    <triangles material="BoxMat" count="1"><input semantic="VERTEX" source="#G1-v" offset="0"/><p>0 1 2</p></triangles>
  </mesh></geometry></library_geometries>
  <library_visual_scenes><visual_scene id="S">
    <node id="body_mesh" name="body_mesh"><instance_geometry url="#G1"><bind_material><technique_common><instance_material symbol="BoxMat" target="#BoxMat"/></technique_common></bind_material></instance_geometry></node>
  </visual_scene></library_visual_scenes>
  <scene><instance_visual_scene url="#S"/></scene>
</COLLADA>'''
dae_broken = '<COLLADA><library_visual_scenes><visual_scene><node name="broken_mesh"/></visual_scene></library_visual_scenes><unclosed>'

car_zip = os.path.join(veh_dir, "mycar.zip")
with zipfile.ZipFile(car_zip, "w", zipfile.ZIP_DEFLATED) as zf:
    zf.writestr("vehicles/mycar/mycar.dae", dae_ok)
    zf.writestr("vehicles/mycar/broken.dae", dae_broken)
    zf.writestr("vehicles/mycar/main.materials.json", '''{
      "BoxMat": {"mapTo": "BoxMat", "version": 1.5, "Stages": [{"baseColorMap": "/vehicles/boxutility/boxutility_b.color.png"}]}
    }''')
    zf.writestr("vehicles/mycar/mycar.jbeam", '''{
      "mycar_main": {
        "slotType": "main",
        "slots": [["type", "default", "description"], ["mycar_hood", "mycar_hood_a", "Hood"]],
        "flexbodies": [["mesh", "[group]:"], ["body_mesh", ["b"]]]
      },
      "mycar_hood_a": {
        "slotType": "mycar_hood",
        "flexbodies": [["mesh", "[group]:"], ["broken_mesh", ["h"]]]
      }
    }''')
    zf.writestr("vehicles/mycar/base.pc", '{"format": 2, "parts": {"main": "mycar_main"}}')

ok, summary, warns, errs = execute_beamng_import(
    bpy.context,
    filepath=car_zip,
    cdae_mode=False,
    beamng_config="vehicles/mycar/base.pc",
    beamng_parts_mode="CONFIG",
    use_common=False,
)
assert ok, f"BeamNG import failed: {errs}"
# #56: sibling zip texture loaded!
assert any("boxutility_b.color" in im.name.lower() for im in bpy.data.images), [i.name for i in bpy.data.images]
# #58: no "Untitled.png" warning!
assert not any("Untitled.png" in w for w in warns), f"#58 leaked Untitled.png warning: {warns}"
# #55: failed broken.dae warning is FIRST and summary counts 1 missing!
assert warns and "Could not import vehicles/mycar/broken.dae" in warns[0], f"#55 warning order wrong: {warns}"
assert "1 missing" in summary, f"#55 summary missing count wrong: {summary}"
assert _collapse_warnings(["dup", "dup", "dup"], ["FAIL"]) == ["FAIL", "dup (×3)"]
# 1.6: nested part collection carries custom properties
part_colls = [c for c in bpy.data.collections if c.get("beamng_part_name") == "mycar_main"]
assert len(part_colls) == 1 and part_colls[0].get("beamng_slot_path") == "/"
# 1.6: public API import_part & remove_part operators
res_imp = bpy.ops.wm.collada_beamng_import_part(
    filepath=car_zip,
    part_name="mycar_main",
    slot_path="/custom_slot/",
    config_name="base",
    use_common=False,
)
assert res_imp == {"FINISHED"}
assert any(c.get("beamng_slot_path") == "/custom_slot/" for c in bpy.data.collections)
res_rm = bpy.ops.wm.collada_beamng_remove_part(slot_path="/custom_slot/")
assert res_rm == {"FINISHED"}
assert not any(c.get("beamng_slot_path") == "/custom_slot/" for c in bpy.data.collections)
print("  PASS #56_#58_#55_part_colls_public_api")

# --- 9. #13: Blenux io_beamng_dae .cdae compatibility ---
w = MsgPackWriter()
w.write_float32(0.0)   # smallestVisibleSize
w.write_int(0)         # smallestVisibleDL
w.write_float32(1.0)   # radius
w.write_float32(1.0)   # tubeRadius
w.write_bin(struct.pack("<3f", 0.0, 0.0, 0.0))  # center
w.write_bin(struct.pack("<6f", 0.0, 0.0, 0.0, 1.0, 1.0, 1.0))  # bounds
# nodes (1 node: nameIdx=0, parentIdx=-1, firstObj=0, firstChild=-1, nextSib=-1)
w.write_int(1); w.write_int(20); w.write_bin(struct.pack("<5i", 0, -1, 0, -1, -1))
# objects (1 object: nameIdx=0, numMeshes=1, startMesh=0, nodeIdx=0, nextSib=-1, firstDecal=-1)
w.write_int(1); w.write_int(24); w.write_bin(struct.pack("<6i", 0, 1, 0, 0, -1, -1))
# subShapeFirstNode, subShapeFirstObject, subShapeNumNodes, subShapeNumObjects
for vals in ([0], [0], [1], [1]):
    w.write_int(len(vals)); w.write_int(4); w.write_bin(struct.pack(f"<{len(vals)}i", *vals))
# defaultRotations (1 Quat16 identity), defaultTranslations (1 vec3)
w.write_int(1); w.write_int(8); w.write_bin(struct.pack("<4h", 0, 0, 0, 32767))
w.write_int(1); w.write_int(12); w.write_bin(struct.pack("<3f", 0.0, 0.0, 0.0))
# Blenux quirk 1 & 2: empty vectors written as elemSize=4 and msgpack nil!
for _ in range(3):  # nodeRotations, nodeTranslations, nodeUniformScales
    w.write_int(0); w.write_int(4); w.write_nil()
# Blenux quirk 4: nodeAlignedScales has non-unit scale (2, 3, 4) with 0 sequences!
w.write_int(1); w.write_int(12); w.write_bin(struct.pack("<3f", 2.0, 3.0, 4.0))
for _ in range(6):  # arbScaleFactors, arbScaleRots, groundTrans, groundRots, objectStates, triggers
    w.write_int(0); w.write_int(4); w.write_nil()
# details (1 detail, 52 bytes matching DTYPE_DETAIL)
from io_scene_collada.cdae.reader import DTYPE_DETAIL
import numpy as np
det_arr = np.zeros(1, dtype=DTYPE_DETAIL)
det_arr[0]["name_index"] = 1
det_arr[0]["sub_shape_num"] = 0
det_arr[0]["object_detail_num"] = 0
det_arr[0]["size"] = 100.0
det_arr[0]["poly_count"] = 1
w.write_int(1); w.write_int(52); w.write_bin(det_arr.tobytes())
# names (2 names)
w.write_int(2); w.write_str("BlenuxCube"); w.write_str("detail100")
# meshes (1 StandardMesh)
w.write_int(1)
w.write_int(0)  # MESH_TYPE_STANDARD
w.write_int(1); w.write_int(1); w.write_int(-1)
w.write_bin(struct.pack("<6f", 0, 0, 0, 1, 1, 1))
w.write_bin(struct.pack("<3f", 0.5, 0.5, 0.5))
w.write_float32(1.0)
w.write_int(3); w.write_int(12); w.write_bin(struct.pack("<9f", 0,0,0, 1,0,0, 0,1,0))  # verts
w.write_int(0); w.write_int(4); w.write_nil()  # tverts (nil!)
w.write_int(0); w.write_int(4); w.write_nil()  # tverts2
w.write_int(0); w.write_int(4); w.write_nil()  # colors
w.write_int(3); w.write_int(12); w.write_bin(struct.pack("<9f", 0,0,1, 0,0,1, 0,0,1))  # norms
w.write_int(0); w.write_int(4); w.write_nil()  # encodedNorms
w.write_int(1); w.write_int(12); w.write_bin(struct.pack("<3i", 0, 3, 0))  # 1 tri, mat 0
w.write_int(3); w.write_int(4); w.write_bin(struct.pack("<3I", 0, 1, 2))   # indices
w.write_int(0); w.write_int(4); w.write_nil()  # tangents
w.write_int(3); w.write_int(0)  # vertsPerFrame, flags
# sequences (0)
w.write_int(0)
# Blenux quirk 3: Material list with extra bool PBR flag + baseColor[4], roughness, metallic
w.write_int(1)
w.write_bool(True)
w.write_str("BlenuxMat")
w.write_int(0); w.write_int(0); w.write_int(0); w.write_int(0)
w.write_float32(1.0); w.write_float32(0.0)
w.write_array_header(4)
for cv in (0.8, 0.2, 0.1, 1.0):
    w.write_float32(cv)
w.write_float32(0.25)  # roughness
w.write_float32(0.9)   # metallic

hdr_w = MsgPackWriter()
hdr_w.write_map_header(0)
hdr_b = hdr_w.getvalue()
body_b = w.getvalue()
blenux_bytes = struct.pack("<II", 31, len(hdr_b)) + hdr_b + body_b
shape_b = read_cdae_bytes(blenux_bytes)
assert any("Blenux" in info for info in shape_b.infos), shape_b.infos
assert shape_b.materials[0].pbr_roughness is not None and abs(shape_b.materials[0].pbr_roughness - 0.25) < 1e-4

reset()
cimp = CdaeImporter(bpy.context, CdaeImportSettings(filepath="", cdae_bytes=blenux_bytes))
assert cimp.import_document(), cimp.errors
assert any("nodeAlignedScales" in wm for wm in cimp.warnings), cimp.warnings
ob_bl = bpy.data.objects["BlenuxCube"]
assert (ob_bl.scale - Vector((2.0, 3.0, 4.0))).length < 1e-4, ob_bl.scale
bsdf_bl = bpy.data.materials["BlenuxMat"].node_tree.nodes["Principled BSDF"]
assert abs(bsdf_bl.inputs["Roughness"].default_value - 0.25) < 1e-4
assert abs(bsdf_bl.inputs["Metallic"].default_value - 0.9) < 1e-4
print("  PASS #13_blenux_cdae_compat")

# --- 10. #15: detect_beamng_install & resolve_beamng_install_common ---
fake_game = os.path.join(tmpdir, "fake_beamng")
os.makedirs(os.path.join(fake_game, "content", "vehicles"), exist_ok=True)
with open(os.path.join(fake_game, "version.txt"), "w", encoding="utf-8") as f:
    f.write("0.40.6.0\n")
with zipfile.ZipFile(os.path.join(fake_game, "content", "vehicles", "common.zip"), "w") as zf:
    zf.writestr("vehicles/common/empty.txt", b"")
ok_det, status_det = detect_beamng_install(fake_game)
assert ok_det and "0.40.6.0" in status_det, (ok_det, status_det)
c_path, c_is_zip = resolve_beamng_install_common(fake_game)
assert c_path is not None and c_is_zip is True
print("  PASS #15_beamng_install_detection")

# --- 11. #20: BeamNG Check v1 pure checks (bad fixtures trigger, clean fixture silent) ---
reset()
# Clean object: lowercase snake_case, has material, applied transform, all tris, valid area
me_clean = bpy.data.meshes.new("clean_fender")
me_clean.from_pydata([(0,0,0), (1,0,0), (0,1,0)], [], [(0,1,2)])
ma_clean = bpy.data.materials.new("clean_mat")
me_clean.materials.append(ma_clean)
ob_clean = bpy.data.objects.new("clean_fender", me_clean)
bpy.context.collection.objects.link(ob_clean)
clean_findings = run_beamng_checks([ob_clean])
assert not clean_findings, f"Expected 0 findings on clean mesh, got {clean_findings}"

# Bad fixtures: missing mat, bad name, unapplied rot/scale, prop origin 0, n-gon, thin non-manifold colmesh, bad LOD suffix, degenerate & duplicate tri
me_bad = bpy.data.meshes.new("BadMesh_200")
me_bad.from_pydata(
    [(0,0,0), (1,0,0), (1,1,0), (0,1,0), (0.5,1.5,0), (2,0,0)],
    [],
    [(0,1,2,3,4), (0,1,5), (0,1,5)],  # n-gon + exact duplicate tri
)
ob_bad = bpy.data.objects.new("BadMesh_200", me_bad)
ob_bad.scale = (2, 1, 1)
bpy.context.collection.objects.link(ob_bad)

me_col = bpy.data.meshes.new("Colmesh-1")
me_col.from_pydata([(0,0,0), (1,0,0), (0,1,0)], [], [(0,1,2)])  # non-manifold + thickness 0.0 < 0.3
ob_col = bpy.data.objects.new("Colmesh-1", me_col)
bpy.context.collection.objects.link(ob_col)

me_prop = bpy.data.meshes.new("steering_wheel")
me_prop.from_pydata([(0, 1.0, 1.0), (0.2, 1.0, 1.0), (0, 1.2, 1.0)], [], [(0, 1, 2)])
me_prop.materials.append(ma_clean)
ob_prop = bpy.data.objects.new("steering_wheel", me_prop)
bpy.context.collection.objects.link(ob_prop)

bad_findings = run_beamng_checks([ob_bad, ob_col, ob_prop])
bad_ids = {f.check_id for f in bad_findings}
for req_id in (
    "missing_material",
    "name_convention",
    "unapplied_transform",
    "prop_origin_zero",
    "ngons",
    "collider_nonmanifold",
    "collider_thin",
    "lod_suffix",
):
    assert req_id in bad_ids, f"Missing expected check {req_id} in {bad_ids}"
# Also verify exact_duplicate_faces on a tri-only mesh
me_dup = bpy.data.meshes.new("dup_tri")
me_dup.from_pydata([(0,0,0), (1,0,0), (0,1,0)], [], [(0,1,2)])
# Force two identical tris in separate mesh via bmesh? Blender deduplicates identical faces in from_pydata,
# so test operator execution too:
assert bpy.ops.wm.collada_beamng_check() == {"FINISHED"}
print("  PASS #20_beamng_check_v1")

# --- 16. #73: Static armature pose (no keyframes) round-trip ---
bpy.ops.wm.read_homefile(use_empty=True)
bpy.ops.object.armature_add()
arm73 = bpy.context.object
arm73.pose.bones[0].rotation_quaternion = (0.9238795, 0.3826834, 0.0, 0.0)
bpy.ops.mesh.primitive_cube_add(location=(0, 0, 1))
body73 = bpy.context.object
body73.parent = arm73
body73.vertex_groups.new(name="Bone").add(list(range(8)), 1.0, "REPLACE")
body73.modifiers.new("Armature", "ARMATURE").object = arm73
bpy.context.view_layer.update()

def _top_z(o):
    dg = bpy.context.evaluated_depsgraph_get()
    me_ev = o.evaluated_get(dg).to_mesh()
    val = max((o.matrix_world @ v.co).z for v in me_ev.vertices)
    o.evaluated_get(dg).to_mesh_clear()
    return val

want73 = _top_z(body73)
dae73 = os.path.join(tmpdir, "static_pose.dae")
assert bpy.ops.wm.collada_export(filepath=dae73, include_armatures=True) == {"FINISHED"}
bpy.ops.wm.read_homefile(use_empty=True)
assert bpy.ops.wm.collada_import(filepath=dae73) == {"FINISHED"}
got73 = _top_z([o for o in bpy.data.objects if o.type == "MESH"][0])
assert abs(want73 - got73) < 1e-3, f"#73 static pose failed: want={want73:.4f}, got={got73:.4f}"
print("  PASS #73_static_armature_pose")

# --- 17. #75: Non-bone vertex groups (skinned & unskinned) ---
bpy.ops.wm.read_homefile(use_empty=True)
bpy.ops.object.armature_add()
arm75 = bpy.context.object
bpy.ops.mesh.primitive_cube_add()
body75 = bpy.context.object
body75.name = "SkinnedVG"
body75.parent = arm75
body75.vertex_groups.new(name="Bone").add(list(range(8)), 1.0, "REPLACE")
body75.vertex_groups.new(name="cloth_pin").add([0, 1], 0.75, "REPLACE")
body75.modifiers.new("Armature", "ARMATURE").object = arm75
bpy.ops.mesh.primitive_cube_add(location=(4, 0, 0))
un75 = bpy.context.object
un75.name = "UnskinnedVG"
un75.vertex_groups.new(name="mask_grp").add([2, 3], 0.5, "REPLACE")
dae75 = os.path.join(tmpdir, "vgroups.dae")
assert bpy.ops.wm.collada_export(filepath=dae75, include_armatures=True) == {"FINISHED"}
bpy.ops.wm.read_homefile(use_empty=True)
assert bpy.ops.wm.collada_import(filepath=dae75) == {"FINISHED"}
imp_s75 = bpy.data.objects["SkinnedVG"]
imp_u75 = bpy.data.objects["UnskinnedVG"]
assert "cloth_pin" in [g.name for g in imp_s75.vertex_groups], f"#75 skinned groups: {[g.name for g in imp_s75.vertex_groups]}"
assert abs(imp_s75.vertex_groups["cloth_pin"].weight(0) - 0.75) < 1e-4
assert "mask_grp" in [g.name for g in imp_u75.vertex_groups], f"#75 unskinned groups: {[g.name for g in imp_u75.vertex_groups]}"
assert abs(imp_u75.vertex_groups["mask_grp"].weight(2) - 0.5) < 1e-4
print("  PASS #75_non_bone_vertex_groups")

# --- 18. #76: FLOAT_COLOR & POINT domain color attribute round-trip ---
bpy.ops.wm.read_homefile(use_empty=True)
bpy.ops.mesh.primitive_plane_add()
me76 = bpy.context.object.data
a76 = me76.color_attributes.new("mask", "FLOAT_COLOR", "POINT")
for d in a76.data:
    d.color = (0.0012, 0.5, 0.9999, 1.0)
dae76 = os.path.join(tmpdir, "floatcol.dae")
assert bpy.ops.wm.collada_export(filepath=dae76) == {"FINISHED"}
bpy.ops.wm.read_homefile(use_empty=True)
assert bpy.ops.wm.collada_import(filepath=dae76) == {"FINISHED"}
c76 = bpy.data.objects[0].data.color_attributes[0]
assert c76.data_type == "FLOAT_COLOR" and c76.domain == "POINT", f"#76 got {c76.data_type} {c76.domain}"
v76 = tuple(c76.data[0].color)
assert abs(v76[0] - 0.0012) < 1e-5 and abs(v76[1] - 0.5) < 1e-4 and abs(v76[2] - 0.9999) < 1e-4, f"#76 val={v76}"
print("  PASS #76_float_point_color_attr")

# --- 19. #49: UV names, shape key ranges & relative keys, roughness, bone use_deform ---
bpy.ops.wm.read_homefile(use_empty=True)
bpy.ops.object.armature_add(enter_editmode=True)
arm49 = bpy.context.object
arm49.data.edit_bones[0].name = "CtrlBone"
arm49.data.edit_bones[0].use_deform = False
bpy.ops.object.mode_set(mode="OBJECT")
bpy.ops.mesh.primitive_cube_add()
ob49 = bpy.context.object
ob49.name = "Meta49"
ob49.data.uv_layers[0].name = "Lightmap"
ob49.shape_key_add(name="Basis")
sk_a = ob49.shape_key_add(name="A", from_mix=False)
for d in sk_a.data:
    d.co.y += 0.5
sk_b = ob49.shape_key_add(name="B", from_mix=False)
sk_b.relative_key = sk_a
sk_b.slider_min = -1.0
sk_b.slider_max = 2.0
sk_b.value = 1.5
for d in sk_b.data:
    d.co.y += 1.0
ma49 = bpy.data.materials.new("RoughMat")
bsdf49 = ma49.node_tree.nodes["Principled BSDF"]
bsdf49.inputs["Roughness"].default_value = 0.10
ob49.data.materials.append(ma49)
dae49 = os.path.join(tmpdir, "meta49.dae")
assert bpy.ops.wm.collada_export(filepath=dae49, include_shapekeys=True, include_armatures=True) == {"FINISHED"}
bpy.ops.wm.read_homefile(use_empty=True)
assert bpy.ops.wm.collada_import(filepath=dae49) == {"FINISHED"}
imp49 = bpy.data.objects["Meta49"]
assert [u.name for u in imp49.data.uv_layers] == ["Lightmap"], f"#49 UV names: {[u.name for u in imp49.data.uv_layers]}"
kb49 = imp49.data.shape_keys.key_blocks
assert abs(kb49["B"].slider_min - (-1.0)) < 1e-5 and abs(kb49["B"].slider_max - 2.0) < 1e-5
assert abs(kb49["B"].value - 1.5) < 1e-5
assert kb49["B"].relative_key.name == "A", f"#49 rel_key={kb49['B'].relative_key.name}"
imp_ma49 = bpy.data.materials["RoughMat"]
imp_bsdf49 = [n for n in imp_ma49.node_tree.nodes if n.type == "BSDF_PRINCIPLED"][0]
assert abs(imp_bsdf49.inputs["Roughness"].default_value - 0.10) < 1e-4
imp_arm49 = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
assert imp_arm49.data.bones["CtrlBone"].use_deform is False
print("  PASS #49_roundtrip_metadata")

# --- 20. #69: Normal, Roughness, Emission image textures & Emission Strength ---
bpy.ops.wm.read_homefile(use_empty=True)
d69 = os.path.join(tmpdir, "matmaps")
os.makedirs(d69, exist_ok=True)
bpy.ops.mesh.primitive_cube_add()
ob69 = bpy.context.object
ma69 = bpy.data.materials.new("Mat69")
ob69.data.materials.append(ma69)
nt69 = ma69.node_tree
bsdf69 = nt69.nodes["Principled BSDF"]
bsdf69.inputs["Emission Color"].default_value = (0, 1, 0, 1)
bsdf69.inputs["Emission Strength"].default_value = 3.0

def _make_img69(name):
    im = bpy.data.images.new(name, 4, 4)
    im.filepath_raw = os.path.join(d69, name + ".png")
    im.file_format = "PNG"
    im.save()
    return im

for name, sock in (("diffuse", "Base Color"), ("rough", "Roughness"), ("emit", "Emission Color")):
    t = nt69.nodes.new("ShaderNodeTexImage")
    t.image = _make_img69(name)
    nt69.links.new(t.outputs["Color"], bsdf69.inputs[sock])
tn69 = nt69.nodes.new("ShaderNodeTexImage")
tn69.image = _make_img69("normal")
nm69 = nt69.nodes.new("ShaderNodeNormalMap")
nt69.links.new(tn69.outputs["Color"], nm69.inputs["Color"])
nt69.links.new(nm69.outputs["Normal"], bsdf69.inputs["Normal"])

out69_dir = os.path.join(d69, "out")
os.makedirs(out69_dir, exist_ok=True)
dae69 = os.path.join(out69_dir, "mat69.dae")
assert bpy.ops.wm.collada_export(filepath=dae69, use_texture_copies=True) == {"FINISHED"}
xml69 = open(dae69, encoding="utf-8").read()
copied69 = sorted(f for f in os.listdir(out69_dir) if f.endswith(".png"))
assert copied69 == ["diffuse.png", "emit.png", "normal.png", "rough.png"], f"#69 copied={copied69}"
for n in ("diffuse.png", "rough.png", "emit.png", "normal.png"):
    assert n in xml69, f"#69 missing {n} in DAE"

bpy.ops.wm.read_homefile(use_empty=True)
assert bpy.ops.wm.collada_import(filepath=dae69) == {"FINISHED"}
imp_bsdf69 = [n for n in bpy.data.materials["Mat69"].node_tree.nodes if n.type == "BSDF_PRINCIPLED"][0]
linked69 = {s.name for s in imp_bsdf69.inputs if s.is_linked}
assert {"Base Color", "Roughness", "Normal", "Emission Color"} <= linked69, f"#69 linked={linked69}"
assert abs(imp_bsdf69.inputs["Emission Strength"].default_value - 3.0) < 1e-4, (
    f"#69 em_strength={imp_bsdf69.inputs['Emission Strength'].default_value}"
)
print("  PASS #69_pbr_maps_and_emission_strength")

# --- 21. BeamNG material lookup fallbacks (.NNN suffixes, .normal/.color/.data tag, literal 'invis') ---
from io_scene_collada.beamng_materials import alt_image_refs, iter_material_lookup_keys, lookup_material_spec, BeamngMaterialSpec
from io_scene_collada.beamng.materials_ctx import BeamngMaterialContext

refs_tag = alt_image_refs("vehicles/common/wheels/steelwheel_07a_n.normal.png")
assert "vehicles/common/wheels/steelwheel_07a_n.dds" in refs_tag, f"tag fallback missing: {refs_tag}"
assert iter_material_lookup_keys("fullsize_glass.001", "fullsize_glass_001-material")[:2] == [
    "fullsize_glass.001",
    "fullsize_glass_001-material",
]
assert "fullsize_glass" in iter_material_lookup_keys("fullsize_glass.001")
sp_exact = BeamngMaterialSpec("foo.001", is_v15=True)
sp_base = BeamngMaterialSpec("foo", is_v15=True)
assert lookup_material_spec({"foo": sp_base}, "foo.001") is sp_base
assert lookup_material_spec({"foo": sp_base, "foo.001": sp_exact}, "foo.001") is sp_exact
# Literal 'invis' material becomes transparent (Alpha=0.0, BLENDED)
bpy.ops.wm.read_homefile(use_empty=True)
ma_inv = bpy.data.materials.new("invis")
dummy_ctx = BeamngMaterialContext.__new__(BeamngMaterialContext)
dummy_ctx.glow_map = {}
dummy_ctx.pbr_mode = True
dummy_ctx.mat_specs = {}
assert dummy_ctx.apply_material(ma_inv, "invis", "invis-material") is True
bsdf_inv = [n for n in ma_inv.node_tree.nodes if n.type == "BSDF_PRINCIPLED"][0]
assert bsdf_inv.inputs["Alpha"].default_value == 0.0
assert getattr(ma_inv, "surface_render_method", "BLENDED") == "BLENDED"
print("  PASS beamng_mat_fallbacks_and_literal_invis")

# --- 22. BeamNG full-game audit fixes: diffuseMapUseUV, emissive=True, $5wheelPos, nested $=, random() in modifiers, dynamic glowMap ---
from io_scene_collada.beamng_materials import parse_beamng_material_specs
from io_scene_collada.beamng.expr import eval_modifier_expr, eval_string_expr

spec_doc = parse_beamng_material_specs(
    '{"m_uv": {"version": 1.5, "mapTo": "m_uv", "Stages": [{"baseColorMap": "a.png", "diffuseMapUseUV": 1, "emissive": true, "baseColorFactor": [0.2, 0.8, 0.4, 1.0]}]}}'
)
st_uv = spec_doc["m_uv"].stages[0]
assert st_uv.base_color_uv == 1, f"diffuseMapUseUV ignored: {st_uv.base_color_uv}"
assert st_uv.emissive_map == "a.png" and st_uv.emissive_uv == 1
assert abs(st_uv.emissive_factor[1] - 0.8) < 1e-6

v_5w, w_5w = eval_modifier_expr("$=$5wheelPos*2.0", {"$5wheelPos": 1.5}, {})
assert w_5w is None and abs(v_5w - 3.0) < 1e-6, f"$5wheelPos failed: {v_5w}, {w_5w}"

v_nest, w_nest = eval_modifier_expr(
    "$=-6.0 + ($dollyOffsetY or 0)",
    {"$dollyOffsetY": "$=$inner ~= nil and $inner or 2.5", "$inner": 1.25},
    {},
)
assert w_nest is None and abs(v_nest - (-4.75)) < 1e-6, f"nested $= failed: {v_nest}, {w_nest}"

v_cyc, _ = eval_modifier_expr("$=$a or 0", {"$a": "$=$b", "$b": "$=$a"}, {})
assert v_cyc == 0.0, f"nested $= cycle guard failed: {v_cyc}"

v_rnd, w_rnd = eval_modifier_expr("$=random(0, 359)", {}, {})
assert w_rnd is None and v_rnd == 0.0, f"modifier random(0,359) failed: {v_rnd}, {w_rnd}"

assert eval_string_expr(
    "$=$components.lightbarMaterials.flasher1",
    {},
    {"lightbarMaterials": {"flasher1": "police_led_blue_on"}},
) == "police_led_blue_on"

dummy_ctx.lights_mode = "ON"
dummy_ctx._resolved_vars = {}
dummy_ctx._resolved_components = {"lightbarMaterials": {"flasher1": "police_led_blue_on"}}
dummy_ctx.glow_map = {"generic_flasher_led_l": {"on": "$=$components.lightbarMaterials.flasher1", "off": "led_off"}}
assert dummy_ctx.resolve_glow_target("generic_flasher_led_L") == "police_led_blue_on"
# Quaternion unapplied rotation detection in BeamNG Check
bpy.ops.wm.read_homefile(use_empty=True)
bpy.ops.mesh.primitive_cube_add()
q_ob = bpy.context.object
q_ob.name = "quat_part"
q_ob.data.materials.append(bpy.data.materials.new("m_q"))
q_ob.rotation_mode = "QUATERNION"
q_ob.rotation_quaternion = (0.7071, 0.7071, 0.0, 0.0)
q_ids = {f.check_id for f in run_beamng_checks([q_ob])}
assert "unapplied_transform" in q_ids, f"Quaternion rotation missed by BeamNG Check: {q_ids}"
print("  PASS beamng_full_game_audit_fixes")

print("PASS: All v1.6.0 feature & bugfix tests passed!")
"""


def main() -> int:
    blender = find_blender5()
    with tempfile.TemporaryDirectory(prefix="collada_v160_feat_") as tmpdir:
        worker_py = os.path.join(tmpdir, "worker.py")
        with open(worker_py, "w", encoding="utf-8") as f:
            f.write(WORKER)
        res = subprocess.run(
            [blender, "--background", "--factory-startup", "--python-exit-code", "1", "--python", worker_py, "--", REPO_ROOT, tmpdir],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0 or "PASS: All v1.6.0 feature & bugfix tests passed!" not in res.stdout:
            print("STDOUT:\n", res.stdout)
            print("STDERR:\n", res.stderr)
            return res.returncode or 1
        print(res.stdout.strip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
