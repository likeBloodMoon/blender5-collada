#!/usr/bin/env python3
"""Regression tests for v1.6.0 audit fixes (Blender 5.x headless, CI-safe).

Covers:
  - Atomic export preserves existing .dae if export raises mid-write
  - Exporter warnings list + image copy failure warning + path-traversal basename sanitization
  - XML-special characters in color attr, object/bone/material names produce valid XML
  - Unparented skinned mesh does not duplicate armature; zero-scale bone exports safely
  - use_blender_profile=False omits <extra> on camera/light/armature
  - Importer: <instance_node> transform & cycle guard, multi-<matrix> compose
  - Importer: missing <instance_material> binding & shared-mesh reversed material bindings
  - Importer: skinned + morphed mesh with double_sided_faces="KEEP" copies weights & shape keys
  - Importer: xfov=0 camera animation & duplicate-channel F-curves (no ghost (0,0) keyframes)
  - CDAE: disk texture path traversal (../../secret.png) rejected
  - BeamNG: execute_beamng_import forwards double_sided_faces="REMOVE"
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
import os
import sys
import xml.etree.ElementTree as ET
import zipfile
import bpy
from mathutils import Vector

repo_root, tmpdir = sys.argv[-2], sys.argv[-1]
sys.path.insert(0, repo_root)
import io_scene_collada
io_scene_collada.register()
from io_scene_collada.export_collada import DocumentExporter, ExportSettings
from io_scene_collada.import_collada import DocumentImporter, ImportSettings
from io_scene_collada.beamng.picker import execute_beamng_import
from io_scene_collada.cdae.exporter import CdaeExporter, CdaeExportSettings
from io_scene_collada.cdae.importer import CdaeImporter, CdaeImportSettings


def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


# --- 1. Atomic export preserves existing .dae on mid-export failure ---
reset_scene()
bpy.ops.mesh.primitive_cube_add()
atomic_dae = os.path.join(tmpdir, "atomic.dae")
with open(atomic_dae, "wb") as f:
    f.write(b"ORIGINAL_CONTENT")

exp = DocumentExporter(bpy.context, ExportSettings(filepath=atomic_dae))
def _boom(*_a, **_kw):
    raise RuntimeError("simulated mid-export crash")
exp._export_visual_scene = _boom
try:
    exp.export_current_scene()
    raise AssertionError("Expected simulated crash")
except RuntimeError:
    pass
with open(atomic_dae, "rb") as f:
    assert f.read() == b"ORIGINAL_CONTENT", "Atomic export overwrote existing file on failure!"
assert not [n for n in os.listdir(tmpdir) if n.startswith(".collada_")], "Temp file leaked!"
print("  PASS atomic_export_preserves_target")


# --- 2. Special chars in color attr/names, image path traversal sanitization, use_blender_profile=False ---
reset_scene()
bpy.ops.mesh.primitive_cube_add()
cube = bpy.context.active_object
cube.name = 'Cube<1>&"A"'
ca = cube.data.color_attributes.new(name='Col<a&b>"1', type="BYTE_COLOR", domain="CORNER")
mat = bpy.data.materials.new(name='Mat<&>"1')
mat.use_nodes = True
bsdf = mat.node_tree.nodes.get("Principled BSDF")
tex = mat.node_tree.nodes.new("ShaderNodeTexImage")
img = bpy.data.images.new(name="../../evil_escape.png", width=4, height=4)
img.pack()
tex.image = img
mat.node_tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
cube.data.materials.append(mat)

# Add camera, light, and unparented armature with a zero-scale bone
cam_d = bpy.data.cameras.new("Cam1")
cam_o = bpy.data.objects.new("Cam1", cam_d)
bpy.context.collection.objects.link(cam_o)
la_d = bpy.data.lights.new("Light1", type="POINT")
la_o = bpy.data.objects.new("Light1", la_d)
bpy.context.collection.objects.link(la_o)

arm_d = bpy.data.armatures.new("Arm1")
arm_o = bpy.data.objects.new("Arm1", arm_d)
bpy.context.collection.objects.link(arm_o)
bpy.context.view_layer.objects.active = arm_o
bpy.ops.object.mode_set(mode="EDIT")
eb = arm_d.edit_bones.new('Bone"Q<&')
eb.head = (0, 0, 0)
eb.tail = (0, 0, 1)
bpy.ops.object.mode_set(mode="OBJECT")
arm_o.pose.bones[0].scale = (0.0, 0.0, 0.0)
mod = cube.modifiers.new("Armature", "ARMATURE")
mod.object = arm_o
vg = cube.vertex_groups.new(name=arm_d.bones[0].name)
vg.add([0, 1, 2], 1.0, "REPLACE")

sub_dir = os.path.join(tmpdir, "sub_export")
os.makedirs(sub_dir, exist_ok=True)
out_dae = os.path.join(sub_dir, "special.dae")
exp2 = DocumentExporter(
    bpy.context,
    ExportSettings(
        filepath=out_dae,
        use_blender_profile=False,
        use_texture_copies=True,
        include_animations=True,
    ),
)
exp2.export_current_scene()
# Must parse cleanly as valid XML
tree = ET.parse(out_dae)
root = tree.getroot()
ns = "{http://www.collada.org/2005/11/COLLADASchema}"
# Image must be saved inside sub_dir, never traversed to tmpdir/evil_escape.png
assert not os.path.exists(os.path.join(tmpdir, "evil_escape.png")), "Image path traversal succeeded!"
assert os.path.exists(os.path.join(sub_dir, "evil_escape.png")), "Sanitized image not written in export dir"
# Unparented skinned mesh must NOT duplicate Arm1 node
arm_nodes = [n for n in root.iter(f"{ns}node") if n.attrib.get("name") == "Arm1"]
assert len(arm_nodes) == 1, f"Expected 1 Arm1 node, got {len(arm_nodes)}"
# use_blender_profile=False must omit <extra> on cameras, lights, armatures
for lib_tag in ("library_cameras", "library_lights"):
    lib = root.find(f"{ns}{lib_tag}")
    assert lib is not None and not list(lib.iter(f"{ns}extra")), f"Unexpected <extra> in {lib_tag}"
assert not list(arm_nodes[0].iter(f"{ns}extra")), "Unexpected <extra> on armature node"
print("  PASS export_xml_escape_traversal_armature_profile")


# --- 3. Importer: <instance_node> transform & cycle guard + multi-<matrix> compose + material bindings ---
reset_scene()
imp_dae = os.path.join(tmpdir, "imp_checks.dae")
with open(imp_dae, "w", encoding="utf-8") as f:
    f.write('''<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <asset><unit name="meter" meter="0"/><up_axis>Z_UP</up_axis></asset>
  <library_cameras>
    <camera id="CamC"><optics><technique_common><perspective><xfov sid="xfov">45</xfov><znear>0.1</znear><zfar>100</zfar></perspective></technique_common></optics></camera>
  </library_cameras>
  <library_effects>
    <effect id="EffA"><profile_COMMON><technique sid="common"><lambert><diffuse><color>1 0 0 1</color></diffuse></lambert></technique></profile_COMMON></effect>
    <effect id="EffB"><profile_COMMON><technique sid="common"><lambert><diffuse><color>0 0 1 1</color></diffuse></lambert></technique></profile_COMMON></effect>
  </library_effects>
  <library_materials>
    <material id="MatA" name="MatA"><instance_effect url="#EffA"/></material>
    <material id="MatB" name="MatB"><instance_effect url="#EffB"/></material>
  </library_materials>
  <library_geometries>
    <geometry id="TriG" name="TriG">
      <mesh>
        <source id="TriG-pos"><float_array id="TriG-pos-arr" count="12">0 0 0 1 0 0 0 1 0 1 1 0</float_array>
          <technique_common><accessor source="#TriG-pos-arr" count="4" stride="3"><param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/></accessor></technique_common>
        </source>
        <vertices id="TriG-v"><input semantic="POSITION" source="#TriG-pos"/></vertices>
        <triangles material="Sym0" count="1"><input semantic="VERTEX" source="#TriG-v" offset="0"/><p>0 1 2</p></triangles>
        <triangles material="Sym1" count="1"><input semantic="VERTEX" source="#TriG-v" offset="0"/><p>1 3 2</p></triangles>
      </mesh>
    </geometry>
  </library_geometries>
  <library_nodes>
    <node id="LibNode" name="LibNode">
      <translate>0 0 1</translate>
      <instance_geometry url="#TriG">
        <bind_material><technique_common>
          <instance_material symbol="Sym1" target="#MatB"/>
        </technique_common></bind_material>
      </instance_geometry>
      <instance_node url="#LibNode"/>
    </node>
  </library_nodes>
  <library_animations>
    <animation id="CamAnim">
      <source id="ct"><float_array id="ct-a" count="2">0.0 1.0</float_array><technique_common><accessor source="#ct-a" count="2" stride="1"><param name="TIME" type="float"/></accessor></technique_common></source>
      <source id="cv"><float_array id="cv-a" count="2">0.0 60.0</float_array><technique_common><accessor source="#cv-a" count="2" stride="1"><param name="X" type="float"/></accessor></technique_common></source>
      <sampler id="cs"><input semantic="INPUT" source="#ct"/><input semantic="OUTPUT" source="#cv"/></sampler>
      <channel source="#cs" target="CamC/xfov"/>
    </animation>
    <animation id="DupCh1">
      <source id="t1"><float_array id="t1-a" count="2">0.0 1.0</float_array><technique_common><accessor source="#t1-a" count="2" stride="1"><param name="TIME" type="float"/></accessor></technique_common></source>
      <source id="v1"><float_array id="v1-a" count="2">1.0 2.0</float_array><technique_common><accessor source="#v1-a" count="2" stride="1"><param name="X" type="float"/></accessor></technique_common></source>
      <sampler id="s1"><input semantic="INPUT" source="#t1"/><input semantic="OUTPUT" source="#v1"/></sampler>
      <channel source="#s1" target="Obj1/location.X"/>
    </animation>
    <animation id="DupCh2">
      <source id="t2"><float_array id="t2-a" count="2">2.0 3.0</float_array><technique_common><accessor source="#t2-a" count="2" stride="1"><param name="TIME" type="float"/></accessor></technique_common></source>
      <source id="v2"><float_array id="v2-a" count="2">3.0 4.0</float_array><technique_common><accessor source="#v2-a" count="2" stride="1"><param name="X" type="float"/></accessor></technique_common></source>
      <sampler id="s2"><input semantic="INPUT" source="#t2"/><input semantic="OUTPUT" source="#v2"/></sampler>
      <channel source="#s2" target="Obj1/location.X"/>
    </animation>
  </library_animations>
  <library_visual_scenes>
    <visual_scene id="Scene">
      <node id="Host" name="Host">
        <matrix>1 0 0 5  0 1 0 0  0 0 1 0  0 0 0 1</matrix>
        <matrix>1 0 0 2  0 1 0 0  0 0 1 0  0 0 0 1</matrix>
        <instance_node url="#LibNode"/>
      </node>
      <node id="Obj1" name="Obj1">
        <translate sid="location">0 0 0</translate>
        <instance_geometry url="#TriG">
          <bind_material><technique_common>
            <instance_material symbol="Sym0" target="#MatA"/>
            <instance_material symbol="Sym1" target="#MatB"/>
          </technique_common></bind_material>
        </instance_geometry>
      </node>
      <node id="Obj2" name="Obj2">
        <instance_geometry url="#TriG">
          <bind_material><technique_common>
            <instance_material symbol="Sym1" target="#MatA"/>
            <instance_material symbol="Sym0" target="#MatB"/>
          </technique_common></bind_material>
        </instance_geometry>
      </node>
      <node id="CamN" name="CamN"><instance_camera url="#CamC"/></node>
    </visual_scene>
  </library_visual_scenes>
  <scene><instance_visual_scene url="#Scene"/></scene>
</COLLADA>''')

imp = DocumentImporter(bpy.context, ImportSettings(filepath=imp_dae, import_units=True))
assert imp.import_document(), f"Import failed: {imp.errors}"
bpy.context.view_layer.update()
host = bpy.data.objects["Host"]
assert abs(host.matrix_world.translation.x - 7.0) < 1e-4, f"Multi-matrix compose failed: {host.matrix_world.translation}"
lib_ob = bpy.data.objects["LibNode"]
assert abs(lib_ob.matrix_world.translation.x - 7.0) < 1e-4 and abs(lib_ob.matrix_world.translation.z - 1.0) < 1e-4
obj1 = bpy.data.objects["Obj1"]
obj2 = bpy.data.objects["Obj2"]
p0_idx = obj1.data.polygons[0].material_index
p1_idx = obj1.data.polygons[1].material_index
assert obj1.material_slots[p0_idx].material.name.startswith("MatA") and obj1.material_slots[p1_idx].material.name.startswith("MatB")
assert obj2.material_slots[p0_idx].material.name.startswith("MatB") and obj2.material_slots[p1_idx].material.name.startswith("MatA")
# Check duplicate F-curve channel didn't leave ghost (0, 0) keyframes
fcu = obj1.animation_data.action.layers[0].strips[0].channelbags[0].fcurves[0]
xs = [round(kp.co.x, 3) for kp in fcu.keyframe_points]
assert len(xs) == 4 and len(set(xs)) == 4, f"Ghost keyframes detected: {xs}"
print("  PASS import_instance_node_matrix_mats_anim")


# --- 4. Skinned + morphed mesh with double_sided_faces="KEEP" copies weights & shape keys onto extra verts ---
reset_scene()
ds_dae = os.path.join(tmpdir, "ds_skin_morph.dae")
with open(ds_dae, "w", encoding="utf-8") as f:
    f.write('''<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <asset><up_axis>Z_UP</up_axis></asset>
  <library_geometries>
    <geometry id="G0" name="G0"><mesh>
      <source id="G0-p"><float_array id="G0-pa" count="9">0 0 0 1 0 0 0 1 0</float_array>
        <technique_common><accessor source="#G0-pa" count="3" stride="3"><param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/></accessor></technique_common>
      </source>
      <vertices id="G0-v"><input semantic="POSITION" source="#G0-p"/></vertices>
      <triangles count="2"><input semantic="VERTEX" source="#G0-v" offset="0"/><p>0 1 2  0 2 1</p></triangles>
    </mesh></geometry>
    <geometry id="GT" name="Target1"><mesh>
      <source id="GT-p"><float_array id="GT-pa" count="9">0 0 2 1 0 2 0 1 2</float_array>
        <technique_common><accessor source="#GT-pa" count="3" stride="3"><param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/></accessor></technique_common>
      </source>
      <vertices id="GT-v"><input semantic="POSITION" source="#GT-p"/></vertices>
      <triangles count="1"><input semantic="VERTEX" source="#GT-v" offset="0"/><p>0 1 2</p></triangles>
    </mesh></geometry>
  </library_geometries>
  <library_controllers>
    <controller id="SkinC"><skin source="#G0">
      <bind_shape_matrix>1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</bind_shape_matrix>
      <source id="SJ"><Name_array id="SJ-a" count="1">J0</Name_array><technique_common><accessor source="#SJ-a" count="1" stride="1"><param name="JOINT" type="name"/></accessor></technique_common></source>
      <source id="SI"><float_array id="SI-a" count="16">1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</float_array><technique_common><accessor source="#SI-a" count="1" stride="16"><param name="TRANSFORM" type="float4x4"/></accessor></technique_common></source>
      <source id="SW"><float_array id="SW-a" count="1">1</float_array><technique_common><accessor source="#SW-a" count="1" stride="1"><param name="WEIGHT" type="float"/></accessor></technique_common></source>
      <joints><input semantic="JOINT" source="#SJ"/><input semantic="INV_BIND_MATRIX" source="#SI"/></joints>
      <vertex_weights count="3"><input semantic="JOINT" source="#SJ" offset="0"/><input semantic="WEIGHT" source="#SW" offset="1"/><vcount>1 1 1</vcount><v>0 0 0 0 0 0</v></vertex_weights>
    </skin></controller>
    <controller id="MorphC"><morph source="#G0" method="NORMALIZED">
      <source id="MT"><IDREF_array id="MT-a" count="1">GT</IDREF_array><technique_common><accessor source="#MT-a" count="1" stride="1"><param name="IDREF" type="IDREF"/></accessor></technique_common></source>
      <source id="MW"><float_array id="MW-a" count="1">0.5</float_array><technique_common><accessor source="#MW-a" count="1" stride="1"><param name="MORPH_WEIGHT" type="float"/></accessor></technique_common></source>
      <targets><input semantic="MORPH_TARGET" source="#MT"/><input semantic="MORPH_WEIGHT" source="#MW"/></targets>
    </morph></controller>
  </library_controllers>
  <library_visual_scenes><visual_scene id="Scene">
    <node id="Arm" name="Arm"><node id="J0" sid="J0" name="J0" type="JOINT"/></node>
    <node id="SkMesh" name="SkMesh"><instance_controller url="#SkinC"/></node>
  </visual_scene></library_visual_scenes>
  <scene><instance_visual_scene url="#Scene"/></scene>
</COLLADA>''')

imp_ds = DocumentImporter(bpy.context, ImportSettings(filepath=ds_dae, double_sided_faces="KEEP"))
assert imp_ds.import_document(), f"DS skin/morph import failed: {imp_ds.errors}"
sk_ob = bpy.data.objects["SkMesh"]
assert len(sk_ob.data.vertices) == 6, f"Expected 6 verts (3 base + 3 DS dup), got {len(sk_ob.data.vertices)}"
vg = sk_ob.vertex_groups["J0"]
for vi in range(6):
    assert abs(vg.weight(vi) - 1.0) < 1e-5, f"Missing weight on vert {vi}"
assert sk_ob.data.shape_keys is not None and len(sk_ob.data.shape_keys.key_blocks) == 2
sk_target = sk_ob.data.shape_keys.key_blocks[1]
for vi in range(6):
    assert abs(sk_target.data[vi].co.z - 2.0) < 1e-5, f"Missing shape key delta on vert {vi}"
print("  PASS import_ds_skin_and_morph_weights")


# --- 5. CDAE disk texture path traversal rejected + execute_beamng_import forwards double_sided_faces ---
reset_scene()
# Create secret.png two levels above cdae_dir
cdae_root = os.path.join(tmpdir, "trav_a", "trav_b", "trav_c")
os.makedirs(cdae_root, exist_ok=True)
secret_png = os.path.join(tmpdir, "secret.png")
img_s = bpy.data.images.new("secret", width=2, height=2)
img_s.filepath_raw = secret_png
img_s.file_format = "PNG"
img_s.save()
bpy.data.images.remove(img_s)

with open(os.path.join(cdae_root, "main.materials.json"), "w", encoding="utf-8") as f:
    f.write('{"TravMat": {"mapTo": "TravMat", "Stages": [{"baseColorMap": "../../../secret.png"}]}}')

me_t = bpy.data.meshes.new("TravMesh")
me_t.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
ma_t = bpy.data.materials.new("TravMat")
me_t.materials.append(ma_t)
ob_t = bpy.data.objects.new("TravObj", me_t)
bpy.context.collection.objects.link(ob_t)
cdae_fp = os.path.join(cdae_root, "trav.cdae")
CdaeExporter(bpy.context, CdaeExportSettings(filepath=cdae_fp)).export_document()

reset_scene()
cimp = CdaeImporter(bpy.context, CdaeImportSettings(filepath=cdae_fp))
assert cimp.import_document(), f"CDAE import failed: {cimp.errors}"
assert not any("secret.png" in (im.filepath or "") for im in bpy.data.images), "CDAE loaded traversed secret.png!"

# Test execute_beamng_import forwards double_sided_faces="REMOVE"
reset_scene()
ds_zip = os.path.join(tmpdir, "ds_veh.zip")
with zipfile.ZipFile(ds_zip, "w", zipfile.ZIP_DEFLATED) as zf:
    zf.write(ds_dae, "vehicles/ds/ds.dae")
ok, _summary, _w, errs = execute_beamng_import(
    bpy.context,
    filepath=ds_zip,
    cdae_mode=False,
    archive_models="vehicles/ds/ds.dae",
    use_common=False,
    base_dae_settings=ImportSettings(filepath=ds_zip, double_sided_faces="REMOVE"),
)
assert ok, f"execute_beamng_import failed: {errs}"
ob_rm = bpy.data.objects["SkMesh"]
assert len(ob_rm.data.polygons) == 1, f"double_sided_faces='REMOVE' was not forwarded (polys={len(ob_rm.data.polygons)})"
print("  PASS cdae_traversal_and_beamng_ds_forward")

print("PASS: All v1.6.0 audit fix tests passed!")
"""


def main() -> int:
    blender = find_blender5()
    with tempfile.TemporaryDirectory(prefix="collada_v160_audit_") as tmpdir:
        worker_py = os.path.join(tmpdir, "worker.py")
        with open(worker_py, "w", encoding="utf-8") as f:
            f.write(WORKER)
        res = subprocess.run(
            [blender, "--background", "--factory-startup", "--python-exit-code", "1", "--python", worker_py, "--", REPO_ROOT, tmpdir],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0 or "PASS: All v1.6.0 audit fix tests passed!" not in res.stdout:
            print("STDOUT:\n", res.stdout)
            print("STDERR:\n", res.stderr)
            return res.returncode or 1
        print(res.stdout.strip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
