"""Regression tests for v1.8.0 GitHub issues #83-#95 and #60 legacy import toggle.

Zero game files required; runs headless in Blender 5.x.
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
import time
import xml.etree.ElementTree as ET
import zlib

import bpy
from mathutils import Euler, Matrix, Vector

argv = sys.argv[sys.argv.index("--") + 1:]
repo_root, tmpdir = argv[0], argv[1]
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

import io_scene_collada
from io_scene_collada.beamng import expr, source
from io_scene_collada.beamng.parts import PartIndex
from io_scene_collada.beamng.resolve import MAX_RESOLVED_PARTS, parse_pc, resolve_config
from io_scene_collada.import_collada import DocumentImporter, ImportSettings
from io_scene_collada.export_collada import DocumentExporter, ExportSettings
from io_scene_collada.cdae.importer import CdaeImporter, CdaeImportSettings
from io_scene_collada.cdae.exporter import CdaeExporter, CdaeExportSettings

io_scene_collada.register()


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_png(path, rgba=(200, 100, 50, 255)):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 6, 0, 0, 0)
    idat = zlib.compress(b"\x00" + bytes(rgba))
    data = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(data)


# ---------------------------------------------------------------------------
# #83: .cdae mesh with 0 faces left after merging skips cleanly (no ValueError)
# ---------------------------------------------------------------------------
reset()
tiny_me = bpy.data.meshes.new("Tiny")
tiny_me.from_pydata([(0.0, 0.0, 0.0), (1e-6, 0.0, 0.0), (0.0, 1e-6, 0.0)], [], [(0, 1, 2)])
tiny_me.materials.append(bpy.data.materials.new("mat_t"))
tiny_ob = bpy.data.objects.new("Tiny", tiny_me)
bpy.context.scene.collection.objects.link(tiny_ob)

bpy.ops.mesh.primitive_cube_add(size=1.0, location=(2.0, 0.0, 0.0))
norm_ob = bpy.context.object
norm_ob.name = "Normal"
norm_ob.data.materials.append(bpy.data.materials.new("mat_n"))

cdae_83 = os.path.join(tmpdir, "issue83.cdae")
exp83 = CdaeExporter(bpy.context, CdaeExportSettings(filepath=cdae_83))
assert exp83.export_document(), exp83.errors

reset()
imp83 = CdaeImporter(bpy.context, CdaeImportSettings(filepath=cdae_83, merge_distance=1e-4))
ok83 = imp83.import_document()
assert ok83 and not imp83.errors, (imp83.errors, imp83.warnings)
assert "Normal" in bpy.data.objects
assert any("no faces left" in m for m in imp83.infos), imp83.infos
print("  PASS issue_83_cdae_empty_mesh_and_cleanup")


# ---------------------------------------------------------------------------
# #84: Exported texture copies keep real extension when image name has .001
# ---------------------------------------------------------------------------
reset()
dir_a = os.path.join(tmpdir, "tex_a")
dir_b = os.path.join(tmpdir, "tex_b")
os.makedirs(dir_a, exist_ok=True)
os.makedirs(dir_b, exist_ok=True)
pa = os.path.join(dir_a, "albedo.png")
pb = os.path.join(dir_b, "albedo.png")
make_png(pa, (255, 0, 0, 255))
make_png(pb, (0, 0, 255, 255))
ia = bpy.data.images.load(pa)
ib = bpy.data.images.load(pb)
assert ib.name.endswith(".001"), f"Expected .001 image name, got {ib.name}"

bpy.ops.mesh.primitive_cube_add()
ob84 = bpy.context.object
for idx, img in enumerate((ia, ib)):
    ma = bpy.data.materials.new(f"m84_{idx}")
    ma.use_nodes = True
    bsdf = next(n for n in ma.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    tex = ma.node_tree.nodes.new("ShaderNodeTexImage")
    tex.image = img
    ma.node_tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    ob84.data.materials.append(ma)
ob84.data.polygons[0].material_index = 1

out84_dir = os.path.join(tmpdir, "out84")
os.makedirs(out84_dir, exist_ok=True)
out84 = os.path.join(out84_dir, "scene.dae")
exp84 = DocumentExporter(bpy.context, ExportSettings(filepath=out84, use_texture_copies=True))
assert exp84.export_current_scene() > 0
files84 = set(os.listdir(out84_dir))
assert "albedo.png" in files84, files84
assert "albedo.png.001.png" in files84, files84
assert "albedo.png.001" not in files84, files84
print("  PASS issue_84_texture_copy_extension")


# ---------------------------------------------------------------------------
# #85: Missing source textures emit <image> + warning (no dangling init_from)
# ---------------------------------------------------------------------------
reset()
gone_path = os.path.join(tmpdir, "gone_tex.png")
make_png(gone_path)
ig = bpy.data.images.load(gone_path)
os.remove(gone_path)
bpy.ops.mesh.primitive_cube_add()
ob85 = bpy.context.object
ma85 = bpy.data.materials.new("m85")
ma85.use_nodes = True
bsdf85 = next(n for n in ma85.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
tex85 = ma85.node_tree.nodes.new("ShaderNodeTexImage")
tex85.image = ig
ma85.node_tree.links.new(tex85.outputs["Color"], bsdf85.inputs["Base Color"])
ob85.data.materials.append(ma85)

out85 = os.path.join(tmpdir, "issue85.dae")
exp85 = DocumentExporter(bpy.context, ExportSettings(filepath=out85, use_texture_copies=False))
assert exp85.export_current_scene() > 0
assert any("not found" in w.lower() for w in exp85.warnings), exp85.warnings
root85 = ET.parse(out85).getroot()
ns = {"c": "http://www.collada.org/2005/11/COLLADASchema"}
img_ids = {el.attrib["id"] for el in root85.findall(".//c:library_images/c:image", ns)}
init_refs = {el.text.strip() for el in root85.findall(".//c:surface/c:init_from", ns) if el.text}
assert init_refs and init_refs.issubset(img_ids), (init_refs, img_ids)
print("  PASS issue_85_missing_texture_no_dangling_ref")


# ---------------------------------------------------------------------------
# #86: Interactive BeamNG picker carries all 5 armature props + #60 toggle
# ---------------------------------------------------------------------------
picker_rna = bpy.ops.wm.collada_beamng_picker.get_rna_type().properties
for prop_name in (
    "fix_orientation",
    "find_chains",
    "auto_connect",
    "min_chain_length",
    "keep_bind_info",
    "legacy_decomposed_order",
    "beamng_import_lights",
):
    assert prop_name in picker_rna, f"Missing picker property: {prop_name}"
print("  PASS issue_86_picker_properties_present")


# ---------------------------------------------------------------------------
# #87: Large flat import selects all objects cleanly (batch select_set)
# ---------------------------------------------------------------------------
reset()
nodes_xml = "\n".join(
    f'<node id="n{i}" name="Obj{i}"><instance_geometry url="#g0"/></node>'
    for i in range(600)
)
dae87 = os.path.join(tmpdir, "issue87.dae")
with open(dae87, "w", encoding="utf-8") as f:
    f.write(f"""<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <asset><up_axis>Z_UP</up_axis></asset>
  <library_geometries>
    <geometry id="g0" name="g0"><mesh>
      <source id="p"><float_array id="pa" count="9">0 0 0 1 0 0 0 1 0</float_array>
        <technique_common><accessor source="#pa" count="3" stride="3"><param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/></accessor></technique_common>
      </source>
      <vertices id="v"><input semantic="POSITION" source="#p"/></vertices>
      <triangles count="1"><input semantic="VERTEX" source="#v" offset="0"/><p>0 1 2</p></triangles>
    </mesh></geometry>
  </library_geometries>
  <library_visual_scenes><visual_scene id="s">{nodes_xml}</visual_scene></library_visual_scenes>
  <scene><instance_visual_scene url="#s"/></scene>
</COLLADA>""")
t0 = time.perf_counter()
imp87 = DocumentImporter(bpy.context, ImportSettings(filepath=dae87))
assert imp87.import_document(), imp87.errors
dt87 = time.perf_counter() - t0
assert len(bpy.context.selected_objects) == 600, len(bpy.context.selected_objects)
assert bpy.context.view_layer.objects.active is not None
assert dt87 < 10.0, f"Too slow: {dt87:.2f}s"
print(f"  PASS issue_87_batch_selection ({dt87:.3f}s for 600 objects)")


# ---------------------------------------------------------------------------
# #88: Diamond-shaped slot graph stops at MAX_RESOLVED_PARTS
# ---------------------------------------------------------------------------
diamond = {"root": {"slotType": "main", "slots": [["type", "default", "desc"], ["s0a", "p0", "a"], ["s0b", "p0", "b"]]}}
for i in range(18):
    nxt = f"p{i+1}" if i < 17 else "leaf"
    diamond[f"p{i}"] = {
        "slotType": f"t{i}",
        "slots": [["type", "default", "desc"], [f"a{i}", nxt, "a"], [f"b{i}", nxt, "b"]],
    }
diamond["leaf"] = {"slotType": "leaf"}
idx88 = PartIndex()
idx88.add_jbeam_text(json.dumps(diamond), "diamond.jbeam")
res88 = resolve_config(parse_pc(json.dumps({"format": 2, "parts": {}}), "d.pc"), idx88.parts, {})
assert len(res88.parts) == MAX_RESOLVED_PARTS, len(res88.parts)
assert any("too large" in w.lower() for w in res88.warnings), res88.warnings
print("  PASS issue_88_slot_bomb_capped")


# ---------------------------------------------------------------------------
# #89: <instance_node> fan-out capped (patched lower limit for fast test)
# ---------------------------------------------------------------------------
reset()
import io_scene_collada.importer.scene as imp_scene
orig_cap = imp_scene.MAX_IMPORTED_OBJECTS
imp_scene.MAX_IMPORTED_OBJECTS = 50
try:
    dae89 = os.path.join(tmpdir, "issue89.dae")
    insts_l1 = "".join('<instance_node url="#L0"/>' for _ in range(6))
    insts_l2 = "".join('<instance_node url="#L1"/>' for _ in range(6))
    insts_l3 = "".join('<instance_node url="#L2"/>' for _ in range(6))
    with open(dae89, "w", encoding="utf-8") as f:
        f.write(f"""<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <library_nodes>
    <node id="L0" name="L0"/>
    <node id="L1" name="L1">{insts_l1}</node>
    <node id="L2" name="L2">{insts_l2}</node>
  </library_nodes>
  <library_visual_scenes><visual_scene id="s"><node id="R" name="R">{insts_l3}</node></visual_scene></library_visual_scenes>
  <scene><instance_visual_scene url="#s"/></scene>
</COLLADA>""")
    imp89 = DocumentImporter(bpy.context, ImportSettings(filepath=dae89))
    assert imp89.import_document(), imp89.errors
    assert len(bpy.data.objects) <= 55, len(bpy.data.objects)
    assert any("object limit" in w.lower() for w in imp89.warnings), imp89.warnings
finally:
    imp_scene.MAX_IMPORTED_OBJECTS = orig_cap
print("  PASS issue_89_instance_node_fanout_capped")


# ---------------------------------------------------------------------------
# #90: Child of rotated, non-uniformly scaled parent preserves shear on import
# ---------------------------------------------------------------------------
reset()
bpy.ops.mesh.primitive_cube_add(size=1.0)
par = bpy.context.object
par.name = "Parent"
par.scale = (-1.0, 2.0, 1.0)
par.rotation_euler = (0.3, 0.2, 0.1)
bpy.ops.mesh.primitive_cube_add(size=1.0, location=(1.0, 0.5, 0.0))
chi = bpy.context.object
chi.name = "Child"
bpy.context.view_layer.update()
chi.parent = par
chi.matrix_parent_inverse = par.matrix_world.inverted()
bpy.context.view_layer.update()
want_world = chi.matrix_world.copy()
dae90 = os.path.join(tmpdir, "issue90.dae")
exp90 = DocumentExporter(bpy.context, ExportSettings(filepath=dae90, include_animations=False))
assert exp90.export_current_scene() > 0

reset()
imp90 = DocumentImporter(bpy.context, ImportSettings(filepath=dae90))
assert imp90.import_document(), imp90.errors
bpy.context.view_layer.update()
got_world = bpy.data.objects["Child"].matrix_world
diff90 = max(abs(want_world[r][c] - got_world[r][c]) for r in range(4) for c in range(4))
assert diff90 < 1e-4, f"Shear lost: max matrix diff {diff90}\nwant={want_world}\ngot={got_world}"
print("  PASS issue_90_shear_preserved_on_import")


# ---------------------------------------------------------------------------
# #91: Huge vertex color values clamped before sRGB->linear (no inf / valid mesh)
# ---------------------------------------------------------------------------
reset()
dae91 = os.path.join(tmpdir, "issue91.dae")
with open(dae91, "w", encoding="utf-8") as f:
    f.write("""<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <library_geometries><geometry id="g" name="BigCol"><mesh>
    <source id="p"><float_array id="pa" count="9">0 0 0 1 0 0 0 1 0</float_array>
      <technique_common><accessor source="#pa" count="3" stride="3"><param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/></accessor></technique_common>
    </source>
    <source id="c"><float_array id="ca" count="12">1e30 2.0 0.5 1.0  0.5 1e20 0.5 1.0  0.1 0.2 0.3 1.0</float_array>
      <technique_common><accessor source="#ca" count="3" stride="4"><param name="R" type="float"/><param name="G" type="float"/><param name="B" type="float"/><param name="A" type="float"/></accessor></technique_common>
    </source>
    <vertices id="v"><input semantic="POSITION" source="#p"/></vertices>
    <triangles count="1"><input semantic="VERTEX" source="#v" offset="0"/><input semantic="COLOR" source="#c" offset="1" set="0"/><p>0 0 1 1 2 2</p></triangles>
  </mesh></geometry></library_geometries>
  <library_visual_scenes><visual_scene id="s"><node id="n" name="BigCol"><instance_geometry url="#g"/></node></visual_scene></library_visual_scenes>
  <scene><instance_visual_scene url="#s"/></scene>
</COLLADA>""")
imp91 = DocumentImporter(bpy.context, ImportSettings(filepath=dae91))
assert imp91.import_document(), imp91.errors
me91 = bpy.data.objects["BigCol"].data
assert any("clamped" in w.lower() for w in imp91.warnings), imp91.warnings
ca91 = me91.color_attributes[0]
for d in ca91.data:
    for ch in d.color:
        assert math.isfinite(ch), f"Non-finite vertex color: {tuple(d.color)}"
print("  PASS issue_91_huge_vertex_color_clamped")


# ---------------------------------------------------------------------------
# #92: OverflowError guarded on huge integer literals + empty material slot warning
# ---------------------------------------------------------------------------
huge = "$=1" + "0" * 400
assert expr.eval_string_expr(huge, {}, {}) is None
assert expr.resolve_jbeam_string(huge, {}, {}) is None
num92, warn92 = expr.eval_modifier_expr(huge, {}, {})
assert num92 is None and warn92 is not None

reset()
bpy.ops.mesh.primitive_cube_add()
ob92 = bpy.context.object
ob92.data.materials.append(bpy.data.materials.new("RealMat"))
ob92.data.materials.append(None)  # empty slot 1
ob92.data.polygons[0].material_index = 1
out92 = os.path.join(tmpdir, "issue92.dae")
exp92 = DocumentExporter(bpy.context, ExportSettings(filepath=out92))
assert exp92.export_current_scene() > 0
assert any("empty material slot" in w.lower() for w in exp92.warnings), exp92.warnings
print("  PASS issue_92_overflow_and_empty_material_slot")


# ---------------------------------------------------------------------------
# #93: IO_FH_collada drag-and-drop excludes .zip (still in File -> Import)
# ---------------------------------------------------------------------------
assert ".zip" not in io_scene_collada.IO_FH_collada.bl_file_extensions
assert ".dae" in io_scene_collada.IO_FH_collada.bl_file_extensions
assert ".zae" in io_scene_collada.IO_FH_collada.bl_file_extensions
assert ".zip" in bpy.ops.wm.collada_import.get_rna_type().properties["filter_glob"].default
print("  PASS issue_93_zip_excluded_from_drop_handler")


# ---------------------------------------------------------------------------
# #94: Deep node nesting fails cleanly with explanatory message
# ---------------------------------------------------------------------------
reset()
open_n = "".join(f'<node id="d{i}" name="d{i}">' for i in range(600))
close_n = "</node>" * 600
dae94 = os.path.join(tmpdir, "issue94.dae")
with open(dae94, "w", encoding="utf-8") as f:
    f.write(f"""<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <library_visual_scenes><visual_scene id="s">{open_n}{close_n}</visual_scene></library_visual_scenes>
  <scene><instance_visual_scene url="#s"/></scene>
</COLLADA>""")
imp94 = DocumentImporter(bpy.context, ImportSettings(filepath=dae94))
ok94 = imp94.import_document()
assert not ok94 and imp94.errors
assert "deeper than" in imp94.errors[0].lower(), imp94.errors
assert len(bpy.data.objects) == 0, "Partial objects should be cleaned up"
print("  PASS issue_94_deep_node_nesting_message")


# ---------------------------------------------------------------------------
# #95: detect_beamng_install() caches per path and clears cleanly
# ---------------------------------------------------------------------------
source.clear_detect_cache()
fake_dir = os.path.join(tmpdir, "fake_beamng")
os.makedirs(os.path.join(fake_dir, "content", "vehicles"), exist_ok=True)
with open(os.path.join(fake_dir, "content", "vehicles", "common.zip"), "wb") as f:
    f.write(b"PK")
with open(os.path.join(fake_dir, "version.txt"), "w", encoding="utf-8") as f:
    f.write("0.99.0\n")
ok95a, msg95a = source.detect_beamng_install(fake_dir)
assert ok95a and "0.99.0" in msg95a, (ok95a, msg95a)
with open(os.path.join(fake_dir, "version.txt"), "w", encoding="utf-8") as f:
    f.write("0.100.0\n")
ok95b, msg95b = source.detect_beamng_install(fake_dir)
assert ok95b and "0.99.0" in msg95b, f"Expected cached value, got {msg95b}"
source.clear_detect_cache()
ok95c, msg95c = source.detect_beamng_install(fake_dir)
assert ok95c and "0.100.0" in msg95c, (ok95c, msg95c)
print("  PASS issue_95_detect_beamng_install_cached")


# ---------------------------------------------------------------------------
# #60: legacy_decomposed_order import toggle restores Blender 4.5.1 S·R·T files
# ---------------------------------------------------------------------------
reset()
dae60 = os.path.join(tmpdir, "issue60_legacy.dae")
with open(dae60, "w", encoding="utf-8") as f:
    f.write("""<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <asset><up_axis>Z_UP</up_axis></asset>
  <library_visual_scenes><visual_scene id="s">
    <node id="LegacyCube" name="LegacyCube">
      <scale sid="scale">2 1 1</scale>
      <rotate sid="rotationZ">0 0 1 0</rotate>
      <rotate sid="rotationY">0 1 0 0</rotate>
      <rotate sid="rotationX">1 0 0 28.64789</rotate>
      <translate sid="location">1 2 3</translate>
    </node>
  </visual_scene></library_visual_scenes>
  <scene><instance_visual_scene url="#s"/></scene>
</COLLADA>""")
# Standard COLLADA order yields wrong translation (2.0, 0.317, 3.592)
imp60_std = DocumentImporter(bpy.context, ImportSettings(filepath=dae60, legacy_decomposed_order=False))
assert imp60_std.import_document(), imp60_std.errors
std_pos = bpy.data.objects["LegacyCube"].matrix_world.translation.copy()
assert (std_pos - Vector((1.0, 2.0, 3.0))).length > 1.0, std_pos

reset()
imp60_leg = DocumentImporter(bpy.context, ImportSettings(filepath=dae60, legacy_decomposed_order=True))
assert imp60_leg.import_document(), imp60_leg.errors
leg_pos = bpy.data.objects["LegacyCube"].matrix_world.translation.copy()
assert (leg_pos - Vector((1.0, 2.0, 3.0))).length < 1e-4, leg_pos
print("  PASS issue_60_legacy_decomposed_order_toggle")

print("ALL V1.8.0 ISSUE TESTS PASSED")
'''


def main() -> int:
    blender = find_blender5()
    with tempfile.TemporaryDirectory() as tmpdir:
        worker_path = os.path.join(tmpdir, "worker.py")
        with open(worker_path, "w", encoding="utf-8") as f:
            f.write(WORKER)
        res = subprocess.run(
            [blender, "--background", "--factory-startup", "--python", worker_path, "--", REPO_ROOT, tmpdir],
            capture_output=True,
            text=True,
        )
        print(res.stdout)
        if res.returncode != 0 or "ALL V1.8.0 ISSUE TESTS PASSED" not in res.stdout:
            print(res.stderr, file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
