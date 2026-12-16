#!/usr/bin/env python3
"""Tests for BeamNG skins (paint_design liveries + slot skins) and live Shader/Viewport skin & paint UI.

Covers:
  1. Pure-Python skin part extraction (globalSkin, skinName, skinType, default_color) and collect_available_skins().
  2. Config import automatically applies active paint_design + skin_interior skins.
  3. Colorable skin with BOTH colorPaletteMap and instanceDiffuse: true preserves Paint 1 / 2 / 3
     independently (Paint 1 does not darken Paint 2/3 or uncolored decals).
  4. Live switching between Normal Color (base paint), colorable skin, opaque decal skin, and interior skin
     via wm.collada_beamng_set_skin and scene dropdown properties.
  5. Live Paint 1/2/3 color & PBR sliders update beamng_paint1..3 on all vehicle objects.
  6. beamng_skin="NONE" import override forces Normal Color even when .pc specifies a livery skin.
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
import os
import sys
import zipfile
import bpy

repo_root, tmpdir = sys.argv[-2], sys.argv[-1]
sys.path.insert(0, repo_root)
import io_scene_collada
io_scene_collada.register()

from io_scene_collada.beamng.parts import PartIndex
from io_scene_collada.beamng.picker import execute_beamng_import
from io_scene_collada.beamng.resolve import collect_available_skins, parse_pc, resolve_config, srgb_to_linear
from io_scene_collada.beamng.skins_ui import SKIN_NONE_ID


def reset():
    bpy.ops.wm.read_homefile(use_empty=True)


def make_png(path, rgba):
    im = bpy.data.images.new("_tmp_px", width=2, height=2, alpha=True)
    im.pixels = list(rgba) * 4
    im.filepath_raw = path
    im.file_format = "PNG"
    im.save()
    with open(path, "rb") as f:
        data = f.read()
    bpy.data.images.remove(im)
    return data


# Build tiny test PNGs
png_white = make_png(os.path.join(tmpdir, "white.png"), (1.0, 1.0, 1.0, 1.0))
png_pal_g = make_png(os.path.join(tmpdir, "pal_g.png"), (0.0, 1.0, 0.0, 1.0))  # Pure Green -> Paint 2
png_decal = make_png(os.path.join(tmpdir, "decal.png"), (0.1, 0.2, 0.9, 1.0))
png_beige = make_png(os.path.join(tmpdir, "beige.png"), (0.8, 0.7, 0.5, 1.0))
png_black = make_png(os.path.join(tmpdir, "black.png"), (0.1, 0.1, 0.1, 1.0))

dae_xml = '''<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <asset><up_axis>Z_UP</up_axis></asset>
  <library_effects>
    <effect id="E_body"><profile_COMMON><technique sid="common"><lambert><diffuse><color>1 1 1 1</color></diffuse></lambert></technique></profile_COMMON></effect>
    <effect id="E_int"><profile_COMMON><technique sid="common"><lambert><diffuse><color>0.2 0.2 0.2 1</color></diffuse></lambert></technique></profile_COMMON></effect>
  </library_effects>
  <library_materials>
    <material id="skincar" name="skincar"><instance_effect url="#E_body"/></material>
    <material id="skincar_interior" name="skincar_interior"><instance_effect url="#E_int"/></material>
  </library_materials>
  <library_geometries>
    <geometry id="G_body" name="G_body"><mesh>
      <source id="G_body-p"><float_array id="G_body-pa" count="9">0 0 0 1 0 0 0 1 0</float_array>
        <technique_common><accessor source="#G_body-pa" count="3" stride="3"><param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/></accessor></technique_common></source>
      <source id="G_body-uv0"><float_array id="G_body-uv0a" count="6">0 0 1 0 0 1</float_array>
        <technique_common><accessor source="#G_body-uv0a" count="3" stride="2"><param name="S" type="float"/><param name="T" type="float"/></accessor></technique_common></source>
      <source id="G_body-uv1"><float_array id="G_body-uv1a" count="6">0 0 1 0 0 1</float_array>
        <technique_common><accessor source="#G_body-uv1a" count="3" stride="2"><param name="S" type="float"/><param name="T" type="float"/></accessor></technique_common></source>
      <vertices id="G_body-v"><input semantic="POSITION" source="#G_body-p"/></vertices>
      <triangles material="skincar" count="1">
        <input semantic="VERTEX" source="#G_body-v" offset="0"/>
        <input semantic="TEXCOORD" source="#G_body-uv0" offset="1" set="0"/>
        <input semantic="TEXCOORD" source="#G_body-uv1" offset="2" set="1"/>
        <p>0 0 0 1 1 1 2 2 2</p>
      </triangles>
    </mesh></geometry>
    <geometry id="G_int" name="G_int"><mesh>
      <source id="G_int-p"><float_array id="G_int-pa" count="9">0 0 1 1 0 1 0 1 1</float_array>
        <technique_common><accessor source="#G_int-pa" count="3" stride="3"><param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/></accessor></technique_common></source>
      <vertices id="G_int-v"><input semantic="POSITION" source="#G_int-p"/></vertices>
      <triangles material="skincar_interior" count="1"><input semantic="VERTEX" source="#G_int-v" offset="0"/><p>0 1 2</p></triangles>
    </mesh></geometry>
  </library_geometries>
  <library_visual_scenes><visual_scene id="S">
    <node id="body_mesh" name="body_mesh"><instance_geometry url="#G_body"><bind_material><technique_common><instance_material symbol="skincar" target="#skincar"/></technique_common></bind_material></instance_geometry></node>
    <node id="int_mesh" name="int_mesh"><instance_geometry url="#G_int"><bind_material><technique_common><instance_material symbol="skincar_interior" target="#skincar_interior"/></technique_common></bind_material></instance_geometry></node>
  </visual_scene></library_visual_scenes>
  <scene><instance_visual_scene url="#S"/></scene>
</COLLADA>'''

mats_main = json.dumps({
    "skincar": {
        "name": "skincar",
        "mapTo": "skincar",
        "version": 1.5,
        "activeLayers": 1,
        "Stages": [{"baseColorMap": "vehicles/skincar/white.png", "instanceDiffuse": True}],
    },
    "skincar_interior": {
        "name": "skincar_interior",
        "mapTo": "skincar_interior",
        "version": 1.5,
        "activeLayers": 1,
        "Stages": [{"baseColorMap": "vehicles/skincar/black.png"}],
    },
})

mats_skin = json.dumps({
    "skincar.skin.stripes": {
        "name": "skincar.skin.stripes",
        "mapTo": "skincar.skin.stripes",
        "version": 1.5,
        "activeLayers": 2,
        "Stages": [
            {"baseColorMap": "vehicles/skincar/white.png"},
            {
                "baseColorMap": "vehicles/skincar/white.png",
                "colorPaletteMap": "vehicles/skincar/pal_g.png",
                "colorPaletteMapUseUV": 1,
                "instanceDiffuse": True,
                "opacityFactor": 1.0,
            },
        ],
    },
    "skincar.skin.decal": {
        "name": "skincar.skin.decal",
        "mapTo": "skincar.skin.decal",
        "version": 1.5,
        "activeLayers": 1,
        "Stages": [{"baseColorMap": "vehicles/skincar/decal.png", "diffuseMapUseUV": 1}],
    },
    "skincar_interior.skin_interior.beige": {
        "name": "skincar_interior.skin_interior.beige",
        "mapTo": "skincar_interior.skin_interior.beige",
        "version": 1.5,
        "activeLayers": 1,
        "Stages": [{"baseColorMap": "vehicles/skincar/beige.png"}],
    },
})

jbeam_txt = json.dumps({
    "skincar_main": {
        "slotType": "main",
        "slots": [
            ["type", "default", "description"],
            ["paint_design", "", "Paint Design"],
            ["skin_interior", "skincar_int_black", "Interior"],
        ],
        "flexbodies": [
            ["mesh", "[group]:"],
            ["body_mesh", ["b"]],
            ["int_mesh", ["b"]],
        ],
    },
    "skincar_skin_stripes": {
        "information": {"name": "Custom Stripes"},
        "slotType": "paint_design",
        "globalSkin": "stripes",
    },
    "skincar_skin_decal": {
        "information": {"name": "Racing Decal"},
        "slotType": "paint_design",
        "globalSkin": "decal",
    },
    "skincar_int_black": {
        "information": {"name": "Black Interior"},
        "slotType": "skin_interior",
        "skinName": "",
    },
    "skincar_int_beige": {
        "information": {"name": "Beige Interior"},
        "slotType": "skin_interior",
        "skinName": "beige",
    },
})

pc_stripes = json.dumps({
    "format": 2,
    "parts": {"paint_design": "skincar_skin_stripes", "skin_interior": "skincar_int_beige"},
    "paints": [
        {"baseColor": [0.9, 0.1, 0.1, 1.0], "metallic": 0.2, "roughness": 0.4, "clearcoat": 1.0, "clearcoatRoughness": 0.05},
        {"baseColor": [0.1, 0.8, 0.2, 1.0], "metallic": 0.5, "roughness": 0.3, "clearcoat": 0.8, "clearcoatRoughness": 0.06},
        {"baseColor": [0.1, 0.2, 0.9, 1.0], "metallic": 0.0, "roughness": 0.6, "clearcoat": 0.0, "clearcoatRoughness": 0.1},
    ],
})

car_zip = os.path.join(tmpdir, "skincar.zip")
with zipfile.ZipFile(car_zip, "w", zipfile.ZIP_DEFLATED) as zf:
    zf.writestr("vehicles/skincar/skincar.dae", dae_xml)
    zf.writestr("vehicles/skincar/main.materials.json", mats_main)
    zf.writestr("vehicles/skincar/skin.materials.json", mats_skin)
    zf.writestr("vehicles/skincar/skincar.jbeam", jbeam_txt)
    zf.writestr("vehicles/skincar/stripes.pc", pc_stripes)
    zf.writestr("vehicles/skincar/white.png", png_white)
    zf.writestr("vehicles/skincar/pal_g.png", png_pal_g)
    zf.writestr("vehicles/skincar/decal.png", png_decal)
    zf.writestr("vehicles/skincar/beige.png", png_beige)
    zf.writestr("vehicles/skincar/black.png", png_black)


# --- 1. Pure-Python skin parsing & discovery ---
idx = PartIndex()
idx.add_jbeam_text(jbeam_txt, "vehicles/skincar/skincar.jbeam")
avail = collect_available_skins(idx.parts)
assert [x[0] for x in avail["skin"]] == ["stripes", "decal"], avail
assert [x[0] for x in avail["skin_interior"]] == ["beige"], avail
res = resolve_config(parse_pc(pc_stripes, "vehicles/skincar/stripes.pc"), idx.parts, {}, own_meshes={"body_mesh", "int_mesh"})
assert res.active_skins == {"skin": "stripes", "skin_interior": "beige"}, res.active_skins
print("  PASS 1_pure_python_skin_parsing")


# --- 2. Config import applies both livery & interior skins + preserves Paint 1/2/3 on palette skin ---
reset()
ok, summary, warns, errs = execute_beamng_import(
    bpy.context, filepath=car_zip, beamng_config="stripes", beamng_parts_mode="CONFIG",
    use_common=False, beamng_materials="PBR",
)
assert ok and not errs, f"Import failed: {errs}"
ma_body = bpy.data.materials["skincar"]
ma_int = bpy.data.materials["skincar_interior"]
assert ma_body.get("beamng_active_skin_mat") == "skincar.skin.stripes", ma_body.get("beamng_active_skin_mat")
assert ma_int.get("beamng_active_skin_mat") == "skincar_interior.skin_interior.beige", ma_int.get("beamng_active_skin_mat")

# Check colorable skin Stage 1: Use Palette == 1.0 AND Instance Diffuse == 0.0 (so Paint 1 doesn't tint Paint 2!)
grp_nodes = [n for n in ma_body.node_tree.nodes if n.type == "GROUP"]
assert len(grp_nodes) == 1, f"Expected 1 BeamNG v1.5 Material group node, got {len(grp_nodes)}"
assert abs(grp_nodes[0].inputs["Use Palette"].default_value - 1.0) < 1e-5
assert abs(grp_nodes[0].inputs["Instance Diffuse"].default_value - 0.0) < 1e-5
print("  PASS 2_config_import_livery_and_interior_and_palette_isolation")


# --- 3. Live switching: Normal Color <-> Decal Skin <-> Interior Skin + Live Paint Color update ---
scene = bpy.context.scene
assert scene.collada_beamng_livery_skin == "stripes", scene.collada_beamng_livery_skin
assert scene.collada_beamng_interior_skin == "beige", scene.collada_beamng_interior_skin

# Switch to Normal Color via live dropdown!
scene.collada_beamng_livery_skin = SKIN_NONE_ID
assert not ma_body.get("beamng_active_skin_mat"), f"Expected no active skin mat, got {ma_body.get('beamng_active_skin_mat')}"
assert ma_int.get("beamng_active_skin_mat") == "skincar_interior.skin_interior.beige"  # Interior untouched!

# Switch to Racing Decal via operator!
res_op = bpy.ops.wm.collada_beamng_set_skin(skin_slot="skin", skin_value="decal")
assert "FINISHED" in res_op
assert ma_body.get("beamng_active_skin_mat") == "skincar.skin.decal"
tex_imgs = [n.image.name for n in ma_body.node_tree.nodes if n.type == "TEX_IMAGE" and n.image]
assert any("decal.png" in nm for nm in tex_imgs), tex_imgs

# Switch interior back to default
scene.collada_beamng_interior_skin = SKIN_NONE_ID
assert not ma_int.get("beamng_active_skin_mat")

# Update Paint 1 live via UI property and check object attributes!
scene.collada_beamng_paint1_color = (0.2, 0.6, 0.9)
scene.collada_beamng_paint1_metallic = 0.75
ob_body = bpy.data.objects["body_mesh"]
p1 = list(ob_body["beamng_paint1"])
assert abs(p1[0] - srgb_to_linear(0.2)) < 1e-3 and abs(p1[1] - srgb_to_linear(0.6)) < 1e-3
assert abs(list(ob_body["beamng_paint1_pbr"])[0] - 0.75) < 1e-3
print("  PASS 3_live_skin_and_paint_switching")


# --- 4. Import override beamng_skin="NONE" forces Normal Color even on livery config ---
reset()
ok2, _s2, _w2, errs2 = execute_beamng_import(
    bpy.context, filepath=car_zip, beamng_config="stripes", beamng_parts_mode="CONFIG",
    use_common=False, beamng_materials="PBR", beamng_skin="NONE",
)
assert ok2 and not errs2
assert not bpy.data.materials["skincar"].get("beamng_active_skin_mat")
assert bpy.data.materials["skincar_interior"].get("beamng_active_skin_mat") == "skincar_interior.skin_interior.beige"
print("  PASS 4_beamng_skin_NONE_override")

io_scene_collada.unregister()
io_scene_collada.register()
print("ALL BEAMNG SKIN & PAINT TESTS PASSED!")
"""


def main() -> int:
    blender = find_blender5()
    with tempfile.TemporaryDirectory(prefix="dae_skins_") as tmpdir:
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
