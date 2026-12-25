"""Regression tests for v1.8.1 export bugs:
- Bug 1: .dae geometry ID collision when a MESH and CURVE/FONT share a data name
  (including collision against a real MESH named 'Shared_curve', and preserving normal mesh IDs).
- Bug 2: .cdae export silently dropping CURVE, FONT, SURFACE, and META objects
  (covering keep_normals=True/False, apply_modifiers=True/False, and curves with no surface).
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def find_blender5() -> str:
    env_b = os.environ.get("BLENDER_5X") or os.environ.get("BLENDER5")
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
import os
import sys
import xml.etree.ElementTree as ET

import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
repo_root, tmpdir, mode = argv[0], argv[1], argv[2]
sys.path.insert(0, repo_root)

import io_scene_collada
io_scene_collada.register()

NS = {"c": "http://www.collada.org/2005/11/COLLADASchema"}


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_bevel_circle(ob_name, data_name, loc=(3.0, 0.0, 0.0)):
    bpy.ops.curve.primitive_bezier_circle_add(location=loc)
    ob = bpy.context.active_object
    ob.name = ob_name
    ob.data.name = data_name
    ob.data.bevel_depth = 0.2
    ob.data.bevel_resolution = 2
    return ob


def geom_ids_in_dae(path):
    root = ET.parse(path).getroot()
    return [g.attrib["id"] for g in root.findall(".//c:library_geometries/c:geometry", NS)]


def node_geom_url_map(path):
    root = ET.parse(path).getroot()
    out = {}
    for n in root.findall(".//c:library_visual_scenes//c:node", NS):
        ig = n.find("c:instance_geometry", NS)
        if ig is not None:
            out[n.attrib.get("name", n.attrib.get("id", ""))] = ig.attrib["url"].lstrip("#")
    return out


def run_bug1():
    # 1a. Cube + bevelled curve sharing data name "Shared" (both orders)
    for curve_first in (False, True):
        reset()
        if curve_first:
            make_bevel_circle("MyCurve", "Shared", loc=(3.0, 0.0, 0.0))
            bpy.ops.mesh.primitive_cube_add(location=(0.0, 0.0, 0.0))
            cube = bpy.context.active_object
            cube.name = "MyCube"
            cube.data.name = "Shared"
        else:
            bpy.ops.mesh.primitive_cube_add(location=(0.0, 0.0, 0.0))
            cube = bpy.context.active_object
            cube.name = "MyCube"
            cube.data.name = "Shared"
            make_bevel_circle("MyCurve", "Shared", loc=(3.0, 0.0, 0.0))

        dae_path = os.path.join(tmpdir, f"bug1a_{'cf' if curve_first else 'mf'}.dae")
        res = bpy.ops.wm.collada_export(filepath=dae_path, use_object_instantiation=True)
        assert res == {"FINISHED"}, res

        gids = geom_ids_in_dae(dae_path)
        nmap = node_geom_url_map(dae_path)
        assert len(gids) == 2, f"curve_first={curve_first}: expected 2 geometries, got {gids}"
        assert nmap["MyCube"] == "Shared-mesh", (
            f"curve_first={curve_first}: normal mesh ID must stay 'Shared-mesh', got {nmap}"
        )
        assert nmap["MyCurve"] != nmap["MyCube"], f"curve_first={curve_first}: nodes share same geometry {nmap}"

        reset()
        res_imp = bpy.ops.wm.collada_import(filepath=dae_path)
        assert res_imp == {"FINISHED"}, res_imp
        imp_cube = bpy.data.objects["MyCube"]
        imp_curve = bpy.data.objects["MyCurve"]
        assert len(imp_cube.data.vertices) == 8, f"Cube vertex count wrong: {len(imp_cube.data.vertices)}"
        assert len(imp_curve.data.vertices) > 50, f"Curve vertex count wrong: {len(imp_curve.data.vertices)}"

    # 1b. Mesh("Shared") + Mesh("Shared_curve") + 2 linked Curve("Shared") in both orders
    for curve_first in (False, True):
        reset()
        if curve_first:
            c1 = make_bevel_circle("Curve1", "Shared", loc=(3.0, 0.0, 0.0))
            c2 = bpy.data.objects.new("Curve2", c1.data)
            c2.location = (6.0, 0.0, 0.0)
            bpy.context.collection.objects.link(c2)

        bpy.ops.mesh.primitive_cube_add(location=(0.0, 0.0, 0.0))
        cube = bpy.context.active_object
        cube.name = "MeshShared"
        cube.data.name = "Shared"

        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, location=(0.0, 3.0, 0.0))
        ico = bpy.context.active_object
        ico.name = "MeshSharedCurve"
        ico.data.name = "Shared_curve"

        if not curve_first:
            c1 = make_bevel_circle("Curve1", "Shared", loc=(3.0, 0.0, 0.0))
            c2 = bpy.data.objects.new("Curve2", c1.data)
            c2.location = (6.0, 0.0, 0.0)
            bpy.context.collection.objects.link(c2)

        dae_path = os.path.join(tmpdir, f"bug1b_{'cf' if curve_first else 'mf'}.dae")
        res = bpy.ops.wm.collada_export(filepath=dae_path, use_object_instantiation=True)
        assert res == {"FINISHED"}, res

        gids = geom_ids_in_dae(dae_path)
        nmap = node_geom_url_map(dae_path)
        assert len(gids) == 3, f"curve_first={curve_first}: expected 3 distinct geometries, got {gids}"
        assert nmap["MeshShared"] == "Shared-mesh", nmap
        assert nmap["MeshSharedCurve"] == "Shared_curve-mesh", nmap
        assert nmap["Curve1"] == nmap["Curve2"], f"Linked curves should still share 1 geometry: {nmap}"
        assert nmap["Curve1"] not in ("Shared-mesh", "Shared_curve-mesh"), nmap

        reset()
        assert bpy.ops.wm.collada_import(filepath=dae_path) == {"FINISHED"}
        assert len(bpy.data.objects["MeshShared"].data.vertices) == 8
        assert len(bpy.data.objects["MeshSharedCurve"].data.vertices) == 42
        assert len(bpy.data.objects["Curve1"].data.vertices) > 50
        assert len(bpy.data.objects["Curve2"].data.vertices) > 50

    # 1c. Mesh("Shared") + Font("Shared")
    reset()
    bpy.ops.mesh.primitive_cube_add(location=(0.0, 0.0, 0.0))
    cube = bpy.context.active_object
    cube.name = "MyCube"
    cube.data.name = "Shared"
    bpy.ops.object.text_add(location=(4.0, 0.0, 0.0))
    txt = bpy.context.active_object
    txt.name = "MyText"
    txt.data.name = "Shared"
    txt.data.body = "A"
    dae_path = os.path.join(tmpdir, "bug1c_font.dae")
    assert bpy.ops.wm.collada_export(filepath=dae_path, use_object_instantiation=True) == {"FINISHED"}
    gids = geom_ids_in_dae(dae_path)
    nmap = node_geom_url_map(dae_path)
    assert len(gids) == 2, gids
    assert nmap["MyCube"] == "Shared-mesh", nmap
    assert nmap["MyText"] != "Shared-mesh", nmap
    reset()
    assert bpy.ops.wm.collada_import(filepath=dae_path) == {"FINISHED"}
    assert len(bpy.data.objects["MyCube"].data.vertices) == 8
    assert len(bpy.data.objects["MyText"].data.vertices) > 8
    print("  PASS bug1_dae_geometry_id_collision")


def run_bug2():
    # 2a. Cube + bevelled curve exported to .cdae under keep_normals=True/False & apply_modifiers=True/False
    for keep_normals in (True, False):
        for apply_modifiers in (True, False):
            reset()
            bpy.ops.mesh.primitive_cube_add(location=(0.0, 0.0, 0.0))
            cube = bpy.context.active_object
            cube.name = "TestCube"
            make_bevel_circle("TestCurve", "TestCurveData", loc=(3.0, 0.0, 0.0))

            cdae_path = os.path.join(tmpdir, f"bug2a_kn{int(keep_normals)}_am{int(apply_modifiers)}.cdae")
            res = bpy.ops.export_scene.beamng_cdae(
                filepath=cdae_path,
                keep_normals=keep_normals,
                apply_modifiers=apply_modifiers,
            )
            assert res == {"FINISHED"}, (keep_normals, apply_modifiers, res)

            reset()
            res_imp = bpy.ops.import_scene.beamng_cdae(filepath=cdae_path)
            assert res_imp == {"FINISHED"}, res_imp
            imp_cube = bpy.data.objects.get("TestCube")
            imp_curve = bpy.data.objects.get("TestCurve")
            assert imp_cube is not None and imp_cube.type == "MESH" and len(imp_cube.data.polygons) > 0, imp_cube
            assert imp_curve is not None and imp_curve.type == "MESH" and len(imp_curve.data.polygons) > 0, (
                f"kn={keep_normals} am={apply_modifiers}: curve came back as {imp_curve and imp_curve.type}"
            )

    # 2b. Curve-only scene exports to .cdae without failing
    reset()
    make_bevel_circle("SoloCurve", "SoloCurveData", loc=(0.0, 0.0, 0.0))
    cdae_solo = os.path.join(tmpdir, "bug2b_solo_curve.cdae")
    assert bpy.ops.export_scene.beamng_cdae(filepath=cdae_solo) == {"FINISHED"}
    reset()
    assert bpy.ops.import_scene.beamng_cdae(filepath=cdae_solo) == {"FINISHED"}
    imp_solo = bpy.data.objects.get("SoloCurve")
    assert imp_solo is not None and imp_solo.type == "MESH" and len(imp_solo.data.polygons) > 0, imp_solo

    # 2c. FONT, SURFACE, META all export to .cdae as meshes
    reset()
    bpy.ops.object.text_add(location=(0.0, 0.0, 0.0))
    txt = bpy.context.active_object
    txt.name = "TestText"
    txt.data.body = "B"

    bpy.ops.surface.primitive_nurbs_surface_sphere_add(location=(3.0, 0.0, 0.0))
    surf = bpy.context.active_object
    surf.name = "TestSurface"

    bpy.ops.object.metaball_add(type="BALL", location=(6.0, 0.0, 0.0))
    meta = bpy.context.active_object
    meta.name = "TestMeta"

    cdae_all = os.path.join(tmpdir, "bug2c_convertibles.cdae")
    assert bpy.ops.export_scene.beamng_cdae(filepath=cdae_all, keep_normals=False, apply_modifiers=False) == {"FINISHED"}
    reset()
    assert bpy.ops.import_scene.beamng_cdae(filepath=cdae_all) == {"FINISHED"}
    for nm in ("TestText", "TestSurface", "TestMeta"):
        ob = bpy.data.objects.get(nm)
        assert ob is not None and ob.type == "MESH" and len(ob.data.polygons) > 0, (nm, ob and ob.type)

    # 2d. Curve with NO surface (0 faces) alongside a cube must not break export
    reset()
    bpy.ops.mesh.primitive_cube_add(location=(0.0, 0.0, 0.0))
    bpy.context.active_object.name = "GoodCube"
    bpy.ops.curve.primitive_bezier_curve_add(location=(2.0, 0.0, 0.0))
    flat = bpy.context.active_object
    flat.name = "EmptyCurve"
    flat.data.bevel_depth = 0.0
    flat.data.extrude = 0.0
    flat.data.dimensions = "2D"
    flat.data.fill_mode = "NONE"

    cdae_nosurf = os.path.join(tmpdir, "bug2d_no_surface.cdae")
    assert bpy.ops.export_scene.beamng_cdae(filepath=cdae_nosurf) == {"FINISHED"}
    reset()
    assert bpy.ops.import_scene.beamng_cdae(filepath=cdae_nosurf) == {"FINISHED"}
    good = bpy.data.objects.get("GoodCube")
    assert good is not None and good.type == "MESH" and len(good.data.polygons) > 0
    print("  PASS bug2_cdae_convertible_types")


if mode in ("all", "bug1"):
    run_bug1()
if mode in ("all", "bug2"):
    run_bug2()
print("ALL V1.8.1 EXPORT BUG TESTS PASSED")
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
        if res.returncode != 0 or "ALL V1.8.1 EXPORT BUG TESTS PASSED" not in res.stdout:
            print(res.stderr, file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
