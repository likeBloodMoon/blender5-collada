# Troubleshooting (`.dae`, `.cdae`, and BeamNG.drive)

Common issues when importing or exporting `.dae` / `.cdae` assets for Blender 5.0+ and BeamNG.drive, and how to fix or check them with this add-on.

## Spiky meshes in BeamNG crashes
**Cause:** Mesh vertex density is too high relative to the jbeam node spacing, vertices bind to the wrong node group, or two jbeam nodes share identical positions.
**Fix:**
- Keep flexbody topology clean and matched to the jbeam structure.
- Check for zero-area / duplicate faces using **Tool → BeamNG Check → Run Check** (flags `degenerate_faces` and `exact_duplicate_faces`).
- Verify each mesh's `nodeGroup` in `.jbeam` covers the entire mesh extent.

## `"VY node not found"` in BeamNG console
**Cause:** A flexbody's assigned jbeam node group has fewer than 3 non-collinear nodes (so Torque3D cannot build a local X/Y/Z deformation frame).
**Fix:**
- Ensure the flexbody references a valid `[group]` containing at least 3 non-collinear nodes in the vehicle's `.jbeam`.

## Parts sitting at `(0, 0, 0)` or offset in Blender / in-game
**In Blender (after importing a BeamNG config):**
- Parts that the game positions dynamically via jbeam `pos`/`rot`/`scale`, `nodeOffset`/`nodeMove`, or `props` (such as wheels, steering wheels, gauges, and `common.zip` lightbars) are placed inside the **Needs placement** collection in 1.6. Full automatic flexbody & prop placement lands in **1.7 / 1.8**.
- Each part's evaluated `beamng_node_offset` and `beamng_modifiers` custom properties are already stored on the part collection and objects.

**In-game (after exporting from Blender):**
- Unapplied Object rotation/scale causes flexbodies to appear offset or rotated in BeamNG. Run `Ctrl+A → Apply All Transforms` before export (flagged by **BeamNG Check → `unapplied_transform`**).
- Props (steering wheels, needles, pedals) must have their Object origin at their pivot point, not at `(0, 0, 0)` (flagged by **`prop_origin_zero`**).

## Mesh invisible / not rendering in BeamNG
**Causes & fixes:**
- **No material assigned:** BeamNG skips meshes without a material. Check **`missing_material`** in BeamNG Check.
- **Mesh name mismatch:** The Blender object/mesh name must match the `mesh` column in `.jbeam` `flexbodies`/`props` (case-sensitive).
- **Procedural / BlenderKit shaders:** COLLADA and `.cdae` cannot export Blender node groups or procedural shaders directly. Bake procedural materials to image textures and link them in `main.materials.json`.

## Wrong shading, dark creases, or faceted seams after export
**Cause:** Triangulating n-gons or quads changes Blender's auto-computed normals if normals are not locked before triangulation.
**Fix:**
- Keep **Keep Normals** enabled (default) when exporting `.dae` or `.cdae`.
- When importing game `.dae` files to edit in Blender, enable **Mark Sharp from Normals** so hard creases become real Sharp Edges that update cleanly as you model.
- For `.cdae` imports, use **Exact** (default) for visual fidelity or **Sharp edges** if you plan to edit the mesh heavily.

## Collision meshes ignored or unstable in-game
**Cause:** Collision meshes (`Colmesh-1`, etc.) must be closed manifold hulls at least `0.3 m` thick.
**Fix:** Run **BeamNG Check** — it flags both `collider_nonmanifold` and `collider_thin` (`< 0.3 m`).
