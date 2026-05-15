# Reference: V-Scope Engine (C++/DirectX 9, ~2002-2003)

The `reference/` folder is a git submodule containing the original C++ source code of
"the new v-scope" - a realtime 3D engine and demo application written circa 2002-2003.
It is the second complete redesign of an even older "v-scope" engine.

Author: Markus Mayer (MMT)
Last engine build: 0.2.2200 (final logged run: 2003-11-09, build 2199, 9 seconds)
Toolchain: Visual Studio 2002/2003 (vc70), DirectX 9 SDK, VB.NET build tool

---

## Repository layout

```
reference/
  the new vscope.sln          Visual Studio solution (3 projects)
  logobig.bmp / .dds / .h     Engine logo as bitmap and embedded byte array
  vscope engine/              Engine library (C++ static lib)
  Testanwendung/              Demo application (C++ Win32 exe)
  Versionsverwaltung/         Build counter tool (VB.NET console app)
```

---

## Engine library: `vscope engine/`

Single public header: `source/vscope.h` - includes everything and auto-links the lib
via `#pragma comment(lib, "vscope")`.

### Math subsystem

| Module | Types/functions |
|--------|----------------|
| `vektoren/` | `VECTOR2`, `VECTOR3`, `VECTOR4` with operators, `vectormath.inl.h` for free functions |
| `matrix/` | `MATRIX4` - identity, projection, view, world, rotate (yaw/pitch/roll), multiply |
| `quaternion/` | `QUATERNION` - rotation representation |
| `lines/` | `LINESEG`, `linemath.inl.h` (point-to-line distance, projection) |
| `triangle/` | `TRIANGLE` template, `TRIANGLE3`, `trianglemath` (intersection, ray tests, area) |
| `polygon/` | `TPOLYGON` template, `POLYGON3` (optimize, triangulate, AABB, center) |
| `bounding/` | `AABBOX3`, `AABSPHERE3` with containment tests and mutual conversion |
| `plane/` | `PLANE` |
| `interpolation/` | Linear, cosine, cubic interpolation |
| `fastmath/` | SSE2 intrinsic-backed: `fastsqrt`, `fasttrig`, `fastexp`, `fastfabs`; `fastassort` constants (VAL1d3 etc.) |
| `vsfloat/` | `VSFLOAT` - float wrapper implementing `IVSFloatComparable` for the radix sort |

### Graphics subsystem

| Module | Purpose |
|--------|---------|
| `color/` | `COLOR3`, `COLOR4` - float-component color types |
| `vertices/` | `VSD3DVERTEX_DIFFUSE`, `VSD3DTLVERTEX`, FVF defines |
| `blit/` | `blit2d` - 2D textured quad blit with source-alpha blending |
| `viewcone/` | `VIEWCONE` - view frustum; tests AABBs for LOC_INSIDE / LOC_OUTSIDE / LOC_SPLIT |
| `camera/` | `CAMERA2` - position/orientation, TranslateObjectXYZ, RotateObjectY, LookAt, billboard matrix |
| `gdibitmap/` | `GDIBITMAP` - GDI bitmap wrapper |
| `skybox/` | `SKYBOX` - 6-face cube with optional per-face textures; VFD culling skips ~6/12 triangles at FOV~90 |
| `piped3d2/` | `PIPED3D2` - main Direct3D 9 pipeline: device creation, scene begin/end, world/view/projection matrices, lighting, alpha blend states, material |
| `enginelogo/` | `ENGINELOGO` - loads from embedded byte array (logobig.h), blits transparent HUD logo |
| `texturelockkit/` | Helper for locking/unlocking D3D textures |
| `material/` | `MATERIAL`, `MATERIALMAN` - D3D9 material with auto-ID assignment |
| `dxcommon/` | `getdxver.cpp` - DirectX version detection |

### Primitives

| Module | Shape |
|--------|-------|
| `primitives_circle/` | Circle mesh |
| `primitives_ring/` | Ring/torus mesh |
| `primitives_dome/` | Hemisphere (skydome), LOD type planned |
| `primitives_sphere/` | Full sphere (`PRIMITIVE_SPHERE` / `SPHERE` typedef) |

### Special effects (all 2D texture-manipulation effects)

| Module | Effect |
|--------|--------|
| `fireeffect/` | `FIREEFFECT` - level-1 optimized fire simulation |
| `perlinnoiseeffect/` | `PERLINNOISEEFFECT` - cosine-interpolated Perlin noise onto texture |
| `perlinnoise/` | `PERLINNOISE` - underlying noise generator |
| `watereffect/` | `WATEREFFECT` - ripple/wave simulation |
| `flageffect/` | `FLAGEFFECT`, `FLAGWRAPEFFECT` - cloth-like waving |
| `texturewarpeffect/` | `TEXTUREWARPEFFECT` - UV distortion (incomplete/shelved) |

### Particle system

`particlestorm/`: `PARTICLE`, `PARTICLESTORM`, `BASICEMITTER`, `PARTICLESTORMMAN`.
`prestorm/`: `PrestormParticle`, `PrestormParticleSystem` (alternative implementation).
Sorting: proprietary `WideFloatRadixSort` over `IVSFloatComparable::GetComparableFloat()`
for depth-sorted particle rendering.

### Utilities

| Module | Purpose |
|--------|---------|
| `timer/` | `TIMER` (QueryPerformanceCounter), `FPSTIMER`, optional `RDTSCTIMER` |
| `window/` | `WINDOW` - Win32 window creation and message pump |
| `cpucaps/` | `CPUCAPS`, `cpucapsSSE2.h` - runtime SSE2 detection |
| `memmanager/` | `MEMMANAGER`, `MEMMANAGERDYN` - templated memory pool (had reinterpret_cast issues per history) |
| `linked/` | `DLLIST`, `DLLISTNODE` - doubly linked list |
| `random/` | `RANDOM` - random number functions |
| `common/` | Shared macros, `SAFE_DELETE`, `SAFE_RELEASE`, etc. |
| `programerror/` | `ApplicationStart()`, `ApplicationEnd()` - run lifecycle + debug logging |
| `circularcontroller/` | `CIRCULARCONTROLLER` - circular motion helper |

---

## Build counter tool: `Versionsverwaltung/`

VB.NET console app (`Module1.vb`). Invoked as a pre-build step with the path to
`vscope-version.h` as argument. Reads `VSCOPE_VER_BUILD`, increments it by 1, writes
the file back. This keeps the build number current without manual edits.

---

## Demo application: `Testanwendung/`

`Main.cpp` + `scene.h` + `windowproc.h`. Compiled binary (`Testanwendung.exe`) is
included. MSVC 7.0 debug info files (`vc70.idb`, `vc70.pdb`) are present.

### Scene geometry

906 vertices (`SCENE_ITEMCOUNT`) hand-placed in `scene.h::CreateScene()`. No mesh
loader - all coordinates are hard-coded calls to helper functions:

- `CreateQuadXZ` - horizontal quad (floor/ceiling)
- `CreateQuadXY` - vertical quad aligned to X axis (front/back walls)
- `CreateQuadYZ` - vertical quad aligned to Z axis (side walls)
- `CreateTriXZ` - horizontal triangle (gap fill)

Each quad generates 6 vertices (2 triangles) and 4 normal-visualisation vertices.
The scene is split into three render passes: `RenderSceneFloor` (85 tris),
`RenderSceneWall` (132 tris), `RenderSceneCeiling` (85 tris).

Layout constants:

| Constant | Y value | Meaning |
|----------|---------|---------|
| `FLOOR_Y` | 0.0 | Main floor level |
| `CEILING_Y` | 3.0 | Main ceiling height |
| `GANG_CEILING_Y` | 2.5 | Corridor ceiling (lower) |
| `PODEST_Y` | 1.25 | Raised platform in room 3 |

The level has three rooms ("Raum 1/2/3") connected by three corridors ("Gang 1/2/3"),
one of which has diagonal (non-axis-aligned) walls. Room 3 includes a raised podest
(platform) section. Camera spawn: world position (26, 1.5, -9), looking along -Z.

Vertex colors:
- `FLOOR_COLOR` = ARGB(1.0, 0.75, 0.75, 0.75) - light grey
- `CEILING_COLOR` = ARGB(1.0, 0.75, 0.75, 0.9) - slightly blue-tinted
- `WALL_COLOR` = ARGB(1.0, 0.9, 0.75, 0.75) - slightly red-tinted
- `NORMAL_COLOR` = black (was originally cyan - one likely source of the "color issues")

### Textures

Stored as DDS (DXT-compressed):

| File | Usage |
|------|-------|
| `textures/new-floor.dds` | Floor pass |
| `textures/new-ceiling.dds` | Ceiling pass |
| `textures/new-wall.dds` | Wall pass |
| `textures/sphere.bmp` | Not used in final render loop (sphere uses no texture) |
| `textures/comp_arr.dds` | Compass arrow |
| `textures/comp_rng.dds` | Compass ring |

### HUD elements

- `ENGINELOGO` - semi-transparent v-scope logo, bottom of screen (alpha 192/255)
- `KOMPASS` (compass) - rotates with camera Y angle, top-right corner at (726, 74)
- Window title bar shows camera direction vector + position, switches to FPS display every 50 frames

### Lighting

Point light placed at camera position, facing camera direction. Range 10, no
attenuation falloff other than `Attenuation0=1`. Ambient: 0x00202020 (very dark).

### Vertex shader

`toonshader.vsh` - VS 1.1, not wired up in Main.cpp (no `SetVertexShader` call visible
in the render loop). It projects position, transforms normal to view space, does a
dot-product diffuse calculation, and outputs the result as a 1D texture coordinate -
the classic toon/cel-shading lookup approach.

### Profiler output

`profile.out` is a flat sampling profile from one run. Hot spots:
- `D3DXColorLerp` (441 samples) - DXT texture encode/decode dominates
- `D3DXTex::CCodecDXT::Decode` (124), `Encode` (61), `D3DXEncodeDXT1` (61)
- `QueryPerformanceCounter` (91 kernel32 + 17 ntdll) - timer overhead
- `PRIMITIVE_SPHERE::Create` (4) - sphere tessellation on startup

The profiler was run against a debug or instrumented build (RTC stack checks visible).

### Known color issue (history note)

`History.txt` entry 2003-07-18: "Fix: SPHERE Rendering-Fehler basierte auf der
Grundfarbe 0x00000000, die verwendet wurde. Änderung auf 0x00111111." - sphere
rendered black because the base color was fully transparent/black. The fix used a
near-black non-zero color to let D3D lighting work correctly.

The commented-out `NORMAL_COLOR = COLOR4(0.f, 1.f, 1.f, 1.f)` in scene.h (cyan) vs
the active `COLOR4(0.f, 0.f, 0.f, 0.f)` (black) suggests the normal visualisation
lines were also affected by color debugging at some point.

---

## Development timeline (key milestones from History.txt)

| Date | Event |
|------|-------|
| 2002-05-24 | Project restart ("the new vscope") - full redesign from scratch |
| 2002-05-26 to 06-08 | Math types, camera, skybox, matrix/quaternion |
| 2002-06-11 | Viewcone frustum culling, first scene management with AABBs |
| 2002-07-04 | Second redesign: stricter naming, SSE2, version control tool |
| 2002-07-09 to 07-10 | Full engine integration sprint: triangles, bounding, camera, pipeline, logo |
| 2002-07-15 to 07-17 | 2D effects: fire, water, flag, PerlinNoise |
| 2003-04-29 | Circle, ring primitives; fill and cull states |
| 2003-05-21 | ParticleStorm working |
| 2003-06-07 to 06-09 | CAMERA2 (replaces CAMERA), billboard matrix, pipeline alpha states |
| 2003-06-13 to 06-14 | Skydome, sphere primitives, DirectX 9 migration (2003-06-22) |
| 2003-06-25 | MATERIAL class; test scene 2 at 906 vertices, first run at 18 FPS |
| 2003-07-06 to 07-10 | RadixSort, DLLIST, line math, polygon optimize/triangulate |
| 2003-07-21 to 07-26 | VSFLOAT, TRIANGLE3 subdivide, POLYGON3 AABB, material manager |
