---
name: ope-optics
description: System-level physical and geometric optical simulation, license-free Zemax (.zmx + .AGF + MODE NSC) exchange, unified multi-channel field tracing across focal caustics and arbitrary tilted planes (ASR / Semi-Analytical / Maslov), PyTorch-free direct-Fermat / direct-Newton / bidirectional back-trace & PyTorch autograd wavefront compensation, and headless PNG visual rendering via Optical Path Explorer (OPE).
---

# OPE Optics Agent Skill

Use this skill whenever the user wants to build, import (`.zmx`), modify, simulate, optimize, or **visually inspect results** of an optical system in `Optical_Path_Explorer`.

For extended illumination read [the source guide](../../docs/EXTENDED_SOURCE_GUIDE.md). Use `schema source` or MCP `ope_source` to inspect angular moments and import weighted CSV samples. Use independent tracing for measured joint rays. Keep the original when exporting a geometry copy to Zemax.

## 1. Fastest One-Shot System Simulation & Visual Inspection

Do **not** manually chain 5 CLI steps or write throwaway `matplotlib` scripts when inspecting a system. Run `inspect` directly on any `.ope.json` or `.zmx` file:

```powershell
# Inspect compact JSON flags for any command (e.g. add-element, trace, zmx-to-ope):
.\optics.cmd schema <command>

# Simulate + summarize + render dashboard.png, layout.png, detector_<ID>.png, performance.png:
.\optics.cmd inspect <model.ope.json|lens.zmx> --coherence auto --out-dir output/run1 --force
```

All file-taking CLI commands accept the input path either positionally or via `--input <path>`. When omitting `--out`/`--out-dir` on `trace`/`geometry`/`inspect`/`performance`, pass `--compact` or `--max-stdout-kb 32` to keep stdout small.

Read `output/run1/report.md` for exact quantitative metrics (energy closure, R50/R80/R95, chief rays, interference visibility, channel operators, sequential OPD/MTF), and inspect/embed `output/run1/dashboard.png` (and `detector_<ID>.png`) to view the physical result directly.

## 2. Built-in System Archetype Templates

Generate ready-to-edit `ope-optical-model-v1` benches in one command:

```powershell
.\optics.cmd examples <template_id> --format model --out output/model.ope.json --force
```

Available `<template_id>`:
- `singlet`: Sequential imaging lens with 2 object heights & STOP
- `splitter`: 45-deg beamsplitter with dual orthogonal detectors
- `folded_mirror`: 90-deg 3D folded mirror bench
- `grating_littrow`: Reflective diffraction grating bench
- `keplerian_expander`: 2x Keplerian expander with inline monitors (`MON_IN`, `MON_FOCUS` at internal caustic, `CCD_OUT`)
- `focusing_tilted_sensor`: Focusing singlet onto a 35-deg tilted sensor right through the focal caustic (`debye_vector_asr`)
- `fresnel_aperture_bench`: Hard circular stop near-field Fresnel edge-diffraction bench (`vector_asr`)
- `birefringent_displacer`: Uniaxial Calcite `o`/`e` spatial walk-off polarization displacer
- `cylindrical_shaper`: Crossed `cylinder_u` + `cylinder_v` anamorphic laser shaper

## 3. Semantic System Building, Auto-Focus & Safe `@ID` Editing (Zero Manual 3D Euler Math)

Instead of manually computing 3D folded coordinates, `Rz @ Ry @ Rx` Euler angles, or thick-lens radii, chain semantic building blocks:

```powershell
# 1. Add a 45-deg fold mirror, then an auto-aligned f=60mm N-BK7 lens downstream along the actual reflected chief ray:
.\optics.cmd add-element output/model.ope.json --type mirror --id M1 --after SOURCE --spacing-mm 50 --tilt-deg 0,-45,0 --out output/m1.json --force
.\optics.cmd add-element output/m1.json --type lens --id L1 --after M1 --spacing-mm 40 --focal-mm 60 --material N-BK7 --out output/m2.json --force
.\optics.cmd add-element output/m2.json --type detector --id CCD --after L1 --spacing-mm 50 --out output/m3.json --force

# 2. Automatically move CCD to the exact 3D best focal point (or collimated beam center) & align normal:
.\optics.cmd auto-focus output/m3.json --detector CCD --out output/m_focused.json --force

# 3. For fine-grained parameter sweeps, patch safely by @ID:
.\optics.cmd patch output/m_focused.json --set /elements/@L1/parameters/thickness_mm=3.5 --out output/m_v2.json --force
```

If any detector receives `0` hits during `inspect` or `postprocess`, OPE automatically traces a probe chief ray and prints a **Zero-Hit Ray Diagnostics** section stating the exact last surface hit, exit position/direction, miss distance, and one-line `auto-focus` fix command.

## 4. Coherent Path-Truncation Convergence & Exact `.npz` Post-Processing

In multi-reflection interferometers/cavities (e.g., wedge + glass slab + rear mirror), truncating high-order paths at low `tracing.max_events` can distort coherent amplitude sums even when truncated incoherent power is small (potentially causing passive return power > 1).

- Every coherent / `field_trace` result includes a `truncation_audit` (`passivity_exceeded`, Cauchy-Schwarz amplitude error bound, and automatic warning).
- Run a full multi-depth `max_events` convergence check (verifying total coherent power, passivity, fringe visibility, 2D intensity L2, and bright-pixel phase stability):

```powershell
.\optics.cmd convergence output/cavity.ope.json --events 6,10,16,20 --format markdown
# Or automatically inside inspect:
.\optics.cmd inspect output/cavity.ope.json --coherence coherent --check-convergence --out-dir output/cav_run --force
```

- Exported `.npz` complex-field archives (`--kind interference_npz`) store exact 3×3 Gauss-Legendre sub-pixel quadrature fields (`quadrature_mode="exact_gauss_3x3"` or `"gradient_gauss_3x3"`), guaranteeing `remix_routes()` matches live detector integrals to `< 1e-12` relative error.

## 5. Key Conventions (Prevent Modeling Mistakes)

- **Units**: length/position/radius/OPL = `mm`; wavelength = `nm`; spectral width/scan = `pm`; rotation = `deg` (`Rz @ Ry @ Rx` active); divergence = `mrad` (full angle).
- **Apertures**: `width_mm` / `height_mm` / `diameter_mm` are **FULL widths/diameters** (NOT Zemax semi-diameters).
- **Inline Non-Absorbing Monitors**: place multiple `detector` elements along the optical path with `"absorb": false` (except the final sensor `"absorb": true`) to inspect beam evolution at every station in a single run.
- **Unified Field Tracing (`--coherence`)**:
  - `independent`: fast geometric ray-power / spot trace.
  - `coherent`: strict paraxial (`<= 0.1 rad`), caustic-free geometric ray-tube interferometry.
  - `field_trace` / `auto`: **Unified Field Tracing + Channel Resolver** — tracks topological Maslov/Gouy phases across internal foci, lifts the `0.1 rad` detector tilt cap, and automatically switches to **Semi-Analytical Collins/Talanov** or **3D Vectorial Angular Spectrum Rearrangement (ASR)** across focal caustics, tilted planes (up to 90 deg), and diffracting apertures.
- **Free-Space Arbitrary-Plane Wave Propagation (`wave`)**:
  - Supports `method="asr"` (with arbitrary 3D `tilt_deg=[Rx, Ry, Rz]`, `offset_mm`, `out_dx_mm`, `out_nx` up to `2048`) and `method="sa_asm"` (semi-analytical quadratic pilot-phase peeling across caustics), plus `handoff.mode="asr"|"auto"`.

## 6. Deterministic Zemax `.zmx` Exchange, Geometry Sanity Audit & Wavefront Compensation

- **NEVER manually parse `.zmx` coordinates, CoordinateBreak angles, pickups, or MCE configurations in LLM reasoning!** Always run deterministic conversion via `exchange zmx-to-ope` (CLI) or `ope_convert_zmx` / `ope_inspect_system` (MCP), which deterministically evaluates Zemax `COORDBRK`, inline `SCBD` surface tilts/decenters, `SCBD 3`/`COOR` Coordinate Returns, pickups (`PPAR`/`PZUP`/`GLAS`/`CURV`/`CONI`), `FLOA` stop apertures, and Multi-Configuration (`MCE`) operands, failing fast on unsupported directives.
- **Automatic 3D Geometry & Sequence Sanity Verification (`geometry_sanity`)**: `zmx-to-ope`, `inspect`, and `audit` (`ope_audit_geometry`) automatically verify that chief rays strike inside every component's physical clear aperture (even on `unbounded` mirrors/plates!), never step backward (`t < 0`) without `virtual_propagation=true`, traverse surfaces in valid 3D order, and reach the detector. Always check `checks.geometry_sanity.status == "passed"` before trusting layout visuals!

```powershell
# Multi-config .zmx recommended pipeline: inspect -> split into independent single-config .zmx & strip ignored surfaces:
.\optics.cmd exchange inspect-zmx multi.zmx
.\optics.cmd exchange split-configs multi.zmx --out-dir output/split_zmx --force          # Stage 1+2: independent single-config .zmx with 0 ignored surfaces (add --keep-raw to keep Stage-1 *_raw.zmx too)
.\optics.cmd exchange strip-ignored single.zmx --out output/single_clean.zmx --force      # Standalone Stage 2: strip HIDE/IGNR ignored surfaces from any .zmx
.\optics.cmd exchange zmx-to-ope output/split_zmx/multi_cfg1.zmx --out output/cfg1.ope.json --force
.\optics.cmd exchange zmx-to-nonseq --inputs output/split_zmx/multi_cfg1.zmx,output/split_zmx/multi_cfg2.zmx --detector-placement cavity_inline --ar-upstream --out output/cavity_nonseq.ope.json --force
.\optics.cmd audit output/cfg1.ope.json --format markdown
.\optics.cmd exchange ope-to-zmx output/cfg1.ope.json --out output/rebuilt.zmx --force
.\optics.cmd exchange ope-to-zmx-nsc output/cavity_nonseq.ope.json --out output/cavity_nsc.zmx --zrd-summary --force  # Export OPE non-sequential model to native OpticStudio MODE NSC (add --spec-only for license-free JSON spec)

# Pure post-processing interferometry (multi-config superposition, .npz archive export, zero-retrace route remix, FTPSI spectrum):
.\optics.cmd interferometry cavity.zmx --mode sequential_superposition --configs 1,2,3 --out-plot output/fringes.png --force
.\optics.cmd interferometry output/fields.npz --mode remix_routes --include-routes 0,1,2 --out-plot output/primary3.png --force

# Check stop_id and fields[].sampling. Default pupil_scope=illuminated, full retains physical clipping.
# Replay performance on compensated_model. Compare fields[].after_rms_nm to the matching chief-referenced field.
# Use bidirectional_metrics for fixed-target RMS, image-plane intercepts and closest-approach distances separately.
# Multi-field wavefront compensation (CLI/MCP default to PyTorch-free direct-newton; also supports direct-fermat, exact single-field bidirectional, and torch-lbfgs/scipy-lbfgs with --warm-start):
.\optics.cmd compensate output/imported.ope.json --options-file comp_opts.json --out output/comp.json --force
.\optics.cmd compensate output/imported.ope.json --method bidirectional --field-index 0 --out output/bt.json --force
```

## 7. Native STDIO MCP Server Configuration & Safety Boundary

To attach OPE directly as an MCP tool server in any MCP-compatible IDE or desktop client (recommended: pin `--workdir` to your project folder):

```json
{
  "mcpServers": {
    "ope-optics": {
      "command": "C:\\path\\to\\Optical_Path_Explorer\\optics-mcp.cmd",
      "args": ["--workdir", "C:\\path\\to\\your_optics_workspace"]
    }
  }
}
```

- **Workspace confinement**: `optics-mcp.cmd` restricts file reads/writes to `--workdir` (or `OPE_MCP_WORKDIR`, defaulting to the current working directory; bundled examples remain read-only).
- **Non-destructive defaults (`force=false`)**: `ope_patch_model`, `ope_add_element`, and `ope_auto_focus` automatically create new sibling files (`*_patched`, `*_add_<ID>`, `*_focused`) when `out_path` is omitted, and `ope_create_from_template` / `ope_inspect_system` / `ope_convert_zmx` / `ope_analyze_interferometry` refuse overwriting existing files or non-empty directories unless `force=true`.
- **Compact structured outputs**: `ope_inspect_system` and `ope_check_coherent_convergence` return compact JSON (`quality` score 0–100 + grade, explicit `checks` statuses including `geometry_sanity`, `not_checked` / `not_applicable` / `failed`, `key_metrics`, and `artifacts` paths) plus MCP `structuredContent`; read `artifacts.report_md` or `trace_json` on demand (or pass `detail="full"`).

Exposed MCP tools (13): `ope_capabilities`, `ope_create_from_template`, `ope_add_element`, `ope_auto_focus`, `ope_patch_model`, `ope_convert_zmx`, `ope_audit_geometry`, `ope_inspect_system`, `ope_check_coherent_convergence`, `ope_analyze_interferometry`, `ope_render_plots`, `ope_propagate_asr`, `ope_compensate_wavefront`.

For coating-sensitive ZMX exports (where absorption, custom interface phase, conflicting built-in labels, non-default `COATING.DAT` tokens, or arbitrary multilayer/SMM stacks must not be silently projected), pass `strict: true` to `ope_convert_zmx` or `--strict` to `exchange ope-to-zmx` / `exchange export-zemax`, and inspect `coating_transfer.surfaces` for affected faces. Non-strict lossy exports automatically embed loss provenance inside standard `.zmx` system notes (`NOTE 0` / `TitleNotes.Notes`, zero sidecar files) so downstream agents inspecting only the `.zmx` file still see exact per-face losses. On external `.zmx` import, only default OpticStudio `COATING.DAT` coatings (`AR`, `I.0`, `I.05`, `I.50`, `I.95`, `I.98`, `I.99`, `I.995`, `I.99999999`) auto-activate; unregistered tokens remain inactive and `unresolved`. Use `patch --remove /elements/@ID/...` (CLI) or `ope_patch_model(removals=[...])` (MCP) to cleanly remove fields or coatings.
