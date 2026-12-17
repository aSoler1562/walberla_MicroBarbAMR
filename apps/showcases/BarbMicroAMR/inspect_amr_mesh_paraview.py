"""
ParaView 6.2 Macro / Script: Inspect BarbMicroAMR Octree Mesh, Cells & STL Overlay

Creates a 2x2 inspection layout ('BarbMicroAMR Mesh Check'):
  1. Top-Left:     Local AMR cells slice at X = SLICE_X_MM (Surface With Edges, velocity) + STL contour
  2. Top-Right:    Local AMR cells slice at Z = SLICE_Z_MM tightest barbule gap plane + STL contour
  3. Bottom-Left:  3D overview (BarbSTL + Local domain_decomposition blocks colored by Level)
  4. Bottom-Right: 0.25 um Dry-Run SetupBlockForest octree slice at X = SLICE_X_MM (colored by level) + STL contour

Usage in ParaView GUI:
  - Macros -> Import new macro... -> select this file, then click 'inspect_amr_mesh_paraview' in the Macros toolbar
  - OR: Tools -> Python Shell -> Run Script

Notes:
  - All BarbMicroAMR VTK outputs and the FreeCAD STL use coordinates in mm: [0, 0.26] x [0, 0.20] x [0, 0.50].
  - To inspect a CSF3 run copied to Windows, point LOCAL_VTK_DIR to that run's `vtk_out` directory.
"""

import glob
import os
import re
from paraview.simple import *

# ---------------------------------------------------------------------------
# User configuration (edit these paths/planes as needed)
# ---------------------------------------------------------------------------
def _first_existing(*paths):
    for p in paths:
        try:
            if p and os.path.exists(os.path.normpath(p)):
                return os.path.normpath(p)
        except OSError:
            pass
    return paths[0] if paths else ""


STL_FILE = r"C:\Users\m58387as\OneDrive - The University of Manchester\LBM\walberla\apps\showcases\BarbMicroAMR\stl\FreeCAD_BarbBarbuleMicroscale_SOLID_EXPORT.stl"
LOCAL_VTK_DIR = _first_existing(
    r"C:\Users\m58387as\walberla_local_vtk\barb_micro_local_test\vtk_out",
    r"\\wsl.localhost\Ubuntu-24.04\home\m58387as\walberla_local_runs\barb_micro_local_test\export_local_test\vtk_out",
)
DRYRUN_SBF_FILE = _first_existing(
    r"C:\Users\m58387as\walberla_local_vtk\barb_micro_dryrun\SetupBlockForest.vtk",
    r"\\wsl.localhost\Ubuntu-24.04\home\m58387as\walberla_local_runs\barb_micro_dryrun\export_dryrun\SetupBlockForest.vtk",
)

SLICE_X_MM = 0.130  # Vertical slice through middle of domain [0, 0.26] mm
SLICE_Z_MM = 0.207  # Horizontal slice at tightest barbule gap plane (inside [0.125, 0.375] mm)


def _find_latest_vthb(vtk_dir):
    pattern = os.path.join(vtk_dir, "barb_field", "simulation_step_*.vthb")
    candidates = glob.glob(pattern)
    if not candidates:
        return None

    def _step_key(path):
        m = re.search(r"simulation_step_(\d+)\.vthb$", path)
        return int(m.group(1)) if m else -1

    return max(candidates, key=_step_key)


def _safe_set(obj, prop, value):
    if hasattr(obj, prop):
        setattr(obj, prop, value)


def _apply_preset(lut, preset_names):
    for name in preset_names:
        try:
            if lut.ApplyPreset(name, True):
                return
        except Exception:
            pass


def _make_plane_slice(name, src, origin, normal, triangulate=False):
    existing = FindSource(name)
    sl = existing if existing is not None else Slice(registrationName=name, Input=src)
    sl.Input = src
    sl.SliceType = "Plane"
    sl.SliceType.Origin = list(origin)
    sl.SliceType.Normal = list(normal)
    if hasattr(sl, "Triangulatetheslice"):
        sl.Triangulatetheslice = 1 if triangulate else 0
    sl.UpdatePipeline()
    return sl


def _load_source(name, path):
    if not path:
        return None
    norm_path = os.path.normpath(path)
    try:
        if not os.path.exists(norm_path):
            print(f"  [WARN] File not found for '{name}': {norm_path}")
            return None
    except OSError as exc:
        print(f"  [WARN] Cannot access path for '{name}': {norm_path} ({exc})")
        return None

    existing = FindSource(name)
    src = existing if existing is not None else OpenDataFile(norm_path, registrationName=name)
    if src is None:
        print(f"  [WARN] OpenDataFile returned None for '{name}': {norm_path}")
        return None
    src.UpdatePipeline()
    return src


def _style_stl_contour(src, view, line_color=(0.95, 0.15, 0.15), line_width=2.5):
    if src is None:
        return None
    disp = Show(src, view)
    _safe_set(disp, "Representation", "Wireframe")
    _safe_set(disp, "AmbientColor", list(line_color))
    _safe_set(disp, "DiffuseColor", list(line_color))
    _safe_set(disp, "LineWidth", float(line_width))
    return disp


def _create_quad_views(layout_name):
    existing_layout = GetLayoutByName(layout_name)
    if existing_layout is not None:
        RemoveLayout(existing_layout)

    layout = CreateLayout(layout_name)
    layout.SplitHorizontal(0, 0.5)
    layout.SplitVertical(1, 0.5)
    layout.SplitVertical(2, 0.5)

    # After SplitHorizontal(0) -> (1, 2); SplitVertical(1) -> (3=TL, 4=BL); SplitVertical(2) -> (5=TR, 6=BR)
    views = []
    for cell_id in (3, 5, 4, 6):
        v = CreateView("RenderView")
        AssignViewToLayout(view=v, layout=layout, hint=cell_id)
        _safe_set(v, "OrientationAxesVisibility", 1)
        views.append(v)

    return layout, views[0], views[1], views[2], views[3]


def main():
    paraview.simple._DisableFirstRenderCameraReset()

    vthb_file = _find_latest_vthb(LOCAL_VTK_DIR)
    domain_vtu_file = os.path.join(LOCAL_VTK_DIR, "domain_decomposition", "mesh_0.vtu")

    stl_src = _load_source("BarbSTL", STL_FILE)
    amr_src = _load_source("Local_AMR_Cells", vthb_file)
    dom_src = _load_source("Local_DomainBlocks", domain_vtu_file)
    sbf_src = _load_source("DryRun_0_25um_Octree", DRYRUN_SBF_FILE)

    print("=== BarbMicroAMR Mesh Inspector ===")
    for label, src, path in [
        ("STL Geometry", stl_src, STL_FILE),
        ("Local AMR Cells", amr_src, vthb_file),
        ("Local Domain Blocks", dom_src, domain_vtu_file),
        ("0.25um DryRun Octree", sbf_src, DRYRUN_SBF_FILE),
    ]:
        if src is None:
            print(f"  [SKIP] {label}: not found ({path})")
        else:
            di = src.GetDataInformation()
            print(
                f"  [OK]   {label}: {di.GetNumberOfCells()} cells, bounds={[round(x, 4) for x in di.GetBounds()]}"
            )

    stl_slice_x = _make_plane_slice("STL_Slice_X", stl_src, [SLICE_X_MM, 0.10, 0.25], [1.0, 0.0, 0.0], triangulate=True) if stl_src else None
    stl_slice_z = _make_plane_slice("STL_Slice_Z", stl_src, [0.13, 0.10, SLICE_Z_MM], [0.0, 0.0, 1.0], triangulate=True) if stl_src else None

    amr_slice_x = _make_plane_slice("AMR_Cells_Slice_X", amr_src, [SLICE_X_MM, 0.10, 0.25], [1.0, 0.0, 0.0], triangulate=False) if amr_src else None
    amr_slice_z = _make_plane_slice("AMR_Cells_Slice_Z", amr_src, [0.13, 0.10, SLICE_Z_MM], [0.0, 0.0, 1.0], triangulate=False) if amr_src else None
    sbf_slice_x = _make_plane_slice("DryRun_Octree_Slice_X", sbf_src, [SLICE_X_MM, 0.10, 0.25], [1.0, 0.0, 0.0], triangulate=False) if sbf_src else None

    layout, view_tl, view_tr, view_bl, view_br = _create_quad_views("BarbMicroAMR Mesh Check")

    # 1. Top-Left: Local AMR cells at X = SLICE_X_MM + STL contour
    if amr_slice_x is not None:
        disp_tl = Show(amr_slice_x, view_tl)
        _safe_set(disp_tl, "Representation", "Surface With Edges")
        _safe_set(disp_tl, "EdgeColor", [0.15, 0.15, 0.15])
        ColorBy(disp_tl, ("CELLS", "velocity"))
        vel_lut = GetColorTransferFunction("velocity")
        _safe_set(vel_lut, "VectorMode", "Magnitude")
        _apply_preset(vel_lut, ["Turbo", "Viridis (matplotlib)", "Plasma (matplotlib)"])
        disp_tl.RescaleTransferFunctionToDataRange(True, False)
        disp_tl.SetScalarBarVisibility(view_tl, True)
    _style_stl_contour(stl_slice_x, view_tl)
    view_tl.CameraPosition = [-0.50, 0.10, 0.25]
    view_tl.CameraFocalPoint = [SLICE_X_MM, 0.10, 0.25]
    view_tl.CameraViewUp = [0.0, 0.0, 1.0]
    view_tl.ResetCamera()

    # 2. Top-Right: Local AMR cells at Z = SLICE_Z_MM (gap plane) + STL contour
    if amr_slice_z is not None:
        disp_tr = Show(amr_slice_z, view_tr)
        _safe_set(disp_tr, "Representation", "Surface With Edges")
        _safe_set(disp_tr, "EdgeColor", [0.15, 0.15, 0.15])
        ColorBy(disp_tr, ("CELLS", "velocity"))
        disp_tr.RescaleTransferFunctionToDataRange(True, False)
        disp_tr.SetScalarBarVisibility(view_tr, True)
    _style_stl_contour(stl_slice_z, view_tr)
    view_tr.CameraPosition = [0.13, 0.10, 1.00]
    view_tr.CameraFocalPoint = [0.13, 0.10, SLICE_Z_MM]
    view_tr.CameraViewUp = [0.0, 1.0, 0.0]
    view_tr.ResetCamera()

    # 3. Bottom-Left: 3D Overview (BarbSTL + Local Domain Blocks colored by Level)
    if stl_src is not None:
        disp_stl3d = Show(stl_src, view_bl)
        _safe_set(disp_stl3d, "Representation", "Surface")
        _safe_set(disp_stl3d, "DiffuseColor", [0.78, 0.80, 0.84])
        _safe_set(disp_stl3d, "Opacity", 0.35)
    if dom_src is not None:
        disp_dom = Show(dom_src, view_bl)
        _safe_set(disp_dom, "Representation", "Wireframe")
        _safe_set(disp_dom, "LineWidth", 1.5)
        ColorBy(disp_dom, ("CELLS", "Level"))
        lvl_lut = GetColorTransferFunction("Level")
        _apply_preset(lvl_lut, ["Cool to Warm", "Blue to Red Rainbow"])
        _safe_set(lvl_lut, "Discretize", 1)
        _safe_set(lvl_lut, "NumberOfTableValues", 4)
        disp_dom.RescaleTransferFunctionToDataRange(True, False)
        disp_dom.SetScalarBarVisibility(view_bl, True)
    view_bl.CameraPosition = [0.75, -0.45, 0.55]
    view_bl.CameraFocalPoint = [0.13, 0.10, 0.25]
    view_bl.CameraViewUp = [0.0, 0.0, 1.0]
    view_bl.ResetCamera()

    # 4. Bottom-Right: 0.25 um Dry-Run SetupBlockForest octree slice at X = SLICE_X_MM + STL contour
    if sbf_slice_x is not None:
        disp_br = Show(sbf_slice_x, view_br)
        _safe_set(disp_br, "Representation", "Surface With Edges")
        _safe_set(disp_br, "EdgeColor", [0.10, 0.10, 0.10])
        ColorBy(disp_br, ("CELLS", "level"))
        sbf_lut = GetColorTransferFunction("level")
        _apply_preset(sbf_lut, ["Cool to Warm", "Blue to Red Rainbow"])
        _safe_set(sbf_lut, "Discretize", 1)
        _safe_set(sbf_lut, "NumberOfTableValues", 4)
        disp_br.RescaleTransferFunctionToDataRange(True, False)
        disp_br.SetScalarBarVisibility(view_br, True)
    elif dom_src is not None:
        dom_slice_x = _make_plane_slice("Local_Blocks_Slice_X", dom_src, [SLICE_X_MM, 0.10, 0.25], [1.0, 0.0, 0.0], triangulate=False)
        disp_br = Show(dom_slice_x, view_br)
        _safe_set(disp_br, "Representation", "Surface With Edges")
        ColorBy(disp_br, ("CELLS", "Level"))
        disp_br.RescaleTransferFunctionToDataRange(True, False)
        disp_br.SetScalarBarVisibility(view_br, True)
    _style_stl_contour(stl_slice_x, view_br)
    view_br.CameraPosition = [-0.50, 0.10, 0.25]
    view_br.CameraFocalPoint = [SLICE_X_MM, 0.10, 0.25]
    view_br.CameraViewUp = [0.0, 0.0, 1.0]
    view_br.ResetCamera()

    SetActiveView(view_tl)
    RenderAllViews()
    print(f"Done. Slices at X={SLICE_X_MM} mm and Z={SLICE_Z_MM} mm.")
    print("Tip: In Top-Left / Top-Right, switch ColorBy between 'velocity', 'density', and 'flag'; in Bottom-Left / Bottom-Right, inspect 'Level' / 'level' vs 'Process' / 'process'.")


if __name__ == "__main__":
    main()
else:
    # ParaView GUI executes imported macros at module import time or calls top-level statements
    main()
