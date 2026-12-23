#!/usr/bin/env python3
"""Unreal Engine 5 (5.3 / 5.4 / 5.5) one-click StormEye_V2 scene assembler.

Run inside Unreal Engine via:
    Tools -> Execute Python Script -> D:/StormEye_V2/deliver/ue5_import_storm.py

Or validate configuration, coordinate conversions, VDB/USD discovery, lightning
pulse tables, and CVars outside Unreal Engine with standard Python:
    python ue5_import_storm.py --dry-run

Coordinate System & Unit Conversion (Blender -> Unreal Engine 5)
----------------------------------------------------------------
1. Blender World: Right-Handed, Z-up, 1 unit = 1 meter (m).
     +X = East (right), +Y = North (camera look direction), +Z = Up.
2. UE5 World: Left-Handed, Z-up, 1 unit = 1 centimeter (cm).
   Standard USD / FBX import reflects across the XZ plane (flips Y) and scales
   meters to centimeters (x100):
       X_ue =  X_b * 100.0
       Y_ue = -Y_b * 100.0
       Z_ue =  Z_b * 100.0
   Consequently, Storm_Root at Blender (376, 3760, 0) m maps to UE5
   (37600, -376000, 0) cm.
3. OpenVDB / SparseVolumeTexture Axis & Scale:
   storm_field.py / Houdini authors the 4 VDB grids in Y-up normalized storm
   units where 1 VDB unit = 235 m in Blender (Storm_Root scale = 235). Because
   UE5 treats raw VDB grid units as 1 cm, Storm_Root scales by 235 * 100 = 23500.
   In Blender right-handed space, Storm_Root rotates by Rx_rh(+(90 + tilt)) so
   VDB +Y (altitude) maps to +Z_b and VDB +Z (storm front) maps to -Y_b (toward
   the roadside camera at origin).
   Algebraic handedness note:
     Let F = diag(1, -1, 1) be the Blender -> UE5 Y-axis flip matrix.
     In UE5 left-handed FRotator(roll, pitch, yaw), Roll = +90 deg rotates
     local +Y -> -Z and +Z -> +Y (clockwise looking down +X), which satisfies
     the exact identity:
         F @ Rx_rh(theta) == Rx_lh(+theta) @ F
     Therefore, Storm_Root carries RotX (Roll) = +(90 + tilt) deg = +90 deg.
     IMPORTANT: UE5 5.3-5.5 HeterogeneousVolume raymarching breaks bounding-box
     winding/culling under negative Actor scale, so Storm_Root MUST keep
     positive uniform scale (23500, 23500, 23500). If your VDB importer does not
     flip Y on import (volume appears inverted under Roll = +90), mirror inside
     the Volume Material SVT UVs or set Roll = -90 deg rather than setting a
     negative Actor scale.
4. Lightning World Placement (Sheet_1..3):
   Each storm.json lightning event gives a local VDB coordinate inside
   Storm_Root. We evaluate Blender world space first:
       P_b = T_b + scale * Rx_rh(90 + tilt) @ P_local
   and then apply the exact Blender -> UE5 Y-flip & cm conversion:
       P_ue = (P_b.x * 100, -P_b.y * 100, P_b.z * 100)
   PointLights are placed directly in UE5 world space (NOT parented under the
   23500x scaled Storm_Root, which would inflate attenuation/source radius).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import unreal  # type: ignore
except ImportError:  # Running outside UE5 Editor (--dry-run / CLI validation)
    unreal = None


METERS_TO_CM = 100.0
DEFAULT_CONTENT_ROOT = "/Game/StormEye_V2"
DEFAULT_USD_NAME = "StormEye_V2_foreground.usd"
DEFAULT_LAYER_ORDER = ("mothership", "rain_shaft", "upper_canopy", "scud")

# Matches build_blender.py L358-363:
#   sheet = light(f'Sheet_{i+1}', transform @ Vector(event['local']), 0, (0.65, 0.86, 1), 330)
#   lamp.energy = 2.8 * event['watts'] * pulse[j]
LIGHTNING_COLOR_RGB = (0.65, 0.86, 1.0)
LIGHTNING_SOURCE_RADIUS_M = 330.0
LIGHTNING_ATTENUATION_RADIUS_CM = 450000.0  # 4.5 km coverage across the 6 km supercell
LIGHTNING_ENERGY_MULTIPLIER = 2.8

# Production Console Variables for a 6+ km supercell in UE5.3 / 5.4 / 5.5.
# Storm core sits 3.78 km from camera and spans ~7.5 km across upper_canopy,
# so MaxTraceDistance = 1200000 cm (12 km) prevents far-edge raymarch clipping.
SUPERCELL_CVARS: Dict[str, str] = {
    "r.HeterogeneousVolumes.MaxTraceDistance": "1200000",
    "r.HeterogeneousVolumes.StepSize": "1200",  # 12 m viewport step; drop to 400-600 for MRQ finals
    "r.HeterogeneousVolumes.MaxStepCount": "512",
    "r.HeterogeneousVolumes.Shadows": "1",
    "r.HeterogeneousVolumes.Shadows.Resolution": "1024",
    "r.HeterogeneousVolumes.Shadows.StepSize": "2400",
    "r.HeterogeneousVolumes.Shadows.MaxSampleCount": "64",
    "r.HeterogeneousVolumes.LightingCache.DownsampleFactor": "4",
    "r.HeterogeneousVolumes.DirectionalLight.StepSize": "2400",
    "r.HeterogeneousVolumes.HardwareRayTracing": "0",
    "r.SparseVolumeTexture.Streaming.PrefetchPercentage": "100",
}


Vec3 = Tuple[float, float, float]


@dataclass(frozen=True)
class TransformPlan:
    location_cm: Vec3
    rotation_rpy_deg: Vec3  # (roll_x, pitch_y, yaw_z) matching unreal.Rotator(roll=, pitch=, yaw=)
    scale: Vec3


@dataclass(frozen=True)
class LayerPlan:
    name: str
    vdb_first_frame: Path
    vdb_exists: bool
    vdb_frame_count: int
    svt_asset_name: str
    svt_package_path: str
    material_instance_name: str
    albedo: Vec3
    extinction_per_m: float
    extinction_per_cm: float
    anisotropy: float


@dataclass(frozen=True)
class LightningPlan:
    name: str
    start_frame: int
    pulse: Tuple[float, ...]
    watts: float
    local_vdb: Vec3
    blender_world_m: Vec3
    ue5_world_cm: Vec3
    color_rgb: Vec3
    source_radius_cm: float
    attenuation_radius_cm: float
    keyframes: Tuple[Tuple[int, float], ...]  # (frame_number, intensity_lumens)


@dataclass(frozen=True)
class AssemblyPlan:
    deliver_dir: Path
    manifest_path: Optional[Path]
    storm_json_path: Path
    content_root: str
    fps: int
    frames: int
    usd_path: Path
    usd_exists: bool
    storm_root: TransformPlan
    layers: Tuple[LayerPlan, ...]
    lightning: Tuple[LightningPlan, ...]
    cvars: Dict[str, str] = field(default_factory=dict)
    warnings: Tuple[str, ...] = field(default_factory=tuple)


# ---------------------------------------------------------------------------
# Coordinate Conversion Helpers (Blender Right-Handed m -> UE5 Left-Handed cm)
# ---------------------------------------------------------------------------


def blender_pos_to_ue5(pos_m: Sequence[float]) -> Vec3:
    """Convert Blender world meters (RH Z-up) to UE5 world cm (LH Z-up, Y flipped)."""
    return (
        float(pos_m[0]) * METERS_TO_CM,
        -float(pos_m[1]) * METERS_TO_CM,
        float(pos_m[2]) * METERS_TO_CM,
    )


def storm_local_to_blender_world(
    local_vdb: Sequence[float],
    storm_loc_m: Sequence[float],
    storm_scale: float,
    storm_tilt_deg: float = 0.0,
) -> Vec3:
    """Evaluate Blender `Storm_Root.matrix_world @ Vector(local_vdb)` in meters.

    Matches build_blender.py:
        M_b = T(storm_loc_m) @ Rx_rh(90 + tilt) @ S(storm_scale)
    For right-handed Rx(theta):
        x' = x
        y' = y * cos(theta) - z * sin(theta)
        z' = y * sin(theta) + z * cos(theta)
    At tilt = 0 (theta = 90 deg): (x, y, z) -> (x, -z, y).
    """
    x, y, z = float(local_vdb[0]), float(local_vdb[1]), float(local_vdb[2])
    if float(storm_tilt_deg) == 0.0:
        c, s = 0.0, 1.0
    else:
        theta = math.radians(90.0 + float(storm_tilt_deg))
        c, s = math.cos(theta), math.sin(theta)
    rx = x * storm_scale
    ry = (y * c - z * s) * storm_scale
    rz = (y * s + z * c) * storm_scale
    return (
        float(storm_loc_m[0]) + rx,
        float(storm_loc_m[1]) + ry,
        float(storm_loc_m[2]) + rz,
    )


def compute_storm_root_transform(storm_cfg: Dict[str, Any]) -> TransformPlan:
    """Compute UE5 Storm_Root TransformPlan from storm.json['storm']."""
    loc_m = storm_cfg["location"]
    scale_m = float(storm_cfg["scale"])
    tilt_deg = float(storm_cfg.get("tilt", 0.0))
    ue_scale = scale_m * METERS_TO_CM
    return TransformPlan(
        location_cm=blender_pos_to_ue5(loc_m),
        rotation_rpy_deg=(90.0 + tilt_deg, 0.0, 0.0),
        scale=(ue_scale, ue_scale, ue_scale),
    )


def build_lightning_keyframes(
    start_frame: int,
    pulse: Sequence[float],
    watts: float,
    total_frames: int,
    intensity_scale: float = 1.0,
) -> Tuple[Tuple[int, float], ...]:
    """Generate frame-accurate (frame, intensity) pairs for a lightning burst.

    Mirrors build_blender.py L361-364 (`2.8 * watts * pulse[j]`) and explicitly
    brackets the pulse with 0.0 keys so Sequencer LINEAR interpolation holds
    strictly zero outside the active lightning frames.
    """
    peak_base = LIGHTNING_ENERGY_MULTIPLIER * float(watts) * float(intensity_scale)
    keys: Dict[int, float] = {1: 0.0, int(total_frames): 0.0}
    if start_frame > 1:
        keys[start_frame - 1] = 0.0
    for idx, amp in enumerate(pulse):
        frame = start_frame + idx
        if 1 <= frame <= total_frames:
            keys[frame] = round(peak_base * float(amp), 3)
    end_after = start_frame + len(pulse)
    if end_after <= total_frames:
        keys[end_after] = 0.0
    return tuple(sorted(keys.items()))


# ---------------------------------------------------------------------------
# Manifest & storm.json Discovery / Validation
# ---------------------------------------------------------------------------


def _default_deliver_dir() -> Path:
    if "__file__" in globals():
        return Path(__file__).resolve().parent
    fallback = Path(r"D:\StormEye_V2\deliver")
    return fallback if fallback.is_dir() else Path.cwd()


def _resolve_path(raw: str, base_dir: Path) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (base_dir / p).resolve()


def _extract_usd_path(manifest: Dict[str, Any], base_dir: Path) -> Path:
    candidates: List[Any] = [
        manifest.get("usd"),
        manifest.get("foreground_usd"),
        manifest.get("usd_path"),
    ]
    for nested_key in ("foreground", "assets"):
        nested = manifest.get(nested_key)
        if isinstance(nested, dict):
            candidates.extend(
                nested.get(k) for k in ("usd", "path", "file", "foreground_usd")
            )
    for item in candidates:
        if isinstance(item, str) and item.strip():
            return _resolve_path(item.strip(), base_dir)
        if isinstance(item, dict):
            for k in ("path", "file", "usd"):
                val = item.get(k)
                if isinstance(val, str) and val.strip():
                    return _resolve_path(val.strip(), base_dir)
    return (base_dir / DEFAULT_USD_NAME).resolve()


def _extract_layer_vdb(
    layer_name: str, manifest: Dict[str, Any], deliver_dir: Path, manifest_dir: Path
) -> Tuple[Path, int]:
    """Resolve the first .vdb frame and frame count for a layer."""
    sources: List[Any] = []
    for key in ("vdb_sequences", "vdbs", "volumes", "layers"):
        block = manifest.get(key)
        if isinstance(block, dict) and layer_name in block:
            sources.append(block[layer_name])
    assets = manifest.get("assets")
    if isinstance(assets, dict):
        for key in ("vdb_sequences", "vdbs", "volumes", "layers"):
            block = assets.get(key)
            if isinstance(block, dict) and layer_name in block:
                sources.append(block[layer_name])

    first_path: Optional[Path] = None
    for entry in sources:
        if isinstance(entry, str) and entry.strip():
            cand = _resolve_path(entry.strip(), manifest_dir)
            if cand.is_dir():
                vdbs = sorted(cand.glob("*.vdb"))
                first_path = vdbs[0] if vdbs else cand / f"{layer_name}.0001.vdb"
            else:
                first_path = cand
            break
        if isinstance(entry, list) and entry:
            first_path = _resolve_path(str(sorted(entry)[0]), manifest_dir)
            break
        if isinstance(entry, dict):
            for k in ("first_frame", "first_vdb", "path", "file", "vdb"):
                val = entry.get(k)
                if isinstance(val, str) and val.strip():
                    first_path = _resolve_path(val.strip(), manifest_dir)
                    break
            if first_path is None and isinstance(entry.get("files"), list) and entry["files"]:
                first_path = _resolve_path(str(sorted(entry["files"])[0]), manifest_dir)
            if first_path is None and isinstance(entry.get("dir"), str):
                d = _resolve_path(entry["dir"], manifest_dir)
                vdbs = sorted(d.glob("*.vdb"))
                first_path = vdbs[0] if vdbs else d / f"{layer_name}.0001.vdb"
            if first_path is not None:
                break

    if first_path is None:
        layer_dir = deliver_dir / "vdb" / layer_name
        vdbs = sorted(layer_dir.glob("*.vdb")) if layer_dir.is_dir() else []
        first_path = vdbs[0].resolve() if vdbs else (layer_dir / f"{layer_name}.0001.vdb").resolve()

    frame_count = len(sorted(first_path.parent.glob("*.vdb"))) if first_path.parent.is_dir() else 0
    return first_path, frame_count


def load_assembly_plan(
    deliver_dir: Optional[Path] = None,
    manifest_path: Optional[Path] = None,
    storm_json_path: Optional[Path] = None,
    content_root: str = DEFAULT_CONTENT_ROOT,
    intensity_scale: float = 1.0,
) -> AssemblyPlan:
    """Load ue5_storm_manifest.json + storm.json and compute the full UE5 plan."""
    base_dir = (deliver_dir or _default_deliver_dir()).resolve()
    warnings: List[str] = []

    resolved_manifest = (
        manifest_path.resolve()
        if manifest_path is not None
        else (base_dir / "ue5_storm_manifest.json").resolve()
    )
    manifest: Dict[str, Any] = {}
    used_manifest: Optional[Path] = None
    if resolved_manifest.is_file():
        manifest = json.loads(resolved_manifest.read_text(encoding="utf-8"))
        used_manifest = resolved_manifest
    else:
        warnings.append(
            f"Manifest not found ({resolved_manifest}); falling back to storm.json + deliver/ layout."
        )

    if storm_json_path is not None:
        resolved_storm = storm_json_path.resolve()
    else:
        manifest_storm = manifest.get("storm_json")
        candidates = []
        if isinstance(manifest_storm, str) and manifest_storm.strip():
            candidates.append(_resolve_path(manifest_storm.strip(), resolved_manifest.parent))
        candidates.extend([base_dir / "storm.json", base_dir.parent / "storm.json"])
        resolved_storm = next((p.resolve() for p in candidates if p.is_file()), candidates[-1].resolve())

    if not resolved_storm.is_file():
        raise FileNotFoundError(f"Required storm.json not found: {resolved_storm}")
    storm_doc = json.loads(resolved_storm.read_text(encoding="utf-8"))

    fps = int(manifest.get("fps", storm_doc.get("fps", 24)))
    frames = int(manifest.get("frames", storm_doc.get("frames", 144)))
    eff_content_root = str(manifest.get("content_root", content_root)).rstrip("/")

    # Storm_Root transform (Blender meters -> UE5 cm + Y flip + RotX=+90)
    storm_cfg = dict(storm_doc["storm"])
    if isinstance(manifest.get("storm"), dict):
        storm_cfg.update(manifest["storm"])
    storm_root = compute_storm_root_transform(storm_cfg)
    storm_scale = float(storm_cfg["scale"])
    storm_tilt = float(storm_cfg.get("tilt", 0.0))

    # Optional explicit UE5 override in manifest['storm_root']
    if isinstance(manifest.get("storm_root"), dict):
        sr = manifest["storm_root"]
        loc = tuple(float(v) for v in sr["location_cm"]) if "location_cm" in sr else storm_root.location_cm
        rot = (
            tuple(float(v) for v in sr["rotation_rpy_deg"])
            if "rotation_rpy_deg" in sr
            else storm_root.rotation_rpy_deg
        )
        scl = tuple(float(v) for v in sr["scale"]) if "scale" in sr else storm_root.scale
        storm_root = TransformPlan(location_cm=loc, rotation_rpy_deg=rot, scale=scl)

    # Foreground USD
    manifest_dir = used_manifest.parent if used_manifest else base_dir
    usd_path = _extract_usd_path(manifest, manifest_dir)
    usd_exists = usd_path.is_file()
    if not usd_exists:
        warnings.append(f"Foreground USD not found yet: {usd_path} (run export_ue5.py first).")

    # 4 VDB Layers
    layers_cfg = storm_doc["layers"]
    layer_names = [n for n in DEFAULT_LAYER_ORDER if n in layers_cfg] + [
        n for n in layers_cfg if n not in DEFAULT_LAYER_ORDER
    ]
    layer_plans: List[LayerPlan] = []
    for name in layer_names:
        spec = layers_cfg[name]
        vdb_first, vdb_count = _extract_layer_vdb(name, manifest, base_dir, manifest_dir)
        vdb_exists = vdb_first.is_file()
        if not vdb_exists:
            warnings.append(f"VDB first frame missing for '{name}': {vdb_first}")
        elif vdb_count < frames:
            warnings.append(
                f"Layer '{name}' has {vdb_count} local VDB frame(s) on disk (expected {frames} for full animation)."
            )
        ext_m = float(spec["extinction"]) / storm_scale
        ext_cm = ext_m / METERS_TO_CM  # Beer-Lambert unit conversion: 1/m -> 1/cm
        albedo = tuple(float(c) for c in spec["albedo"][:3])
        layer_plans.append(
            LayerPlan(
                name=name,
                vdb_first_frame=vdb_first,
                vdb_exists=vdb_exists,
                vdb_frame_count=vdb_count,
                svt_asset_name=f"SVT_{name}",
                svt_package_path=f"{eff_content_root}/Volumes",
                material_instance_name=f"MI_Storm_{name}",
                albedo=albedo,
                extinction_per_m=ext_m,
                extinction_per_cm=ext_cm,
                anisotropy=float(spec.get("g", 0.25)),
            )
        )

    # 3 Lightning Sheet PointLights
    lightning_src = manifest.get("lightning", storm_doc.get("lightning", []))
    lightning_plans: List[LightningPlan] = []
    for idx, ev in enumerate(lightning_src, start=1):
        local_vdb = (float(ev["local"][0]), float(ev["local"][1]), float(ev["local"][2]))
        bl_world = storm_local_to_blender_world(
            local_vdb, storm_cfg["location"], storm_scale, storm_tilt
        )
        ue_world = blender_pos_to_ue5(bl_world)
        start_f = int(ev["start"])
        pulse = tuple(float(v) for v in ev["pulse"])
        watts = float(ev["watts"])
        keyframes = build_lightning_keyframes(
            start_f, pulse, watts, frames, intensity_scale=intensity_scale
        )
        lightning_plans.append(
            LightningPlan(
                name=f"Sheet_{idx}",
                start_frame=start_f,
                pulse=pulse,
                watts=watts,
                local_vdb=local_vdb,
                blender_world_m=bl_world,
                ue5_world_cm=ue_world,
                color_rgb=LIGHTNING_COLOR_RGB,
                source_radius_cm=LIGHTNING_SOURCE_RADIUS_M * METERS_TO_CM,
                attenuation_radius_cm=LIGHTNING_ATTENUATION_RADIUS_CM,
                keyframes=keyframes,
            )
        )

    cvars = dict(SUPERCELL_CVARS)
    if isinstance(manifest.get("cvars"), dict):
        for k, v in manifest["cvars"].items():
            cvars[str(k)] = str(v)

    plan = AssemblyPlan(
        deliver_dir=base_dir,
        manifest_path=used_manifest,
        storm_json_path=resolved_storm,
        content_root=eff_content_root,
        fps=fps,
        frames=frames,
        usd_path=usd_path,
        usd_exists=usd_exists,
        storm_root=storm_root,
        layers=tuple(layer_plans),
        lightning=tuple(lightning_plans),
        cvars=cvars,
        warnings=tuple(warnings),
    )
    verify_plan_invariants(plan)
    return plan


def verify_plan_invariants(plan: AssemblyPlan) -> None:
    """Self-check core physical and structural invariants before executing in UE5."""
    assert plan.fps > 0 and plan.frames > 0, "Invalid timeline fps/frames"
    assert all(s > 0.0 for s in plan.storm_root.scale), (
        "Storm_Root scale must remain strictly positive for UE5 HeterogeneousVolume"
    )
    assert len(plan.layers) >= 4, f"Expected 4 storm VDB layers, got {len(plan.layers)}"
    assert len(plan.lightning) >= 1, "Expected lightning events in storm.json"
    for lp in plan.lightning:
        assert lp.ue5_world_cm[2] > 0.0, f"{lp.name} must be above ground (+Z_ue)"
        assert all(val >= 0.0 for _, val in lp.keyframes), f"{lp.name} has negative intensity"
    max_dist = float(plan.cvars["r.HeterogeneousVolumes.MaxTraceDistance"])
    assert max_dist >= 1200000.0, "MaxTraceDistance must be >= 1200000 cm for 6 km supercell"


# ---------------------------------------------------------------------------
# Unreal Engine 5 Editor Automation (runs when `unreal` module is available)
# ---------------------------------------------------------------------------


def _log(msg: str, level: str = "info") -> None:
    prefix = "[StormEye_V2 UE5]"
    if unreal is not None:
        if level == "error":
            unreal.log_error(f"{prefix} {msg}")
        elif level == "warn":
            unreal.log_warning(f"{prefix} {msg}")
        else:
            unreal.log(f"{prefix} {msg}")
    else:
        print(f"{prefix} [{level.upper()}] {msg}")


def _get_editor_world() -> Any:
    if hasattr(unreal, "UnrealEditorSubsystem"):
        subsys = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem)
        if subsys:
            return subsys.get_editor_world()
    return unreal.EditorLevelLibrary.get_editor_world()


def _get_actor_subsystem() -> Any:
    if hasattr(unreal, "EditorActorSubsystem"):
        return unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    return None


def _get_all_level_actors() -> List[Any]:
    subsys = _get_actor_subsystem()
    if subsys is not None:
        return list(subsys.get_all_level_actors())
    return list(unreal.EditorLevelLibrary.get_all_level_actors())


def _destroy_existing_actor_by_label(label: str) -> None:
    subsys = _get_actor_subsystem()
    for actor in _get_all_level_actors():
        if actor and actor.get_actor_label() == label:
            if subsys is not None:
                subsys.destroy_actor(actor)
            else:
                unreal.EditorLevelLibrary.destroy_actor(actor)


def _spawn_actor(actor_class: Any, location: Vec3, rotation_rpy: Vec3, label: str, folder: str) -> Any:
    """Spawn an actor idempotently (replacing any prior actor with the same label)."""
    _destroy_existing_actor_by_label(label)
    loc = unreal.Vector(*location)
    # Always pass keyword args to unreal.Rotator to avoid C++ (Pitch,Yaw,Roll) vs Python (Roll,Pitch,Yaw) traps.
    rot = unreal.Rotator(roll=rotation_rpy[0], pitch=rotation_rpy[1], yaw=rotation_rpy[2])
    subsys = _get_actor_subsystem()
    if subsys is not None:
        actor = subsys.spawn_actor_from_class(actor_class, loc, rot)
    else:
        actor = unreal.EditorLevelLibrary.spawn_actor_from_class(actor_class, loc, rot)
    if actor is None:
        raise RuntimeError(f"Failed to spawn actor '{label}' of class {actor_class}")
    actor.set_actor_label(label)
    actor.set_folder_path(folder)
    return actor


def _set_prop_safe(obj: Any, prop: str, value: Any) -> bool:
    try:
        obj.set_editor_property(prop, value)
        return True
    except Exception:
        return False


def inject_supercell_cvars(cvars: Dict[str, str]) -> None:
    """Apply 6 km supercell HeterogeneousVolume / SVT console variables."""
    world = _get_editor_world()
    for name, value in cvars.items():
        cmd = f"{name} {value}"
        unreal.SystemLibrary.execute_console_command(world, cmd)
        _log(f"CVar applied: {cmd}")


def import_usd_foreground(plan: AssemblyPlan) -> List[str]:
    """Import StormEye_V2_foreground.usd via unreal.AssetToolsHelpers."""
    if not plan.usd_exists:
        _log(f"Skipping USD import (file missing): {plan.usd_path}", level="warn")
        return []

    dest_path = f"{plan.content_root}/Foreground"
    task = unreal.AssetImportTask()
    task.set_editor_property("filename", str(plan.usd_path))
    task.set_editor_property("destination_path", dest_path)
    task.set_editor_property("destination_name", plan.usd_path.stem)
    task.set_editor_property("automated", True)
    task.set_editor_property("replace_existing", True)
    task.set_editor_property("save", True)

    if hasattr(unreal, "UsdStageImportOptions"):
        opts = unreal.UsdStageImportOptions()
        for prop, val in (
            ("import_actors", True),
            ("import_geometry", True),
            ("import_materials", True),
            ("import_cameras", True),
            ("import_lights", True),
        ):
            _set_prop_safe(opts, prop, val)
        task.set_editor_property("options", opts)

    asset_tools = unreal.AssetToolsHelpers.get_asset_tools()
    asset_tools.import_asset_tasks([task])
    imported = list(task.get_editor_property("imported_object_paths") or [])
    _log(f"Imported USD '{plan.usd_path.name}' -> {dest_path} ({len(imported)} asset(s))")
    return imported


def import_vdb_svt_sequences(plan: AssemblyPlan) -> Dict[str, Any]:
    """Import the 4 OpenVDB sequences as SparseVolumeTexture assets."""
    asset_tools = unreal.AssetToolsHelpers.get_asset_tools()
    tasks: List[Tuple[LayerPlan, Any]] = []
    svt_assets: Dict[str, Any] = {}

    for layer in plan.layers:
        asset_object_path = f"{layer.svt_package_path}/{layer.svt_asset_name}"
        if not layer.vdb_exists:
            existing = unreal.EditorAssetLibrary.load_asset(asset_object_path)
            if existing is not None:
                svt_assets[layer.name] = existing
                _log(f"Reusing existing SVT for '{layer.name}': {asset_object_path}")
            else:
                _log(f"Skipping VDB import for '{layer.name}' (missing): {layer.vdb_first_frame}", level="warn")
            continue

        task = unreal.AssetImportTask()
        task.set_editor_property("filename", str(layer.vdb_first_frame))
        task.set_editor_property("destination_path", layer.svt_package_path)
        task.set_editor_property("destination_name", layer.svt_asset_name)
        task.set_editor_property("automated", True)
        task.set_editor_property("replace_existing", True)
        task.set_editor_property("save", True)
        if hasattr(unreal, "SparseVolumeTextureFactory"):
            task.set_editor_property("factory", unreal.SparseVolumeTextureFactory())
        tasks.append((layer, task))

    if tasks:
        asset_tools.import_asset_tasks([t for _, t in tasks])
        for layer, task in tasks:
            imported_paths = list(task.get_editor_property("imported_object_paths") or [])
            target_path = imported_paths[0] if imported_paths else f"{layer.svt_package_path}/{layer.svt_asset_name}"
            asset = unreal.EditorAssetLibrary.load_asset(target_path)
            if asset is not None:
                svt_assets[layer.name] = asset
                _log(f"Imported SVT '{layer.name}' ({layer.vdb_frame_count} local VDB frame(s)) -> {target_path}")
            else:
                _log(f"SVT import produced no loadable asset for '{layer.name}' at {target_path}", level="warn")

    return svt_assets


def ensure_master_volume_material(content_root: str) -> Any:
    """Create (or load) the shared MD_Volume master material sampling DensitySVT."""
    mat_pkg = f"{content_root}/Materials"
    mat_name = "M_StormVolume_Master"
    mat_path = f"{mat_pkg}/{mat_name}"

    existing = unreal.EditorAssetLibrary.load_asset(mat_path)
    if existing is not None:
        return existing

    asset_tools = unreal.AssetToolsHelpers.get_asset_tools()
    mat = asset_tools.create_asset(mat_name, mat_pkg, unreal.Material, unreal.MaterialFactoryNew())
    mat.set_editor_property("material_domain", unreal.MaterialDomain.MD_VOLUME)
    mat.set_editor_property("blend_mode", unreal.BlendMode.BLEND_ADDITIVE)

    mel = unreal.MaterialEditingLibrary
    albedo_node = mel.create_material_expression(mat, unreal.MaterialExpressionVectorParameter, -420, -180)
    albedo_node.set_editor_property("parameter_name", "Albedo")
    albedo_node.set_editor_property("default_value", unreal.LinearColor(0.85, 0.85, 0.85, 1.0))
    # In UE5 MD_Volume domain, MP_BASE_COLOR is the Volume Albedo pin.
    mel.connect_material_property(albedo_node, "", unreal.MaterialProperty.MP_BASE_COLOR)

    ext_node = mel.create_material_expression(mat, unreal.MaterialExpressionScalarParameter, -420, 220)
    ext_node.set_editor_property("parameter_name", "ExtinctionScale")
    ext_node.set_editor_property("default_value", 0.001)

    if hasattr(unreal, "MaterialExpressionSparseVolumeTextureSampleParameter"):
        svt_node = mel.create_material_expression(
            mat, unreal.MaterialExpressionSparseVolumeTextureSampleParameter, -560, 20
        )
        svt_node.set_editor_property("parameter_name", "DensitySVT")
        mul_node = mel.create_material_expression(mat, unreal.MaterialExpressionMultiply, -200, 80)
        connected = False
        for pin_name in ("Attributes A", "RGBA", ""):
            if mel.connect_material_expressions(svt_node, pin_name, mul_node, "A"):
                connected = True
                break
        if not connected:
            _log("Could not auto-wire DensitySVT pin; connect Attributes A -> Multiply.A in M_StormVolume_Master.", level="warn")
        mel.connect_material_expressions(ext_node, "", mul_node, "B")
        # In UE5 MD_Volume domain, MP_SUBSURFACE_COLOR is the Volume Extinction pin.
        mel.connect_material_property(mul_node, "", unreal.MaterialProperty.MP_SUBSURFACE_COLOR)
    else:
        _log("MaterialExpressionSparseVolumeTextureSampleParameter unavailable in this UE build.", level="warn")
        mel.connect_material_property(ext_node, "", unreal.MaterialProperty.MP_SUBSURFACE_COLOR)

    mel.recompile_material(mat)
    unreal.EditorAssetLibrary.save_asset(mat_path)
    _log(f"Created master volume material: {mat_path}")
    return mat


def create_layer_material_instance(
    master_material: Any, layer: LayerPlan, svt_asset: Any, content_root: str
) -> Any:
    """Create/update a per-layer MaterialInstanceConstant bound to its SVT."""
    mat_pkg = f"{content_root}/Materials"
    mi_path = f"{mat_pkg}/{layer.material_instance_name}"
    mi = unreal.EditorAssetLibrary.load_asset(mi_path)
    if mi is None:
        asset_tools = unreal.AssetToolsHelpers.get_asset_tools()
        mi = asset_tools.create_asset(
            layer.material_instance_name,
            mat_pkg,
            unreal.MaterialInstanceConstant,
            unreal.MaterialInstanceConstantFactoryNew(),
        )

    mel = unreal.MaterialEditingLibrary
    mel.set_material_instance_parent(mi, master_material)
    mel.set_material_instance_vector_parameter_value(
        mi, "Albedo", unreal.LinearColor(layer.albedo[0], layer.albedo[1], layer.albedo[2], 1.0)
    )
    mel.set_material_instance_scalar_parameter_value(mi, "ExtinctionScale", layer.extinction_per_cm)
    if svt_asset is not None and hasattr(mel, "set_material_instance_sparse_volume_texture_parameter_value"):
        mel.set_material_instance_sparse_volume_texture_parameter_value(mi, "DensitySVT", svt_asset)
    mel.update_material_instance(mi)
    unreal.EditorAssetLibrary.save_asset(mi_path)
    return mi


def spawn_storm_root(plan: AssemblyPlan) -> Any:
    """Spawn Storm_Root empty transform locator at UE5 cm coordinates and 23500 scale."""
    # TargetPoint provides a built-in movable SceneComponent root (base unreal.Actor has no RootComponent).
    actor_cls = unreal.TargetPoint if hasattr(unreal, "TargetPoint") else unreal.Actor
    root = _spawn_actor(
        actor_cls,
        plan.storm_root.location_cm,
        plan.storm_root.rotation_rpy_deg,
        label="Storm_Root",
        folder="StormEye_V2",
    )
    if root.root_component is not None:
        _set_prop_safe(root.root_component, "mobility", unreal.ComponentMobility.MOVABLE)
    root.set_actor_scale3d(unreal.Vector(*plan.storm_root.scale))
    _set_prop_safe(root, "actor_hidden_in_game", True)
    _log(
        f"Spawned Storm_Root: loc={plan.storm_root.location_cm} cm, "
        f"rot(R,P,Y)={plan.storm_root.rotation_rpy_deg} deg, scale={plan.storm_root.scale}"
    )
    return root


def spawn_heterogeneous_volumes(
    plan: AssemblyPlan, storm_root: Any, svt_assets: Dict[str, Any]
) -> Dict[str, Any]:
    """Spawn 4 HeterogeneousVolume actors, attach to Storm_Root, and bind SVTs."""
    if not hasattr(unreal, "HeterogeneousVolume"):
        raise RuntimeError(
            "unreal.HeterogeneousVolume not available; enable Heterogeneous Volumes (UE 5.3+)."
        )

    master_mat = ensure_master_volume_material(plan.content_root)
    volume_actors: Dict[str, Any] = {}

    for layer in plan.layers:
        label = f"HV_{layer.name}"
        vol_actor = _spawn_actor(
            unreal.HeterogeneousVolume,
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            label=label,
            folder="StormEye_V2/Volumes",
        )
        comp = vol_actor.get_component_by_class(unreal.HeterogeneousVolumeComponent)
        if comp is not None:
            _set_prop_safe(comp, "mobility", unreal.ComponentMobility.MOVABLE)

        vol_actor.attach_to_actor(
            storm_root,
            unreal.Name(),
            unreal.AttachmentRule.KEEP_RELATIVE,
            unreal.AttachmentRule.KEEP_RELATIVE,
            unreal.AttachmentRule.KEEP_RELATIVE,
            False,
        )
        vol_actor.set_actor_relative_location(unreal.Vector(0.0, 0.0, 0.0), False, False)
        vol_actor.set_actor_relative_rotation(unreal.Rotator(roll=0.0, pitch=0.0, yaw=0.0), False, False)
        vol_actor.set_actor_relative_scale3d(unreal.Vector(1.0, 1.0, 1.0))

        svt = svt_assets.get(layer.name)
        mi = create_layer_material_instance(master_mat, layer, svt, plan.content_root)
        if comp is not None:
            comp.set_material(0, mi)
            _set_prop_safe(comp, "cast_shadow", True)
            _set_prop_safe(comp, "step_factor", 1.0)
            _set_prop_safe(comp, "shadow_step_factor", 2.0)
            _configure_volume_playback(comp, plan.fps, max(1, layer.vdb_frame_count or plan.frames))

        volume_actors[layer.name] = vol_actor
        _log(f"Attached {label} -> Storm_Root (SVT={'bound' if svt else 'placeholder'}, ext={layer.extinction_per_cm:.6f}/cm)")

    return volume_actors


def _configure_volume_playback(comp: Any, fps: int, frame_count: int) -> None:
    """Configure HeterogeneousVolumeComponent SVT playback safely across UE 5.3-5.5."""
    end_idx = max(0, frame_count - 1)
    for fn_name, arg in (
        ("set_start_frame", 0.0),
        ("set_end_frame", float(end_idx)),
        ("set_looping", True),
        ("set_playing", True),
    ):
        fn = getattr(comp, fn_name, None)
        if callable(fn):
            try:
                fn(arg)
            except Exception:
                pass
    set_fps = getattr(comp, "set_frame_rate", None)
    if callable(set_fps):
        try:
            set_fps(float(fps))
        except Exception:
            try:
                set_fps(unreal.FrameRate(numerator=int(fps), denominator=1))
            except Exception:
                pass


def spawn_lightning_lights(plan: AssemblyPlan) -> Dict[str, Any]:
    """Spawn Sheet_1..3 PointLights in UE5 world space for storm sheet lightning."""
    lights: Dict[str, Any] = {}
    for lp in plan.lightning:
        actor = _spawn_actor(
            unreal.PointLight,
            lp.ue5_world_cm,
            (0.0, 0.0, 0.0),
            label=lp.name,
            folder="StormEye_V2/Lightning",
        )
        comp = actor.get_component_by_class(unreal.PointLightComponent)
        if comp is not None:
            _set_prop_safe(comp, "mobility", unreal.ComponentMobility.MOVABLE)
            if hasattr(unreal, "LightUnits"):
                _set_prop_safe(comp, "intensity_units", unreal.LightUnits.LUMENS)
            _set_prop_safe(comp, "intensity", 0.0)
            _set_prop_safe(comp, "light_color", unreal.LinearColor(*lp.color_rgb, 1.0).to_fcolor(True))
            _set_prop_safe(comp, "source_radius", lp.source_radius_cm)
            _set_prop_safe(comp, "attenuation_radius", lp.attenuation_radius_cm)
            _set_prop_safe(comp, "use_inverse_squared_falloff", True)
            _set_prop_safe(comp, "volumetric_scattering_intensity", 1.0)
            _set_prop_safe(comp, "cast_volumetric_shadow", True)
        lights[lp.name] = actor
        _log(
            f"Spawned {lp.name}: UE5={tuple(round(v, 1) for v in lp.ue5_world_cm)} cm "
            f"(frames {lp.start_frame}..{lp.start_frame + len(lp.pulse) - 1}, peak={max(v for _, v in lp.keyframes):,.0f} lm)"
        )
    return lights


def apply_lightning_keyframes_to_sequence(
    level_sequence: Any,
    light_actors: Dict[str, Any],
    lightning_plans: Sequence[LightningPlan],
    fps: int = 24,
    total_frames: int = 144,
) -> Any:
    """Write Sheet_1..3 PointLightComponent.Intensity pulse keyframes into a LevelSequence.

    Can be called directly from the UE5 Python Console against any existing
    LevelSequence asset to re-apply or re-time storm.json lightning pulses.
    """
    level_sequence.set_display_rate(unreal.FrameRate(numerator=int(fps), denominator=1))
    level_sequence.set_playback_start(1)
    level_sequence.set_playback_end(int(total_frames) + 1)

    for lp in lightning_plans:
        actor = light_actors.get(lp.name)
        if actor is None:
            _log(f"Sequencer skip: light actor '{lp.name}' not found.", level="warn")
            continue
        comp = actor.get_component_by_class(unreal.PointLightComponent)
        if comp is None:
            continue

        actor_binding = level_sequence.add_possessable(actor)
        comp_binding = level_sequence.add_possessable(comp)
        if hasattr(comp_binding, "set_parent"):
            try:
                comp_binding.set_parent(actor_binding)
            except Exception:
                pass

        track = comp_binding.add_track(unreal.MovieSceneFloatTrack)
        track.set_property_name_and_path("Intensity", "Intensity")
        section = track.add_section()
        if hasattr(section, "set_start_frame_bounded"):
            section.set_start_frame_bounded(1)
            section.set_end_frame_bounded(int(total_frames) + 1)
        elif hasattr(section, "set_range"):
            section.set_range(1, int(total_frames) + 1)

        channels = list(section.get_all_channels() or [])
        if not channels:
            _log(f"No float channel created for {lp.name}.Intensity", level="warn")
            continue
        channel = channels[0]
        # LINEAR interpolation preserves frame-exact lightning flickers with zero cubic undershoot.
        linear_interp = (
            unreal.MovieSceneKeyInterpolation.LINEAR
            if hasattr(unreal, "MovieSceneKeyInterpolation")
            else None
        )
        for frame_num, intensity in lp.keyframes:
            key = channel.add_key(unreal.FrameNumber(int(frame_num)), float(intensity))
            if key is not None and linear_interp is not None:
                _set_prop_safe(key, "interpolation", linear_interp)
        _log(f"Keyframed {lp.name}.Intensity ({len(lp.keyframes)} keys) in {level_sequence.get_name()}")

    if hasattr(unreal, "LevelSequenceEditorBlueprintLibrary"):
        try:
            unreal.LevelSequenceEditorBlueprintLibrary.refresh_current_level_sequence()
        except Exception:
            pass
    return level_sequence


def create_lightning_level_sequence(
    plan: AssemblyPlan, light_actors: Dict[str, Any], sequence_name: str = "LS_StormEye_Lightning"
) -> Any:
    """Create (or update) a LevelSequence asset containing Sheet_1..3 lightning pulses."""
    if not hasattr(unreal, "LevelSequence"):
        _log("LevelSequence plugin unavailable; skipping Sequencer creation.", level="warn")
        return None

    seq_pkg = f"{plan.content_root}/Sequences"
    seq_path = f"{seq_pkg}/{sequence_name}"
    if unreal.EditorAssetLibrary.does_asset_exist(seq_path):
        unreal.EditorAssetLibrary.delete_asset(seq_path)
    asset_tools = unreal.AssetToolsHelpers.get_asset_tools()
    seq = asset_tools.create_asset(
        sequence_name, seq_pkg, unreal.LevelSequence, unreal.LevelSequenceFactoryNew()
    )
    apply_lightning_keyframes_to_sequence(seq, light_actors, plan.lightning, plan.fps, plan.frames)
    unreal.EditorAssetLibrary.save_asset(seq_path)
    return seq


def execute_ue5_assembly(plan: AssemblyPlan) -> None:
    """Run the full end-to-end UE5 import, actor assembly, Sequencer, and CVar pipeline."""
    if unreal is None:
        raise RuntimeError("execute_ue5_assembly requires Unreal Engine's `unreal` module.")

    _log(f"Starting StormEye_V2 assembly -> {plan.content_root} ({plan.frames}f @ {plan.fps} fps)")
    inject_supercell_cvars(plan.cvars)
    import_usd_foreground(plan)
    svt_assets = import_vdb_svt_sequences(plan)
    storm_root = spawn_storm_root(plan)
    spawn_heterogeneous_volumes(plan, storm_root, svt_assets)
    light_actors = spawn_lightning_lights(plan)
    create_lightning_level_sequence(plan, light_actors)
    _log("StormEye_V2 UE5 assembly complete.")


# ---------------------------------------------------------------------------
# Dry-Run Report & CLI Entrypoint
# ---------------------------------------------------------------------------


def print_dry_run_report(plan: AssemblyPlan) -> None:
    """Print a concise, human-readable verification report without UE5."""
    print("=== StormEye_V2 UE5 Import Plan (DRY-RUN) ===")
    print(f"Runtime     : {'UE5 Editor' if unreal is not None else 'Standalone Python (no unreal module)'}")
    print(f"storm.json  : {plan.storm_json_path}")
    print(f"Manifest    : {plan.manifest_path or '(not present - using storm.json fallback)'}")
    print(f"ContentRoot : {plan.content_root}")
    print(f"Timeline    : {plan.frames} frames @ {plan.fps} fps")
    print(f"USD Asset   : {plan.usd_path} [{'OK' if plan.usd_exists else 'MISSING'}]")
    print(
        f"Storm_Root  : loc_cm={plan.storm_root.location_cm}, "
        f"rot_rpy_deg={plan.storm_root.rotation_rpy_deg}, scale={plan.storm_root.scale}"
    )
    print("\n[VDB -> SparseVolumeTexture & HeterogeneousVolume Layers]")
    for lp in plan.layers:
        status = f"OK ({lp.vdb_frame_count} frame(s))" if lp.vdb_exists else "MISSING"
        print(
            f"  - {lp.name:13s} | {status:16s} | ext={lp.extinction_per_cm:.6f}/cm "
            f"| albedo={lp.albedo} | {lp.vdb_first_frame}"
        )
    print("\n[Lightning PointLights & Sequencer Pulse Keyframes]")
    for lt in plan.lightning:
        peak = max(v for _, v in lt.keyframes)
        end_f = lt.start_frame + len(lt.pulse) - 1
        print(
            f"  - {lt.name}: UE5={tuple(round(v, 1) for v in lt.ue5_world_cm)} cm | "
            f"frames {lt.start_frame}..{end_f} ({len(lt.keyframes)} keys, peak={peak:,.0f} lm)"
        )
    print("\n[Supercell CVars]")
    for k, v in plan.cvars.items():
        print(f"  {k} {v}")
    if plan.warnings:
        print("\n[Warnings]")
        for w in plan.warnings:
            print(f"  ! {w}")
    print("\nSelf-check invariants: PASS")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Assemble StormEye_V2 (USD + 4 OpenVDB SVTs + Lightning + CVars) in UE5."
    )
    parser.add_argument("--deliver-dir", type=Path, default=None, help="Directory holding deliver assets/manifest.")
    parser.add_argument("--manifest", type=Path, default=None, help="Path to ue5_storm_manifest.json.")
    parser.add_argument("--storm-json", type=Path, default=None, help="Path to storm.json.")
    parser.add_argument("--content-root", default=DEFAULT_CONTENT_ROOT, help="UE5 Content Browser root path.")
    parser.add_argument(
        "--intensity-scale",
        type=float,
        default=1.0,
        help="Global multiplier on lightning lumens (set 683.0 for physical W->lm calibration).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configs and print UE5 assembly plan without modifying the level.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    # parse_known_args ignores UE5 Editor launch flags passed in sys.argv.
    args, _ = build_arg_parser().parse_known_args(argv)
    plan = load_assembly_plan(
        deliver_dir=args.deliver_dir,
        manifest_path=args.manifest,
        storm_json_path=args.storm_json,
        content_root=args.content_root,
        intensity_scale=args.intensity_scale,
    )
    if args.dry_run or unreal is None:
        if not args.dry_run and unreal is None:
            _log("`unreal` module not detected; gracefully falling back to --dry-run report.", level="warn")
        print_dry_run_report(plan)
        return 0

    execute_ue5_assembly(plan)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
