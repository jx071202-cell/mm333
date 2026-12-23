"""Headless Blender 5.3 -> Unreal Engine 5 (5.3/5.4/5.5) bridge exporter.

Exports all foreground meshes (highway, shoulders, swale/prairie, shape-keyed grass,
utility poles, beveled catenary power lines converted in-memory to meshes, treeline),
the 144-frame Pedestrian camera, and Storm_Root reference empty to USD (primary) and
optional FBX (fallback), while excluding VOLUME objects so OpenVDB sequences stream
natively into UE5 as Sparse Volume Textures (SVT). Also emits ue5_storm_manifest.json.

Usage:
    blender -b StormEye_V2.blend --python export_ue5.py -- --out D:\\StormEye_V2\\work\\ue5_bridge
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import bpy
from mathutils import Vector

# Exact shader overrides authored in build_blender.py (not stored in storm.json).
LAYER_SHADER_SPEC = {
    "mothership": {
        "scattering_model": "dual_lobe_mie",
        "g_fwd": 0.74,
        "g_back": -0.12,
        "weight_fwd": 0.72,
        "weight_back": 0.28,
        "albedo_mode": "world_height_ramp",
        "albedo_height_ref_scale_mult": 4.5,
        "albedo_ramp": [
            {"stop": 0.18, "rgb": [0.76, 0.77, 0.79], "note": "dark_groove_base"},
            {"stop": 0.58, "rgb": [0.935, 0.94, 0.95], "note": "silver_shoulder_peak"},
            {"stop": 0.92, "rgb": [0.79, 0.805, 0.825], "note": "top_fade_to_upper_canopy"},
        ],
        "notes": "Nubis dual-lobe Mie phase; seamless bell-shaped height albedo.",
    },
    "upper_canopy": {
        "scattering_model": "dual_lobe_mie",
        "g_fwd": 0.70,
        "g_back": -0.15,
        "weight_fwd": 0.68,
        "weight_back": 0.32,
        "albedo_mode": "world_height_ramp",
        "albedo_height_ref_scale_mult": 9.5,
        "albedo_ramp": [
            {"stop": 0.40, "rgb": [0.79, 0.805, 0.825], "note": "meets_mothership_top"},
            {"stop": 0.86, "rgb": [0.71, 0.73, 0.76], "note": "brooding_canopy_top"},
        ],
        "notes": "Dual-lobe Mie phase fading upward into dark storm anvil.",
    },
    "rain_shaft": {
        "scattering_model": "single_lobe_hg",
        "g_fwd": 0.48,
        "g_back": None,
        "weight_fwd": 1.0,
        "weight_back": 0.0,
        "albedo_mode": "constant_override",
        "albedo_override": [0.22, 0.24, 0.23],
        "wall_cloud_density_boost": {
            "enabled": True,
            "west_x_threshold_local": -4.0,
            "height_z_smoothstep_local": [0.78, 0.95],
            "max_multiplier": 3.5,
            "notes": "Boosts density up to 3.5x on west lowering wall-cloud above Z=183.3m.",
        },
        "notes": "Forward-scattering precipitation curtain (g=0.48) for warm left-edge sunset bleed.",
    },
    "scud": {
        "scattering_model": "single_lobe_hg",
        "g_fwd": 0.55,
        "g_back": None,
        "weight_fwd": 1.0,
        "weight_back": 0.0,
        "albedo_mode": "constant",
        "notes": "Low inflow scud tags; strong forward scatter (g=max(0.55, cfg.g)).",
    },
}


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Export StormEye_V2 foreground & UE5 manifest.")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for USD/FBX and manifest.")
    parser.add_argument("--storm-json", type=Path, help="Optional path to storm.json (auto-detected if omitted).")
    parser.add_argument("--fbx", action="store_true", help="Also export optional FBX fallback alongside USD.")
    parser.add_argument(
        "--include-lights",
        action="store_true",
        help="Include Blender Cycles lights in USD/FBX (disabled by default to avoid UE5 exposure blowout).",
    )
    parser.add_argument(
        "--no-instancing",
        action="store_true",
        help="Disable USD scenegraph instancing (enabled by default for smaller/faster grass export).",
    )
    return parser.parse_args(argv)


def find_storm_json(explicit: Path | None) -> Path:
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f"storm.json not found: {explicit}")
        return explicit.resolve()
    candidates = [Path(__file__).resolve().parent.parent / "storm.json"]
    if bpy.data.filepath:
        cur = Path(bpy.data.filepath).resolve().parent
        for _ in range(4):
            candidates.append(cur / "storm.json")
            cur = cur.parent
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError("Could not locate storm.json; pass --storm-json explicitly.")


def r4(value: float) -> float:
    v = round(float(value), 4)
    return 0.0 if v == 0.0 else v


def b2ue_pos_cm(vec) -> list[float]:
    """Convert Blender right-handed Z-up meters -> UE5 left-handed Z-up centimeters (Y-flip)."""
    return [r4(vec[0] * 100.0), r4(-vec[1] * 100.0), r4(vec[2] * 100.0)]


def prepare_foreground_selection(scene: bpy.types.Scene, include_lights: bool) -> dict:
    """Convert beveled CURVE objects to MESH in-memory and select non-VOLUME foreground objects."""
    if bpy.ops.object.mode_set.poll():
        bpy.ops.object.mode_set(mode="OBJECT")

    curves = [o for o in scene.objects if o.type == "CURVE"]
    converted_curves = 0
    if curves:
        bpy.ops.object.select_all(action="DESELECT")
        for ob in curves:
            ob.select_set(True)
        bpy.context.view_layer.objects.active = curves[0]
        bpy.ops.object.convert(target="MESH")
        converted_curves = len(curves)

    bpy.ops.object.select_all(action="DESELECT")
    export_types = {"MESH", "CAMERA", "EMPTY"}
    if include_lights:
        export_types.add("LIGHT")

    excluded_volumes: list[str] = []
    excluded_lights: list[str] = []
    exported_counts = {"MESH": 0, "CAMERA": 0, "EMPTY": 0, "LIGHT": 0}
    shapekey_meshes = 0

    for ob in scene.objects:
        if ob.type == "VOLUME":
            excluded_volumes.append(ob.name)
            continue
        if ob.type == "LIGHT" and not include_lights:
            excluded_lights.append(ob.name)
            continue
        if ob.type in export_types:
            ob.select_set(True)
            exported_counts[ob.type] += 1
            if (
                ob.type == "MESH"
                and ob.data
                and ob.data.shape_keys
                and ob.data.shape_keys.animation_data
                and ob.data.shape_keys.animation_data.action
            ):
                shapekey_meshes += 1

    return {
        "exported_counts": exported_counts,
        "converted_bevel_curves_to_mesh": converted_curves,
        "shapekey_animated_meshes": shapekey_meshes,
        "excluded_volumes": sorted(excluded_volumes),
        "excluded_lights_count": len(excluded_lights),
    }


def export_usd(out_path: Path, include_lights: bool, use_instancing: bool) -> float:
    t0 = time.perf_counter()
    # Blender 5.3 wm.usd_export: keep native Z-up and metersPerUnit=1.0 so UE5 USD
    # importer converts meters->cm and RH->LH Y-flip cleanly without a 100x root scale.
    bpy.ops.wm.usd_export(
        filepath=str(out_path),
        selected_objects_only=True,
        export_animation=True,
        export_shapekeys=True,
        use_instancing=use_instancing,
        evaluation_mode="RENDER",
        export_uvmaps=True,
        export_normals=True,
        export_mesh_colors=True,
        export_materials=True,
        generate_preview_surface=True,
        export_meshes=True,
        export_cameras=True,
        export_curves=False,
        export_lights=include_lights,
        export_volumes=False,
        convert_orientation=False,
        convert_scene_units="METERS",
        relative_paths=True,
        author_blender_name=True,
    )
    return round(time.perf_counter() - t0, 3)


def export_fbx(out_path: Path, include_lights: bool) -> float:
    t0 = time.perf_counter()
    obj_types = {"MESH", "CAMERA", "EMPTY"}
    if include_lights:
        obj_types.add("LIGHT")
    bpy.ops.export_scene.fbx(
        filepath=str(out_path),
        use_selection=True,
        object_types=obj_types,
        global_scale=1.0,
        apply_unit_scale=True,
        apply_scale_options="FBX_SCALE_ALL",
        use_space_transform=True,
        bake_space_transform=False,
        mesh_smooth_type="FACE",
        use_mesh_modifiers=True,
        bake_anim=True,
        bake_anim_use_all_bones=False,
        bake_anim_use_nla_strips=False,
        bake_anim_use_all_actions=False,
        bake_anim_force_startend_keying=True,
        bake_anim_step=1.0,
        bake_anim_simplify_factor=0.0,
        axis_forward="-Y",
        axis_up="Z",
    )
    return round(time.perf_counter() - t0, 3)


def sample_camera_info(scene: bpy.types.Scene, cfg: dict) -> dict:
    cam_ob = scene.objects.get("Pedestrian") or scene.camera
    if cam_ob is None or cam_ob.type != "CAMERA":
        return {}
    cam = cam_ob.data
    res_x = scene.render.resolution_x or 1920
    res_y = scene.render.resolution_y or 1080
    aspect = res_x / res_y

    samples = {}
    for label, frame in (("frame_start", scene.frame_start), ("frame_end", scene.frame_end)):
        scene.frame_set(frame)
        bpy.context.view_layer.update()
        mw = cam_ob.matrix_world
        # Camera forward in Blender is local -Z.
        fwd_b = (mw.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()
        fwd_ue = Vector((fwd_b.x, -fwd_b.y, fwd_b.z)).normalized()
        pitch_deg = math.degrees(math.asin(max(-1.0, min(1.0, fwd_ue.z))))
        yaw_deg = math.degrees(math.atan2(fwd_ue.y, fwd_ue.x))
        samples[label] = {
            "frame": frame,
            "blender_location_m": [r4(c) for c in mw.translation],
            "ue5_location_cm": b2ue_pos_cm(mw.translation),
            "ue5_forward_dir": [r4(c) for c in fwd_ue],
            "ue5_pitch_deg": r4(pitch_deg),
            "ue5_yaw_deg": r4(yaw_deg),
        }
    scene.frame_set(scene.frame_start)
    return {
        "name": cam_ob.name,
        "focal_length_mm": r4(cam.lens),
        "sensor_width_mm": r4(cam.sensor_width),
        "sensor_height_mm": r4(cam.sensor_width / aspect),
        "clip_start_cm": r4(cam.clip_start * 100.0),
        "clip_end_cm": r4(cam.clip_end * 100.0),
        "cfg_pitch_deg": cfg["camera"]["pitch"],
        "cfg_rise_deg": cfg["camera"]["rise"],
        "samples": samples,
    }


def build_manifest(
    scene: bpy.types.Scene,
    cfg: dict,
    stats: dict,
    usd_path: Path,
    usd_sec: float,
    fbx_path: Path | None,
    fbx_sec: float | None,
) -> dict:
    fps = float(scene.render.fps) / float(scene.render.fps_base or 1.0)
    frame_start = int(scene.frame_start)
    frame_end = int(scene.frame_end)

    storm_cfg = cfg["storm"]
    storm_root = scene.objects.get("Storm_Root")
    if storm_root is not None:
        scene.frame_set(frame_start)
        bpy.context.view_layer.update()
        storm_mw = storm_root.matrix_world.copy()
        sr_loc_b = list(storm_root.location)
        sr_rot_b_deg = [math.degrees(a) for a in storm_root.rotation_euler]
        sr_scale_b = list(storm_root.scale)
    else:
        from mathutils import Euler, Matrix

        sr_loc_b = list(storm_cfg["location"])
        sr_rot_b_deg = [90.0 + float(storm_cfg["tilt"]), 0.0, 0.0]
        sr_scale_b = [float(storm_cfg["scale"])] * 3
        storm_mw = (
            Matrix.Translation(Vector(sr_loc_b))
            @ Euler([math.radians(a) for a in sr_rot_b_deg], "XYZ").to_matrix().to_4x4()
            @ Matrix.Diagonal((*sr_scale_b, 1.0))
        )

    scale_uniform = sr_scale_b[0]
    scale_ue_svt = scale_uniform * 100.0  # 235 -> 23500

    # Under RH->LH Y-flip conjugation M_F * M_B * M_F, Rx(90+tilt) in Blender maps to Roll=+(90+tilt) in UE5.
    ue_rot_deg = [r4(sr_rot_b_deg[0]), r4(-sr_rot_b_deg[1]), r4(-sr_rot_b_deg[2])]

    # 4 OpenVDB layers & Heterogeneous Volume material parameters
    vdb_layers = {}
    for idx, (layer_name, spec) in enumerate(cfg["layers"].items()):
        vol_ob = scene.objects.get(layer_name)
        shader = LAYER_SHADER_SPEC.get(layer_name, {})

        center_local = Vector(spec["center"])
        size_local = Vector(spec["size"])
        if vol_ob is not None and vol_ob.type == "VOLUME":
            bb = [Vector(pt) for pt in vol_ob.bound_box]
            bmin = Vector((min(p.x for p in bb), min(p.y for p in bb), min(p.z for p in bb)))
            bmax = Vector((max(p.x for p in bb), max(p.y for p in bb), max(p.z for p in bb)))
            has_loaded_bounds = (bmax - bmin).length > 1e-4
            src_fp = vol_ob.data.filepath if vol_ob.data else f"//vdb/{layer_name}/{layer_name}.0001.vdb"
        else:
            has_loaded_bounds = False
            src_fp = f"//vdb/{layer_name}/{layer_name}.0001.vdb"

        if not has_loaded_bounds:
            bmin = center_local - size_local * 0.5
            bmax = center_local + size_local * 0.5

        bbox_center_b = storm_mw @ ((bmin + bmax) * 0.5)
        cfg_center_b = storm_mw @ center_local
        # World extents in UE5 cm (local X->X, local Y->Z, local Z->Y after 90 deg X rotation)
        ext_local = bmax - bmin
        ue_extents_cm = [r4(ext_local.x * scale_ue_svt), r4(ext_local.z * scale_ue_svt), r4(ext_local.y * scale_ue_svt)]

        ext_local_coeff = float(spec["extinction"])
        ext_per_m = ext_local_coeff / scale_uniform
        ext_per_cm = ext_local_coeff / scale_ue_svt

        g_fwd = shader.get("g_fwd", float(spec["g"]))
        g_back = shader.get("g_back")
        w_fwd = shader.get("weight_fwd", 1.0)
        w_back = shader.get("weight_back", 0.0)
        g_single_equiv = g_fwd if g_back is None else (w_fwd * g_fwd + w_back * g_back)

        mat_entry = {
            "extinction_local": ext_local_coeff,
            "extinction_per_m": round(ext_per_m, 6),
            "extinction_per_cm_ue5": round(ext_per_cm, 8),
            "albedo_base": spec["albedo"],
            "albedo_effective": shader.get("albedo_override", spec["albedo"]),
            "albedo_mode": shader.get("albedo_mode", "constant"),
            "anisotropy_base_cfg": float(spec["g"]),
            "phase_function": {
                "model": shader.get("scattering_model", "single_lobe_hg"),
                "g_fwd": g_fwd,
                "g_back": g_back,
                "weight_fwd": w_fwd,
                "weight_back": w_back,
                "g_single_lobe_fallback": round(g_single_equiv, 4),
            },
            "notes": shader.get("notes", ""),
        }
        if "albedo_ramp" in shader:
            ref_z_cm = shader["albedo_height_ref_scale_mult"] * scale_ue_svt
            mat_entry["albedo_height_ramp_ue5"] = {
                "world_z_divisor_cm": r4(ref_z_cm),
                "stops": shader["albedo_ramp"],
            }
        if "wall_cloud_density_boost" in shader:
            wb = shader["wall_cloud_density_boost"]
            mat_entry["wall_cloud_density_boost_ue5"] = {
                "west_x_threshold_cm": r4(wb["west_x_threshold_local"] * scale_ue_svt),
                "height_z_smoothstep_cm": [r4(v * scale_ue_svt) for v in wb["height_z_smoothstep_local"]],
                "max_multiplier": wb["max_multiplier"],
                "notes": wb["notes"],
            }

        voxel_by_preset = {
            preset: {
                "voxel_local": pcfg["voxel"][idx],
                "voxel_world_cm": r4(pcfg["voxel"][idx] * scale_ue_svt),
            }
            for preset, pcfg in cfg["presets"].items()
        }

        vdb_layers[layer_name] = {
            "sequence": {
                "relative_pattern": f"vdb/{layer_name}/{layer_name}.%04d.vdb",
                "first_file": f"vdb/{layer_name}/{layer_name}.{frame_start:04d}.vdb",
                "blend_source_filepath": src_fp.replace("\\", "/"),
                "grid_name": "density",
                "frame_start": frame_start,
                "frame_end": frame_end,
                "frame_count": frame_end - frame_start + 1,
                "fps": fps,
                "half_float": True,
            },
            "bounds": {
                "local_center_cfg": spec["center"],
                "local_size_cfg": spec["size"],
                "local_min": [r4(c) for c in bmin],
                "local_max": [r4(c) for c in bmax],
                "ue5_world_center_from_cfg_cm": b2ue_pos_cm(cfg_center_b),
                "ue5_world_center_from_bounds_cm": b2ue_pos_cm(bbox_center_b),
                "ue5_world_extents_cm": ue_extents_cm,
            },
            "voxel_resolution": voxel_by_preset,
            "heterogeneous_volume_material": mat_entry,
        }

    # 3 Lightning pulses (frames 26 / 74 / 118) with Sequencer-ready UE5 coordinates & timelines
    lightning_pulses = []
    for i, event in enumerate(cfg["lightning"], start=1):
        local_v = Vector(event["local"])
        world_b = storm_mw @ local_v
        start_f = int(event["start"])
        pulse = [float(v) for v in event["pulse"]]
        watts_base = float(event["watts"])
        peak_watts = 2.8 * watts_base

        # Include leading and trailing zero keyframes so Sequencer PointLight returns cleanly to 0.
        keyframes = []
        if start_f > frame_start:
            f0 = start_f - 1
            keyframes.append(
                {"frame": f0, "time_sec": r4((f0 - frame_start) / fps), "relative_intensity": 0.0, "blender_watts": 0.0}
            )
        for offset, rel in enumerate(pulse):
            f = start_f + offset
            keyframes.append(
                {
                    "frame": f,
                    "time_sec": r4((f - frame_start) / fps),
                    "relative_intensity": r4(rel),
                    "blender_watts": round(peak_watts * rel, 1),
                }
            )
        f_end = start_f + len(pulse)
        if f_end <= frame_end:
            keyframes.append(
                {
                    "frame": f_end,
                    "time_sec": r4((f_end - frame_start) / fps),
                    "relative_intensity": 0.0,
                    "blender_watts": 0.0,
                }
            )

        lightning_pulses.append(
            {
                "name": f"Sheet_{i}",
                "start_frame": start_f,
                "end_frame": start_f + len(pulse) - 1,
                "start_time_sec": r4((start_f - frame_start) / fps),
                "duration_frames": len(pulse),
                "blender_local": event["local"],
                "blender_world_m": [r4(c) for c in world_b],
                "ue5_world_location_cm": b2ue_pos_cm(world_b),
                "light_color_rgb": [0.65, 0.86, 1.0],
                "source_radius_cm": 33000.0,
                "attenuation_radius_cm": 600000.0,
                "peak_blender_watts": round(peak_watts, 1),
                "ue5_point_light_note": (
                    "Set Intensity Units = Candelas/Lumens or Unitless, Disable Cast Shadows on "
                    "foreground if undesired, enable Affect Volumetric / Heterogeneous Volumes; "
                    "drive Intensity with relative_intensity * artist peak scale (start ~5e8 cd)."
                ),
                "keyframes": keyframes,
            }
        )

    ue5_cvars = {
        "viewport_lookdev": {
            "r.HeterogeneousVolumes.MaxTraceDistance": 1600000,
            "r.HeterogeneousVolumes.MaxShadowTraceDistance": 1600000,
            "r.HeterogeneousVolumes.StepSize": 800,
            "r.HeterogeneousVolumes.MaxStepCount": 512,
            "r.HeterogeneousVolumes.Shadows": 1,
            "r.HeterogeneousVolumes.Shadows.Resolution": 1024,
            "r.HeterogeneousVolumes.Shadows.StepSize": 2.0,
            "r.HeterogeneousVolumes.IndirectLighting": 1,
            "r.HeterogeneousVolumes.IndirectLighting.Mode": 1,
            "r.HeterogeneousVolumes.LightingCache": 1,
            "r.HeterogeneousVolumes.CompositeWithTranslucency": 1,
        },
        "mrq_4k_final": {
            "r.HeterogeneousVolumes.MaxTraceDistance": 1600000,
            "r.HeterogeneousVolumes.MaxShadowTraceDistance": 1600000,
            "r.HeterogeneousVolumes.StepSize": 400,
            "r.HeterogeneousVolumes.MaxStepCount": 1024,
            "r.HeterogeneousVolumes.Shadows": 1,
            "r.HeterogeneousVolumes.Shadows.Resolution": 2048,
            "r.HeterogeneousVolumes.Shadows.StepSize": 1.0,
            "r.HeterogeneousVolumes.IndirectLighting": 1,
            "r.HeterogeneousVolumes.IndirectLighting.Mode": 1,
            "r.HeterogeneousVolumes.LightingCache": 1,
            "r.HeterogeneousVolumes.CompositeWithTranslucency": 1,
        },
        "notes": {
            "MaxTraceDistance": "Default 30000 cm (300 m) clips our 6+ km supercell; 1600000 cm matches 16 km camera clip_end.",
            "StepSize": "Units in cm. Hero mothership voxel is ~540 cm (ultra_4k); 800 cm for viewport, 400 cm (or -1 auto) for MRQ 4K.",
            "MaxStepCount": "1024 steps x 400 cm covers >4 km dense cloud ray depth without premature termination.",
            "Shadows": "Enables volumetric self-shadowing across the 4 stacked supercell layers.",
            "IndirectLighting": "Prevents pitch-black undersides by injecting SkyLight/Lumen bounce into the storm cloud.",
        },
    }

    return {
        "schema_version": "1.0",
        "project": "StormEye_V2",
        "target_engine": "Unreal Engine 5.3 / 5.4 / 5.5",
        "source_blend": bpy.data.filepath.replace("\\", "/"),
        "blender_version": bpy.app.version_string,
        "timeline": {
            "fps": fps,
            "frame_start": frame_start,
            "frame_end": frame_end,
            "frame_count": frame_end - frame_start + 1,
            "duration_sec": r4((frame_end - frame_start + 1) / fps),
        },
        "exports": {
            "usd": {
                "file": usd_path.name,
                "bytes": usd_path.stat().st_size,
                "export_seconds": usd_sec,
                "up_axis": "Z",
                "meters_per_unit": 1.0,
            },
            "fbx": (
                {
                    "file": fbx_path.name,
                    "bytes": fbx_path.stat().st_size,
                    "export_seconds": fbx_sec,
                }
                if fbx_path is not None
                else None
            ),
            "scene_stats": stats,
        },
        "coordinate_conversion": {
            "blender": "Right-Handed, Z-up, meters (1 unit = 1 m)",
            "ue5": "Left-Handed, Z-up, centimeters (1 unit = 1 cm)",
            "position_formula": "UE5(X, Y, Z)_cm = (100 * X_b, -100 * Y_b, 100 * Z_b)",
            "camera_forward_in_ue5": "-Y (highway extends toward -Y; sunset/west is -X; right flank is +X; up is +Z)",
        },
        "camera": sample_camera_info(scene, cfg),
        "storm_root": {
            "blender": {
                "location_m": [r4(c) for c in sr_loc_b],
                "rotation_euler_deg": [r4(a) for a in sr_rot_b_deg],
                "scale": [r4(s) for s in sr_scale_b],
            },
            "ue5": {
                "location_cm": b2ue_pos_cm(sr_loc_b),
                "rotation_deg_roll_pitch_yaw": ue_rot_deg,
                "scale_svt_uniform": [r4(scale_ue_svt)] * 3,
                "scale_svt_rh_to_lh_yflip": [r4(scale_ue_svt), r4(-scale_ue_svt), r4(scale_ue_svt)],
                "usd_empty_scale": [r4(s) for s in sr_scale_b],
                "placement_note": (
                    "Create an empty UE5 Actor 'Storm_Root_SVT' at Location=(37600, -376000, 0) cm, "
                    "Rotation=(90, 0, 0) deg, Scale=(23500, 23500, 23500) and parent the 4 HeterogeneousVolume "
                    "actors under it (if using the imported USD Storm_Root whose scale is 235, scale each VDB "
                    "child by 100). If OpenVDB SVT did not mirror Y on import, verify cloud left/right alignment "
                    "against the USD foreground and either apply Scale Y=-23500 or flip Y in the SVT sample UVW."
                ),
            },
        },
        "vdb_layers": vdb_layers,
        "lightning_pulses": lightning_pulses,
        "ue5_cvars": ue5_cvars,
    }


def main() -> None:
    t_total = time.perf_counter()
    args = parse_args()
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    storm_json_path = find_storm_json(args.storm_json)
    cfg = json.loads(storm_json_path.read_text(encoding="utf-8"))

    scene = bpy.context.scene
    stem = Path(bpy.data.filepath).stem if bpy.data.filepath else "StormEye_V2"
    usd_path = out_dir / f"{stem}_foreground.usd"
    fbx_path = (out_dir / f"{stem}_foreground.fbx") if args.fbx else None
    manifest_path = out_dir / "ue5_storm_manifest.json"

    stats = prepare_foreground_selection(scene, include_lights=args.include_lights)
    usd_sec = export_usd(usd_path, include_lights=args.include_lights, use_instancing=not args.no_instancing)
    if not usd_path.is_file() or usd_path.stat().st_size == 0:
        raise RuntimeError(f"USD export failed or produced empty file: {usd_path}")

    fbx_sec = None
    if fbx_path is not None:
        fbx_sec = export_fbx(fbx_path, include_lights=args.include_lights)
        if not fbx_path.is_file() or fbx_path.stat().st_size == 0:
            raise RuntimeError(f"FBX export failed or produced empty file: {fbx_path}")

    manifest = build_manifest(scene, cfg, stats, usd_path, usd_sec, fbx_path, fbx_sec)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    total_sec = time.perf_counter() - t_total
    print(
        f"[export_ue5] OK in {total_sec:.2f}s | "
        f"USD={usd_path.name} ({usd_path.stat().st_size / 1e6:.2f} MB, {usd_sec:.2f}s) | "
        f"FBX={'none' if fbx_path is None else f'{fbx_path.name} ({fbx_path.stat().st_size / 1e6:.2f} MB, {fbx_sec:.2f}s)'} | "
        f"manifest={manifest_path.name} | "
        f"meshes={stats['exported_counts']['MESH']} (curves->mesh={stats['converted_bevel_curves_to_mesh']}, "
        f"sk_anim={stats['shapekey_animated_meshes']}), excluded_volumes={len(stats['excluded_volumes'])}"
    )


if __name__ == "__main__":
    main()
