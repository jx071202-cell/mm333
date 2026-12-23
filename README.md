# StormEye V2 — Photorealistic Rotating Mothership Supercell (V28)

Procedural volumetric supercell VFX pipeline built with pure Python/NumPy/CuPy OpenVDB field generation and Blender 5.3 Cycles (`OPTIX`, `AgX`), capturing a rotating Great Plains mothership supercell from a 1.65 m roadside perspective with 17-zone film-calibrated color harmony, silky laminar supercell sculpting, misty boiling anvil sky, physical cloud-shadow gobo lighting, co-rotating GPU micro-relief, hyperfocal DOF, aerial perspective, and 32-bit linear optical compositing.

![V28 1920x1080 Frame 1](preview/v28_frame0001.jpg)

## Project Structure

- `storm_field.py` — Strict `float32` volumetric density generator for all 4 layers (`mothership`, `rain_shaft`, `upper_canopy`, `scud`) with `photoreal` and `vfl_parity` modes (CPU NumPy & GPU CuPy).
- `prairie.py` — Procedural county highway, damp weathered asphalt, drainage V-ditch, foreground golden wild rye, Great Plains pasture, utility poles, and oak treeline.
- `build_blender.py` — Assembles `StormEye_V2.blend` with Cycles `OPTIX`, world sky/sunset slit shaders, volumetric shading graphs, lighting rig, and camera animation (`144` frames @ `24 fps`).
- `storm.json` — Master scene parameters, optical coefficients, lightning keyframes, and `lookdev` / `hero_4k` / `ultra_4k` presets.
- `gen_cache.py` — Generates sparse FP16 Fog Volume `.vdb` caches (`--stage field|vdb|all`).
- `sync_deliver.py` — Audits and rebuilds the self-contained cloud delivery package in `deliver/`.
- `deliver/` — Clean 16-file cloud rendering & post-production bundle (`StormEye_V2.blend`, `cloud_pipeline.py`, `render_cloud.py`, `grade_and_mux.py`, `StormEye_V2_Colab_A100.ipynb`, UE5 export scripts, `storm_audio.wav`, and guides).
- `ref_v1/` — Preserved V1 reference baseline scripts.

## Quick Start (Local Blender 5.3)

```powershell
# 1. Bake frame 1 native coarse=1.0 VDBs
python gen_cache.py --stage all --preset lookdev --frames 1 --out work/lookdev --backend numpy --coarse 1.0

# 2. Build blend and render frame 1 (1920x1080, 40 spp, 8 bounces)
blender --background --factory-startup --python-exit-code 1 --python build_blender.py -- `
  --preset lookdev --cache-dir work/lookdev/vdb --blend-out work/lookdev/StormEye_V2.blend `
  --preview-dir work/lookdev/renders --render-frames 1
```

## Cloud Multi-Frame Rendering (Colab L4)

See `deliver/CLOUD_RENDER_GUIDE.md` and `deliver/COLAB_SHARD_GUIDE.md` for running sharded 144-frame renders with `--resume` and assembling the final H.264 / 10-bit HEVC master via `deliver/grade_and_mux.py`.
