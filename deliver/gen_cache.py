"""Pure-Python / OpenVDB storm cache generator (local CPU numpy + Colab A100 CuPy).

Stages:
  --stage field : Any Python with numpy/cupy -> writes float16 .npy + meta .json
  --stage vdb   : Blender's Python (with openvdb) -> converts .npy -> sparse FP16 .vdb
  --stage all   : Single-step in Blender's Python (numpy or cupy -> sparse FP16 .vdb)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

from storm_field import LAYERS, generate_layer_array

ROOT = Path(__file__).resolve().parent


def parse_frames(spec: str, end: int) -> List[int]:
    result = set()
    for part in spec.split(','):
        bounds = list(map(int, part.split('-')))
        if len(bounds) > 2 or not 1 <= bounds[0] <= bounds[-1] <= end:
            raise ValueError(f'Bad frame range: {part}')
        result.update(range(bounds[0], bounds[-1] + 1))
    return sorted(result)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2), encoding='utf-8')
    tmp.replace(path)


def array_to_vdb(arr: np.ndarray, ijk_min: tuple, dx: float, out_path: Path, tolerance: float = 1e-4) -> dict:
    """Convert float16/float32 (X,Y,Z) array to sparse FP16 Fog Volume OpenVDB matching Houdini layout."""
    import openvdb as vdb

    arr32 = np.ascontiguousarray(arr, dtype=np.float32)
    grid = vdb.FloatGrid()
    grid.name = 'density'
    grid.gridClass = vdb.GridClass.FOG_VOLUME
    grid.transform = vdb.createLinearTransform(voxelSize=float(dx))
    grid.copyFromArray(arr32, ijk=tuple(int(v) for v in ijk_min), tolerance=float(tolerance))
    grid.pruneInactive()
    if hasattr(grid, 'saveFloatAsHalf'):
        grid.saveFloatAsHalf = True

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix('.part.vdb')
    vdb.write(str(tmp), grids=[grid])

    # Read-back verification (lightweight metadata check)
    chk = vdb.read(str(tmp), 'density')
    active = int(chk.activeVoxelCount())
    if active <= 0:
        raise RuntimeError(f'{out_path}: empty VDB grid after prune')
    half = bool(getattr(chk, 'saveFloatAsHalf', True))
    peak = float(arr32.max()) if arr32.size else 0.0
    tmp.replace(out_path)
    return {
        'active': active,
        'voxel': float(dx),
        'peak': peak,
        'half': half,
        'bytes': out_path.stat().st_size,
        'sha256': sha256_file(out_path),
    }


def compute_signature(cfg: dict, preset_name: str, coarse: float, mode: str) -> str:
    preset = cfg['presets'][preset_name]
    payload = {
        'engine': 'storm_field_py_v1',
        'mode': mode,
        'coarse': float(coarse),
        'seed': cfg['seed'],
        'frames': cfg['frames'],
        'fps': cfg['fps'],
        'storm': cfg['storm'],
        'grids': [(n, cfg['layers'][n]['size'], cfg['layers'][n]['center']) for n in LAYERS],
        'preset': preset_name,
        'voxel': [float(v) * float(coarse) for v in preset['voxel']],
        'steps': preset['steps'],
    }
    src = (ROOT / 'storm_field.py').read_text(encoding='utf-8')
    return hashlib.sha256((src + json.dumps(payload, sort_keys=True)).encode('utf-8')).hexdigest()


def run_stage_field(cfg: dict, args) -> None:
    out_dir = Path(args.out).resolve()
    field_dir = out_dir / 'field_npy'
    frames = parse_frames(args.frames, cfg['frames'])
    wanted = list(LAYERS) if args.layers == 'all' else args.layers.split(',')

    for name in wanted:
        layer_dir = field_dir / name
        layer_dir.mkdir(parents=True, exist_ok=True)
        for f in frames:
            npy_path = layer_dir / f'{name}.{f:04d}.npy'
            meta_path = layer_dir / f'{name}.{f:04d}.json'
            if args.resume and npy_path.is_file() and meta_path.is_file():
                continue
            t0 = time.monotonic()
            arr, ijk_min, dx = generate_layer_array(
                cfg, name, args.preset, f,
                backend=args.backend, coarse=args.coarse, mode=args.mode,
            )
            tmp_npy = npy_path.with_suffix('.part.npy')
            np.save(tmp_npy, arr)
            tmp_npy.replace(npy_path)
            meta = {
                'layer': name, 'frame': f, 'preset': args.preset,
                'mode': args.mode, 'coarse': float(args.coarse),
                'ijk_min': list(ijk_min), 'shape': list(arr.shape),
                'origin': [ijk_min[0] * dx, ijk_min[1] * dx, ijk_min[2] * dx],
                'voxel': dx,
            }
            write_json_atomic(meta_path, meta)
            print(f'[field/{args.backend}] {name}.{f:04d} shape={arr.shape} peak={float(arr.max()):.3f} {time.monotonic()-t0:.2f}s', flush=True)


def run_stage_vdb(cfg: dict, args) -> None:
    out_dir = Path(args.out).resolve()
    field_dir = out_dir / 'field_npy'
    vdb_dir = out_dir / 'vdb'
    manifest_path = out_dir / 'manifest.json'
    frames = parse_frames(args.frames, cfg['frames'])
    wanted = list(LAYERS) if args.layers == 'all' else args.layers.split(',')

    sig = compute_signature(cfg, args.preset, args.coarse, args.mode)
    data = json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.is_file() else {}
    if data.get('signature') != sig:
        data = {'signature': sig, 'preset': args.preset, 'mode': args.mode, 'files': {}}
    data.update(presets=cfg['presets'], layers=list(LAYERS), fps=cfg['fps'], frames=cfg['frames'])

    for name in wanted:
        for f in frames:
            npy_path = field_dir / name / f'{name}.{f:04d}.npy'
            meta_path = field_dir / name / f'{name}.{f:04d}.json'
            vdb_path = vdb_dir / name / f'{name}.{f:04d}.vdb'
            key = vdb_path.relative_to(out_dir).as_posix()
            old = data['files'].get(key)
            if args.resume and old and vdb_path.is_file() and vdb_path.stat().st_size == old['bytes']:
                continue
            t0 = time.monotonic()
            meta = json.loads(meta_path.read_text(encoding='utf-8'))
            arr = np.load(npy_path)
            info = array_to_vdb(arr, tuple(meta['ijk_min']), float(meta['voxel']), vdb_path)
            data['files'][key] = info
            write_json_atomic(manifest_path, data)
            print(f'[vdb] {key} active={info["active"]} bytes={info["bytes"]} half={info["half"]} {time.monotonic()-t0:.2f}s', flush=True)


def run_stage_all(cfg: dict, args) -> None:
    out_dir = Path(args.out).resolve()
    vdb_dir = out_dir / 'vdb'
    manifest_path = out_dir / 'manifest.json'
    frames = parse_frames(args.frames, cfg['frames'])
    wanted = list(LAYERS) if args.layers == 'all' else args.layers.split(',')

    sig = compute_signature(cfg, args.preset, args.coarse, args.mode)
    data = json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.is_file() else {}
    if data.get('signature') != sig:
        data = {'signature': sig, 'preset': args.preset, 'mode': args.mode, 'files': {}}
    data.update(presets=cfg['presets'], layers=list(LAYERS), fps=cfg['fps'], frames=cfg['frames'])

    for name in wanted:
        for f in frames:
            vdb_path = vdb_dir / name / f'{name}.{f:04d}.vdb'
            key = vdb_path.relative_to(out_dir).as_posix()
            old = data['files'].get(key)
            if args.resume and old and vdb_path.is_file() and vdb_path.stat().st_size == old['bytes'] and sha256_file(vdb_path) == old['sha256']:
                continue
            t0 = time.monotonic()
            arr, ijk_min, dx = generate_layer_array(
                cfg, name, args.preset, f,
                backend=args.backend, coarse=args.coarse, mode=args.mode,
            )
            info = array_to_vdb(arr, ijk_min, dx, vdb_path)
            data['files'][key] = info
            write_json_atomic(manifest_path, data)
            print(f'[all/{args.backend}] {key} active={info["active"]} bytes={info["bytes"]} half={info["half"]} peak={info["peak"]:.3f} {time.monotonic()-t0:.2f}s', flush=True)


def main() -> None:
    cfg = json.loads((ROOT / 'storm.json').read_text(encoding='utf-8'))
    p = argparse.ArgumentParser(description='Generate StormEye V2 OpenVDB caches via NumPy/CuPy.')
    p.add_argument('--stage', choices=('field', 'vdb', 'all'), default='all')
    p.add_argument('--preset', choices=tuple(cfg['presets']), default='lookdev')
    p.add_argument('--frames', default='1')
    p.add_argument('--layers', default='all')
    p.add_argument('--out', type=Path, default=ROOT / 'work/lookdev')
    p.add_argument('--backend', choices=('numpy', 'cupy'), default='numpy')
    p.add_argument('--coarse', type=float, default=1.0)
    p.add_argument('--mode', choices=('photoreal', 'vfl_parity'), default='photoreal')
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()

    if args.stage == 'field':
        run_stage_field(cfg, args)
    elif args.stage == 'vdb':
        run_stage_vdb(cfg, args)
    else:
        run_stage_all(cfg, args)


if __name__ == '__main__':
    main()
