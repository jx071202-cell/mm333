"""Colab A100 / Local end-to-end per-frame cloud pipeline: generate VDB -> render PNG -> clean cache.

Zero 30-60 GB VDB uploads: only lightweight scripts, storm.json, and StormEye_V2.blend (~1 MB)
live on Google Drive. Each frame's four VDB layers are generated on local scratch disk using
CuPy (A100 GPU) or NumPy (CPU dry-run), converted to sparse FP16 OpenVDB inside Blender's Python,
rendered via Cycles GPU, saved atomically to Drive with .done verification, and immediately deleted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

DELIVER_DIR = Path(__file__).resolve().parent
REQUIRED_CORE_FILES = ('storm.json', 'storm_field.py', 'gen_cache.py')


def resolve_script_root() -> Path:
    """Locate storm.json + storm_field.py + gen_cache.py in deliver/ (standalone) or its parent (repo)."""
    candidates = (DELIVER_DIR, DELIVER_DIR.parent)
    for cand in candidates:
        if all((cand / name).is_file() for name in REQUIRED_CORE_FILES):
            return cand
    missing_report = []
    for cand in candidates:
        missing = [name for name in REQUIRED_CORE_FILES if not (cand / name).is_file()]
        missing_report.append(f'  - {cand}: missing {", ".join(missing)}')
    raise FileNotFoundError(
        'Could not locate self-contained StormEye core files (storm.json, storm_field.py, gen_cache.py).\n'
        'Checked:\n' + '\n'.join(missing_report)
    )


SCRIPT_ROOT = resolve_script_root()
if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

from storm_field import LAYERS, evaluate_block, get_backend


def parse_frames(spec: str, end: int) -> list[int]:
    result: set[int] = set()
    for part in spec.split(','):
        part = part.strip()
        if not part:
            continue
        bounds = list(map(int, part.split('-')))
        if len(bounds) > 2 or not 1 <= bounds[0] <= bounds[-1] <= end:
            raise ValueError(f'Bad frame spec: {part}')
        result.update(range(bounds[0], bounds[-1] + 1))
    if not result:
        raise ValueError(f'Empty frame spec: {spec!r}')
    return sorted(result)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def verify_numpy_cupy_parity(cfg: dict, mode: str) -> float:
    """Verify CuPy matches NumPy on a 32^3 test block (max abs error < 2e-3)."""
    cp = get_backend('cupy')
    g = np.linspace(-2.0, 2.0, 32, dtype=np.float32)
    gx, gy, gz = np.meshgrid(g, np.linspace(1.2, 3.6, 32, dtype=np.float32), g, indexing='ij')
    fx, fy, fz = gx.ravel(), gy.ravel(), gz.ravel()

    max_err = 0.0
    try:
        for layer_idx in range(4):
            ref = evaluate_block(fx, fy, fz, layer_idx, 1, cfg, 0.05, 3, np, mode=mode)
            gpu = evaluate_block(
                cp.asarray(fx), cp.asarray(fy), cp.asarray(fz),
                layer_idx, 1, cfg, 0.05, 3, cp, mode=mode,
            ).get()
            err = float(np.max(np.abs(ref - gpu)))
            max_err = max(max_err, err)
    finally:
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()

    print(f'[parity] numpy vs cupy 32^3 max_abs_err = {max_err:.6f}', flush=True)
    if max_err >= 2e-3:
        raise RuntimeError(f'NumPy vs CuPy parity check failed: max_abs_err={max_err:.6f} >= 2e-3')
    return max_err


def find_blender(explicit: str | None = None) -> Path:
    if explicit:
        p = Path(explicit)
        if p.is_file():
            return p.resolve()
        raise FileNotFoundError(f'Specified --blender executable not found: {explicit}')

    env_bl = os.environ.get('BLENDER')
    if env_bl:
        p = Path(env_bl)
        if p.is_file():
            return p.resolve()

    candidates: list[Path] = [Path('/content/blender/blender')]
    if os.name == 'nt':
        pf = Path(os.environ.get('PROGRAMFILES', r'C:\Program Files')) / 'Blender Foundation'
        if pf.is_dir():
            candidates.extend(sorted(pf.glob('Blender 5.*/blender.exe'), reverse=True))
    which_bl = shutil.which('blender')
    if which_bl:
        candidates.append(Path(which_bl))

    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    raise FileNotFoundError('Could not locate Blender 5.x executable; pass --blender or set BLENDER')


def blender_python_exe(blender_exe: Path) -> Path:
    base = blender_exe.resolve().parent
    if os.name == 'nt':
        matches = sorted(base.glob('[0-9]*.[0-9]*/python/bin/python.exe'), reverse=True)
    else:
        matches = [
            p for p in sorted(base.glob('[0-9]*.[0-9]*/python/bin/python3*'), reverse=True)
            if p.is_file() and os.access(p, os.X_OK) and not p.name.endswith('-config') and '.' in p.name
        ]
        if not matches:
            matches = [
                p for p in sorted(base.glob('[0-9]*.[0-9]*/python/bin/python*'), reverse=True)
                if p.is_file() and os.access(p, os.X_OK) and not p.name.endswith('-config')
            ]
    if matches:
        return matches[0]

    # Fallback: query Blender directly for its bundled sys.executable
    out = subprocess.check_output(
        [str(blender_exe), '-b', '--factory-startup', '--python-expr', 'import sys; print("BPY_EXE=" + sys.executable)'],
        text=True,
    )
    for line in out.splitlines():
        if line.startswith('BPY_EXE='):
            py = Path(line.split('=', 1)[1].strip())
            if py.is_file():
                return py
    raise FileNotFoundError(f'Blender bundled Python not found near {blender_exe}')


def cleanup_frame_scratch(scratch_dir: Path, frame: int, include_vdb: bool = True) -> None:
    """Remove per-frame ephemeral .npy/.json (and optionally .vdb) plus partial temp files."""
    field_root = scratch_dir / 'field_npy'
    if field_root.is_dir():
        for layer in LAYERS:
            ldir = field_root / layer
            for name in (
                f'{layer}.{frame:04d}.npy',
                f'{layer}.{frame:04d}.part.npy',
                f'{layer}.{frame:04d}.json',
                f'{layer}.{frame:04d}.json.tmp',
            ):
                (ldir / name).unlink(missing_ok=True)
    if include_vdb:
        vdb_root = scratch_dir / 'vdb'
        if vdb_root.is_dir():
            for layer in LAYERS:
                ldir = vdb_root / layer
                for name in (
                    f'{layer}.{frame:04d}.vdb',
                    f'{layer}.{frame:04d}.part.vdb',
                ):
                    (ldir / name).unlink(missing_ok=True)


def build_sub_env(scratch_dir: Path) -> dict[str, str]:
    env = os.environ.copy()
    existing_pp = env.get('PYTHONPATH', '')
    env['PYTHONPATH'] = str(SCRIPT_ROOT) + (os.pathsep + existing_pp if existing_pp else '')
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    if os.name != 'nt':
        cache_root = scratch_dir / '.cache'
        for key, sub in (
            ('TMPDIR', 'tmp'),
            ('XDG_CACHE_HOME', 'xdg'),
            ('CUDA_CACHE_PATH', 'cuda'),
            ('OPTIX_CACHE_PATH', 'optix'),
            ('BLENDER_USER_RESOURCES', 'blender'),
        ):
            if not env.get(key) or env[key].startswith('/content/drive'):
                d = cache_root / sub
                d.mkdir(parents=True, exist_ok=True)
                env[key] = str(d)
    return env


def sync_filesystem() -> None:
    if hasattr(os, 'sync'):
        os.sync()


def _ffmpeg_supports_pix_fmt(ffmpeg: str, encoder: str, pix_fmt: str) -> bool:
    try:
        out = subprocess.check_output([ffmpeg, '-hide_banner', '-h', f'encoder={encoder}'], text=True, stderr=subprocess.STDOUT)
        return pix_fmt in out
    except Exception:
        return False


def assemble_mp4(
    out_dir: Path,
    scratch_dir: Path,
    preset: str,
    jobs: list[int],
    fps: int,
    codec_mode: str = 'h264',
    crf: int | None = None,
) -> list[Path]:
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg:
        raise FileNotFoundError('ffmpeg not found for --mp4 assembly')

    missing = [f for f in jobs if not (out_dir / f'storm.{f:04d}.png').is_file() or (out_dir / f'storm.{f:04d}.png').stat().st_size == 0]
    if missing:
        preview = ', '.join(str(x) for x in missing[:10]) + (' ...' if len(missing) > 10 else '')
        raise FileNotFoundError(f'Cannot assemble MP4; missing/empty {len(missing)} frame(s): {preview}')

    codecs = ['h264', 'hevc'] if codec_mode == 'both' else [codec_mode]
    outputs: list[Path] = []
    for codec in codecs:
        if codec == 'h264':
            v_crf = str(crf if crf is not None else 15)
            v_args = ['-c:v', 'libx264', '-preset', 'slow', '-crf', v_crf, '-pix_fmt', 'yuv420p']
            suffix = '' if codec_mode == 'h264' else '_h264'
        else:
            v_crf = str(crf if crf is not None else 16)
            pix = 'yuv420p10le' if _ffmpeg_supports_pix_fmt(ffmpeg, 'libx265', 'yuv420p10le') else 'yuv420p'
            v_args = ['-c:v', 'libx265', '-preset', 'medium', '-crf', v_crf, '-pix_fmt', pix, '-tag:v', 'hvc1']
            suffix = '_hevc'

        movie = out_dir / f'StormEye_V2_{preset}_{jobs[0]:04d}_{jobs[-1]:04d}_{fps}fps{suffix}.mp4'
        local_part = scratch_dir / f'.{movie.name}.partial.mp4'
        dest_part = out_dir / f'.{movie.name}.partial.mp4'
        try:
            subprocess.run([
                ffmpeg, '-y', '-framerate', str(fps), '-start_number', str(jobs[0]),
                '-i', str(out_dir / 'storm.%04d.png'), '-frames:v', str(len(jobs)),
                *v_args,
                '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709',
                '-movflags', '+faststart', str(local_part),
            ], check=True)
            shutil.copy2(local_part, dest_part)
            with dest_part.open('rb') as fp:
                os.fsync(fp.fileno())
            dest_part.replace(movie)
            sync_filesystem()
            outputs.append(movie)
            print(f'[mp4/{codec}] {movie} ({movie.stat().st_size / (1024 * 1024):.1f} MB)', flush=True)
        except Exception:
            dest_part.unlink(missing_ok=True)
            raise
        finally:
            local_part.unlink(missing_ok=True)
    return outputs


def main() -> None:
    p = argparse.ArgumentParser(description='Per-frame StormEye V2 cloud generation + Cycles rendering.')
    p.add_argument('--preset', choices=('lookdev', 'hero_4k', 'ultra_4k'), default='ultra_4k')
    p.add_argument('--frames', default='1-144')
    p.add_argument('--resume', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--backend', choices=('numpy', 'cupy'), default='cupy')
    p.add_argument('--cycles-backend', choices=('auto', 'CUDA', 'OPTIX'), default='auto')
    p.add_argument('--mode', choices=('photoreal', 'vfl_parity'), default='photoreal')
    p.add_argument('--coarse', type=float, default=1.0)
    p.add_argument('--out', type=Path, help='Persistent output folder (e.g. Google Drive)')
    p.add_argument('--scratch', type=Path, help='Fast local ephemeral scratch folder for per-frame npy/vdb')
    p.add_argument('--blend', type=Path, help='Path to StormEye_V2.blend')
    p.add_argument('--blender', type=str, help='Path to Blender 5.x binary')
    p.add_argument('--samples', type=int, help='Override Cycles samples (e.g. 512 on A100 if needed)')
    p.add_argument('--draft', action='store_true', help='Fast 704x396 12-sample smoke/dry-run')
    p.add_argument('--exr', action='store_true')
    p.add_argument('--mp4', action='store_true')
    p.add_argument('--mp4-codec', choices=('h264', 'hevc', 'both'), default='h264')
    p.add_argument('--crf', type=int, help='Override ffmpeg CRF for --mp4')
    p.add_argument('--parity-only', action='store_true', help=argparse.SUPPRESS)
    args = p.parse_args()

    cfg_path = SCRIPT_ROOT / 'storm.json'
    cfg = json.loads(cfg_path.read_text(encoding='utf-8'))

    if args.parity_only:
        verify_numpy_cupy_parity(cfg, args.mode)
        return

    if not args.out:
        p.error('the following arguments are required: --out')

    jobs = parse_frames(args.frames, cfg['frames'])
    if args.mp4 and (args.exr or jobs != list(range(jobs[0], jobs[-1] + 1))):
        p.error('--mp4 requires a contiguous PNG frame range')

    gen_cache_py = SCRIPT_ROOT / 'gen_cache.py'
    render_cloud_py = DELIVER_DIR / 'render_cloud.py'
    if not render_cloud_py.is_file():
        raise FileNotFoundError(f'Missing render_cloud.py next to cloud_pipeline.py: {render_cloud_py}')

    if args.blend:
        blend_src = args.blend.resolve()
        if not blend_src.is_file():
            raise FileNotFoundError(f'Specified --blend file not found: {blend_src}')
    else:
        blend_src = (DELIVER_DIR / 'StormEye_V2.blend').resolve()
        if not blend_src.is_file():
            fallback = SCRIPT_ROOT / 'work/lookdev/StormEye_V2.blend'
            if fallback.is_file():
                blend_src = fallback.resolve()
            else:
                raise FileNotFoundError(f'Missing StormEye_V2.blend (checked {blend_src} and {fallback})')

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ext = 'exr' if args.exr else 'png'

    if args.scratch:
        scratch_dir = args.scratch.resolve()
    elif os.name != 'nt' and Path('/content').exists():
        scratch_dir = Path('/content/stormeye_scratch')
    elif os.name != 'nt':
        scratch_dir = Path(os.environ.get('TMPDIR', '/tmp')) / 'stormeye_scratch'
    else:
        scratch_dir = (SCRIPT_ROOT / 'work/temp/cloud_scratch').resolve()
    scratch_dir.mkdir(parents=True, exist_ok=True)
    if str(scratch_dir).startswith('/content/drive'):
        print(f'[warn] --scratch points inside Google Drive ({scratch_dir}); local /content is strongly recommended.', flush=True)

    effective_samples = args.samples if args.samples is not None else cfg['presets'][args.preset]['samples']
    sig_src = (
        sha256_file(cfg_path)
        + sha256_file(SCRIPT_ROOT / 'storm_field.py')
        + sha256_file(blend_src)
        + json.dumps({
            'preset': args.preset, 'mode': args.mode, 'coarse': float(args.coarse),
            'samples': int(effective_samples), 'draft': args.draft, 'ext': ext,
        }, sort_keys=True)
    )
    run_sig = hashlib.sha256(sig_src.encode('utf-8')).hexdigest()

    def is_frame_complete(frame: int) -> bool:
        target = out_dir / f'storm.{frame:04d}.{ext}'
        done_mark = target.with_suffix('.done')
        if not (args.resume and target.is_file() and done_mark.is_file()):
            return False
        try:
            return done_mark.read_text(encoding='utf-8').strip() == run_sig + ':' + sha256_file(target)
        except OSError:
            return False

    pending = [f for f in jobs if not is_frame_complete(f)]
    skipped = len(jobs) - len(pending)
    if skipped:
        print(f'[resume] skipping {skipped}/{len(jobs)} already-verified frame(s) in {out_dir}', flush=True)

    if pending:
        blender_exe = find_blender(args.blender)
        bpython = blender_python_exe(blender_exe)
        sub_env = build_sub_env(scratch_dir)
        print(
            f'[init] blender={blender_exe} | bpython={bpython} | script_root={SCRIPT_ROOT} | scratch={scratch_dir}',
            flush=True,
        )

        # Run CuPy parity check in a short-lived subprocess so this parent process holds 0 MB CUDA VRAM.
        if args.backend == 'cupy':
            subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), '--parity-only', '--mode', args.mode],
                env=sub_env,
                check=True,
            )

        # Copy .blend into scratch_dir so relative //vdb/<layer>/<layer>.####.vdb resolves locally.
        work_blend = scratch_dir / 'StormEye_V2.blend'
        shutil.copy2(blend_src, work_blend)

        t_run = time.monotonic()
        for idx, f in enumerate(pending, start=1):
            target = out_dir / f'storm.{f:04d}.{ext}'
            done_mark = target.with_suffix('.done')
            t_frame = time.monotonic()
            print(
                f'\n=== [{idx}/{len(pending)}] Frame {f:04d} ({args.preset}, backend={args.backend}, mode={args.mode}) ===',
                flush=True,
            )

            try:
                # 1) Generate fields -> sparse FP16 VDB in local scratch
                if args.backend == 'cupy':
                    subprocess.run([
                        sys.executable, str(gen_cache_py),
                        '--stage', 'field', '--preset', args.preset, '--frames', str(f),
                        '--out', str(scratch_dir), '--backend', 'cupy',
                        '--coarse', str(args.coarse), '--mode', args.mode,
                    ], env=sub_env, check=True)
                    subprocess.run([
                        str(bpython), str(gen_cache_py),
                        '--stage', 'vdb', '--preset', args.preset, '--frames', str(f),
                        '--out', str(scratch_dir), '--coarse', str(args.coarse), '--mode', args.mode,
                    ], env=sub_env, check=True)
                    # Free ~800 MB dense float16 .npy immediately before launching Cycles
                    cleanup_frame_scratch(scratch_dir, f, include_vdb=False)
                else:
                    subprocess.run([
                        str(bpython), str(gen_cache_py),
                        '--stage', 'all', '--preset', args.preset, '--frames', str(f),
                        '--out', str(scratch_dir), '--backend', 'numpy',
                        '--coarse', str(args.coarse), '--mode', args.mode,
                    ], env=sub_env, check=True)

                # 2) Render single frame via Blender Cycles + render_cloud.py
                cmd = [
                    str(blender_exe), '-b', '--factory-startup', '--disable-autoexec',
                    str(work_blend), '--python-exit-code', '1',
                    '-P', str(render_cloud_py), '--',
                    '--preset', args.preset, '--frames', str(f),
                    '--backend', args.cycles_backend, '--out-dir', str(out_dir),
                    '--no-resume', '--skip-signature-check', '--no-done-stamp',
                ]
                if args.draft:
                    cmd.append('--draft')
                if args.samples is not None:
                    cmd.extend(['--samples', str(args.samples)])
                if args.exr:
                    cmd.append('--exr')

                subprocess.run(cmd, env=sub_env, check=True)

                if not target.is_file() or target.stat().st_size == 0:
                    raise RuntimeError(f'Render succeeded but output missing/empty: {target}')
                stamp_tmp = out_dir / f'.{os.getpid()}.storm.{f:04d}.done.tmp'
                with stamp_tmp.open('w', encoding='utf-8') as fp:
                    fp.write(run_sig + ':' + sha256_file(target))
                    fp.flush()
                    try:
                        os.fsync(fp.fileno())
                    except OSError:
                        pass
                stamp_tmp.replace(done_mark)
                sync_filesystem()
            finally:
                # 3) Always clean up per-frame ephemeral npy & vdb even on error/interrupt
                cleanup_frame_scratch(scratch_dir, f, include_vdb=True)

            dt = time.monotonic() - t_frame
            avg = (time.monotonic() - t_run) / idx
            eta_min = avg * (len(pending) - idx) / 60.0
            print(
                f'[done] frame {f:04d} -> {target.name} ({target.stat().st_size / 1024:.0f} KB) '
                f'in {dt:.1f}s (ETA {eta_min:.1f} min)',
                flush=True,
            )

    if args.mp4:
        assemble_mp4(
            out_dir=out_dir,
            scratch_dir=scratch_dir,
            preset=args.preset,
            jobs=jobs,
            fps=int(cfg['fps']),
            codec_mode=args.mp4_codec,
            crf=args.crf,
        )


if __name__ == '__main__':
    main()
