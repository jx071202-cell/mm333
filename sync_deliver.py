"""Audit, clean, sync, and validate the lightweight StormEye V2 deliver/ upload kit for Google Drive.

Default mode is --dry-run (strictly read-only, zero writes).
Pass --apply after approving lookdev/clay to clean stale VDB/cache artifacts, sync core scripts,
optionally rebuild deliver/StormEye_V2.blend with --rebuild-blend, and verify the upload whitelist.

Usage:
    python sync_deliver.py                                  # dry-run audit report
    python sync_deliver.py --dry-run --rebuild-blend        # preview full sync + blend rebuild
    python sync_deliver.py --apply --rebuild-blend          # execute clean + sync + rebuild + verify
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DELIVER = ROOT / 'deliver'

CLEANUP_TARGETS = (
    'vdb',
    'manifest.json',
    '__pycache__',
    'camera_rig.json',
)

REQUIRED_SYNC_FILES = (
    (ROOT / 'storm.json', 'storm.json'),
    (ROOT / 'storm_field.py', 'storm_field.py'),
    (ROOT / 'gen_cache.py', 'gen_cache.py'),
)

OPTIONAL_SYNC_FILES = (
    (ROOT / 'work/audio/storm_audio.wav', 'storm_audio.wav'),
)

REQUIRED_WHITELIST = (
    'StormEye_V2.blend',
    'storm.json',
    'storm_field.py',
    'gen_cache.py',
    'cloud_pipeline.py',
    'render_cloud.py',
    'render_cloud.sh',
    'StormEye_V2_Colab_A100.ipynb',
    'CLOUD_RENDER_GUIDE.md',
)

OPTIONAL_WHITELIST = (
    'storm_audio.wav',
    'export_ue5.py',
    'UE5_LINK_GUIDE.md',
    'ue5_import_storm.py',
    'check_render_progress.py',
    'COLAB_SHARD_GUIDE.md',
    'grade_and_mux.py',
)

TEXT_SUFFIXES = {'.py', '.json', '.sh', '.ipynb', '.md', '.txt'}

BLENDER_TEMP_KEYS = (
    'TEMP', 'TMP', 'TMPDIR', 'BLENDER_TEMP',
    'BLENDER_USER_RESOURCES', 'BLENDER_USER_CONFIG',
    'BLENDER_USER_SCRIPTS', 'BLENDER_USER_DATAFILES',
    'CUDA_CACHE_PATH', 'OPTIX_CACHE_PATH', 'XDG_CACHE_HOME',
    'PYTHONPYCACHEPREFIX', 'APPDATA', 'LOCALAPPDATA',
)


def fmt_size(n: int) -> str:
    if n >= 1024 * 1024:
        return f'{n / (1024 * 1024):.2f} MB'
    if n >= 1024:
        return f'{n / 1024:.1f} KB'
    return f'{n} B'


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def path_stats(path: Path) -> tuple[int, int]:
    """Return (file_count, total_bytes) for a file or directory."""
    if path.is_file() or path.is_symlink():
        return 1, path.stat().st_size if path.is_file() else 0
    if path.is_dir():
        count = 0
        total = 0
        for p in path.rglob('*'):
            if p.is_file():
                count += 1
                total += p.stat().st_size
        return count, total
    return 0, 0


def find_blender(explicit: str | None = None) -> Path:
    if explicit:
        p = Path(explicit)
        if p.is_file():
            return p.resolve()
        raise FileNotFoundError(f'Specified --blender executable not found: {explicit}')
    env_bl = os.environ.get('BLENDER')
    if env_bl and Path(env_bl).is_file():
        return Path(env_bl).resolve()
    candidates: list[Path] = []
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


def discover_cleanup_items() -> list[Path]:
    items: list[Path] = []
    seen: set[Path] = set()
    for rel in CLEANUP_TARGETS:
        p = DELIVER / rel
        if p.exists():
            rp = p.resolve()
            items.append(p)
            seen.add(rp)
    if DELIVER.is_dir():
        for p in sorted(DELIVER.rglob('*')):
            if any(p.resolve().is_relative_to(s) for s in seen):
                continue
            if (p.is_dir() and p.name == '__pycache__') or (p.is_file() and p.suffix == '.pyc'):
                items.append(p)
                seen.add(p.resolve())
    return items


def rebuild_blend(blender_exe: Path, preset: str) -> None:
    build_py = ROOT / 'build_blender.py'
    if not build_py.is_file():
        raise FileNotFoundError(f'Missing {build_py}')
    temp_root = ROOT / 'work/temp'
    env = os.environ.copy()
    for key in BLENDER_TEMP_KEYS:
        d = temp_root / key
        d.mkdir(parents=True, exist_ok=True)
        env[key] = str(d)
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    env['PYTHONNOUSERSITE'] = '1'

    cmd = [
        str(blender_exe), '--background', '--factory-startup', '--python-exit-code', '1',
        '--python', str(build_py), '--',
        '--preset', preset, '--allow-missing-cache',
        '--blend-out', str(DELIVER / 'StormEye_V2.blend'),
    ]
    print(f'[rebuild] Running: {" ".join(cmd)}', flush=True)
    print(f'[rebuild] TEMP/TMP redirected -> {temp_root} (zero C: writes)', flush=True)
    subprocess.run(cmd, cwd=str(ROOT), env=env, check=True)


def atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f'.{os.getpid()}.{dst.name}.tmp')
    try:
        shutil.copy2(src, tmp)
        tmp.replace(dst)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def main() -> int:
    p = argparse.ArgumentParser(
        description='Audit, clean, sync, and verify StormEye V2 deliver/ upload bundle for Google Drive.',
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true', default=True, help='Preview cleanup/sync/validation without modifying disk (default)')
    mode.add_argument('--apply', action='store_true', help='Apply cleanup, file sync, and optional .blend rebuild')
    p.add_argument('--rebuild-blend', action='store_true', help='Rebuild deliver/StormEye_V2.blend via Blender 5.3 --allow-missing-cache')
    p.add_argument('--preset', choices=('lookdev', 'hero_4k', 'ultra_4k'), default='ultra_4k', help='Preset for --rebuild-blend (default: ultra_4k)')
    p.add_argument('--blender', type=str, help='Explicit path to Blender 5.x binary')
    args = p.parse_args()

    apply_mode = bool(args.apply)
    mode_tag = 'APPLY' if apply_mode else 'DRY-RUN'
    print(f'=== StormEye V2 deliver/ Sync & Audit [{mode_tag}] ===')
    print(f'Root   : {ROOT}')
    print(f'Deliver: {DELIVER}\n')

    if not DELIVER.is_dir():
        print(f'[error] Missing deliver directory: {DELIVER}', file=sys.stderr)
        return 1

    # 1) Cleanup inventory (stale / oversized artifacts)
    cleanup_items = discover_cleanup_items()
    cleanup_files = 0
    cleanup_bytes = 0
    print('[1/4] Cleanup targets (stale/large artifacts blocked from Drive upload):')
    if not cleanup_items:
        print('  (clean - no stale artifacts found)')
    else:
        for item in cleanup_items:
            rel = item.relative_to(DELIVER).as_posix() + ('/' if item.is_dir() else '')
            fc, nb = path_stats(item)
            cleanup_files += fc
            cleanup_bytes += nb
            action = 'DELETE' if apply_mode else 'WOULD DELETE'
            print(f'  - [{action}] deliver/{rel:<24} ({fc} file(s), {nb:,} B / {fmt_size(nb)})')
            if apply_mode:
                resolved = item.resolve()
                if not resolved.is_relative_to(DELIVER.resolve()) or resolved == DELIVER.resolve():
                    raise RuntimeError(f'Refusing to delete outside deliver/: {resolved}')
                if item.is_dir():
                    shutil.rmtree(item)
                else:
                    item.unlink()
        verb = 'Reclaimed' if apply_mode else 'Will reclaim'
        print(f'  => {verb}: {cleanup_files} file(s), {cleanup_bytes:,} B ({fmt_size(cleanup_bytes)})')

    # 2) Sync core + optional files from project root
    print('\n[2/4] Core & optional file sync (root -> deliver/):')
    sync_plan: list[tuple[Path, Path, str, bool]] = []
    missing_sources: list[Path] = []
    for src, dst_name in REQUIRED_SYNC_FILES:
        dst = DELIVER / dst_name
        if not src.is_file():
            missing_sources.append(src)
            print(f'  - [MISSING] {src.relative_to(ROOT).as_posix()} -> deliver/{dst_name}')
            continue
        if dst.is_file() and sha256_file(src) == sha256_file(dst):
            status = 'SAME'
        elif dst.is_file():
            status = 'UPDATE'
        else:
            status = 'NEW'
        sync_plan.append((src, dst, status, True))

    for src, dst_name in OPTIONAL_SYNC_FILES:
        dst = DELIVER / dst_name
        if src.is_file():
            if dst.is_file() and sha256_file(src) == sha256_file(dst):
                status = 'SAME'
            elif dst.is_file():
                status = 'UPDATE'
            else:
                status = 'NEW'
            sync_plan.append((src, dst, status, False))
        else:
            note = 'present in deliver/' if dst.is_file() else 'not present (optional)'
            print(f'  - [OPT-SKIP] {src.relative_to(ROOT).as_posix():<28} ({note})')

    for src, dst, status, _req in sync_plan:
        nb = src.stat().st_size
        if status == 'SAME':
            tag = 'UP-TO-DATE'
        elif apply_mode:
            atomic_copy(src, dst)
            tag = f'COPIED ({status})'
        else:
            tag = f'WOULD COPY ({status})'
        print(f'  - [{tag:<19}] {src.relative_to(ROOT).as_posix():<28} -> deliver/{dst.name} ({nb:,} B / {fmt_size(nb)})')

    # 3) Optional StormEye_V2.blend rebuild
    print('\n[3/4] Blend rebuild (--rebuild-blend):')
    if args.rebuild_blend:
        blender_exe = find_blender(args.blender)
        if apply_mode:
            rebuild_blend(blender_exe, args.preset)
        else:
            print(f'  - [WOULD RUN] "{blender_exe}" --background --factory-startup --python-exit-code 1 '
                  f'--python "{ROOT / "build_blender.py"}" -- --preset {args.preset} '
                  f'--allow-missing-cache --blend-out "{DELIVER / "StormEye_V2.blend"}"')
            print(f'  - [ENV] TEMP/TMP/BLENDER_* -> {ROOT / "work/temp"} (zero C: drive writes)')
    else:
        print('  - (skipped; pass --rebuild-blend to regenerate deliver/StormEye_V2.blend)')

    # 4) Final whitelist & hygiene verification
    print('\n[4/4] Final Drive upload whitelist verification:')
    allowed = set(REQUIRED_WHITELIST) | set(OPTIONAL_WHITELIST)
    cleanup_resolved = {p.resolve() for p in cleanup_items}
    pending_sync_map = {dst.name: src for src, dst, _status, _req in sync_plan}

    # Build final file map: relative posix path -> Path to read for size/content validation
    final_files: dict[str, Path] = {}
    for p_cur in sorted(DELIVER.rglob('*')):
        if not p_cur.is_file():
            continue
        if not apply_mode and any(p_cur.resolve().is_relative_to(c) for c in cleanup_resolved):
            continue
        rel = p_cur.relative_to(DELIVER).as_posix()
        final_files[rel] = p_cur

    if not apply_mode:
        for dst_name, src in pending_sync_map.items():
            final_files[dst_name] = src

    errors: list[str] = []
    if missing_sources:
        errors.append(f'Missing required root source file(s): {[s.name for s in missing_sources]}')

    # Check required whitelist presence
    missing_req = [name for name in REQUIRED_WHITELIST if name not in final_files]
    if missing_req:
        errors.append(f'Missing required whitelist file(s): {missing_req}')

    # Hygiene checks: zero .vdb, zero .pyc, zero non-whitelist files, zero ref_v1 references
    bad_vdb = [rel for rel in final_files if rel.lower().endswith('.vdb')]
    bad_pyc = [rel for rel in final_files if rel.lower().endswith('.pyc') or '__pycache__' in rel.split('/')]
    unexpected = [rel for rel in final_files if rel not in allowed]
    ref_v1_hits: list[str] = []

    for rel, inspect_path in sorted(final_files.items()):
        if inspect_path.suffix.lower() in TEXT_SUFFIXES:
            text = inspect_path.read_text(encoding='utf-8', errors='replace')
            if 'ref_v1' in text:
                ref_v1_hits.append(rel)

    if bad_vdb:
        errors.append(f'Disallowed .vdb file(s) remaining: {bad_vdb}')
    if bad_pyc:
        errors.append(f'Disallowed .pyc/__pycache__ remaining: {bad_pyc}')
    if unexpected:
        errors.append(f'Non-whitelist file(s) remaining in deliver/: {unexpected}')
    if ref_v1_hits:
        errors.append(f'Found ref_v1 reference(s) in: {ref_v1_hits}')

    total_bytes = 0
    ordered_names = [n for n in REQUIRED_WHITELIST if n in final_files] + [n for n in OPTIONAL_WHITELIST if n in final_files]
    for name in ordered_names:
        fp = final_files[name]
        nb = fp.stat().st_size
        total_bytes += nb
        tag = 'REQ' if name in REQUIRED_WHITELIST else 'OPT'
        note = ' (from root)' if (not apply_mode and name in pending_sync_map and fp == pending_sync_map[name]) else ''
        print(f'  [{tag}] {name:<32} {nb:>10,} B  ({fmt_size(nb):>8}){note}')

    print('\n--- Summary ---')
    print(f'  Upload files   : {len(ordered_names)} ({len(REQUIRED_WHITELIST) - len(missing_req)}/{len(REQUIRED_WHITELIST)} required, '
          f'{sum(1 for n in OPTIONAL_WHITELIST if n in final_files)} optional)')
    print(f'  Exact bytes    : {total_bytes:,} B')
    print(f'  Estimated size : {fmt_size(total_bytes)}')
    print(f'  Hygiene checks : vdb={len(bad_vdb)}, pyc={len(bad_pyc)}, unexpected={len(unexpected)}, ref_v1={len(ref_v1_hits)}')

    if errors:
        print('\n[FAIL] Validation errors:')
        for err in errors:
            print(f'  - {err}')
        return 1

    if not apply_mode:
        print('\n[PASS] Dry-run audit clean. Run with --apply (and --rebuild-blend if needed) to execute.')
    else:
        print('\n[PASS] deliver/ is synced, clean, and verified ready for Google Drive upload.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
