#!/usr/bin/env python3
"""StormEye V2 Colab A100 render progress inspector and shard command generator.

Pure Python standard library (Linux/Colab & Windows compatible).
Scans a render directory for storm.XXXX.png + storm.XXXX.done stamps, reports
completed / corrupt-or-unverified / missing frames, disk usage, ETA from recent
frame timestamps, a compact 144-frame visual map, and copy-pasteable Colab
sharding commands for unfinished frames.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shlex
import statistics
import sys
from pathlib import Path

DEFAULT_COLAB_PROJECT = '/content/drive/MyDrive/StormEye_V2/deliver'
DEFAULT_COLAB_RENDERS = '/content/drive/MyDrive/StormEye_V2/renders'
DEFAULT_COLAB_BLENDER = '/content/blender/blender'
PRESETS = ('lookdev', 'hero_4k', 'ultra_4k')
SESSION_GAP_SEC = 2 * 3600.0  # Gaps > 2h are treated as cross-session breaks for ETA


def detect_default_total() -> int:
    here = Path(__file__).resolve().parent
    for cand in (here / 'storm.json', here.parent / 'storm.json'):
        if cand.is_file():
            try:
                frames = int(json.loads(cand.read_text(encoding='utf-8')).get('frames', 0))
                if frames > 0:
                    return frames
            except (OSError, ValueError, TypeError):
                pass
    return 144


def infer_preset(scan_dir: Path, explicit: str | None) -> str:
    if explicit:
        return explicit
    return scan_dir.name if scan_dir.name in PRESETS else 'ultra_4k'


def pick_glyphs() -> tuple[str, str, str, str, str]:
    """Return (bar_fill, bar_empty, map_done, map_bad, map_miss) safe for stdout."""
    enc = sys.stdout.encoding or 'ascii'
    try:
        '█░!·'.encode(enc)
        return ('█', '░', '█', '!', '·')
    except (UnicodeEncodeError, LookupError):
        return ('#', '.', '#', '!', '.')


def compress_ranges(frames: list[int]) -> str:
    if not frames:
        return ''
    nums = sorted(set(frames))
    parts: list[str] = []
    start = prev = nums[0]
    for n in nums[1:]:
        if n == prev + 1:
            prev = n
        else:
            parts.append(f'{start}' if start == prev else f'{start}-{prev}')
            start = prev = n
    parts.append(f'{start}' if start == prev else f'{start}-{prev}')
    return ','.join(parts)


def split_shards(frames: list[int], n_shards: int) -> list[list[int]]:
    if not frames or n_shards <= 0:
        return []
    ordered = sorted(set(frames))
    k = min(n_shards, len(ordered))
    base, rem = divmod(len(ordered), k)
    shards: list[list[int]] = []
    idx = 0
    for i in range(k):
        size = base + (1 if i < rem else 0)
        shards.append(ordered[idx:idx + size])
        idx += size
    return shards


def format_duration(seconds: float) -> str:
    if seconds < 60:
        return f'{seconds:.0f}s'
    if seconds < 3600:
        return f'{seconds / 60:.1f} min'
    total_min = int(round(seconds / 60))
    hours, mins = divmod(total_min, 60)
    return f'{hours}h {mins:02d}m'


def scan_renders(scan_dir: Path, total: int, min_bytes: int) -> dict:
    completed: list[int] = []
    corrupt: dict[int, tuple[int, str]] = {}
    missing: list[int] = []
    status: dict[int, str] = {}
    done_mtimes: list[tuple[float, int]] = []
    png_bytes = 0
    png_count = 0

    dir_exists = scan_dir.is_dir()
    for f in range(1, total + 1):
        if not dir_exists:
            missing.append(f)
            status[f] = 'miss'
            continue

        png = scan_dir / f'storm.{f:04d}.png'
        done = scan_dir / f'storm.{f:04d}.done'
        png_ok = png.is_file()
        done_exists = done.is_file()

        if png_ok:
            st = png.stat()
            size = st.st_size
            png_bytes += size
            png_count += 1

            done_valid = False
            done_mtime = st.st_mtime
            if done_exists:
                try:
                    dst = done.stat()
                    if dst.st_size > 0 and done.read_text(encoding='utf-8', errors='ignore').strip():
                        done_valid = True
                        done_mtime = dst.st_mtime
                except OSError:
                    done_valid = False

            if size >= min_bytes and done_valid:
                completed.append(f)
                status[f] = 'done'
                done_mtimes.append((done_mtime, f))
            else:
                reasons: list[str] = []
                if size == 0:
                    reasons.append('0B空文件')
                elif size < min_bytes:
                    reasons.append(f'{size / 1024:.1f}KB<{min_bytes / 1024:.0f}KB')
                if not done_exists:
                    reasons.append('缺.done')
                elif not done_valid:
                    reasons.append('.done无效')
                corrupt[f] = (size, ', '.join(reasons))
                status[f] = 'bad'
        elif done_exists:
            corrupt[f] = (0, '孤立.done(缺PNG)')
            status[f] = 'bad'
        else:
            missing.append(f)
            status[f] = 'miss'

    return {
        'dir_exists': dir_exists,
        'completed': completed,
        'corrupt': corrupt,
        'missing': missing,
        'status': status,
        'done_mtimes': done_mtimes,
        'png_bytes': png_bytes,
        'png_count': png_count,
    }


def estimate_eta(
    done_mtimes: list[tuple[float, int]], remaining: int, window: int = 16
) -> tuple[float | None, float | None, int, tuple[float, int] | None]:
    if not done_mtimes:
        return (None, None, 0, None)
    ordered = sorted(done_mtimes, key=lambda item: item[0])
    latest = ordered[-1]
    if remaining <= 0:
        return (None, 0.0, 0, latest)
    if len(ordered) < 2:
        return (None, None, 0, latest)

    recent_ts = [t for t, _ in ordered[-window:]]
    deltas = [b - a for a, b in zip(recent_ts, recent_ts[1:]) if b > a]
    valid = [d for d in deltas if d <= SESSION_GAP_SEC]
    if not valid:
        return (None, None, 0, latest)

    sec_per_frame = statistics.median(valid)
    return (sec_per_frame, sec_per_frame * remaining, len(valid), latest)


def resolve_colab_out(scan_dir: Path, preset: str, explicit_out: str | None) -> str:
    if explicit_out:
        return explicit_out
    raw = str(scan_dir)
    if raw.startswith('/content/'):
        return raw.rstrip('/')
    if os.name != 'nt':
        return str(scan_dir.resolve())
    return f'{DEFAULT_COLAB_RENDERS}/{preset}'


def build_colab_command(
    frame_spec: str,
    preset: str,
    out_path: str,
    project: str,
    blender: str,
    cycles_backend: str,
    samples: int | None,
) -> str:
    proj = project.rstrip('/')
    parts = [
        'python3', '-u', f'{proj}/cloud_pipeline.py',
        '--preset', preset, '--mode', 'photoreal',
        '--frames', frame_spec,
        '--backend', 'cupy', '--cycles-backend', cycles_backend,
        '--blend', f'{proj}/StormEye_V2.blend',
        '--blender', blender,
        '--out', out_path, '--resume',
    ]
    if samples is not None:
        parts.extend(['--samples', str(samples)])
    return ' '.join(shlex.quote(p) for p in parts)


def render_report(
    scan_dir: Path,
    total: int,
    min_kb: float,
    data: dict,
    shards_n: int,
    preset: str,
    out_path: str,
    project: str,
    blender: str,
    cycles_backend: str,
    samples: int | None,
) -> None:
    bar_fill, bar_empty, g_done, g_bad, g_miss = pick_glyphs()
    completed: list[int] = data['completed']
    corrupt: dict[int, tuple[int, str]] = data['corrupt']
    missing: list[int] = data['missing']
    status: dict[int, str] = data['status']
    unfinished = sorted(list(corrupt.keys()) + missing)

    n_done = len(completed)
    n_bad = len(corrupt)
    n_miss = len(missing)
    pct = (n_done / total * 100.0) if total else 0.0

    bar_w = 36
    filled = int(round(bar_w * n_done / total)) if total else 0
    bar = bar_fill * filled + bar_empty * (bar_w - filled)

    gb = data['png_bytes'] / (1024 ** 3)
    mb = data['png_bytes'] / (1024 ** 2)
    avg_mb = (mb / data['png_count']) if data['png_count'] else 0.0
    est_total_gb = (avg_mb * total / 1024.0) if data['png_count'] else 0.0

    sec_per_frame, eta_sec, sample_cnt, latest = estimate_eta(data['done_mtimes'], len(unfinished))

    print('=' * 72)
    print(f'StormEye V2 渲染进度巡检  |  目录: {scan_dir}')
    if not data['dir_exists']:
        print('[提示] 目录尚不存在，按 0 帧已完成估算并生成分片方案。')
    print('=' * 72)
    print(f'总进度: [{bar}] {n_done:3d}/{total} ({pct:5.1f}%)')
    print(f'帧状态: 已完成(PNG+.done) {n_done} | 损坏/残缺(<{min_kb:.0f}KB或缺.done) {n_bad} | 未渲染 {n_miss}')

    if data['png_count']:
        print(
            f'磁盘占: {gb:.3f} GB ({mb:.1f} MB, 共 {data["png_count"]} 张 PNG, '
            f'均值 {avg_mb:.2f} MB/帧, 预估 {total} 帧 ~{est_total_gb:.2f} GB)'
        )
    else:
        print('磁盘占: 0.000 GB (尚无 storm.XXXX.png)')

    if len(unfinished) == 0:
        eta_line = '0s (全部已完成，0 漏帧!)'
    elif sec_per_frame is not None and eta_sec is not None:
        eta_line = (
            f'约 {format_duration(eta_sec)} '
            f'(近 {sample_cnt} 段中位 {format_duration(sec_per_frame)}/帧, 剩余 {len(unfinished)} 帧)'
        )
    else:
        eta_line = f'N/A (需 >=2 帧同会话已完成帧才可估算, 剩余 {len(unfinished)} 帧)'
    if latest is not None:
        ts_str = dt.datetime.fromtimestamp(latest[0]).strftime('%Y-%m-%d %H:%M:%S')
        eta_line += f' | 最近完成: #{latest[1]:04d} @ {ts_str}'
    print(f'预计ETA: {eta_line}')

    # Compact 144-frame visual grid (24 frames/row = 1s @ 24fps)
    row_len = 24
    print(f'\n帧地图 (每行 {row_len} 帧=1s@24fps | {g_done}=已完成  {g_bad}=残缺/未验  {g_miss}=未渲染):')
    glyph_map = {'done': g_done, 'bad': g_bad, 'miss': g_miss}
    for row_start in range(1, total + 1, row_len):
        row_end = min(row_start + row_len - 1, total)
        cells = ''.join(glyph_map[status[f]] for f in range(row_start, row_end + 1))
        pad = ' ' * (row_len - (row_end - row_start + 1))
        row_done = sum(1 for f in range(row_start, row_end + 1) if status[f] == 'done')
        row_cnt = row_end - row_start + 1
        print(f'  {row_start:03d}-{row_end:03d} | {cells}{pad} | {row_done:2d}/{row_cnt:2d}')

    if corrupt:
        print(f'\n[注意] 损坏/残缺帧 ({n_bad} 帧, 范围: {compress_ranges(list(corrupt))}):')
        shown = sorted(corrupt.items())[:12]
        for f, (sz, reason) in shown:
            print(f'  - storm.{f:04d}.png ({sz / 1024:.1f} KB): {reason}')
        if len(corrupt) > len(shown):
            print(f'  ... 其余 {len(corrupt) - len(shown)} 帧已折叠（续渲 --resume 时会自动重渲）')

    if missing:
        print(f'\n未渲染帧 ({n_miss} 帧): {compress_ranges(missing)}')

    if shards_n > 0:
        print('\n' + '-' * 72)
        if not unfinished:
            print(f'分片建议 (--shards {shards_n}): 全部 {total} 帧已完成，无需分片，可直接合成 MP4!')
        else:
            shards = split_shards(unfinished, shards_n)
            print(
                f'Colab 分片命令 (--shards {shards_n} -> {len(shards)} 片, '
                f'覆盖全部 {len(unfinished)} 未完成帧, preset={preset}):'
            )
            if os.name == 'nt' and out_path.startswith('/content/'):
                print(f'  (Colab Drive 输出目标: {out_path}，可用 --out 覆盖)')
            for idx, shard in enumerate(shards, start=1):
                spec = compress_ranges(shard)
                cmd = build_colab_command(
                    frame_spec=spec,
                    preset=preset,
                    out_path=out_path,
                    project=project,
                    blender=blender,
                    cycles_backend=cycles_backend,
                    samples=samples,
                )
                print(f"\n[Shard {idx}/{len(shards)}] {len(shard)} 帧 | Notebook Cell 3: FRAMES = '{spec}'")
                print(f'  {cmd}')
        print('-' * 72)


def main() -> None:
    default_total = detect_default_total()
    p = argparse.ArgumentParser(
        description='巡检 StormEye V2 渲染目录进度、校验 .done 完整性，并生成 Colab 多片续渲命令。'
    )
    p.add_argument(
        '--dir', type=Path, default=Path(f'{DEFAULT_COLAB_RENDERS}/ultra_4k'),
        help='渲染输出目录 (默认: /content/drive/MyDrive/StormEye_V2/renders/ultra_4k)',
    )
    p.add_argument('--total', type=int, default=default_total, help=f'总帧数 (默认: {default_total})')
    p.add_argument('--min-kb', type=float, default=50.0, help='判定损坏/残缺帧的最小文件阈值 KB (默认: 50)')
    p.add_argument('--shards', type=int, default=0, help='将所有未完成帧均匀拆分成 N 段连续 Colab 续跑命令')
    p.add_argument('--preset', choices=PRESETS, default=None, help='生成命令所用 preset (默认按目录名推断或 ultra_4k)')
    p.add_argument('--cycles-backend', choices=('auto', 'CUDA', 'OPTIX'), default='CUDA', help='Cycles 后端 (默认: CUDA)')
    p.add_argument('--samples', type=int, default=None, help='可选：在生成命令中附加 --samples 覆盖')
    p.add_argument('--out', type=str, default=None, help='可选：覆盖生成命令中的 --out 目录')
    p.add_argument('--project', type=str, default=DEFAULT_COLAB_PROJECT, help='Colab deliver 目录路径')
    p.add_argument('--blender', type=str, default=DEFAULT_COLAB_BLENDER, help='Colab Blender 可执行路径')
    args = p.parse_args()

    if args.total < 1:
        p.error('--total 必须 >= 1')
    if args.shards < 0:
        p.error('--shards 必须 >= 0')
    if args.min_kb < 0:
        p.error('--min-kb 必须 >= 0')
    if args.dir.exists() and not args.dir.is_dir():
        p.error(f'--dir 不是目录: {args.dir}')

    preset = infer_preset(args.dir, args.preset)
    out_path = resolve_colab_out(args.dir, preset, args.out)
    data = scan_renders(args.dir, args.total, int(round(args.min_kb * 1024)))
    render_report(
        scan_dir=args.dir,
        total=args.total,
        min_kb=args.min_kb,
        data=data,
        shards_n=args.shards,
        preset=preset,
        out_path=out_path,
        project=args.project,
        blender=args.blender,
        cycles_backend=args.cycles_backend,
        samples=args.samples,
    )


if __name__ == '__main__':
    main()
