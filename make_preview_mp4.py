"""Assemble a local PNG image sequence into a playable H.264 MP4 via Blender 5.3 VSE (no external ffmpeg.exe).

Usage:
    blender.exe --background --factory-startup --python make_preview_mp4.py -- ^
        --input-dir <dir> --pattern "storm.%04d.png" --out <mp4_path> --fps 24
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from pathlib import Path

try:
    import bpy
except ImportError as exc:
    sys.exit(
        f'make_preview_mp4.py must be run inside Blender (missing bpy: {exc}).\n'
        'Example:\n'
        '  blender.exe --background --factory-startup --python make_preview_mp4.py -- '
        '--input-dir <dir> --pattern "storm.%04d.png" --out <out.mp4> --fps 24'
    )


def collect_frames(input_dir: Path, pattern: str) -> list[Path]:
    if not input_dir.is_dir():
        raise FileNotFoundError(f'Input directory not found: {input_dir}')

    if '%' in pattern:
        parts = re.split(r'(%0?\d*d)', pattern)
        if len(parts) < 3:
            raise ValueError(f'Unsupported printf pattern (expected %d or %0Nd): {pattern!r}')
        regex_str = '^' + ''.join(r'(\d+)' if i % 2 == 1 else re.escape(p) for i, p in enumerate(parts)) + '$'
        rx = re.compile(regex_str)
        matched: list[tuple[int, str, Path]] = []
        for entry in input_dir.iterdir():
            if not entry.is_file():
                continue
            m = rx.fullmatch(entry.name)
            if m:
                matched.append((int(m.group(1)), entry.name, entry))
        matched.sort(key=lambda item: (item[0], item[1]))
        return [item[2] for item in matched]

    return sorted(p for p in input_dir.glob(pattern) if p.is_file())


def main() -> None:
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    p = argparse.ArgumentParser(description='Encode PNG sequence to H.264 MP4 using Blender 5.3 VSE.')
    p.add_argument('--input-dir', type=Path, required=True, help='Folder containing input PNG frames')
    p.add_argument('--pattern', default='storm.%04d.png', help='Printf pattern (e.g. storm.%04d.png) or glob (*.png)')
    p.add_argument('--out', type=Path, required=True, help='Output .mp4 path')
    p.add_argument('--fps', type=int, default=24, help='Playback framerate (default: 24)')
    args = p.parse_args(argv)

    if args.fps <= 0:
        p.error('--fps must be positive')

    t0 = time.monotonic()
    input_dir = args.input_dir.resolve()
    frames = collect_frames(input_dir, args.pattern)
    if not frames:
        raise FileNotFoundError(f'No frames matched {args.pattern!r} in {input_dir}')

    first_img = bpy.data.images.load(str(frames[0]), check_existing=False)
    try:
        width, height = int(first_img.size[0]), int(first_img.size[1])
    finally:
        bpy.data.images.remove(first_img)
    if width <= 0 or height <= 0:
        raise RuntimeError(f'Invalid image dimensions in {frames[0]}: {width}x{height}')

    # H.264 yuv420p requires even width and height.
    enc_w = width - (width % 2)
    enc_h = height - (height % 2)
    if (enc_w, enc_h) != (width, height):
        print(f'[warn] Adjusted odd frame size {width}x{height} -> {enc_w}x{enc_h} for H.264', flush=True)

    scene = bpy.context.scene
    scene.render.resolution_x = enc_w
    scene.render.resolution_y = enc_h
    scene.render.resolution_percentage = 100
    scene.render.fps = args.fps
    scene.render.fps_base = 1.0
    scene.frame_start = 1
    scene.frame_end = len(frames)

    # Preserve already-tonemapped sRGB PNGs (avoid applying AgX a second time).
    scene.view_settings.view_transform = 'Standard'
    scene.view_settings.look = 'None'
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0
    if hasattr(scene, 'sequencer_colorspace_settings'):
        scene.sequencer_colorspace_settings.name = 'sRGB'

    scene.render.use_sequencer = True
    scene.render.use_compositing = False

    se = scene.sequence_editor or scene.sequence_editor_create()
    strips = se.strips if hasattr(se, 'strips') else se.sequences
    for existing in list(strips):
        strips.remove(existing)

    strip = strips.new_image(name='preview_seq', filepath=str(frames[0]), channel=1, frame_start=1)
    for frame_path in frames[1:]:
        strip.elements.append(frame_path.name)
    if hasattr(strip, 'colorspace_settings'):
        strip.colorspace_settings.name = 'sRGB'

    out_path = args.out.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = out_path.suffix or '.mp4'
    tmp_path = out_path.with_name(f'.{os.getpid()}.{out_path.stem}.part{suffix}')

    img_set = scene.render.image_settings
    if hasattr(img_set, 'media_type'):
        img_set.media_type = 'VIDEO'
    img_set.file_format = 'FFMPEG'

    ff = scene.render.ffmpeg
    ff.format = 'MPEG4'
    ff.codec = 'H264'
    ff.constant_rate_factor = 'HIGH'
    ff.ffmpeg_preset = 'GOOD'
    ff.gopsize = max(12, args.fps // 2)
    ff.audio_codec = 'NONE'

    scene.render.use_file_extension = False
    scene.render.filepath = str(tmp_path)

    try:
        bpy.ops.render.render(animation=True)
        if not tmp_path.is_file() or tmp_path.stat().st_size == 0:
            raise RuntimeError(f'Blender VSE render did not produce output: {tmp_path}')
        tmp_path.replace(out_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    print(
        f'[preview_mp4] {len(frames)} frame(s) ({enc_w}x{enc_h} @ {args.fps}fps) -> '
        f'{out_path} ({out_path.stat().st_size / 1024:.1f} KB) in {time.monotonic() - t0:.2f}s',
        flush=True,
    )


if __name__ == '__main__':
    main()
