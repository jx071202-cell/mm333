"""4K cinema-grade finishing & audio-video muxing master tool for StormEye V2.

Designed for Colab A100 (with system ffmpeg) using pure Python stdlib:
  - Validates 16-bit PNG sequence contiguity, IHDR uniformity, and IEND integrity.
  - Validates optional WAV audio (PCM or IEEE float) duration against video length.
  - Supports two looks:
      * clean         : zero video filters, native 16-bit PNG -> 4K BT.709 master.
      * cinema_subtle : subtle optical vignette (PI/7) + 35mm organic grain
                        (noise=alls=3:allf=t+u) with strict BT.709 color preservation.
  - Encodes universal 4K H.264 master (libx264 CRF 15, yuv420p, +faststart, AAC 320k),
    and optionally 10-bit 4K H.265 archive (--hevc, libx265 CRF 16, yuv420p10le, hvc1).
  - Always encodes on fast local scratch first, then fsync + atomic replace into --out-dir
    to avoid Google Drive FUSE stalls during MP4 +faststart relocation.

Examples:
  # Colab A100 live master render (H.264 + 10-bit H.265 with audio):
  python deliver/grade_and_mux.py \
      --frames-dir /content/drive/MyDrive/StormEye_V2/renders \
      --audio /content/drive/MyDrive/StormEye_V2/storm_audio.wav \
      --out-dir /content/drive/MyDrive/StormEye_V2/masters \
      --fps 24 --look cinema_subtle --hevc

  # Local audit without ffmpeg:
  python deliver/grade_and_mux.py \
      --frames-dir work/lookdev/renders/preview \
      --out-dir work/masters --fps 24 --look cinema_subtle --hevc --dry-run
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import re
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import time

PNG_SIG = b'\x89PNG\r\n\x1a\n'
PNG_IEND = b'\x00\x00\x00\x00IEND\xaeB\x60\x82'
PNG_COLOR_TYPES = {
    0: 'Grayscale',
    2: 'RGB',
    3: 'Indexed',
    4: 'Grayscale+Alpha',
    6: 'RGBA',
}

# Optical vignette in full-range RGB avoids YUV studio-black crushing; lossless planar swap
# (gbrp) satisfies vf_noise's planar 8-bit requirement before a single BT.709 RGB->YUV scale.
CINEMA_SUBTLE_VF = (
    'format=rgb24,vignette=PI/7,format=gbrp,'
    'noise=alls=3:allf=t+u,scale=out_color_matrix=bt709:out_range=tv'
)
BT709_FLAGS = (
    '-colorspace', 'bt709',
    '-color_primaries', 'bt709',
    '-color_trc', 'bt709',
    '-color_range', 'tv',
)


@dataclass(frozen=True)
class FrameSequence:
    frames_dir: Path
    pattern: str
    start_frame: int
    end_frame: int
    count: int
    width: int
    height: int
    bit_depth: int
    color_type: int
    total_bytes: int

    @property
    def color_label(self) -> str:
        return PNG_COLOR_TYPES.get(self.color_type, f'type={self.color_type}')

    @property
    def res_tag(self) -> str:
        return '4K' if self.width >= 3840 else f'{self.width}x{self.height}'


@dataclass(frozen=True)
class AudioInfo:
    path: Path
    format_label: str
    channels: int | None
    sample_rate: int | None
    bits_per_sample: int | None
    duration: float | None
    size_bytes: int


def parse_printf_pattern(pattern: str) -> tuple[re.Pattern[str], bool, int]:
    """Parse a single-placeholder printf frame pattern like 'storm.%04d.png'."""
    m = re.fullmatch(r'([^%]*)%(0?)(\d*)d([^%]*)', pattern)
    if not m:
        raise ValueError(f'Unsupported printf pattern (expected single %d or %0Nd): {pattern!r}')
    prefix, zero_pad, width_str, suffix = m.groups()
    pad_width = int(width_str) if width_str else 0
    rx = re.compile(f'^{re.escape(prefix)}(\\d+){re.escape(suffix)}$')
    return rx, bool(zero_pad and pad_width), pad_width


def inspect_png(path: Path) -> tuple[int, int, int, int, int]:
    """Validate PNG signature, IHDR metadata, and trailing IEND chunk."""
    size = path.stat().st_size
    if size < 45:
        raise ValueError(f'Corrupt/truncated PNG ({size} bytes): {path}')
    with path.open('rb') as fp:
        hdr = fp.read(33)
        if len(hdr) < 33 or hdr[:8] != PNG_SIG or hdr[8:16] != b'\x00\x00\x00\rIHDR':
            raise ValueError(f'Invalid PNG/IHDR header: {path}')
        width, height, bit_depth, color_type = struct.unpack('>IIBB', hdr[16:26])
        if width <= 0 or height <= 0:
            raise ValueError(f'Invalid PNG dimensions {width}x{height}: {path}')
        fp.seek(max(0, size - 32))
        tail = fp.read(32)
        if PNG_IEND not in tail:
            raise ValueError(f'Truncated PNG (missing IEND marker): {path}')
    return width, height, bit_depth, color_type, size


def validate_frames(frames_dir: Path, pattern: str) -> FrameSequence:
    """Verify PNG sequence exists, is contiguous, and has uniform valid headers."""
    if not frames_dir.is_dir():
        raise FileNotFoundError(f'Frames directory not found: {frames_dir}')

    rx, is_zero_padded, pad_width = parse_printf_pattern(pattern)
    matched: list[tuple[int, str, Path]] = []
    for entry in frames_dir.iterdir():
        if not entry.is_file():
            continue
        m = rx.fullmatch(entry.name)
        if not m:
            continue
        digits = m.group(1)
        num = int(digits)
        expected_digits = f'{num:0{pad_width}d}' if is_zero_padded else str(num)
        if digits != expected_digits:
            continue
        matched.append((num, entry.name, entry))

    if not matched:
        raise FileNotFoundError(f'No frames matched {pattern!r} in {frames_dir}')

    matched.sort(key=lambda item: (item[0], item[1]))
    nums = [item[0] for item in matched]
    if len(set(nums)) != len(nums):
        raise ValueError(f'Duplicate frame indices matched {pattern!r} in {frames_dir}')

    start_frame, end_frame = nums[0], nums[-1]
    expected_count = end_frame - start_frame + 1
    if len(nums) != expected_count:
        present = set(nums)
        missing = [f for f in range(start_frame, end_frame + 1) if f not in present]
        preview = ', '.join(str(x) for x in missing[:10]) + (' ...' if len(missing) > 10 else '')
        raise ValueError(
            f'Non-contiguous sequence ({start_frame}..{end_frame}): '
            f'missing {len(missing)} frame(s): {preview}'
        )

    ref_spec: tuple[int, int, int, int] | None = None
    total_bytes = 0
    for _, _, frame_path in matched:
        w, h, bit_depth, color_type, size = inspect_png(frame_path)
        spec = (w, h, bit_depth, color_type)
        if ref_spec is None:
            ref_spec = spec
        elif spec != ref_spec:
            raise ValueError(
                f'Frame format mismatch at {frame_path.name}: '
                f'{w}x{h} {bit_depth}-bit type={color_type} != '
                f'{ref_spec[0]}x{ref_spec[1]} {ref_spec[2]}-bit type={ref_spec[3]}'
            )
        total_bytes += size

    assert ref_spec is not None
    width, height, bit_depth, color_type = ref_spec
    if width % 2 != 0 or height % 2 != 0:
        raise ValueError(
            f'Odd frame resolution {width}x{height} is incompatible with yuv420p/yuv420p10le'
        )

    return FrameSequence(
        frames_dir=frames_dir,
        pattern=pattern,
        start_frame=start_frame,
        end_frame=end_frame,
        count=len(matched),
        width=width,
        height=height,
        bit_depth=bit_depth,
        color_type=color_type,
        total_bytes=total_bytes,
    )


def _inspect_wav(path: Path, size: int) -> AudioInfo:
    """Parse RIFF/WAVE fmt + data chunks directly (supports PCM and IEEE 32-bit float)."""
    with path.open('rb') as fp:
        riff = fp.read(12)
        if len(riff) < 12 or riff[:4] != b'RIFF' or riff[8:12] != b'WAVE':
            raise ValueError(f'Not a valid RIFF/WAVE file: {path}')
        fmt_tag = channels = sample_rate = byte_rate = block_align = bits_per_sample = None
        data_size = None
        while True:
            chunk_hdr = fp.read(8)
            if len(chunk_hdr) < 8:
                break
            chunk_id, chunk_size = struct.unpack('<4sI', chunk_hdr)
            chunk_start = fp.tell()
            if chunk_id == b'fmt ':
                if chunk_size < 16:
                    raise ValueError(f'Truncated WAV fmt chunk in {path}')
                fmt_bytes = fp.read(16)
                fmt_tag, channels, sample_rate, byte_rate, block_align, bits_per_sample = (
                    struct.unpack('<HHIIHH', fmt_bytes)
                )
            elif chunk_id == b'data':
                data_size = chunk_size
                if fmt_tag is not None:
                    break
            next_pos = chunk_start + chunk_size + (chunk_size & 1)
            if next_pos > size:
                break
            fp.seek(next_pos)

    if fmt_tag is None or data_size is None:
        raise ValueError(f'Incomplete WAV structure (missing fmt or data chunk): {path}')
    if not channels or not sample_rate or not block_align:
        raise ValueError(f'Invalid WAV stream parameters in {path}')
    nframes = data_size // block_align
    if nframes <= 0:
        raise ValueError(f'WAV contains zero audio samples: {path}')

    tag_names = {1: 'PCM', 3: 'IEEE-Float', 0xFFFE: 'Extensible'}
    fmt_name = tag_names.get(fmt_tag, f'fmt=0x{fmt_tag:x}')
    return AudioInfo(
        path=path,
        format_label=f'WAV/{fmt_name}',
        channels=channels,
        sample_rate=sample_rate,
        bits_per_sample=bits_per_sample,
        duration=nframes / sample_rate,
        size_bytes=size,
    )


def inspect_audio(audio_path: Path) -> AudioInfo:
    """Validate optional audio file and determine its duration."""
    if not audio_path.is_file():
        raise FileNotFoundError(f'Audio file not found: {audio_path}')
    size = audio_path.stat().st_size
    if size <= 0:
        raise ValueError(f'Audio file is empty: {audio_path}')

    with audio_path.open('rb') as fp:
        head = fp.read(12)
    if audio_path.suffix.lower() == '.wav' or (head[:4] == b'RIFF' and head[8:12] == b'WAVE'):
        return _inspect_wav(audio_path, size)

    # shortcut: non-WAV metadata relies on ffprobe when installed; extend only if non-WAV inputs become standard.
    ffprobe = shutil.which('ffprobe')
    duration: float | None = None
    if ffprobe:
        proc = subprocess.run(
            [
                ffprobe, '-v', 'error', '-show_entries', 'format=duration',
                '-of', 'default=noprint_wrappers=1:nokey=1', str(audio_path),
            ],
            capture_output=True, text=True, check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            try:
                duration = float(proc.stdout.strip())
            except ValueError:
                duration = None
    return AudioInfo(
        path=audio_path,
        format_label=audio_path.suffix.lstrip('.').upper() or 'AUDIO',
        channels=None,
        sample_rate=None,
        bits_per_sample=None,
        duration=duration,
        size_bytes=size,
    )


def ffmpeg_supports_pix_fmt(ffmpeg: str, encoder: str, pix_fmt: str) -> bool:
    proc = subprocess.run(
        [ffmpeg, '-hide_banner', '-h', f'encoder={encoder}'],
        capture_output=True, text=True, check=False,
    )
    return proc.returncode == 0 and pix_fmt in proc.stdout


def build_ffmpeg_cmd(
    ffmpeg: str,
    seq: FrameSequence,
    fps: int,
    look: str,
    codec: str,
    pix_fmt: str,
    output_path: Path,
    audio: AudioInfo | None,
    trim_audio_to_video: bool,
) -> list[str]:
    """Assemble an auditable, deterministic ffmpeg command for one master target."""
    cmd: list[str] = [
        ffmpeg, '-y', '-hide_banner', '-loglevel', 'warning', '-stats',
        '-framerate', str(fps),
        '-start_number', str(seq.start_frame),
        '-i', str(seq.frames_dir / seq.pattern),
    ]
    if audio is not None:
        cmd.extend(['-i', str(audio.path)])

    cmd.extend(['-map', '0:v:0'])
    if audio is not None:
        cmd.extend(['-map', '1:a:0'])

    cmd.extend(['-frames:v', str(seq.count)])

    if look == 'cinema_subtle':
        cmd.extend(['-vf', CINEMA_SUBTLE_VF])
    elif look != 'clean':
        raise ValueError(f'Unknown look: {look!r}')

    if codec == 'h264':
        cmd.extend([
            '-c:v', 'libx264',
            '-preset', 'slow',
            '-crf', '15',
            '-pix_fmt', pix_fmt,
        ])
    elif codec == 'hevc':
        cmd.extend([
            '-c:v', 'libx265',
            '-preset', 'medium',
            '-crf', '16',
            '-pix_fmt', pix_fmt,
            '-tag:v', 'hvc1',
        ])
    else:
        raise ValueError(f'Unsupported codec: {codec!r}')

    cmd.extend(BT709_FLAGS)

    if audio is not None:
        cmd.extend(['-c:a', 'aac', '-b:a', '320k'])
        if trim_audio_to_video:
            cmd.append('-shortest')
    else:
        cmd.append('-an')

    cmd.extend(['-movflags', '+faststart', str(output_path)])
    return cmd


def atomic_copy_to_dest(src: Path, dst: Path) -> None:
    """Stream local scratch file to destination dir, fsync, then atomically replace."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.parent / f'.{os.getpid()}.{dst.name}.part.mp4'
    try:
        with src.open('rb') as rfp, part.open('wb') as wfp:
            shutil.copyfileobj(rfp, wfp, 4 * 1024 * 1024)
            wfp.flush()
            os.fsync(wfp.fileno())
        part.replace(dst)
        if hasattr(os, 'sync'):
            os.sync()
    except Exception:
        part.unlink(missing_ok=True)
        raise


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description='4K cinema-grade finishing and audio/video muxing for StormEye V2.'
    )
    p.add_argument('--frames-dir', type=Path, required=True, help='Directory of 16-bit PNG frames')
    p.add_argument('--audio', type=Path, default=None, help='Optional master audio (e.g. storm_audio.wav)')
    p.add_argument('--out-dir', type=Path, required=True, help='Destination directory (e.g. Google Drive)')
    p.add_argument('--fps', type=int, default=24, help='Framerate (default: 24)')
    p.add_argument(
        '--look',
        choices=('clean', 'cinema_subtle'),
        default='cinema_subtle',
        help='Finishing look (default: cinema_subtle)',
    )
    p.add_argument(
        '--hevc',
        action='store_true',
        help='Also encode 10-bit 4K H.265 archive (libx265 CRF 16, yuv420p10le, hvc1)',
    )
    p.add_argument(
        '--pattern',
        default='storm.%04d.png',
        help='Printf frame filename pattern (default: storm.%%04d.png)',
    )
    p.add_argument(
        '--scratch',
        type=Path,
        default=None,
        help='Local fast scratch directory for ffmpeg encode (default: system temp dir)',
    )
    p.add_argument(
        '--dry-run',
        action='store_true',
        help='Validate frames/audio and print full auditable ffmpeg command(s) without encoding',
    )
    args = p.parse_args(argv)
    if args.fps <= 0:
        p.error('--fps must be positive')
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    frames_dir = args.frames_dir.resolve()
    out_dir = args.out_dir.resolve()
    audio_path = args.audio.resolve() if args.audio is not None else None

    seq = validate_frames(frames_dir, args.pattern)
    video_duration = seq.count / args.fps

    audio: AudioInfo | None = None
    trim_audio_to_video = False
    if audio_path is not None:
        audio = inspect_audio(audio_path)
        if audio.duration is not None and audio.duration > video_duration:
            trim_audio_to_video = True

    ffmpeg_bin = shutil.which('ffmpeg')
    if not args.dry_run and not ffmpeg_bin:
        raise FileNotFoundError('ffmpeg not found on PATH (required outside --dry-run)')
    ffmpeg_cmd_bin = ffmpeg_bin or 'ffmpeg'

    # Print structured preflight audit summary
    print(
        f'[frames] {seq.count} frame(s) ({seq.start_frame:04d}..{seq.end_frame:04d}), '
        f'{seq.width}x{seq.height} {seq.bit_depth}-bit {seq.color_label}, '
        f'{args.fps} fps -> {video_duration:.3f}s ({seq.total_bytes / (1024 * 1024):.1f} MB)',
        flush=True,
    )
    if seq.bit_depth != 16:
        print(
            f'[note] Input PNGs are {seq.bit_depth}-bit (production 4K master expects 16-bit PNGs).',
            flush=True,
        )

    if audio is not None:
        spec_parts = [audio.format_label]
        if audio.sample_rate:
            spec_parts.append(f'{audio.sample_rate} Hz')
        if audio.channels:
            spec_parts.append(f'{audio.channels}ch')
        if audio.bits_per_sample:
            spec_parts.append(f'{audio.bits_per_sample}-bit')
        dur_str = f'{audio.duration:.3f}s' if audio.duration is not None else 'unknown'
        print(
            f'[audio]  {audio.path} ({", ".join(spec_parts)}, duration={dur_str}, '
            f'{audio.size_bytes / (1024 * 1024):.2f} MB)',
            flush=True,
        )
        if audio.duration is not None:
            delta = audio.duration - video_duration
            if abs(delta) > (1.0 / args.fps):
                action = 'will trim trailing audio with -shortest' if trim_audio_to_video else 'audio shorter than video'
                print(
                    f'[warn]   Audio/video duration delta = {delta:+.3f}s '
                    f'(audio={audio.duration:.3f}s vs video={video_duration:.3f}s; {action})',
                    flush=True,
                )
        else:
            print('[warn]   Could not determine non-WAV audio duration locally (ffprobe not found).', flush=True)
    else:
        print('[audio]  none (video-only master)', flush=True)

    print(
        f'[look]   {args.look} '
        f'({"vf=" + CINEMA_SUBTLE_VF if args.look == "cinema_subtle" else "zero video filters"})',
        flush=True,
    )
    if args.dry_run and not ffmpeg_bin:
        print('[info]   ffmpeg not found locally (dry-run audit OK; run live on Colab with ffmpeg).', flush=True)

    # Plan targets: always H.264 universal master, plus 10-bit H.265 archive when --hevc is set.
    targets: list[tuple[str, str, str]] = [('h264', 'yuv420p', 'h264')]
    if args.hevc:
        hevc_pix = 'yuv420p10le'
        if not args.dry_run and not ffmpeg_supports_pix_fmt(ffmpeg_cmd_bin, 'libx265', 'yuv420p10le'):
            print('[warn]   ffmpeg libx265 lacks yuv420p10le support; falling back to yuv420p.', flush=True)
            hevc_pix = 'yuv420p'
        hevc_tag = 'hevc10' if hevc_pix == 'yuv420p10le' else 'hevc'
        targets.append(('hevc', hevc_pix, hevc_tag))

    stem = f'StormEye_V2_{seq.res_tag}_{args.look}_{args.fps}fps'

    if args.dry_run:
        preview_scratch = args.scratch.resolve() if args.scratch else Path(tempfile.gettempdir()) / 'stormeye_mux_scratch'
        for codec, pix_fmt, tag in targets:
            final_path = out_dir / f'{stem}_{tag}.mp4'
            local_tmp = preview_scratch / f'.{final_path.name}.tmp.mp4'
            cmd = build_ffmpeg_cmd(
                ffmpeg=ffmpeg_cmd_bin,
                seq=seq,
                fps=args.fps,
                look=args.look,
                codec=codec,
                pix_fmt=pix_fmt,
                output_path=local_tmp,
                audio=audio,
                trim_audio_to_video=trim_audio_to_video,
            )
            print(f'[dry-run/{codec}] target : {final_path}', flush=True)
            print(f'[dry-run/{codec}] scratch: {local_tmp} -> atomic copy/replace -> {final_path}', flush=True)
            print(f'[dry-run/{codec}] cmd    : {shlex.join(cmd)}', flush=True)
        return 0

    temp_ctx = None
    if args.scratch is not None:
        scratch_dir = args.scratch.resolve()
        scratch_dir.mkdir(parents=True, exist_ok=True)
    else:
        temp_ctx = tempfile.TemporaryDirectory(prefix='stormeye_mux_')
        scratch_dir = Path(temp_ctx.name)

    try:
        for codec, pix_fmt, tag in targets:
            final_path = out_dir / f'{stem}_{tag}.mp4'
            local_tmp = scratch_dir / f'.{os.getpid()}.{final_path.name}.tmp.mp4'
            cmd = build_ffmpeg_cmd(
                ffmpeg=ffmpeg_cmd_bin,
                seq=seq,
                fps=args.fps,
                look=args.look,
                codec=codec,
                pix_fmt=pix_fmt,
                output_path=local_tmp,
                audio=audio,
                trim_audio_to_video=trim_audio_to_video,
            )
            print(f'[encode/{codec}] {shlex.join(cmd)}', flush=True)
            t0 = time.monotonic()
            try:
                subprocess.run(cmd, check=True)
                if not local_tmp.is_file() or local_tmp.stat().st_size == 0:
                    raise RuntimeError(f'ffmpeg produced missing or empty file: {local_tmp}')
                atomic_copy_to_dest(local_tmp, final_path)
            finally:
                local_tmp.unlink(missing_ok=True)
            mb = final_path.stat().st_size / (1024 * 1024)
            print(
                f'[done/{codec}]   {final_path} ({mb:.1f} MB) in {time.monotonic() - t0:.1f}s',
                flush=True,
            )
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()

    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f'[error] {exc}', file=sys.stderr, flush=True)
        raise SystemExit(1)
