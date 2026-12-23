import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import bpy

LAYERS = ('mothership', 'rain_shaft', 'upper_canopy', 'scud')
PRESETS = ('lookdev', 'hero_4k', 'ultra_4k')


def gpu(scene, backend='auto'):
    pref = bpy.context.preferences.addons['cycles'].preferences
    pref.refresh_devices()
    if backend == 'auto':
        # Datacenter GPUs (A100/H100/V100) have no RT cores and Colab often lacks libnvoptix.
        has_datacenter = any(
            d.type == 'CUDA' and any(k in d.name.upper() for k in ('A100', 'H100', 'H200', 'V100'))
            for d in pref.devices
        )
        order = ['CUDA', 'OPTIX'] if has_datacenter else ['OPTIX', 'CUDA']
    else:
        order = [backend]

    for api in order:
        pref.compute_device_type = api
        devs = list(pref.get_devices_for_type(api)) if hasattr(pref, 'get_devices_for_type') else list(pref.devices)
        matches = [d for d in devs if d.type == api]
        if not matches:
            continue
        for d in pref.devices:
            d.use = False
        for d in devs:
            d.use = (d.type == api)
        scene.cycles.device = 'GPU'
        print('Cycles', api, [d.name for d in matches], flush=True)
        return
    detected = [(d.name, d.type) for d in pref.devices]
    raise RuntimeError(f'No requested NVIDIA backend ({order}) available; detected: {detected}')


def configure(s, preset, backend='auto'):
    s.render.engine = 'CYCLES'
    gpu(s, backend)
    r = s.render
    r.resolution_x = preset['width']
    r.resolution_y = preset['width'] * 9 // 16
    r.resolution_percentage = 100
    c = s.cycles
    c.samples = preset['samples']
    c.use_adaptive_sampling = True
    c.adaptive_threshold = preset['threshold']
    default_min = min(64, max(1, c.samples // 3)) if c.samples >= 3 else c.samples
    c.adaptive_min_samples = min(c.samples, int(preset.get('adaptive_min_samples', default_min)))
    c.volume_biased = True
    c.volume_step_rate = float(preset.get('step_rate', 1.25))
    c.volume_max_steps = 512
    c.volume_bounces = preset['bounces']
    c.max_bounces = c.volume_bounces + 8
    c.use_denoising = True
    c.denoiser = 'OPENIMAGEDENOISE'
    r.use_persistent_data = False
    r.use_file_extension = True
    if hasattr(r.image_settings, 'media_type'):
        r.image_settings.media_type = 'IMAGE'
    r.image_settings.file_format = 'PNG'
    r.image_settings.color_mode = 'RGB'
    r.image_settings.color_depth = '16'


def frames(spec, end):
    result = set()
    for part in spec.split(','):
        part = part.strip()
        if not part:
            continue
        bounds = list(map(int, part.split('-')))
        if len(bounds) > 2 or not 1 <= bounds[0] <= bounds[-1] <= end:
            raise ValueError(part)
        result.update(range(bounds[0], bounds[-1] + 1))
    if not result:
        raise ValueError(f'Empty frame spec: {spec!r}')
    return sorted(result)


def check_grids(s, f, root=None):
    s.frame_set(f)
    deps = bpy.context.evaluated_depsgraph_get()
    volumes = [o for o in s.objects if o.type == 'VOLUME']
    if {o.name for o in volumes} != set(LAYERS) or len(volumes) != len(LAYERS):
        raise RuntimeError(f'Expected {LAYERS}, got {[o.name for o in volumes]}')
    for o in volumes:
        data = o.evaluated_get(deps).data
        if data.render.space != 'WORLD' or not data.is_sequence:
            raise RuntimeError(f'{o.name} must be a WORLD-space VDB sequence')
        data.grids.load()
        path = Path(bpy.path.abspath(data.grids.frame_filepath)).resolve()
        expected = f'{o.name}.{f:04}.vdb'
        if 'density' not in data.grids or path.name != expected:
            raise RuntimeError(f'Expected density in {expected}, got {path}')
        if root is not None and path != (root / 'vdb' / o.name / expected).resolve():
            raise RuntimeError(f'Volume outside the verified sequence: {path}')


def preflight(root, manifest, preset, jobs):
    if tuple(manifest.get('layers', ())) != LAYERS:
        raise ValueError('Rebuild the four mothership VDB layers and .blend')
    baked = manifest['preset']
    if PRESETS.index(baked) < PRESETS.index(preset):
        raise ValueError(f'{preset} requires at least a {preset} cache, found {baked}')
    voxels = manifest['presets'][baked]['voxel']
    for f in jobs:
        for i, name in enumerate(LAYERS):
            key = f'vdb/{name}/{name}.{f:04}.vdb'
            entry = manifest['files'].get(key)
            path = root / key
            if not entry or not path.is_file() or path.stat().st_size != entry['bytes']:
                raise FileNotFoundError(f'Missing or incomplete cache: {path}')
            if not entry['half'] or entry['voxel'] != voxels[i]:
                raise ValueError(f'Expected FP16 with voxel {voxels[i]}: {path}')


def checksum(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--preset', choices=(*PRESETS, '1080p', '4k'), default='4k')
    p.add_argument('--frames', default='1-144')
    p.add_argument('--backend', choices=['auto', 'CUDA', 'OPTIX'], default='auto')
    p.add_argument('--resume', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--mp4', action='store_true')
    p.add_argument('--exr', action='store_true')
    p.add_argument('--draft', action='store_true', help='Fast 704x396 12-sample dry-run')
    p.add_argument('--samples', type=int, help='Override Cycles samples')
    p.add_argument('--out-dir', type=Path, help='Override output directory for rendered frames')
    p.add_argument('--skip-signature-check', action='store_true', help='Allow runtime-generated VDB caches from cloud_pipeline.py')
    p.add_argument('--no-done-stamp', action='store_true', help='Skip writing .done stamps (used when cloud_pipeline.py owns .done)')
    p.add_argument('--validate-only', action='store_true', help='Verify all requested caches without rendering')
    a = p.parse_args(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else [])

    s = bpy.context.scene
    # A Windows-authored relative path may retain backslashes on Linux.
    for obj in s.objects:
        if obj.type == 'VOLUME' and obj.data.filepath.startswith('//'):
            obj.data.filepath = obj.data.filepath.replace('\\', '/')

    jobs = frames(a.frames, s.frame_end)
    if a.mp4 and (a.exr or jobs != list(range(jobs[0], jobs[-1] + 1))):
        p.error('MP4 requires a contiguous PNG frame range')

    if not bpy.data.filepath:
        p.error('Open a StormEye_V2.blend file before running render_cloud.py')
    blend = Path(bpy.data.filepath).resolve()
    root = blend.parent
    manifest_path = root / 'manifest.json'
    if not manifest_path.is_file():
        raise FileNotFoundError(f'Missing cache manifest alongside blend: {manifest_path}')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))

    if not a.skip_signature_check and s.get('storm_signature') != manifest['signature']:
        p.error('Cache signature changed. Rebuild StormEye_V2.blend')
    if s.render.fps != manifest['fps'] or s.frame_end != manifest['frames']:
        p.error('Frame rate or duration does not match manifest')

    if a.preset == '4k':
        a.preset = 'hero_4k'
    profile = 'hero_4k' if a.preset == '1080p' else a.preset
    if not a.skip_signature_check:
        preflight(root, manifest, profile, jobs)

    if a.validate_only:
        for f in jobs:
            for name in LAYERS:
                key = f'vdb/{name}/{name}.{f:04}.vdb'
                if checksum(root / key) != manifest['files'][key]['sha256']:
                    raise ValueError(key)
            check_grids(s, f, root)
            print(f'Validated frame {f} ({len(LAYERS)} layers)', flush=True)
        return

    setting = manifest['presets'][profile].copy()
    if a.preset == '1080p':
        setting['width'] = 1920
    if a.samples is not None:
        setting['samples'] = a.samples
    configure(s, setting, a.backend)
    if a.draft:
        s.render.resolution_x, s.render.resolution_y = 704, 396
        s.cycles.samples = 12
        s.cycles.adaptive_min_samples = 6
        s.cycles.volume_bounces = 8

    ext = 'exr' if a.exr else 'png'
    if a.exr:
        img = s.render.image_settings
        img.file_format = 'OPEN_EXR'
        img.color_depth = '16'
        img.exr_codec = 'ZIP'

    folder = a.out_dir.resolve() if a.out_dir else (root / 'renders' / a.preset / ext)
    folder.mkdir(parents=True, exist_ok=True)
    sig_meta = {'setting': setting, 'draft': a.draft, 'exr': a.exr}
    version = (
        checksum(blend)
        + checksum(Path(__file__))
        + hashlib.sha256(json.dumps(sig_meta, sort_keys=True).encode('utf-8')).hexdigest()
    )

    for f in jobs:
        digest = version
        inputs = []
        for name in LAYERS:
            key = f'vdb/{name}/{name}.{f:04}.vdb'
            entry = manifest['files'].get(key)
            if not entry:
                raise FileNotFoundError(f'Manifest missing {key}; run gen_cache.py first')
            inputs.append((root / key, entry['sha256']))
            digest += entry['sha256']
        target = folder / f'storm.{f:04}.{ext}'
        mark = target.with_suffix('.done')
        if a.resume and mark.is_file() and target.is_file():
            try:
                if mark.read_text(encoding='utf-8').strip() == digest + checksum(target):
                    continue
            except OSError:
                pass
        for path, expected in inputs:
            if not path.is_file():
                raise FileNotFoundError(f'Missing VDB cache for frame {f:04}: {path}')
            if not a.skip_signature_check and checksum(path) != expected:
                raise ValueError(path)
        check_grids(s, f, root)
        tmp = folder / f'.{os.getpid()}.{f:04}.{ext}'
        try:
            s.render.filepath = str(tmp)
            bpy.ops.render.render(write_still=True)
            if not tmp.is_file() or tmp.stat().st_size == 0:
                raise RuntimeError(f'Blender finished without writing {tmp}')
            test = bpy.data.images.load(str(tmp), check_existing=False)
            try:
                if tuple(test.size) != (s.render.resolution_x, s.render.resolution_y):
                    raise RuntimeError(
                        f'Rendered size mismatch: got {tuple(test.size)}, '
                        f'expected {(s.render.resolution_x, s.render.resolution_y)}'
                    )
            finally:
                bpy.data.images.remove(test)
            tmp.replace(target)
        except Exception:
            if tmp.is_file():
                tmp.unlink(missing_ok=True)
            raise
        if not a.no_done_stamp:
            stamp = folder / f'.{os.getpid()}.{f:04}.done'
            stamp.write_text(digest + checksum(target), encoding='utf-8')
            stamp.replace(mark)
        print('Completed', target, flush=True)

    if a.mp4:
        movie = folder / f'StormEye_{jobs[0]:04}_{jobs[-1]:04}.mp4'
        part = movie.with_suffix('.partial.mp4')
        try:
            subprocess.run([
                'ffmpeg', '-y', '-framerate', str(s.render.fps), '-start_number', str(jobs[0]),
                '-i', str(folder / 'storm.%04d.png'), '-frames:v', str(len(jobs)),
                '-c:v', 'libx264', '-preset', 'slow', '-crf', '15', '-pix_fmt', 'yuv420p',
                '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709',
                '-movflags', '+faststart', str(part),
            ], check=True)
            part.replace(movie)
        except Exception:
            part.unlink(missing_ok=True)
            raise


if __name__ == '__main__':
    main()
