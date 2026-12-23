import argparse
import hashlib
import json
import time
from pathlib import Path

import hou

root = Path(__file__).resolve().parent
cfg = json.loads((root/'storm.json').read_text())
vex = (root/'storm.vfl').read_text()
parser = argparse.ArgumentParser()
parser.add_argument('--preset', choices=cfg['presets'], default='lookdev')
parser.add_argument('--frames', default='1')
parser.add_argument('--layers', default='all')
parser.add_argument('--cache-dir', type=Path)
parser.add_argument('--resume', action='store_true')
parser.add_argument('--save-hip', action='store_true')
args = parser.parse_args()
preset = cfg['presets'][args.preset]
out = root/('deliver' if args.preset != 'lookdev' else 'work/lookdev')
cache = (args.cache_dir or out/'vdb').resolve()
if not cache.is_relative_to(root) or cache.is_relative_to(root/'ref_v1'):
    parser.error('cache must be inside project outside ref_v1')
if not Path(hou.text.expandString('$HOUDINI_TEMP_DIR')).is_absolute() or not Path(hou.text.expandString('$HOUDINI_TEMP_DIR')).resolve().is_relative_to(root):
    parser.error('Load env.ps1 before starting hython')
frames = set()
for token in args.frames.split(','):
    ends = list(map(int, token.split('-')))
    if len(ends)>2 or not 1 <= ends[0] <= ends[-1] <= cfg['frames']:
        parser.error('bad frame range')
    frames.update(range(ends[0], ends[-1]+1))
layers = list(cfg['layers'])
if layers != ['mothership','rain_shaft','upper_canopy','scud'] or cfg['storm']['tilt'] != 0:
    parser.error('Use horizontal Y-up mesocyclone layers in VEX order')
wanted = layers if args.layers=='all' else args.layers.split(',')
if set(wanted)-set(layers):
    parser.error('unknown layer')
out.mkdir(parents=True, exist_ok=True)
(root/'deliver').mkdir(exist_ok=True)
(root/'work').mkdir(exist_ok=True)

def write(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)

rig = {k:cfg[k] for k in ('camera','storm','fps','frames')}
rig['coordinates'] = 'Blender metres, camera Rz(yaw) @ Rx(90+pitch+rise*u) @ Rz(roll), VDB T @ Rx(90+tilt) @ S'
write(root/'deliver/camera_rig.json', rig)
manifest = cache.parent/'manifest.json'
fields = {k:cfg[k] for k in ('seed','frames','fps','storm')}
fields['grids'] = [(name, cfg['layers'][name]['size'], cfg['layers'][name]['center']) for name in layers]
fields.update(preset=args.preset, voxel=preset['voxel'], steps=preset['steps'])
signature = hashlib.sha256((vex+json.dumps(fields)+Path(__file__).read_text()).encode()).hexdigest()
data = json.loads(manifest.read_text()) if manifest.exists() else {}
if data.get('signature') != signature:
    data = dict(signature=signature, preset=args.preset, files={})
data.update(presets=cfg['presets'], layers=layers, fps=cfg['fps'], frames=cfg['frames'])
hou.setFps(cfg['fps'])
hou.playbar.setFrameRange(1,cfg['frames'])
hou.playbar.setPlaybackRange(1,cfg['frames'])
hou.setFrame(min(frames))
obj = hou.node('/obj')
half = 'vdb_is_saved_as_half_float'
for name in wanted:
    start = time.monotonic()
    i = layers.index(name)
    spec = cfg['layers'][name]
    dx = preset['voxel'][i]
    geo = obj.createNode('geo',name,run_init_scripts=False)
    grid = geo.createNode('vdb','Fog')
    grid.setParms(dict(name1='density',class1=2,type1=0,voxelsize=dx))
    activate = grid.createOutputNode('vdbactivate','Bounds')
    for key in ('center','size'):
        activate.parmTuple(key).set(spec[key])
    sculpt = activate.createOutputNode('volumewrangle','Storm')
    controls = dict(layer=i, steps=preset['steps'], dx=dx, seed=float(cfg['seed']),
                    reference=(cfg['frames']-1)/(2*cfg['fps']))
    controls.update({k:float(cfg['storm'][k]) for k in ('inner','outer','shear','radius')})
    for key,value in controls.items():
        cls = hou.IntParmTemplate if isinstance(value,int) else hou.FloatParmTemplate
        sculpt.addSpareParmTuple(cls(key,key,1,default_value=(value,)))
    sculpt.parm('snippet').set(vex)
    clean = sculpt.createOutputNode('vdbactivate','Deactivate_and_prune')
    clean.setParms(dict(regiontype1=4,prune=1,tolerance=0,bgtolerance=0))
    node = clean.createOutputNode('null','OUT_density')
    node.setDisplayFlag(True)
    node.setRenderFlag(True)
    geo.layoutChildren()
    folder = cache/name
    folder.mkdir(parents=True,exist_ok=True)
    for f in sorted(frames):
        path = folder/f'{name}.{f:04}.vdb'
        key = path.relative_to(cache.parent).as_posix()
        old = data['files'].get(key)
        if args.resume and old and path.exists() and path.stat().st_size==old['bytes'] and hashlib.sha256(path.read_bytes()).hexdigest()==old['sha256']:
            continue
        hou.setFrame(f)
        g = hou.Geometry()
        cooked = node.geometry()
        if cooked is None:
            raise RuntimeError([(n.name(),n.errors()) for n in geo.children() if n.errors()])
        g.merge(cooked)
        if not g.prims():
            raise RuntimeError([(n.name(),n.errors()) for n in geo.children() if n.errors()])
        v = g.prim(0)
        assert v.activeVoxelCount()>0 and abs(v.voxelSize()[0]-dx)<1e-5
        if half in v.intrinsicNames() and not v.intrinsicReadOnly(half):
            v.setIntrinsicValue(half,1)
        tmp = path.with_suffix('.part.vdb')
        g.saveToFile(tmp.as_posix())
        check = hou.Geometry()
        check.loadFromFile(tmp.as_posix())
        p = check.prim(0)
        assert p.attribValue('name')=='density' and p.intrinsicValue('vdb_class')=='fog volume'
        assert p.activeVoxelCount()==v.activeVoxelCount()
        peak = p.intrinsicValue('volumemaxvalue')
        assert 0 < peak <= 1.501 and p.intrinsicValue('volumeminvalue')>=0
        fp16 = bool(p.intrinsicValue(half)) if half in p.intrinsicNames() else False
        if not fp16:
            raise RuntimeError(f'{path}: required OpenVDB FP16 storage missing')
        tmp.replace(path)
        info = dict(active=p.activeVoxelCount(),voxel=dx,peak=peak,half=fp16,bytes=path.stat().st_size,
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        data['files'][key]=info
        write(manifest,data)
        print(key,info,round(time.monotonic()-start,2),'s',flush=True)
        del p,v,check,g
        start = time.monotonic()
    if not args.save_hip:
        geo.destroy()
    else:
        geo.setDisplayFlag(False)
if args.save_hip:
    obj.layoutChildren()
    hou.setFrame(min(frames))
    hou.hipFile.save((root/'work/StormEye_V2.hipnc').as_posix(),save_to_recent_files=False)

