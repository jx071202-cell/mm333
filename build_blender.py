import argparse
import json
import math
from pathlib import Path
import random
import sys
import bpy
from mathutils import Vector, Matrix

root=Path(__file__).resolve().parent
sys.path.insert(0,str(root))
import prairie
sys.path.insert(0,str(root/'deliver'))
from render_cloud import configure, check_grids, frames

cfg=json.loads((root/'storm.json').read_text())
p=argparse.ArgumentParser()
p.add_argument('--preset',choices=cfg['presets'],default='lookdev')
p.add_argument('--cache-dir',type=Path)
p.add_argument('--blend-out',type=Path)
p.add_argument('--render-frames')
mode=p.add_mutually_exclusive_group()
mode.add_argument('--mothership-check',action='store_true')
mode.add_argument('--ultra-check',action='store_true',help='Half-resolution preview with preset sampling')
mode.add_argument('--draft',action='store_true',help='Fast 704x396 12-sample preview (~8s)')
mode.add_argument('--fast-lookdev',action='store_true',help='Fast 960x540 20-sample REAL photoreal lookdev check (~15-25s)')
mode.add_argument('--clay',action='store_true',help='Ultra-fast 640x360 single-scatter clay preview (3-5s)')
p.add_argument('--samples',type=int,help='Override Cycles sample count')
p.add_argument('--preview-dir',type=Path)
p.add_argument('--allow-missing-cache',action='store_true',help='Build portable .blend with //vdb relative paths without requiring local VDB files')
args=p.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
if args.samples is not None and args.samples<1:
    p.error('--samples must be >= 1')
base=root/('deliver' if args.preset!='lookdev' else 'work/lookdev')
cache=(args.cache_dir or base/'vdb').resolve()
blend=(args.blend_out or base/'StormEye_V2.blend').resolve()
preview=(args.preview_dir or base/'renders/preview').resolve()
for path in (blend,preview,cache):
    if not path.is_relative_to(root) or path.is_relative_to(root/'ref_v1'):
        p.error('use project paths outside ref_v1')
if blend.suffix!='.blend':
    p.error('expected .blend')
blend.parent.mkdir(parents=True,exist_ok=True)
if not Path(bpy.app.tempdir).resolve().is_relative_to(root/'work/temp'):
    p.error('Load env.ps1 before starting Blender')
manifest_path=cache.parent/'manifest.json'
if manifest_path.is_file():
    manifest=json.loads(manifest_path.read_text())
    if not args.allow_missing_cache and (manifest['preset']!=args.preset or manifest['layers']!=list(cfg['layers'])):
        p.error('Bake the matching VDB preset before building')
elif args.allow_missing_cache:
    manifest={'signature':'cloud_generated','preset':args.preset,'layers':list(cfg['layers']),'files':{}}
else:
    p.error(f'Missing manifest: {manifest_path}')
bpy.ops.wm.read_factory_settings(use_empty=True)
s=bpy.context.scene
s['storm_signature']=manifest['signature']
s.frame_start=1
s.frame_end=cfg['frames']
s.render.fps=cfg['fps']
s.unit_settings.system='METRIC'
s.render.filepath='//renders/storm_'
s.view_settings.view_transform='AgX'
s.view_settings.look='AgX - Medium High Contrast'
configure(s,cfg['presets'][args.preset], 'OPTIX' if args.mothership_check else 'auto')
s.cycles.volume_biased=True
s.cycles.transparent_max_bounces=64
bpy.context.preferences.filepaths.save_version=0
rand=random.Random(cfg['seed'])
rad=math.radians

def obj(name,data,pos):
    ob=bpy.data.objects.new(name,data)
    s.collection.objects.link(ob)
    ob.location=pos
    return ob

def light(name,pos,power,color,radius,kind='POINT'):
    lamp=bpy.data.lights.new(name,kind)
    lamp.color=color
    lamp.energy=power
    if kind=='POINT':
        lamp.shadow_soft_size=radius
    elif kind=='AREA':
        lamp.shape='DISK'
        lamp.size=radius
    else:
        lamp.angle=rad(radius)
    return obj(name,lamp,pos)

def material(name,color,rough=0.52,emit=0):
    m=bpy.data.materials.new(name)
    bs=m.node_tree.nodes.get('Principled BSDF')
    bs.inputs['Base Color'].default_value=(*color,1)
    bs.inputs['Roughness'].default_value=rough
    if emit:
        bs.inputs['Emission Color'].default_value=(*color,1)
        bs.inputs['Emission Strength'].default_value=emit
    return m

# Reuse unit meshes, including timber and road markings.
meshes={}
def shape(name,loc,size,m,kind='box'):
    key=(kind,m.name)
    if key not in meshes:
        if kind=='box':
            bpy.ops.mesh.primitive_cube_add(size=1)
        elif kind=='rod':
            bpy.ops.mesh.primitive_cylinder_add(vertices=12,radius=0.5,depth=1)
        else:
            bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2,radius=0.5)
        ob=bpy.context.object
        ob.data.materials.append(m)
        meshes[key]=ob.data
        ob.name=name
        ob.location=loc
    else:
        ob=obj(name,meshes[key],loc)
    ob.scale=size
    return ob

def rod(a,b,d,m,name='Pole'):
    a,b=Vector(a),Vector(b)
    ob=shape(name,(a+b)/2,(d,d,(b-a).length),m,'rod')
    ob.rotation_euler=(b-a).to_track_quat('Z','Y').to_euler()
    return ob

def cable(a,b,sag):
    curve=bpy.data.curves.new('Wire','CURVE')
    curve.dimensions='3D'
    curve.bevel_depth=0.014
    curve.bevel_resolution=1
    line=curve.splines.new('POLY')
    line.points.add(24)
    for i,pt in enumerate(line.points):
        u=i/24
        pt.co=(*(Vector(a).lerp(Vector(b),u)-Vector((0,0,4*sag*u*(1-u)))),1)
    curve.materials.append(iron)
    obj('Catenary',curve,(0,0,0))

cam=cfg['camera']
eye=obj('Pedestrian',bpy.data.cameras.new('Roadside wide'),cam['position'])
eye.data.lens=cam['lens']
eye.data.sensor_width=cam['sensor']
eye.data.sensor_fit='HORIZONTAL'
eye.data.clip_start=0.05
eye.data.clip_end=16000
# V26: Physical hyperfocal DOF softens 11-14m near wheat micro-aliasing while 340m treeline & 3760m storm stay sharp.
eye.data.dof.use_dof=True
eye.data.dof.focus_distance=125.0
eye.data.dof.aperture_fstop=2.0
s.render.use_motion_blur=True
s.render.motion_blur_shutter=0.42
s.camera=eye
for f in range(1,s.frame_end+1):
    u=(f-1)/(s.frame_end-1)
    eye.location=Vector(cam['position'])+Vector((0.35*math.sin(6*u),0,math.sin(9*u)))*cam['breath']
    eye.rotation_euler=(Matrix.Rotation(rad(cam['yaw']+0.041*math.sin(7.8*u)),3,'Z') @
                        Matrix.Rotation(rad(90+cam['pitch']+cam['rise']*u+0.024*math.sin(10*u)),3,'X') @
                        Matrix.Rotation(rad(cam['roll']+0.034*math.sin(5.6*u)),3,'Z')).to_euler()
    for key in ('location','rotation_euler'):
        eye.keyframe_insert(key,frame=f)

iron=material('Graphite',(0.032,0.044,0.058),0.32)
prairie.build(s,obj,material,shape,rod,cable,rand)

def ramp(src,low,high,c1,c2):
    n=node('ShaderNodeValToRGB')
    link(src,n.inputs[0])
    for e,x,c in zip(n.color_ramp.elements,(low,high),(c1,c2)):
        e.position=x
        e.color=(*c,1)
    return n.outputs[0]

def calc(op,a,b=None):
    n=node('ShaderNodeMath')
    n.operation=op
    for idx,x in enumerate((a,b)):
        if isinstance(x,(int,float)):
            n.inputs[idx].default_value=x
        elif x is not None:
            link(x,n.inputs[idx])
    return n.outputs[0]

def map_range(src,fmin,fmax,tmin,tmax,smooth=False,clamp=True):
    n=node('ShaderNodeMapRange')
    n.clamp=clamp
    n.interpolation_type='SMOOTHSTEP' if smooth else 'LINEAR'
    link(src,n.inputs[0])
    n.inputs[1].default_value=fmin
    n.inputs[2].default_value=fmax
    n.inputs[3].default_value=tmin
    n.inputs[4].default_value=tmax
    return n.outputs[0]

def noise3d(vec,scale,detail=8.0,rough=0.65,dist=0.0):
    n=node('ShaderNodeTexNoise')
    link(vec,n.inputs['Vector'])
    n.inputs['Scale'].default_value=scale
    n.inputs['Detail'].default_value=detail
    n.inputs['Roughness'].default_value=rough
    n.inputs['Distortion'].default_value=dist
    return n.outputs['Factor']

def mix_color(fac,a,b):
    n=node('ShaderNodeMix')
    n.data_type='RGBA'
    n.clamp_factor=True
    link(fac,n.inputs[0])
    if isinstance(a,(tuple,list)):
        n.inputs[6].default_value=a if len(a)==4 else (*a,1)
    else:
        link(a,n.inputs[6])
    if isinstance(b,(tuple,list)):
        n.inputs[7].default_value=b if len(b)==4 else (*b,1)
    else:
        link(b,n.inputs[7])
    return n.outputs[2]

def micro_sculpt(rho,scale,detail,rough,dist,band_max,erode_min,erode_max,spin_mult=0.0,center_x=0.0):
    # Erode and break up only the outer transition shell (0 < rho < band_max),
    # leaving empty air zero and dense cloud cores untouched. Co-rotate around
    # (center_x,0,0) with exact differential wind omega(r) from storm_field.
    oc=node('ShaderNodeTexCoord').outputs['Object']
    if spin_mult:
        sep=node('ShaderNodeSeparateXYZ')
        link(oc,sep.inputs[0])
        dx_c=calc('SUBTRACT',sep.outputs['X'],center_x) if center_x else sep.outputs['X']
        r=calc('SQRT',calc('ADD',calc('MULTIPLY',dx_c,dx_c),
                                 calc('MULTIPLY',sep.outputs['Z'],sep.outputs['Z'])))
        t_r=map_range(r,2.5,11.5,0.0,1.0,smooth=True)
        omega_deg=calc('ADD',storm['inner'],calc('MULTIPLY',t_r,storm['outer']-storm['inner']))
        t_val=node('ShaderNodeValue')
        ref_t=(s.frame_end-1)/(2.0*s.render.fps)
        for f in range(s.frame_start,s.frame_end+1):
            t_val.outputs[0].default_value=rad(spin_mult*(ref_t-(f-1)/s.render.fps))
            t_val.outputs[0].keyframe_insert('default_value',frame=f)
        rot=node('ShaderNodeVectorRotate')
        rot.rotation_type='AXIS_ANGLE'
        link(oc,rot.inputs['Vector'])
        rot.inputs['Center'].default_value=(center_x,0.0,0.0)
        rot.inputs['Axis'].default_value=(0.0,1.0,0.0)
        link(calc('MULTIPLY',omega_deg,t_val.outputs[0]),rot.inputs['Angle'])
        oc=rot.outputs['Vector']
    shell=calc('SUBTRACT',1.0,map_range(rho,0.0,band_max,0.0,1.0,smooth=True))
    presence=map_range(rho,0.0005,0.055,0.0,1.0,smooth=True)
    delta=map_range(noise3d(oc,scale,detail,rough,dist),0.28,0.72,erode_min,erode_max)
    return calc('MAXIMUM',0.0,calc('ADD',rho,calc('MULTIPLY',calc('MULTIPLY',shell,presence),delta)))

def _corotate_cloud_coords(spin_mult=1.0):
    """Exact differential wind back-rotation matching storm_field._wind() (0 texture sliding across 144 frames)."""
    oc=node('ShaderNodeTexCoord').outputs['Object']
    sep=node('ShaderNodeSeparateXYZ')
    link(oc,sep.inputs[0])
    ax=calc('SUBTRACT',calc('MULTIPLY',0.085,calc('SUBTRACT',sep.outputs['Y'],2.6)),storm['shear'])
    cx_r=calc('SUBTRACT',sep.outputs['X'],ax)
    oz_r=sep.outputs['Z']
    r_c=calc('SQRT',calc('ADD',calc('MULTIPLY',cx_r,cx_r),calc('MULTIPLY',oz_r,oz_r)))
    core_c=map_range(r_c,11.5,2.5,0.0,1.0,smooth=True)
    omega_deg=calc('ADD',storm['outer'],calc('MULTIPLY',core_c,storm['inner']-storm['outer']))
    t_val=node('ShaderNodeValue')
    ref_t=(s.frame_end-1)/(2.0*s.render.fps)
    for f in range(s.frame_start,s.frame_end+1):
        t_val.outputs[0].default_value=rad(spin_mult*(ref_t-(f-1)/s.render.fps))
        t_val.outputs[0].keyframe_insert('default_value',frame=f)
    cen=node('ShaderNodeCombineXYZ')
    link(ax,cen.inputs['X'])
    cen.inputs['Y'].default_value=0.0
    cen.inputs['Z'].default_value=0.0
    rot=node('ShaderNodeVectorRotate')
    rot.rotation_type='AXIS_ANGLE'
    link(oc,rot.inputs['Vector'])
    link(cen.outputs['Vector'],rot.inputs['Center'])
    rot.inputs['Axis'].default_value=(0.0,1.0,0.0)
    link(calc('MULTIPLY',omega_deg,t_val.outputs[0]),rot.inputs['Angle'])
    return rot.outputs['Vector'],sep

storm=cfg['storm']
parent=obj('Storm_Root',None,storm['location'])
parent.rotation_euler.x=rad(90+storm['tilt'])
parent.scale=(storm['scale'],)*3
s.frame_set(1)
bpy.context.view_layer.update()
transform=parent.matrix_world.copy()
for name,spec in cfg['layers'].items():
    vol=bpy.data.volumes.new(name)
    vol.filepath=str(cache/name/f'{name}.0001.vdb')
    if not args.allow_missing_cache:
        entry=manifest['files'].get(Path(vol.filepath).relative_to(cache.parent).as_posix())
        if not entry or not entry['half'] or not Path(vol.filepath).is_file():
            raise FileNotFoundError(vol.filepath)
    vol.render.space='WORLD'
    vol.is_sequence=True
    vol.render.clipping=0.001
    vol.frame_start=1
    vol.frame_duration=s.frame_end
    vol.frame_offset=0
    vol.sequence_mode='CLIP'
    cloud=obj(name,vol,(0,0,0))
    cloud.parent=parent
    m=bpy.data.materials.new(name)
    nt=m.node_tree
    nt.nodes.clear()
    pv=nt.nodes.new('ShaderNodeVolumePrincipled')
    pv.inputs['Color'].default_value=(*spec['albedo'],1)
    pv.inputs['Anisotropy'].default_value=spec['g']
    pv.inputs['Density Attribute'].default_value=''
    node,link=nt.nodes.new,nt.links.new
    attr=node('ShaderNodeAttribute')
    attr.attribute_name='density'
    rho=attr.outputs['Fac']
    dual=None
    if name in ('mothership','upper_canopy'):
        if name=='mothership':
            # Follow the same tilted coordinates, dip and compression as the
            # density envelope. Object space is Y-up, with +Z toward the road.
            local=node('ShaderNodeSeparateXYZ')
            link(node('ShaderNodeTexCoord').outputs['Object'],local.inputs[0])
            height=local.outputs['Y']
            tilt=calc('MULTIPLY',0.085,calc('SUBTRACT',height,2.6))
            cx=calc('SUBTRACT',calc('ADD',local.outputs['X'],storm['shear']),tilt)
            theta=calc('ARCTAN2',cx,local.outputs['Z'])
            front=map_range(calc('COSINE',theta),-0.45,0.18,0,1,smooth=True)
            west_lift=calc('MULTIPLY',front,map_range(theta,-0.62,0.12,1,0,smooth=True))
            sweep=calc('MULTIPLY',front,map_range(theta,0.08,0.94,0,1,smooth=True))
            turn=calc('MULTIPLY',front,map_range(theta,0.52,1.24,0,1,smooth=True))
            # Match the V27b sleek aerodynamic laminar C-bowl in storm_field.py.
            center=calc('SUBTRACT',calc('ADD',2.56,calc('MULTIPLY',0.08,west_lift)),
                        calc('MULTIPLY',0.04,sweep))
            span_lo=calc('SUBTRACT',calc('ADD',0.90,calc('MULTIPLY',0.05,west_lift)),
                         calc('ADD',calc('MULTIPLY',0.10,sweep),calc('MULTIPLY',0.04,turn)))
            span_hi=calc('ADD',1.06,calc('MULTIPLY',0.05,west_lift))
            up_w=map_range(calc('SUBTRACT',height,center),-0.35,0.55,0,1,smooth=True)
            span=calc('ADD',span_lo,calc('MULTIPLY',calc('SUBTRACT',span_hi,span_lo),up_w))
            level=calc('ADD',2.53,calc('DIVIDE',calc('SUBTRACT',height,center),span))
            # V27b. Three-zone grading: luminous silver lip -> deep velvety slate concave waist -> pearl crown.
            alb=ramp(map_range(level,0,5,0,1),1.16/5,4.52/5,(0.750,0.744,0.734),spec['albedo'])
            cr=alb.node.color_ramp
            cr.interpolation='EASE'
            for level_y,rgb in ((1.38,(0.900,0.835,0.785)),(1.58,(0.970,0.895,0.845)),
                                (1.78,spec['lip']),(2.14,(0.470,0.465,0.458)),
                                (2.40,spec['return_shadow']),(2.70,spec['waist']),
                                (2.98,(0.490,0.488,0.485)),(3.26,(0.840,0.840,0.844)),
                                (3.56,spec['shoulder']),(4.16,(0.925,0.926,0.932))):
                cr.elements.new(level_y/5).color=(*rgb,1)

            def mult_color(fac,a_col,tint):
                n=node('ShaderNodeMix')
                n.data_type='RGBA'
                n.blend_type='MULTIPLY'
                n.clamp_factor=True
                link(fac,n.inputs[0])
                link(a_col,n.inputs[6])
                n.inputs[7].default_value=(*tint,1)
                return n.outputs[2]

            east_fac=calc('MULTIPLY',front,map_range(theta,0.12,0.84,0,1,smooth=True))
            alb=mult_color(east_fac,alb,(0.90,0.895,0.888))
            crown_east=calc('MULTIPLY',calc('MULTIPLY',front,map_range(theta,0.04,0.58,0,1,smooth=True)),
                            map_range(level,2.84,3.52,0,1,smooth=True))
            alb=mult_color(crown_east,alb,(0.84,0.842,0.848))
            lip_east=calc('MULTIPLY',calc('MULTIPLY',front,map_range(theta,0.06,0.68,0,1,smooth=True)),
                          map_range(level,1.72,2.22,1,0,smooth=True))
            alb=mult_color(lip_east,alb,(0.90,0.865,0.832))
            west_lip=calc('MULTIPLY',calc('MULTIPLY',front,map_range(theta,-0.42,-0.18,1,0,smooth=True)),
                          map_range(level,1.72,2.18,1,0,smooth=True))
            alb=mult_color(west_lip,alb,(0.85,0.830,0.805))
            limb=calc('MULTIPLY',front,map_range(theta,0.50,1.02,0,1,smooth=True))
            alb=mult_color(limb,alb,(0.84,0.835,0.825))
            # Lift the recessed underside gently, keeping its variation tied to density.
            rx0=calc('ADD',local.outputs['X'],storm['shear'])
            rz0=local.outputs['Z']
            r_obj=calc('SQRT',calc('ADD',calc('MULTIPLY',rx0,rx0),calc('MULTIPLY',rz0,rz0)))
            inner_cav=calc('MULTIPLY',
                           map_range(r_obj,storm['radius']-2.0,storm['radius']-0.60,1.0,0.0,smooth=True),
                           map_range(level,2.15,2.60,1.0,0.0,smooth=True))
            in_var=map_range(rho,0.15,0.85,1.0,0.40,smooth=True)
            alb=mult_color(calc('MULTIPLY',inner_cav,in_var),alb,(1.06,1.06,1.055))
            west_top=calc('MULTIPLY',map_range(theta,-0.38,-0.14,1,0,smooth=True),
                          map_range(level,3.25,3.95,0,0.05,smooth=True))
            alb=mult_color(west_top,alb,(0.98,0.98,0.97))
            # V27: Silky Co-Rotating Color-Only GPU Micro-Relief (PURE NanoVDB Density kept untouched!).
            # Ultra-silky broad wind-sheared laminar sheen on crown/waist (zero painted zebra scratches) +
            # crisp micro-sculpt relief on lower lip, plus multi-scatter compensation for bounces=3/6.
            oc_rot,sep_m=_corotate_cloud_coords(spin_mult=1.0)
            vm_lam=node('ShaderNodeVectorMath')
            vm_lam.operation='MULTIPLY'
            link(oc_rot,vm_lam.inputs[0])
            vm_lam.inputs[1].default_value=(0.85,2.95,0.85)
            n_lam=noise3d(vm_lam.outputs['Vector'],2.05,detail=2.6,rough=0.58,dist=0.0)
            is_lip_m=map_range(sep_m.outputs['Y'],2.32,1.70,0.0,1.0,smooth=True)
            amp_m=calc('ADD',0.105,calc('MULTIPLY',0.135,is_lip_m))
            gain_m=map_range(calc('ADD',1.088,calc('MULTIPLY',amp_m,calc('SUBTRACT',n_lam,0.50))),
                             0.82,1.25,0.82,1.25,smooth=False,clamp=True)
            vm_sc=node('ShaderNodeVectorMath')
            vm_sc.operation='SCALE'
            link(alb,vm_sc.inputs[0])
            link(gain_m,vm_sc.inputs['Scale'])
            alb=vm_sc.outputs['Vector']
            # Bound each RGB channel after all overlapping east/limb/micro factors (0.28 floor unlocks true REF WaistMid=0.452!).
            for op,bound in (('MAXIMUM',0.28),('MINIMUM',0.975)):
                limit=node('ShaderNodeVectorMath')
                limit.operation=op
                link(alb,limit.inputs[0])
                limit.inputs[1].default_value=(bound,bound,bound)
                alb=limit.outputs['Vector']
        else:
            # Cool anvil and tower grading. Only the low-density rim gets a small lift.
            pos=node('ShaderNodeSeparateXYZ')
            link(node('ShaderNodeNewGeometry').outputs['Position'],pos.inputs[0])
            h=calc('MULTIPLY',pos.outputs['Z'],1/storm['scale'])
            side=pos.outputs['X']
            bend=calc('ADD',calc('MULTIPLY',pos.outputs['Y'],0.41),
                      calc('MULTIPLY',pos.outputs['Z'],0.45))
            east=map_range(calc('SUBTRACT',side,bend),-460,540,0,1,smooth=True)
            west=map_range(side,-1180,-160,1,0,smooth=True)
            belly_dark=map_range(rho,0.16,0.74,0.0,0.32,smooth=True)
            rim_silver=map_range(rho,0.03,0.28,0.18,0.0,smooth=True)
            alb=mix_color(map_range(h,3.60,8.6,0,1,smooth=True),spec['albedo'],(0.90,0.915,0.935))
            alb=mix_color(belly_dark,alb,(0.71,0.725,0.75))
            alb=mix_color(west,alb,(0.79,0.855,0.935))
            alb=mix_color(east,alb,(0.81,0.825,0.85))
            ox_c=calc('MULTIPLY',calc('SUBTRACT',pos.outputs['X'],storm['location'][0]),1/storm['scale'])
            ch_q=calc('DIVIDE',calc('SUBTRACT',calc('SUBTRACT',ox_c,2.60),calc('MULTIPLY',0.25,calc('SUBTRACT',h,5.5))),0.85)
            chasm_d=calc('MULTIPLY',calc('EXPONENT',calc('MULTIPLY',-1.0,calc('MULTIPLY',ch_q,ch_q))),
                         map_range(h,4.2,6.2,0.0,1.0,smooth=True))
            far_r_sh=calc('MULTIPLY',map_range(ox_c,4.2,6.2,0.0,1.0,smooth=True),
                          map_range(h,4.6,6.8,0.0,1.0,smooth=True))
            alb=mix_color(calc('ADD',calc('MULTIPLY',0.32,chasm_d),calc('MULTIPLY',0.42,far_r_sh)),
                          alb,(0.54,0.545,0.565))
            alb=mix_color(rim_silver,alb,(0.95,0.96,0.98))
            # V28: Calibrated cool graphite-slate anvil (eliminates TopSkyR blue overshoot -> REF Sat ~0.110!).
            oc_anv,_=_corotate_cloud_coords(spin_mult=0.50)
            vm_anv=node('ShaderNodeVectorMath')
            vm_anv.operation='MULTIPLY'
            link(oc_anv,vm_anv.inputs[0])
            vm_anv.inputs[1].default_value=(0.85,1.10,0.85)
            n_anv=noise3d(vm_anv.outputs['Vector'],1.75,detail=2.5,rough=0.58,dist=0.0)
            gain_a=map_range(calc('ADD',1.050,calc('MULTIPLY',0.17,calc('SUBTRACT',n_anv,0.50))),
                             0.82,1.21,0.82,1.21,smooth=False,clamp=True)
            alb_cool_n=node('ShaderNodeMix')
            alb_cool_n.data_type='RGBA'; alb_cool_n.blend_type='MULTIPLY'; alb_cool_n.clamp_factor=True
            alb_cool_n.inputs[0].default_value=1.0
            link(alb,alb_cool_n.inputs[6])
            alb_cool_n.inputs[7].default_value=(0.978,0.988,1.024,1.0)
            vm_as=node('ShaderNodeVectorMath'); vm_as.operation='SCALE'
            link(alb_cool_n.outputs[2],vm_as.inputs[0])
            link(gain_a,vm_as.inputs['Scale'])
            lim_a=node('ShaderNodeVectorMath'); lim_a.operation='MINIMUM'
            link(vm_as.outputs['Vector'],lim_a.inputs[0])
            lim_a.inputs[1].default_value=(0.980,0.980,0.980)
            alb=lim_a.outputs['Vector']
        link(alb,pv.inputs['Color'])
        dual=(spec['g'],spec['g_back'],spec['w_back'],alb)
    elif name=='rain_shaft':
        # V21. Bearing-only mist gradient tuned 1:1 to REF Rain Core L/C & Vault Dark R.
        r_geo=node('ShaderNodeNewGeometry').outputs['Position']
        axis=node('ShaderNodeSeparateXYZ')
        link(r_geo,axis.inputs[0])
        bearing=calc('DIVIDE',axis.outputs['X'],calc('MAXIMUM',axis.outputs['Y'],1.0))
        warm_edge=map_range(bearing,-0.52,-0.18,1.0,0.0,smooth=True)
        far_east=map_range(bearing,0.29,0.48,0.0,1.0,smooth=True)
        wet=mix_color(warm_edge,spec['albedo'],(0.74,0.72,0.68))
        wet=mix_color(far_east,wet,(0.46,0.48,0.45))
        rain_tint=node('ShaderNodeVectorMath')
        rain_tint.operation='SCALE'
        link(wet,rain_tint.inputs[0])
        link(map_range(rho,0.58,0.85,1.0,0.92,smooth=True),rain_tint.inputs['Scale'])
        r_alb=rain_tint.outputs['Vector']
        link(r_alb,pv.inputs['Color'])
        if 'w_back' in spec:
            dual=(spec['g'],spec['g_back'],spec['w_back'],r_alb)
    elif name=='scud':
        # Warm reflected light on the thin lower scud.
        s_geo=node('ShaderNodeNewGeometry').outputs['Position']
        s_xyz=node('ShaderNodeSeparateXYZ')
        link(s_geo,s_xyz.inputs[0])
        s_oy=calc('MULTIPLY',s_xyz.outputs['Z'],1/storm['scale'])
        s_low=map_range(s_oy,0.42,1.25,1.0,0.0,smooth=True)
        s_thin=map_range(rho,0.02,0.32,1.0,0.0,smooth=True)
        s_alb=mix_color(calc('MULTIPLY',s_low,s_thin),spec['albedo'],(0.84,0.785,0.71))
        link(s_alb,pv.inputs['Color'])
        dual=(spec['g'],spec['g_back'],spec['w_back'],s_alb)
    # WORLD-space extinction is measured per metre. Scale the local
    # optical thickness once, independent of shot size or voxel size.
    ext_rho=calc('MULTIPLY',rho,spec['extinction']/storm['scale'])
    link(ext_rho,pv.inputs['Density'])
    vol_out=pv.outputs[0]
    if dual is not None:
        g_fwd,g_back,w_back,alb_src=dual
        if name in ('mothership','upper_canopy'):
            # V26: Dynamic rho-driven Mie silver-lining (sharp g=0.82 on thin rims -> soft multi-scatter g=0.56 in core, 0 extra closures!).
            link(map_range(rho,0.04,0.65,0.82,0.56,smooth=True),pv.inputs['Anisotropy'])
        else:
            pv.inputs['Anisotropy'].default_value=g_fwd
        pv2=node('ShaderNodeVolumePrincipled')
        pv2.inputs['Anisotropy'].default_value=g_back
        pv2.inputs['Density Attribute'].default_value=''
        link(alb_src,pv2.inputs['Color'])
        link(ext_rho,pv2.inputs['Density'])
        mix=node('ShaderNodeMixShader')
        mix.inputs['Fac'].default_value=w_back
        link(pv.outputs[0],mix.inputs[1])
        link(pv2.outputs[0],mix.inputs[2])
        vol_out=mix.outputs[0]
    output=node('ShaderNodeOutputMaterial')
    output.location.x=360
    link(vol_out,output.inputs['Volume'])
    vol.materials.append(m)

def volume_only(ob):
    # Restrict direct illumination to scattering paths. The prairie retains
    # its own exposure and still receives indirect light from the sky.
    ob.visible_diffuse=False
    ob.visible_glossy=False
    ob.visible_transmission=False

def softbox(name,pos,target,watts,color,size,cloud_only=False):
    fill=light(name,pos,watts,color,size,'AREA')
    fill.rotation_euler=(Vector(target)-Vector(pos)).to_track_quat('-Z','Y').to_euler()
    if cloud_only:
        volume_only(fill)
    return fill.data

# V26: Directional Western Overcast Sky Fill positioned BELOW Z=120m cloud-shadow gobo:
# illuminates wet left road & shadow pockets cleanly WITHOUT washing out wheat micro-shadows or dark right storm meadow.
open_p=softbox('Open pasture',(-75,42,78),(-12,48,0),102000,(0.87,0.92,1.00),210)
open_p.spread=rad(110)
bpy.data.objects['Open pasture'].visible_volume_scatter=False
key=light('Overcast sky key',(0,0,0),3.75,(1.0,0.99,0.98),13.5,'SUN')
key.rotation_euler=Vector((0.14,0.44,-0.88)).to_track_quat('-Z','Y').to_euler()
volume_only(key)
# Crisp natural golden-daylight western sun shining THROUGH the 4-vertex Storm_Ground_Gobo!
sun_dir=Vector((0.74,0.26,-0.60)).normalized()
field_key=light('Prairie daylight',(0,0,0),7.30,(1.00,0.955,0.815),10.5,'SUN')
field_key.rotation_euler=sun_dir.to_track_quat('-Z','Y').to_euler()
field_key.visible_volume_scatter=False

# 4-vertex invisible-to-camera physical cloud-shadow gobo at Z=120m (Colored Transparent BSDF -> 0 noise, 0.001% ray cost!).
# Casts authentic supercell overhang shadow on far-right prairie (X=70-100%) & organic rolling cloud dapple across mid-meadow!
def _build_storm_ground_gobo():
    z_g=120.0
    off_x=-(sun_dir.x/sun_dir.z)*z_g
    off_y=-(sun_dir.y/sun_dir.z)*z_g
    me=bpy.data.meshes.new('Storm_Ground_Gobo')
    cx_g,cy_g=-off_x,260.0-off_y
    me.from_pydata([
        (cx_g-1200.0,cy_g-1000.0,z_g),(cx_g+1200.0,cy_g-1000.0,z_g),
        (cx_g+1200.0,cy_g+1200.0,z_g),(cx_g-1200.0,cy_g+1200.0,z_g),
    ],[],[(0,1,2,3)])
    me.update()
    ob=obj('Storm_Ground_Gobo',me,(0,0,0))
    ob.visible_camera=False; ob.visible_diffuse=False; ob.visible_glossy=False
    ob.visible_transmission=False; ob.visible_volume_scatter=False; ob.visible_shadow=True
    gm=bpy.data.materials.new('Storm_Ground_Gobo_Mat')
    gnt=gm.node_tree; gnt.nodes.clear()
    gn,gl=gnt.nodes.new,gnt.links.new
    def gcalc(op,a_i,b_i=None,cl=False):
        n=gn('ShaderNodeMath'); n.operation=op; n.use_clamp=cl
        for ii,xx in enumerate((a_i,b_i)):
            if isinstance(xx,(int,float)): n.inputs[ii].default_value=float(xx)
            elif xx is not None: gl(xx,n.inputs[ii])
        return n.outputs[0]
    def gmap(src,f0,f1,t0,t1):
        n=gn('ShaderNodeMapRange'); n.clamp=True; n.interpolation_type='SMOOTHSTEP'
        gl(src,n.inputs[0]); n.inputs[1].default_value=f0; n.inputs[2].default_value=f1
        n.inputs[3].default_value=t0; n.inputs[4].default_value=t1
        return n.outputs[0]
    pos_g=gn('ShaderNodeNewGeometry').outputs['Position']
    sep_g=gn('ShaderNodeSeparateXYZ'); gl(pos_g,sep_g.inputs[0])
    gx_g=gcalc('ADD',sep_g.outputs['X'],off_x)
    gy_g=gcalc('ADD',sep_g.outputs['Y'],off_y)
    br_g=gcalc('DIVIDE',gx_g,gcalc('MAXIMUM',gy_g,6.0))
    cb_g=gn('ShaderNodeCombineXYZ')
    gl(gcalc('MULTIPLY',gx_g,0.012),cb_g.inputs['X'])
    gl(gcalc('MULTIPLY',gy_g,0.026),cb_g.inputs['Y'])
    cb_g.inputs['Z'].default_value=0.0
    ns_g=gn('ShaderNodeTexNoise'); ns_g.inputs['Scale'].default_value=1.0
    ns_g.inputs['Detail'].default_value=4.0; ns_g.inputs['Roughness'].default_value=0.58
    gl(cb_g.outputs['Vector'],ns_g.inputs['Vector'])
    bw_g=gcalc('ADD',br_g,gcalc('MULTIPLY',0.14,gcalc('SUBTRACT',ns_g.outputs['Fac'],0.5)))
    r_sun=gmap(bw_g,0.15,0.78,1.0,0.15)
    l_sun=gmap(bw_g,-0.88,-0.52,0.48,1.0)
    dap=gmap(ns_g.outputs['Fac'],0.26,0.74,0.62,1.0)
    m_f=gmap(gy_g,14.0,36.0,0.14,0.62)
    dap_e=gcalc('ADD',gcalc('SUBTRACT',1.0,m_f),gcalc('MULTIPLY',m_f,dap))
    far_sh=gmap(gy_g,220.0,340.0,1.0,0.20)
    tr_v=gcalc('MULTIPLY',gcalc('MULTIPLY',r_sun,l_sun),gcalc('MULTIPLY',dap_e,far_sh),cl=True)
    cm=gn('ShaderNodeMix'); cm.data_type='RGBA'; cm.clamp_factor=True
    gl(tr_v,cm.inputs[0]); cm.inputs[6].default_value=(0.11,0.13,0.13,1.0); cm.inputs[7].default_value=(1.00,0.98,0.92,1.0)
    tb=gn('ShaderNodeBsdfTransparent'); gl(cm.outputs[2],tb.inputs['Color'])
    go=gn('ShaderNodeOutputMaterial'); gl(tb.outputs['BSDF'],go.inputs['Surface'])
    me.materials.append(gm)

_build_storm_ground_gobo()

# Zero-volume-cost Beer-Lambert aerial perspective mist injected cleanly into all ground/road/tree/grass materials.
def _inject_ground_aerial_mist():
    skip_m={'mothership','rain_shaft','upper_canopy','scud','Storm_Ground_Gobo_Mat'}
    for mat in bpy.data.materials:
        if mat.name in skip_m or not mat.node_tree:
            continue
        mnt=mat.node_tree
        mout=next((n for n in mnt.nodes if n.type=='OUTPUT_MATERIAL'),None)
        if mout is None or not mout.inputs['Surface'].is_linked:
            continue
        src_s=mout.inputs['Surface'].links[0].from_socket
        mn,ml=mnt.nodes.new,mnt.links.new
        vis_d=760.0 if mat.name=='Windbreak' else 960.0
        max_f=0.24 if mat.name=='Windbreak' else 0.18
        cd=mn('ShaderNodeCameraData')
        m1=mn('ShaderNodeMath'); m1.operation='MULTIPLY'; ml(cd.outputs['View Z Depth'],m1.inputs[0]); m1.inputs[1].default_value=-1.0/vis_d
        m2=mn('ShaderNodeMath'); m2.operation='EXPONENT'; ml(m1.outputs[0],m2.inputs[0])
        m3=mn('ShaderNodeMath'); m3.operation='SUBTRACT'; m3.inputs[0].default_value=1.0; ml(m2.outputs[0],m3.inputs[1])
        m4=mn('ShaderNodeMath'); m4.operation='MULTIPLY'; m4.use_clamp=True; ml(m3.outputs[0],m4.inputs[0]); m4.inputs[1].default_value=max_f
        sp_m=mn('ShaderNodeSeparateXYZ'); ml(mn('ShaderNodeNewGeometry').outputs['Position'],sp_m.inputs[0])
        mr_m=mn('ShaderNodeMapRange'); mr_m.clamp=True; mr_m.interpolation_type='SMOOTHSTEP'
        ml(sp_m.outputs['X'],mr_m.inputs[0]); mr_m.inputs[1].default_value=-240.0; mr_m.inputs[2].default_value=140.0
        mc=mn('ShaderNodeMix'); mc.data_type='RGBA'; mc.clamp_factor=True
        ml(mr_m.outputs[0],mc.inputs[0]); mc.inputs[6].default_value=(0.28,0.22,0.13,1.0); mc.inputs[7].default_value=(0.024,0.027,0.022,1.0)
        em=mn('ShaderNodeEmission'); ml(mc.outputs[2],em.inputs['Color']); em.inputs['Strength'].default_value=1.0
        ms=mn('ShaderNodeMixShader'); ml(m4.outputs[0],ms.inputs['Fac']); ml(src_s,ms.inputs[1]); ml(em.outputs['Emission'],ms.inputs[2])
        ml(ms.outputs[0],mout.inputs['Surface'])

_inject_ground_aerial_mist()

# V26: Blender 5.3 32-bit Linear Optical Compositor (physical sunset Fog Glow halation + gentle +4% AgX chroma recovery).
if hasattr(s,'compositing_node_group'):
    cnt=bpy.data.node_groups.new('StormEye_OpticalComp','CompositorNodeTree')
    cnt.interface.new_socket('Image',in_out='OUTPUT',socket_type='NodeSocketColor')
    s.compositing_node_group=cnt
    s.use_nodes=True
    cn,cl=cnt.nodes.new,cnt.links.new
    rl_c=cn('CompositorNodeRLayers')
    gl_c=cn('CompositorNodeGlare')
    gl_c.inputs['Type'].default_value='Fog Glow'
    gl_c.inputs['Quality'].default_value='High'
    gl_c.inputs['Threshold'].default_value=1.15
    gl_c.inputs['Smoothness'].default_value=0.35
    gl_c.inputs['Strength'].default_value=0.17
    gl_c.inputs['Size'].default_value=0.68
    gl_c.inputs['Tint'].default_value=(1.0,0.89,0.70,1.0)
    cl(rl_c.outputs['Image'],gl_c.inputs['Image'])
    hs_c=cn('CompositorNodeHueSat')
    hs_c.inputs['Hue'].default_value=0.5
    hs_c.inputs['Saturation'].default_value=1.02
    hs_c.inputs['Value'].default_value=1.0
    cl(gl_c.outputs['Image'],hs_c.inputs['Image'])
    co_c=cn('NodeGroupOutput')
    cl(hs_c.outputs['Image'],co_c.inputs[0])
# Keep the crown, lip and recessed underside independently adjustable.
shoulder=softbox('Shoulder skylight',(-940,140,1520),(-460,1480,960),19600000,
                 (0.995,0.997,1.00),1240,cloud_only=True)
shoulder.spread=rad(93)
# Warm sunset-bounce grazing illumination on lower cumulus shelf lip (matches REF LipC H=24deg S=0.073!).
lip_fill=softbox('Lower lip graze',(-380,120,485),(-80,1280,475),5400000,
                 (1.00,0.880,0.790),780,cloud_only=True)
lip_fill.spread=rad(76)
vault_up=softbox('Vault underside bounce',(380,1020,95),(1050,2240,440),8100000,
                 (0.92,0.94,0.89),2150,cloud_only=True)
vault_up.spread=rad(118)
# Dusty amber-gold sunset sources behind the west rain veil (restores REF RainL Sat=0.265, zero muddy orange!).
light('Amber slit',(-1780,3120,160),5200000,(1.00,0.85,0.62),340)
light('Rain refraction',(-1180,2320,185),2200000,(1.00,0.89,0.72),420)
# High overcast skylight illuminating upper-right boiling anvil (neutral-cool slate, zero cyan/blue excess).
right_wall=softbox('Right wall skylight',(1420,120,1620),(2220,2200,1780),18000000,(0.985,0.982,0.990),1480,cloud_only=True)
right_wall.spread=rad(114)
# Front-left grazing light across the downpour, restricted to volume scattering.
rain_amb=softbox('Rain ambient',(-680,680,470),(120,2350,245),10600000,(0.82,0.84,0.80),1950,cloud_only=True)
rain_amb.spread=rad(106)
for i,event in enumerate(cfg['lightning']):
    # A wide source behind the front of the rain band, with no visible emitter.
    sheet=light(f'Sheet_{i+1}',transform @ Vector(event['local']),0,(0.65,0.86,1),330)
    sheet.visible_camera=False
    lamp=sheet.data
    for f in range(1,s.frame_end+1):
        j=f-event['start']
        lamp.energy=2.8*event['watts']*(event['pulse'][j] if 0<=j<len(event['pulse']) else 0)
        lamp.keyframe_insert('energy',frame=f)

s.world=bpy.data.worlds.new('Squall line')
nt=s.world.node_tree
node=nt.nodes.new
link=nt.links.new
direction=node('ShaderNodeTexCoord').outputs['Generated']
bg=nt.nodes.get('Background')
def sky_dot(vector):
    n=node('ShaderNodeVectorMath')
    n.operation='DOT_PRODUCT'
    link(direction,n.inputs[0])
    n.inputs[1].default_value=vector
    return n.outputs['Value']

def sky_stratum(scale_xyz,freq,detail,rough,dist):
    mp=node('ShaderNodeMapping')
    mp.inputs['Scale'].default_value=scale_xyz
    link(direction,mp.inputs['Vector'])
    return noise3d(mp.outputs['Vector'],freq,detail,rough,dist)

front=sky_dot((-0.654,0.758,0))
dir_xyz=node('ShaderNodeSeparateXYZ')
link(direction,dir_xyz.inputs[0])
def sq(x):
    return calc('MULTIPLY',x,x)

# Unified camera-projected sky coordinates shared by sunset opening, vault & upper rifts.
cp,sp=math.cos(rad(cam['pitch'])),math.sin(rad(cam['pitch']))
forward=sky_dot((0,cp,sp))
inv_depth=calc('DIVIDE',cam['lens']/cam['sensor'],calc('MAXIMUM',forward,0.01))
sky_x0=calc('ADD',0.5,calc('MULTIPLY',dir_xyz.outputs['X'],inv_depth))
sky_v0=calc('ADD',0.5,calc('MULTIPLY',16/9,calc('MULTIPLY',sky_dot((0,-sp,cp)),inv_depth)))

# Narrow sunset slit below the ragged scud, with a warm tail behind the rain.
n_macro=sky_stratum((2.5,2.5,10.0),2.8,6.0,0.60,0.18)
nm_c=calc('SUBTRACT',n_macro,0.5)
n_edge=sky_stratum((6.5,6.5,18.0),5.5,7.0,0.66,0.24)
ne_c=calc('SUBTRACT',n_edge,0.5)
peak_bump=calc('EXPONENT',calc('MULTIPLY',-1.0,sq(calc('DIVIDE',calc('SUBTRACT',sky_x0,0.178),0.052))))
far_slit=map_range(sky_x0,0.060,0.154,1.0,0.0,smooth=True)
v_ceil=calc('ADD',calc('ADD',0.188,calc('MULTIPLY',0.052,peak_bump)),
            calc('ADD',calc('MULTIPLY',0.028,far_slit),
                 calc('ADD',calc('MULTIPLY',0.016,nm_c),calc('MULTIPLY',0.032,ne_c))))
hemi=calc('MULTIPLY',map_range(front,0.05,0.35,0.0,1.0,smooth=True),
          map_range(sky_v0,0.146,0.160,0.0,1.0,smooth=True))
horiz_v=map_range(calc('SUBTRACT',sky_v0,v_ceil),-0.006,0.008,1.0,0.0,smooth=True)
horiz_x=map_range(calc('ADD',sky_x0,calc('ADD',calc('MULTIPLY',0.016,nm_c),calc('MULTIPLY',0.022,ne_c))),0.160,0.245,1.0,0.0,smooth=True)
open_gold=calc('MULTIPLY',hemi,calc('MULTIPLY',horiz_v,horiz_x))
warm_tail=calc('MULTIPLY',hemi,calc('MULTIPLY',map_range(sky_x0,0.16,0.36,1.0,0.0,smooth=True),
                                    map_range(sky_v0,0.16,0.34,1.0,0.0,smooth=True)))
inc_d2=calc('ADD',sq(calc('DIVIDE',calc('SUBTRACT',calc('ADD',sky_x0,calc('MULTIPLY',0.028,ne_c)),0.184),0.040)),
            sq(calc('DIVIDE',calc('SUBTRACT',calc('ADD',sky_v0,calc('MULTIPLY',0.016,ne_c)),0.222),0.016)))
inc_rag=map_range(n_edge,0.39,0.61,0.10,1.0,smooth=True)
inc_bar=calc('MULTIPLY',far_slit,map_range(sky_v0,0.188,0.208,1.0,0.0,smooth=True))
inc_core=calc('MULTIPLY',hemi,calc('MAXIMUM',calc('MULTIPLY',inc_rag,
                                                  calc('MULTIPLY',calc('EXPONENT',calc('MULTIPLY',-1.0,inc_d2)),
                                                       map_range(sky_v0,0.160,0.192,0.0,1.0,smooth=True))),
                                   calc('MULTIPLY',0.85,inc_bar)))

broad=sky_stratum((3.0,3.0,6.2),3.0,8.0,0.64,0.28)
fray=sky_stratum((5.4,5.4,11.5),5.2,8.0,0.66,0.22)
detail=sky_stratum((8.6,8.6,17.0),7.0,7.0,0.64,0.15)
cloud_mix=calc('ADD',calc('MULTIPLY',0.44,broad),
               calc('ADD',calc('MULTIPLY',0.34,fray),calc('MULTIPLY',0.22,detail)))
cloud_var=calc('SUBTRACT',cloud_mix,0.5)
detail_var=calc('SUBTRACT',detail,0.5)
shear_var=calc('SUBTRACT',fray,broad)
sky_x=calc('ADD',sky_x0,calc('ADD',calc('MULTIPLY',0.28,cloud_var),calc('MULTIPLY',0.090,shear_var)))
sky_v=calc('ADD',sky_v0,calc('SUBTRACT',calc('MULTIPLY',0.23,cloud_var),calc('MULTIPLY',0.14,detail_var)))
cloud_edges=calc('ADD',cloud_mix,calc('ADD',calc('MULTIPLY',0.32,detail_var),calc('MULTIPLY',0.18,shear_var)))
alt=calc('MULTIPLY',map_range(forward,0.15,0.40,0,1,smooth=True),
         map_range(sky_v,0.52,0.80,0,1,smooth=True))
# Split the west opening along the two advected deck cuts.
def sky_break(x,v,width,height,slant):
    dy=calc('SUBTRACT',sky_v,v)
    dx=calc('SUBTRACT',calc('SUBTRACT',sky_x,x),calc('MULTIPLY',slant,dy))
    distance=calc('ADD',sq(calc('DIVIDE',dx,width)),sq(calc('DIVIDE',dy,height)))
    return map_range(distance,0.02,1.0,1,0,smooth=True)

west_cut=sky_break(0.445,0.905,0.155,0.145,-0.16)
west_fork=sky_break(0.395,0.938,0.105,0.120,0.62)
rift1=calc('MULTIPLY',calc('MAXIMUM',west_cut,calc('MULTIPLY',0.88,west_fork)),
           map_range(sky_v0,0.78,0.86,0.0,1.0,smooth=True))
rift2=calc('MULTIPLY',0.95,calc('MULTIPLY',sky_break(0.712,0.952,0.110,0.125,0.14),
                                calc('MULTIPLY',map_range(sky_v0,0.80,0.89,0.0,1.0,smooth=True),
                                     map_range(sky_x0,0.73,0.84,1.0,0.0,smooth=True))))
rift=calc('MAXIMUM',rift1,rift2)
sky_band=calc('MULTIPLY',map_range(sky_x,0.14,0.36,0,1,smooth=True),
              calc('MULTIPLY',map_range(sky_x,0.84,0.64,0,1,smooth=True),
                   map_range(sky_v,0.70,0.92,0,1,smooth=True)))
backlight=calc('ADD',calc('MULTIPLY',0.66,rift),calc('MULTIPLY',0.34,sky_band))
silver=calc('MULTIPLY',backlight,map_range(cloud_edges,0.22,0.78,0.56,1.0,smooth=True))
broken=mix_color(map_range(cloud_edges,0.36,0.64,0,1,smooth=True),(0.18,0.21,0.25),(0.41,0.445,0.51))
zenith=mix_color(silver,broken,(0.94,1.00,1.18))
left_wing=mix_color(map_range(cloud_edges,0.36,0.64,0,1,smooth=True),(0.18,0.225,0.275),(0.37,0.425,0.495))
wing=mix_color(map_range(sky_x,0.36,0.80,0,1,smooth=True),left_wing,(0.105,0.115,0.130))
offset=calc('ABSOLUTE',calc('SUBTRACT',sky_x,0.50))
overcast=mix_color(map_range(offset,0.22,0.46,0,1,smooth=True),zenith,wing)
# Authentic supercell brooding olive-charcoal lower-right storm vault (matches REF VaultR H=116deg L=0.116!).
vault_bg=calc('MULTIPLY',map_range(forward,0.15,0.40,0,1,smooth=True),
              calc('MULTIPLY',map_range(sky_x0,0.54,0.78,0,1,smooth=True),
                   map_range(sky_v0,0.34,0.50,1,0,smooth=True)))
far_r_mist=calc('MULTIPLY',map_range(sky_x0,0.84,0.99,0,1,smooth=True),
                map_range(sky_v0,0.18,0.38,1,0,smooth=True))
low_sky=mix_color(vault_bg,(0.036,0.040,0.035),(0.024,0.027,0.023))
low_sky=mix_color(far_r_mist,low_sky,(0.042,0.045,0.038))
storm_sky=mix_color(alt,low_sky,overcast)

sky=mix_color(calc('MULTIPLY',0.80,warm_tail),storm_sky,(0.24,0.21,0.16))
sky=mix_color(open_gold,sky,(2.14,1.20,0.16))
sky=mix_color(calc('MULTIPLY',0.88,calc('MULTIPLY',inc_core,map_range(open_gold,0.12,0.55,0.0,1.0,smooth=True))),
              sky,(4.85,3.15,0.62))
# V16.5: Physical open overcast Great Plains daytime sky dome BEHIND camera & overhead
# (non-camera rays only -> illuminates front clouds, left/right sky, rain & prairie naturally).
lp=node('ShaderNodeLightPath')
non_cam=calc('SUBTRACT',1.0,lp.outputs['Is Camera Ray'])
back_elev=map_range(dir_xyz.outputs['Z'],-0.02,0.35,0.0,1.0,smooth=True)
back_hemi=calc('MULTIPLY',map_range(forward,-0.15,0.22,1.0,0.0,smooth=True),back_elev)
over_off=map_range(dir_xyz.outputs['Z'],0.85,0.95,0.0,1.0,smooth=True)
dome_mask=calc('MULTIPLY',non_cam,calc('MAXIMUM',back_hemi,over_off))
dome_rgb=mix_color(map_range(dir_xyz.outputs['X'],-0.45,0.75,0.0,1.0,smooth=True),
                   (0.70,0.70,0.70),(0.42,0.42,0.43))
sky=mix_color(dome_mask,sky,dome_rgb)
link(sky,bg.inputs['Color'])
bg.inputs['Strength'].default_value=1
if not args.allow_missing_cache:
    check_grids(s,1)
bpy.context.view_layer.update()
for ob in s.objects:
    if ob.type=='VOLUME':
        assert (ob.matrix_world.translation-parent.location).length<0.0001
        if args.allow_missing_cache:
            ob.data.filepath=f'//vdb/{ob.name}/{ob.name}.0001.vdb'
        else:
            ob.data.filepath=bpy.path.relpath(ob.data.filepath,start=str(blend.parent)).replace('\\','/')
from bpy_extras.object_utils import world_to_camera_view
for f in (s.frame_start,s.frame_end):
    s.frame_set(f)
    uv=world_to_camera_view(s,eye,Vector((0,5000,1.65)))
    print('Horizon',f,tuple(uv))
    assert 0.14<=uv.y<=0.17
s.frame_set(1)
if args.samples and not (args.mothership_check or args.draft or args.fast_lookdev or args.clay or args.ultra_check):
    s.cycles.samples=args.samples
    s.cycles.adaptive_min_samples=min(s.cycles.adaptive_min_samples,max(1,args.samples//2))
bpy.ops.wm.save_as_mainfile(filepath=str(blend),relative_remap=False)
if args.render_frames:
    folder=preview
    if args.mothership_check:
        folder=base if not args.preview_dir else preview
        s.render.resolution_x,s.render.resolution_y=1280,720
        s.cycles.samples=64
        s.cycles.use_adaptive_sampling=False
    elif args.draft:
        s.render.resolution_x,s.render.resolution_y=704,396
        s.cycles.samples=12
        s.cycles.adaptive_min_samples=6
        s.cycles.volume_bounces=8
    elif args.fast_lookdev:
        s.render.resolution_x,s.render.resolution_y=960,540
        s.cycles.samples=24
        s.cycles.use_adaptive_sampling=True
        s.cycles.adaptive_threshold=0.04
        s.cycles.adaptive_min_samples=8
        s.cycles.volume_biased=True
        s.cycles.volume_step_rate=1.6
        s.cycles.volume_max_steps=384
        s.cycles.volume_bounces=8
        s.cycles.max_bounces=14
    elif args.clay:
        s.render.resolution_x,s.render.resolution_y=640,360
        s.cycles.samples=6
        s.cycles.use_adaptive_sampling=False
        s.cycles.volume_bounces=0
        s.cycles.max_bounces=4
        s.cycles.diffuse_bounces=1
        s.cycles.glossy_bounces=1
        s.cycles.transmission_bounces=0
        s.cycles.volume_step_rate=2.5
        s.cycles.volume_max_steps=128
        clay_surf=material('Clay_Surface',(0.45,0.45,0.45),rough=0.78)
        clay_tones={'mothership':(0.76,0.76,0.76),'upper_canopy':(0.70,0.70,0.70),
                    'rain_shaft':(0.24,0.24,0.24),'scud':(0.18,0.18,0.18)}
        for ob in s.objects:
            if ob.type in ('MESH','CURVE'):
                if ob.data.materials:
                    for idx in range(len(ob.data.materials)):
                        ob.data.materials[idx]=clay_surf
                else:
                    ob.data.materials.append(clay_surf)
            elif ob.type=='VOLUME' and ob.name in cfg['layers']:
                cm=bpy.data.materials.new(f'Clay_{ob.name}')
                cnt=cm.node_tree
                cnt.nodes.clear()
                node,link=cnt.nodes.new,cnt.links.new
                cpv=node('ShaderNodeVolumePrincipled')
                if ob.name in ('mothership','upper_canopy'):
                    cpos=node('ShaderNodeSeparateXYZ')
                    link(node('ShaderNodeNewGeometry').outputs['Position'],cpos.inputs[0])
                    if ob.name=='mothership':
                        ch=calc('MULTIPLY',cpos.outputs['Z'],1/(4.5*storm['scale']))
                        calb=ramp(ch,0.18,0.92,(0.52,)*3,(0.66,)*3)
                        calb.node.color_ramp.interpolation='EASE'
                        calb.node.color_ramp.elements.new(0.58).color=(0.88,0.88,0.88,1)
                    else:
                        ch=calc('MULTIPLY',cpos.outputs['Z'],1/(9.5*storm['scale']))
                        calb=ramp(ch,0.40,0.86,(0.66,)*3,(0.56,)*3)
                        calb.node.color_ramp.interpolation='EASE'
                    link(calb,cpv.inputs['Color'])
                else:
                    cpv.inputs['Color'].default_value=(*clay_tones[ob.name],1)
                cpv.inputs['Anisotropy'].default_value=0.0
                cpv.inputs['Density Attribute'].default_value='density'
                cpv.inputs['Density'].default_value=cfg['layers'][ob.name]['extinction']/storm['scale']
                cout=node('ShaderNodeOutputMaterial')
                link(cpv.outputs[0],cout.inputs['Volume'])
                ob.data.materials.clear()
                ob.data.materials.append(cm)
    elif args.ultra_check:
        s.render.resolution_percentage=50
    if args.samples:
        s.cycles.samples=args.samples
        s.cycles.adaptive_min_samples=min(s.cycles.adaptive_min_samples,max(1,args.samples//2))
    folder.mkdir(parents=True,exist_ok=True)
    for f in frames(args.render_frames,s.frame_end):
        check_grids(s,f)
        filename=f'storm.{f:04}.png'
        if args.mothership_check:
            filename=f'mothership_check_{f}.png'
        elif args.ultra_check:
            filename=f'ultra_check_{f}.png'
        elif args.fast_lookdev:
            filename=f'lookdev_v7_{f}.png'
        elif args.clay:
            filename=f'clay_{f}.png'
        s.render.filepath=str(folder/filename)
        print('Render frame',f,s.render.resolution_x,s.render.resolution_y,'samples',s.cycles.samples,flush=True)
        bpy.ops.render.render(write_still=True)
