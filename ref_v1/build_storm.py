import hou, time, json, sys, os
from pathlib import Path
base=Path(__file__).resolve().parent
outpath=base.parent/'outputs'
label='StormEye'
hip=base/(label+'.hipnc')
hou.setFps(24)
hou.playbar.setFrameRange(1,144)
hou.playbar.setPlaybackRange(1,144)
hou.playbar.setRealTime(True)
hou.setFrame(1)
obj=hou.node('/obj')
def node(parent,typ,name,loc,color=None,src=None):
 n=parent.createNode(typ,name,run_init_scripts=typ!='geo')
 n.setPosition(hou.Vector2(*loc))
 if color: n.setColor(hou.Color(color))
 if src: n.setInput(0,src)
 return n
gold=(.95,.43,.12)
teal=(.05,.51,.57)
ice=(.18,.39,.64)
ctrl=node(obj,'null','Controls',(-.5,2.8),gold)
ctrl.setDisplayFlag(False)
grp=ctrl.parmTemplateGroup()
folder=hou.FolderParmTemplate('storm','Storm Eye',folder_type=hou.folderType.Simple)
def slider(name,disp,val,lo,hi,integer=False):
 tp= hou.IntParmTemplate if integer else hou.FloatParmTemplate
 folder.addParmTemplate(tp(name,disp,1,default_value=(val,),min=lo,max=hi))
slider('speed','Spin  /  degrees per second',2.4,-10.,10.)
slider('shelf','Outer speed ratio',.34,0,1.3)
slider('eye','Eye radius',2.05,1.,3.5)
slider('spiral','Spiral pitch',2.85,1.,5.)
slider('billows','Cloud turbulence',1.,.1,1.75)
slider('density','Density',1.,.1,2.5)
slider('res','Core resolution',208,96,384,True)
slider('outerres','Outer resolution',288,112,480,True)
grp.insertBefore(grp.entries()[0],folder)
ctrl.setParmTemplateGroup(grp)
geo=node(obj,'geo','Supercell',(-.5,1),teal)
vex=(base/'supercell.vfl').read_text(encoding='utf-8-sig')
m=node(geo,'merge','Cloud_Deck',(0,0),ice)
fields=[]
meta={}
for core,name,x,c,size,parm in ((1,'Eyewall',-2.1,teal,16,'res'),(0,'Outer_Shelf',2.1,ice,36,'outerres')):
 v=node(geo,'volume',name+'_Grid',(x,4.5),c)
 v.parmTuple('size').set((size,9,size))
 v.parm('name').set('density')
 v.parm('samplediv').setExpression('ch("../../Controls/'+parm+'")')
 w=node(geo,'volumewrangle',name+'_Sculpt',(x,3.),c,v)
 w.addSpareParmTuple(hou.IntParmTemplate('core','Inner field',1,default_value=(core,)))
 w.parm('snippet').set(vex)
 rot=node(geo,'xform',name+'_Spin',(x,1.5),gold,w)
 rot.parm('ry').setExpression('($F-1)/$FPS * ch("../../Controls/speed")'+('' if core else ' * ch("../../Controls/shelf")'))
 m.setInput(1-core,rot)
 fields.append((name,w,rot))
vis=node(geo,'volumevisualization','Viewport_Shading',(0,-1.4),ice,m)
vis.setParms({'densityscale':2.25,'shadowscale':1.65,'setambientcolors':1,'setambientshadows':1,'ambientshadows':1,'setmaxres':1,'maxres':320})
vis.parmTuple('ambientexposed').set((.31,.47,.63))
vis.parmTuple('ambientoccluded').set((.019,.035,.061))
out=node(geo,'null','OUT_STORM',(0,-2.85),teal,vis)
out.setDisplayFlag(True)
out.setRenderFlag(True)
cam=node(obj,'cam','Eye_Camera',(3.,1.),ice)
cam.parmTuple('t').set((-.72,-6.4,10.6))
cam.parmTuple('r').set((29.6,0,0))
cam.parm('aperture').set(36)
cam.parm('focal').set(22.2)
cam.parmTuple('res').set((1280,720))
cam.setDisplayFlag(False)
for name,loc,pos,col,dist,power in [('Dawn',(3,2.8),(0,3.2,-1.1),(1.,.47,.28),4,2.6),('Sky_Fill',(6,2.8),(-6,-4.,5.),(.24,.52,.88),6,.55)]:
 light=node(obj,'hlight',name,loc,gold if name=='Dawn' else ice)
 light.parmTuple('t').set(pos)
 light.parmTuple('light_color').set(col)
 light.setParms({'light_intensity':power,'atten_dist':dist})
 light.setDisplayFlag(False)
for name,w,rot in fields:
 t=time.monotonic()
 g=w.geometry()
 print(name,w.errors(),w.warnings(),flush=True)
 assert g and not w.errors()
 v=g.prim(0)
 res=list(v.resolution())
 print(res,v.boundingBox(),time.monotonic()-t,flush=True)
 (base/(name+'.f32')).write_bytes(v.allVoxelsAsString())
 meta[name]=res
for f in (1,73,144):
 hou.setFrame(f)
 print('Frame',f,[r.evalParm('ry') for _,w,r in fields],len(out.geometry().prims()),flush=True)
 assert not any(n.errors() for n in geo.children())
hou.setFrame(1)
ctrl.setSelected(True,clear_all_selected=True)
meta['params']={p.name():p.eval() for p in folder.parmTemplates() for p in [ctrl.parm(p.name())]}
meta['cam']=[list(cam.parmTuple('t').eval()),cam.evalParm('rx'),cam.evalParm('focal')]
(base/'storm.json').write_text(json.dumps(meta))
hou.hipFile.save(file_name=hip.as_posix(),save_to_recent_files=False)
print(hip)


