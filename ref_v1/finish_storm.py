import hou, pathlib
def finish_storm():
    obj=hou.node('/obj')
    ctrl=obj.node('Controls')
    assert ctrl and obj.node('Supercell') and obj.node('Eye_Camera')
    assert not obj.node('Eyewall_Render') and not hou.node('/out/Storm_Karma')
    hou.setFrame(1)
    grp=ctrl.parmTemplateGroup()
    main=grp.find('storm')
    print('folder',main)
    param_list=[]
    for name,label,val,mn,mx in [('speed','Rotation (degrees/sec)',2.4,-8.,8.),('shelf','Outer speed ratio',.34,0.,1.),('eye','Eye radius',1.88,1.,3.5),('spiral','Spiral pitch',3.66,1.,5.),('billows','Turbulence',.94,.1,1.75),('density','Cloud opacity',2.65,.1,5.),('evolve','Updraft in final render',1.,0.,2.),('sun','Warm light',1.,0.,2.),('sky','Cool light',1.,0.,2.),('res','Viewport inner resolution',288,128,384),('outerres','Viewport outer resolution',320,128,448),('hires','Render inner resolution',416,180,576),('hiouter','Render outer resolution',448,220,576)]:
        cls=hou.IntParmTemplate if isinstance(val,int) else hou.FloatParmTemplate
        param_list.append(cls(name,label,1,default_value=(val,),min=mn,max=mx))
    main.setParmTemplates(param_list)
    grp.replace('storm',main)
    ctrl.setParmTemplateGroup(grp)
    def style(n,pos,rgb):
        n.setPosition(hou.Vector2(*pos))
        n.setColor(hou.Color(rgb))
    gold=(.88,.38,.095)
    blue=(.1,.36,.63)
    cyan=(.05,.5,.51)
    style(ctrl,(-.3,3.9),gold)
    style(obj.node('Supercell'),(-.3,2.25),cyan)
    style(obj.node('Eye_Camera'),(-.3,.55),blue)
    for j,name in enumerate(('Eyewall','Outer_Shelf')):
        g=obj.createNode('geo',name+'_Render',run_init_scripts=False)
        g.setDisplayFlag(False)
        style(g,(-.3+j*3.15,-1.55),cyan)
        src=obj.node('Supercell')
        grid=g.createNode('volume','Grid')
        grid.parm('name').set('density')
        grid.parmTuple('size').set(src.node(name+'_Grid').parmTuple('size').eval())
        grid.parm('samplediv').setExpression('ch("../../Controls/'+('hiouter' if j else 'hires')+'")')
        sculpt=g.createNode('volumewrangle','Advected_Cumulus')
        sculpt.addSpareParmTuple(hou.IntParmTemplate('core','Inner field',1,default_value=(1-j,)))
        sculpt.setInput(0,grid)
        snippet=src.node(name+'_Sculpt').parm('snippet').unexpandedString()
        assert 'vector P = @P;' in snippet
        snippet=snippet.replace('vector P = @P;', '''// Sample a continuous rest field with height-dependent shear and buoyancy.
vector P = @P;
float phase = (@Time - 2.97917)*chf("../../Controls/evolve");
float rr0 = length(set(P.x,0,P.z));
float falloff = core ? 1.0-smooth(2.,7.8,rr0) : 1.0-smooth(6.,16.,rr0);
float lift = phase * falloff;
float da = lift*.0042*(P.y+1.3);
P = set(cos(da)*P.x-sin(da)*P.z, P.y, sin(da)*P.x+cos(da)*P.z);
vector wind = vector(noise(P*.64+set(1.4,2.7,13.)))-.5;
P -= lift*(wind*set(.047,.066,.047)+set(0,.022,0));''')
        sculpt.parm('snippet').set(snippet.replace('max(0.,d)*chf','8.679245*max(0.,d)*chf'))
        spin=g.createNode('xform','Differential_Rotation')
        spin.parm('ry').setExpression('ch("../../Supercell/'+name+'_Spin/ry")')
        spin.setInput(0,sculpt)
        output=g.createNode('null','OUT_DENSITY')
        output.setInput(0,spin)
        output.setDisplayFlag(True)
        output.setRenderFlag(True)
        for k,n in enumerate([grid,sculpt,spin,output]):
            style(n,(0,5.-1.55*k),[blue,cyan,gold,cyan][k])
    cam=obj.node('Eye_Camera')
    cam.parmTuple('res').set((1280,720))
    for i,(nm,pos,col,power) in enumerate([('Dawn',(0,1.68,-.45),(1,.425,.35),9.6),('Sky_Fill',(-6,-5.1,-1.5),(.21,.45,.59),3.5),('Twilight',(6.7,-5.4,-.85),(.18,.43,.57),4.3),('Haze',(0,-6,-9),(.36,.52,.95),2.2),('Horizon',(-2.45,-5.35,8.),(.24,.43,.59),2.35)]):
        l=obj.node(nm) or obj.createNode('hlight',nm)
        l.parmTuple('t').set(pos)
        l.parmTuple('light_color').set(col)
        l.setParms({'atten_dist':10 if i<2 else 5,'light_type':4,'areasize1':1.66 if i==0 else 3.6,'normalizearea':1})
        l.parm('light_intensity').setExpression(str(power)+' * ch("../Controls/'+('sun' if i==0 else 'sky')+'")')
        l.setDisplayFlag(False)
        style(l,(3.0+i%2*2.9,3.9-i//2*1.65),gold if i==0 else blue)
    rop=hou.node('/out').createNode('karma','Storm_Karma')
    style(rop,(0,0),gold)
    rop.setParms({'camera':cam.path(),'engine':'xpu','resolutionx':1280,'resolutiony':720,'pathtracedsamples':96,'allframesatonce':0,'volumesteprate':.25,'pixelfilter':'box','oracle':'uniform','enablemblur':0,'candobjects':'','objects':'Eyewall_Render Outer_Shelf_Render','lights':'Dawn Sky_Fill Twilight Haze Horizon','picture':'$HIP/render/StormEye.$F4.png','denoiser':'oidn','trange':1,'mkpath':1})
    for n,v in zip(['f1','f2','f3'],[1,144,1]):
        rop.parm(n).deleteAllKeyframes()
        rop.parm(n).set(v)
    ctrl.setSelected(True,clear_all_selected=True)
    ctrl.setCurrent(True,clear_all_selected=True)
    print(ctrl.evalParm('speed'),ctrl.evalParm('sun'),ctrl.evalParm('hires'),ctrl.evalParm('density'))
finish_storm()

