"""Photorealistic Great Plains county road, mowed drainage ditch, sun-dappled rolling pasture,
ultra-fine wild wheat bank, roadside scrub, and dark oak shelterbelt (V26 prototype).
Matches ref_target.jpg 1:1 in layout, botanical scale, shadow contrast, and natural chaos.
"""
from math import cos, sin, pi, atan2, exp
import bpy


def build(s, obj, material, shape, rod, cable, rand):
    uniform = rand.uniform
    a = atan2(0.66, 1.0)
    c, h = cos(a), sin(a)

    def point(d, t, z=0.0):
        return c * d - h * t, h * d + c * t, z

    def unpoint(x, y):
        return c * x + h * y, -h * x + c * y

    def smoothstep(e0, e1, x):
        if e0 == e1:
            return 1.0 if x >= e1 else 0.0
        u = max(0.0, min(1.0, (x - e0) / (e1 - e0)))
        return u * u * (3.0 - 2.0 * u)

    def road_z(d):
        u = min(1.0, abs(d + 8.3) / 3.9)
        return 0.020 * (1.0 - u * u)

    def shoulder_edge(t, side=1):
        wobble = (0.14 * sin(t * 0.15 + 0.5 * side)
                  + 0.08 * sin(t * 0.41 - 1.1 * side))
        return (-3.62 + wobble) if side > 0 else (-12.78 - 0.6 * wobble)

    def turf(d, t=0.0):
        # Gentle shallow mowed roadside drainage swale (NO steep CAD prism ramp!)
        # + soft sunlit embankment + subtle organic Great Plains rolling meadow.
        swale_c = -1.25 + 0.22 * sin(t * 0.048 + 0.6) + 0.11 * sin(t * 0.13 - 0.8)
        u_swale = (d - swale_c) / 3.10
        if abs(u_swale) < 1.0:
            v_shape = 0.60 * (0.5 + 0.5 * cos(pi * u_swale)) + 0.40 * (1.0 - abs(u_swale)) ** 1.15
            ditch = -0.34 * v_shape
        else:
            ditch = 0.0

        # Gentle west-facing roadside slope catching warm western sunlight.
        berm_u = (d - 2.25) / 1.95
        berm = 0.11 * exp(-(berm_u * berm_u))
        fur_u = (d - 4.35) / 1.25
        outer_furrow = -0.05 * exp(-(fur_u * fur_u))

        u_left = (d + 15.8) / 3.8
        left_dip = -0.18 * (0.5 + 0.5 * cos(pi * u_left)) if abs(u_left) < 1.0 else 0.0

        under_road = smoothstep(-12.6, -12.1, d) * (1.0 - smoothstep(-4.5, -4.0, d))
        base_z = -0.032 - 0.022 * under_road
        bank = 0.09 * smoothstep(2.0, 6.2, d) + berm + outer_furrow

        open_fade = smoothstep(3.8, 14.0, d)
        far_fade = 1.0 - smoothstep(280.0, 620.0, t)
        undul = (0.16 * sin(d * 0.042 + t * 0.024 + 0.7)
                 + 0.10 * sin(d * 0.095 - t * 0.038 + 2.1)
                 + 0.05 * sin(t * 0.075 + d * 0.032)) * open_fade * far_fade

        micro = (0.024 * sin(t * 0.23 + d * 0.58)
                 + 0.016 * sin(t * 0.52 - d * 1.05)) * (1.0 - under_road)
        return base_z + ditch + left_dip + bank + undul + micro

    # ---- Procedural Shader Helpers ----
    def new_math(nt, op, a_in, b_in=None):
        n = nt.nodes.new('ShaderNodeMath')
        n.operation = op
        for idx, val in enumerate((a_in, b_in)):
            if isinstance(val, (int, float)):
                n.inputs[idx].default_value = float(val)
            elif val is not None:
                nt.links.new(val, n.inputs[idx])
        return n.outputs[0]

    def new_vmath(nt, op, a_in, b_in=None):
        n = nt.nodes.new('ShaderNodeVectorMath')
        n.operation = op
        for idx, val in enumerate((a_in, b_in)):
            if isinstance(val, tuple):
                n.inputs[idx].default_value = val
            elif isinstance(val, (int, float)):
                n.inputs['Scale' if op == 'SCALE' and idx == 1 else idx].default_value = float(val)
            elif val is not None:
                sock = n.inputs['Scale'] if (op == 'SCALE' and idx == 1) else n.inputs[idx]
                nt.links.new(val, sock)
        return n.outputs['Value' if op == 'DOT_PRODUCT' else 'Vector']

    def new_noise(nt, vec, freq, detail=5.5, rough=0.68, dist=0.0):
        n = nt.nodes.new('ShaderNodeTexNoise')
        n.inputs['Scale'].default_value = float(freq)
        n.inputs['Detail'].default_value = float(detail)
        n.inputs['Roughness'].default_value = float(rough)
        n.inputs['Distortion'].default_value = float(dist)
        nt.links.new(vec, n.inputs['Vector'])
        return n.outputs['Fac']

    def new_voronoi(nt, vec, freq):
        n = nt.nodes.new('ShaderNodeTexVoronoi')
        n.inputs['Scale'].default_value = float(freq)
        nt.links.new(vec, n.inputs['Vector'])
        return n.outputs['Distance']

    def new_ramp(nt, src, stops, interp='EASE'):
        r = nt.nodes.new('ShaderNodeValToRGB')
        r.color_ramp.interpolation = interp
        elems = r.color_ramp.elements
        elems[0].position, elems[0].color = stops[0][0], (*stops[0][1], 1.0)
        elems[1].position, elems[1].color = stops[-1][0], (*stops[-1][1], 1.0)
        for pos_x, rgb in stops[1:-1]:
            e = elems.new(pos_x)
            e.color = (*rgb, 1.0)
        nt.links.new(src, r.inputs[0])
        return r.outputs[0]

    def new_mix(nt, fac, c1, c2, blend='MIX'):
        n = nt.nodes.new('ShaderNodeMix')
        n.data_type = 'RGBA'
        n.blend_type = blend
        n.clamp_factor = True
        if isinstance(fac, (int, float)):
            n.inputs[0].default_value = float(fac)
        else:
            nt.links.new(fac, n.inputs[0])
        for idx, val in zip((6, 7), (c1, c2)):
            if isinstance(val, tuple):
                n.inputs[idx].default_value = (*val, 1.0) if len(val) == 3 else val
            else:
                nt.links.new(val, n.inputs[idx])
        return n.outputs[2]

    def new_map(nt, src, f0, f1, t0, t1, smooth=True):
        n = nt.nodes.new('ShaderNodeMapRange')
        n.clamp = True
        n.interpolation_type = 'SMOOTHSTEP' if smooth else 'LINEAR'
        nt.links.new(src, n.inputs[0])
        n.inputs[1].default_value = float(f0)
        n.inputs[2].default_value = float(f1)
        n.inputs[3].default_value = float(t0)
        n.inputs[4].default_value = float(t1)
        return n.outputs[0]

    def road_axis_coords(nt, pos):
        d_out = new_vmath(nt, 'DOT_PRODUCT', pos, (c, h, 0.0))
        t_out = new_vmath(nt, 'DOT_PRODUCT', pos, (-h, c, 0.0))
        return d_out, t_out

    def foliage_mat(name, low, high, scale, rough=0.72, spec=0.14, translucent=0.24,
                    z_top=0.80, root_dark=0.38, tip_boost=1.24,
                    bump_freq=0.0, bump_str=0.0, bump_dist=0.008):
        """Photoreal foliage material with world macro-dapple + root-to-tip local Z shading + translucency."""
        m = material(name, low, rough)
        nt = m.node_tree
        link = nt.links.new
        bs = nt.nodes.get('Principled BSDF')
        bs.inputs['Specular IOR Level'].default_value = spec
        pos = nt.nodes.new('ShaderNodeNewGeometry').outputs['Position']

        # Combine broad meadow variation (0.06/m) + clump variation + blade-scale mottling.
        n_broad = new_noise(nt, pos, 0.055, detail=4.0, rough=0.62)
        n_clump = new_noise(nt, pos, scale, detail=5.0, rough=0.68)
        n_fine  = new_noise(nt, pos, scale * 9.0, detail=4.0, rough=0.70)
        n_blend = new_mix(nt, 0.42, new_mix(nt, 0.55, n_broad, n_clump), n_fine)
        tone = new_ramp(nt, n_blend, [(0.26, low), (0.74, high)], 'EASE')

        # Physical root-to-tip AO & sunlit tip lift using Object Z (roots deep shaded, tips bright).
        if z_top > 0.0:
            tc = nt.nodes.new('ShaderNodeTexCoord')
            sep_l = nt.nodes.new('ShaderNodeSeparateXYZ')
            link(tc.outputs['Object'], sep_l.inputs[0])
            z_fac = new_map(nt, sep_l.outputs['Z'], -0.02, z_top, root_dark, tip_boost, smooth=True)
            tone = new_vmath(nt, 'SCALE', tone, z_fac)

        link(tone, bs.inputs['Base Color'])

        if bump_freq > 0 and bump_str > 0:
            bump = nt.nodes.new('ShaderNodeBump')
            bump.inputs['Distance'].default_value = bump_dist
            bump.inputs['Strength'].default_value = bump_str
            link(new_noise(nt, pos, bump_freq, detail=5.0, rough=0.70), bump.inputs['Height'])
            link(bump.outputs['Normal'], bs.inputs['Normal'])

        if translucent > 0:
            out = next((nd for nd in nt.nodes if nd.type == 'OUTPUT_MATERIAL'), None)
            if out is not None:
                tr = nt.nodes.new('ShaderNodeBsdfTranslucent')
                link(tone, tr.inputs[0])
                mx = nt.nodes.new('ShaderNodeMixShader')
                mx.inputs[0].default_value = translucent
                link(bs.outputs[0], mx.inputs[1])
                link(tr.outputs[0], mx.inputs[2])
                link(mx.outputs[0], out.inputs['Surface'])
        return m

    def build_pasture_mat():
        """Rich organic Great Plains meadow: sunlit lime-olive swaths, dark mottled weed pockets,
        crisp mowed ditch & bright sunlit embankment track, dark left roadside brush shadow."""
        m = material('Patchwork pasture', (0.048, 0.072, 0.016), 0.84)
        nt = m.node_tree
        link = nt.links.new
        bs = nt.nodes.get('Principled BSDF')
        bs.inputs['Specular IOR Level'].default_value = 0.09
        pos = nt.nodes.new('ShaderNodeNewGeometry').outputs['Position']
        d_c, t_c = road_axis_coords(nt, pos)
        sep = nt.nodes.new('ShaderNodeSeparateXYZ')
        link(pos, sep.inputs[0])

        # Organic multi-scale meadow swaths + mottled grass/clover/weed patches + subtle farm tracks.
        swath_v = new_vmath(nt, 'MULTIPLY', pos, (0.012, 0.055, 0.05))
        broad = new_noise(nt, swath_v, 1.0, detail=5.0, rough=0.64, dist=0.25)
        med = new_noise(nt, pos, 0.14, detail=6.0, rough=0.70, dist=0.18)
        clump = new_noise(nt, pos, 0.65, detail=6.0, rough=0.74)
        # Subtle horizontal mowing/pasture tractor swaths across the distant meadow like REF.
        comb_f = nt.nodes.new('ShaderNodeCombineXYZ')
        link(new_math(nt, 'MULTIPLY', sep.outputs['X'], 0.014), comb_f.inputs['X'])
        link(new_math(nt, 'MULTIPLY', sep.outputs['Y'], 0.14), comb_f.inputs['Y'])
        comb_f.inputs['Z'].default_value = 0.0
        furrows = new_noise(nt, comb_f.outputs['Vector'], 1.0, detail=4.5, rough=0.62)

        # Dark organic tuft/shadow pockets breaking up flat CG smoothness (seamlessly matches 3D clumps!).
        pocket_n = new_noise(nt, pos, 0.34, detail=5.5, rough=0.72)
        micro_ao = new_noise(nt, pos, 2.80, detail=6.0, rough=0.76)
        pocket_fac = new_ramp(nt, new_mix(nt, 0.42, pocket_n, micro_ao), [
            (0.24, (0.52, 0.56, 0.46)),
            (0.54, (0.90, 0.92, 0.88)),
            (0.82, (1.14, 1.12, 1.04)),
        ], 'EASE')

        field_mix = new_mix(nt, 0.45, new_mix(nt, 0.48, broad, furrows), new_mix(nt, 0.52, med, clump))
        # Calibrated olive-meadow ground matching 3D pasture grass canopy (ZERO bald bright neon gaps!).
        base_col = new_ramp(nt, field_mix, [
            (0.18, (0.042, 0.062, 0.018)),   # damp shadow hollow
            (0.44, (0.105, 0.138, 0.038)),   # natural Great Plains prairie olive
            (0.68, (0.195, 0.222, 0.064)),   # sunlit lime-olive meadow
            (0.88, (0.285, 0.292, 0.102)),   # warm pale grass crest
        ], 'EASE')
        base_col = new_mix(nt, 1.0, base_col, pocket_fac, 'MULTIPLY')

        # Subtle dry straw litter mottled naturally inside the meadow.
        dry_n = new_noise(nt, pos, 0.26, detail=5.0, rough=0.70)
        dry_fac = new_ramp(nt, dry_n, [(0.62, (0.0, 0.0, 0.0)), (0.84, (0.36, 0.36, 0.36))], 'EASE')
        base_col = new_mix(nt, dry_fac, base_col, (0.245, 0.225, 0.105))

        # Deep lush emerald mowed ditch trough (d_c ~ -3.4..+0.6).
        ditch_u = new_math(nt, 'MULTIPLY', new_math(nt, 'ABSOLUTE', new_math(nt, 'SUBTRACT', d_c, -1.25)), 0.36)
        ditch_fac = new_ramp(nt, ditch_u, [(0.12, (0.82, 0.82, 0.82)), (0.94, (0.0, 0.0, 0.0))], 'EASE')
        ditch_col = new_ramp(nt, new_mix(nt, 0.45, med, clump), [
            (0.24, (0.024, 0.056, 0.014)),
            (0.76, (0.088, 0.148, 0.032)),
        ], 'EASE')
        base_col = new_mix(nt, ditch_fac, base_col, ditch_col)

        # Soft mottled sunlit roadside embankment track (d_c ~ +0.8..+3.0), broken by clump noise so NEVER a smooth ramp!
        berm_u = new_math(nt, 'MULTIPLY', new_math(nt, 'ABSOLUTE', new_math(nt, 'SUBTRACT', d_c, 1.85)), 0.56)
        berm_raw = new_ramp(nt, berm_u, [(0.06, (0.72, 0.72, 0.72)), (0.90, (0.0, 0.0, 0.0))], 'EASE')
        berm_fac = new_mix(nt, 1.0, berm_raw, pocket_fac, 'MULTIPLY')
        berm_col = new_ramp(nt, clump, [
            (0.24, (0.145, 0.195, 0.048)),
            (0.76, (0.275, 0.315, 0.095)),
        ], 'EASE')
        base_col = new_mix(nt, berm_fac, base_col, berm_col)

        # Darker weed/fenceline shadow furrow at d_c ~ 3.4..4.8 right beside the wheat border.
        fur_u = new_math(nt, 'MULTIPLY', new_math(nt, 'ABSOLUTE', new_math(nt, 'SUBTRACT', d_c, 4.15)), 0.66)
        fur_fac = new_ramp(nt, fur_u, [(0.12, (0.48, 0.48, 0.48)), (0.90, (0.0, 0.0, 0.0))], 'EASE')
        base_col = new_mix(nt, fur_fac, base_col, (0.032, 0.054, 0.014))

        # Dark shadowed left-of-road roadside brush verge (d_c < -12.3).
        left_mask = new_map(nt, d_c, -12.2, -15.5, 0.0, 0.80, smooth=True)
        base_col = new_mix(nt, left_mask, base_col, (0.022, 0.032, 0.012))

        link(base_col, bs.inputs['Base Color'])

        rough_val = new_ramp(nt, new_mix(nt, 0.45, broad, med),
                             [(0.25, (0.70, 0.70, 0.70)), (0.75, (0.94, 0.94, 0.94))], 'EASE')
        link(rough_val, bs.inputs['Roughness'])

        # Velvety multi-scale meadow clump & micro-grass bump (makes distant bare terrain read as dense ruffled grass!).
        turf_h = new_mix(nt, 0.48, new_noise(nt, pos, 0.95, detail=6.0, rough=0.72),
                         new_noise(nt, pos, 5.2, detail=6.0, rough=0.76))
        bump = nt.nodes.new('ShaderNodeBump')
        bump.inputs['Distance'].default_value = 0.085
        bump.inputs['Strength'].default_value = 0.78
        link(turf_h, bump.inputs['Height'])
        link(bump.outputs['Normal'], bs.inputs['Normal'])
        return m

    def build_bitumen_mat():
        """Authentic damp rural highway asphalt with smooth continuous silvery-warm sky sheen."""
        m = material('Rain-dark bitumen', (0.072, 0.070, 0.066), 0.34)
        nt = m.node_tree
        link = nt.links.new
        bs = nt.nodes.get('Principled BSDF')
        bs.inputs['Specular IOR Level'].default_value = 0.56
        if 'Coat Weight' in bs.inputs:
            bs.inputs['Coat Weight'].default_value = 0.30
        if 'Coat Roughness' in bs.inputs:
            bs.inputs['Coat Roughness'].default_value = 0.26
        pos = nt.nodes.new('ShaderNodeNewGeometry').outputs['Position']
        d_c, t_c = road_axis_coords(nt, pos)

        u_road = new_math(nt, 'MULTIPLY', new_math(nt, 'ADD', d_c, 12.2), 1.0 / 7.8)
        ruts = new_ramp(nt, u_road, [
            (0.00, (0.16, 0.16, 0.16)),
            (0.16, (0.85, 0.85, 0.85)),
            (0.28, (0.34, 0.34, 0.34)),
            (0.40, (0.80, 0.80, 0.80)),
            (0.50, (0.24, 0.24, 0.24)),
            (0.62, (0.80, 0.80, 0.80)),
            (0.74, (0.34, 0.34, 0.34)),
            (0.85, (0.88, 0.88, 0.88)),
            (1.00, (0.14, 0.14, 0.14)),
        ], 'EASE')

        comb = nt.nodes.new('ShaderNodeCombineXYZ')
        link(new_math(nt, 'MULTIPLY', d_c, 0.38), comb.inputs['X'])
        link(new_math(nt, 'MULTIPLY', t_c, 0.040), comb.inputs['Y'])
        comb.inputs['Z'].default_value = 0.0
        streaks = new_noise(nt, comb.outputs['Vector'], 1.0, detail=5.0, rough=0.64)
        puddles = new_noise(nt, pos, 0.22, detail=4.5, rough=0.62)
        wet_wear = new_mix(nt, 0.50, ruts, new_mix(nt, 0.46, streaks, puddles))

        grit = new_noise(nt, pos, 36.0, detail=5.5, rough=0.72)
        asphalt_tone = new_ramp(nt, new_mix(nt, 0.25, wet_wear, grit), [
            (0.22, (0.112, 0.108, 0.100)),
            (0.54, (0.068, 0.066, 0.061)),
            (0.84, (0.040, 0.039, 0.037)),
        ], 'EASE')
        edge_mask = new_ramp(nt, u_road, [
            (0.00, (0.45, 0.45, 0.45)),
            (0.07, (0.00, 0.00, 0.00)),
            (0.93, (0.00, 0.00, 0.00)),
            (1.00, (0.48, 0.48, 0.48)),
        ], 'EASE')
        link(new_mix(nt, edge_mask, asphalt_tone, (0.088, 0.082, 0.070)), bs.inputs['Base Color'])

        rough_val = new_ramp(nt, wet_wear, [
            (0.20, (0.46, 0.46, 0.46)),
            (0.55, (0.31, 0.31, 0.31)),
            (0.84, (0.19, 0.19, 0.19)),
        ], 'EASE')
        link(rough_val, bs.inputs['Roughness'])

        # Gentle smooth tarmac undulation + subtle micro-grain (no 225Hz noisy sparkle).
        bump_h = new_mix(nt, 0.40, new_noise(nt, pos, 2.6, detail=4.0, rough=0.60), grit)
        bump = nt.nodes.new('ShaderNodeBump')
        bump.inputs['Distance'].default_value = 0.0032
        bump.inputs['Strength'].default_value = 0.34
        link(bump_h, bump.inputs['Height'])
        link(bump.outputs['Normal'], bs.inputs['Normal'])
        return m

    def build_gravel_mat():
        m = material('Gravel', (0.085, 0.078, 0.062), 0.78)
        nt = m.node_tree
        link = nt.links.new
        bs = nt.nodes.get('Principled BSDF')
        bs.inputs['Specular IOR Level'].default_value = 0.14
        pos = nt.nodes.new('ShaderNodeNewGeometry').outputs['Position']
        d_c, _ = road_axis_coords(nt, pos)
        peb = new_voronoi(nt, pos, 34.0)
        dirt_n = new_noise(nt, pos, 3.2, detail=5.0, rough=0.70)
        stone_col = new_ramp(nt, new_mix(nt, 0.48, peb, dirt_n), [
            (0.22, (0.022, 0.020, 0.015)),
            (0.55, (0.058, 0.052, 0.042)),
            (0.82, (0.115, 0.105, 0.086)),
        ], 'EASE')
        mud_col = new_ramp(nt, dirt_n, [(0.28, (0.018, 0.020, 0.011)), (0.72, (0.046, 0.044, 0.028))], 'EASE')
        dist_out = new_math(nt, 'ABSOLUTE', new_math(nt, 'ADD', d_c, 8.3))
        verge_u = new_math(nt, 'MULTIPLY', new_math(nt, 'SUBTRACT', dist_out, 3.95), 1.0 / 1.15)
        earth_fac = new_ramp(nt, verge_u, [(0.20, (0.10, 0.10, 0.10)), (0.88, (0.65, 0.65, 0.65))], 'EASE')
        link(new_mix(nt, earth_fac, stone_col, mud_col), bs.inputs['Base Color'])
        bump = nt.nodes.new('ShaderNodeBump')
        bump.inputs['Distance'].default_value = 0.010
        bump.inputs['Strength'].default_value = 0.62
        link(new_mix(nt, 0.35, dirt_n, peb), bump.inputs['Height'])
        link(bump.outputs['Normal'], bs.inputs['Normal'])
        return m

    def build_marking_mat(name, low, high, rough_low, rough_high, scuff=(0.14, 0.135, 0.125)):
        m = material(name, high, rough_low)
        nt = m.node_tree
        link = nt.links.new
        bs = nt.nodes.get('Principled BSDF')
        bs.inputs['Specular IOR Level'].default_value = 0.16
        pos = nt.nodes.new('ShaderNodeNewGeometry').outputs['Position']
        d_c, t_c = road_axis_coords(nt, pos)
        comb = nt.nodes.new('ShaderNodeCombineXYZ')
        link(new_math(nt, 'MULTIPLY', d_c, 3.6), comb.inputs['X'])
        link(new_math(nt, 'MULTIPLY', t_c, 0.20), comb.inputs['Y'])
        comb.inputs['Z'].default_value = 0.0
        wear = new_noise(nt, comb.outputs['Vector'], 1.0, detail=5.0, rough=0.68)
        grit = new_noise(nt, pos, 40.0, detail=5.0, rough=0.70)
        paint_col = new_ramp(nt, new_mix(nt, 0.25, wear, grit), [
            (0.12, scuff),
            (0.28, low),
            (0.68, high),
        ], 'EASE')
        link(paint_col, bs.inputs['Base Color'])
        link(new_ramp(nt, wear, [(0.3, (rough_low,) * 3), (0.7, (rough_high,) * 3)], 'EASE'),
             bs.inputs['Roughness'])
        return m

    def mesh(name, verts, faces, materials, ids=None):
        data = bpy.data.meshes.new(name)
        data.from_pydata(verts, [], faces, shade_flat=False)
        for m in materials:
            data.materials.append(m)
        if ids:
            data.polygons.foreach_set('material_index', ids)
        data.update()
        return data

    # ---- 1. Sculpted Drainage Swale & Rolling Prairie Ground ----
    sod = build_pasture_mat()
    d_sec = [
        -1100.0, -320.0, -140.0, -60.0, -28.0, -18.5, -15.2, -13.2, -12.2,
        -8.3, -4.4, -3.8, -3.2, -2.5, -1.8, -1.1, -0.4, 0.15, 0.65, 1.15,
        1.75, 2.4, 3.1, 3.8, 4.5, 5.4, 6.6, 8.2, 10.4, 13.2, 17.0, 23.0,
        33.0, 48.0, 72.0, 112.0, 175.0, 270.0, 430.0, 700.0, 1050.0,
    ]
    t_sec = [
        -40.0, -12.0, 0.0, 4.0, 8.0, 12.0, 16.0, 21.0, 27.0, 34.0, 42.0,
        52.0, 64.0, 78.0, 96.0, 118.0, 145.0, 178.0, 220.0, 275.0, 345.0,
        440.0, 580.0, 800.0, 1120.0, 1480.0,
    ]
    nt_len = len(t_sec)
    g_verts = [point(d, t, turf(d, t)) for d in d_sec for t in t_sec]
    g_faces = [
        (i * nt_len + j, (i + 1) * nt_len + j, (i + 1) * nt_len + j + 1, i * nt_len + j + 1)
        for i in range(len(d_sec) - 1) for j in range(nt_len - 1)
    ]
    obj('Swale and open fields', mesh('Drainage profile', g_verts, g_faces, [sod]), (0, 0, 0))

    # ---- 2. Wet Bitumen Highway, Clean Gravel Shoulder & Crisp White Fog Line ----
    road = build_bitumen_mat()
    gravel = build_gravel_mat()
    paint = build_marking_mat('Scuffed paint', (0.58, 0.57, 0.54), (0.88, 0.87, 0.83), 0.42, 0.62)

    t_road = [
        -30.0, -12.0, 0.0, 3.0, 6.0, 9.0, 12.0, 15.0, 18.0, 21.5, 25.0, 29.0,
        33.5, 38.5, 44.0, 51.0, 60.0, 72.0, 88.0, 110.0, 138.0, 172.0, 215.0,
        270.0, 345.0, 445.0, 580.0, 745.0,
    ]
    nr = len(t_road)

    def build_ribbon(name, mat, cols_fn):
        verts, faces = [], []
        ncols = None
        for t in t_road:
            row = cols_fn(t)
            ncols = len(row)
            verts.extend(row)
        for j in range(nr - 1):
            base = j * ncols
            nxt = (j + 1) * ncols
            for i in range(ncols - 1):
                faces.append((base + i, base + i + 1, nxt + i + 1, nxt + i))
        obj(name, mesh(name, verts, faces, [mat]), (0, 0, 0))

    for side, label in ((1, 'Aggregate shoulder right'), (-1, 'Aggregate shoulder left')):
        def shoulder_row(t, sd=side):
            d_out = shoulder_edge(t, sd)
            if sd > 0:
                d0, d1, d3 = -4.52, -4.24, d_out
                d2 = d1 * 0.52 + d3 * 0.48
                zs = (-0.014, -0.010, -0.008 * 0.5 + turf(d2, t) * 0.5 + 0.004, turf(d3, t) - 0.022)
                ds = (d0, d1, d2, d3)
            else:
                d0, d1, d3 = d_out, -12.36, -12.08
                d2 = d0 * 0.48 + d1 * 0.52
                zs = (turf(d0, t) - 0.022, -0.008 * 0.5 + turf(d2, t) * 0.5 + 0.004, -0.010, -0.014)
                ds = (d0, d2, d1, d3)
            return [point(dv, t, zv) for dv, zv in zip(ds, zs)]
        build_ribbon(label, gravel, shoulder_row)

    def road_row(t):
        ew = 0.020 * sin(t * 0.31 + 0.4) + 0.012 * sin(t * 0.87 - 1.2)
        ds = (-12.28 + ew, -12.20 + ew, -10.25, -8.30, -6.35, -4.40 + ew, -4.32 + ew)
        zs = (-0.022, 0.0, road_z(-10.25), road_z(-8.30), road_z(-6.35), 0.0, -0.022)
        return [point(dv, t, zv) for dv, zv in zip(ds, zs)]
    build_ribbon('County highway', road, road_row)

    for sign in (-1, 1):
        d_fog = -8.3 + sign * 3.55
        hw = 0.075 if sign > 0 else 0.060
        build_ribbon('Fog line', paint, lambda t, df=d_fog, w=hw: [
            point(df - w, t, road_z(df - w) + 0.0024),
            point(df + w, t, road_z(df + w) + 0.0024),
        ])

    # ---- 3. Leaning Timber Utility Poles & Sagging Power Lines ----
    wood = foliage_mat('Creosote', (0.003, 0.002, 0.0015), (0.016, 0.010, 0.005), 4.1,
                       rough=0.84, spec=0.08, translucent=0.0, z_top=0.0)
    pin = material('Weathered insulator', (0.014, 0.018, 0.015), 0.36)
    prev = {}
    for t in range(34, 521, 46):
        d = -13.45 + uniform(-0.20, 0.20)
        z = uniform(8.2, 9.0)
        lean = uniform(0.85, 1.35)
        base_z = turf(d, t) - 0.35
        rod(point(d, t, base_z), point(d + lean, t, z), 0.295, wood, 'Timber pole')
        rod(point(d + lean - 1.55, t, z - 0.88), point(d + lean + 1.55, t, z - 0.88),
            0.155, wood, 'Crossarm')
        for j in (-1, 0, 1):
            px = d + lean + 1.19 * j
            top = z + 0.16 - abs(j) * 0.78
            tip = point(px, t, top)
            rod(point(px, t, top - 0.24), tip, 0.14, pin, 'Insulator')
            if j in prev:
                cable(prev[j], tip, 1.02 + j * 0.09)
            prev[j] = tip

    # Subtle slim weathered wooden fence posts peeking behind wheat like ref_target.jpg!
    for fx, fy, fh in ((1.8, 28.5, 0.82), (42.0, 96.0, 1.15)):
        fd, ft = unpoint(fx, fy)
        fz = turf(fd, ft)
        rod((fx, fy, fz - 0.10), (fx + uniform(-0.05, 0.05), fy, fz + fh), 0.055, wood, 'Fence post')

    # ---- 4. Brooding Dark Treeline, Roadside Left Scrub & Oak Shelterbelt ----
    # Deep storm-shadowed woodland albedo so trees read as dramatic Great Plains silhouettes (not bright broccoli!).
    leaves = foliage_mat('Windbreak', (0.004, 0.007, 0.0035), (0.016, 0.022, 0.011),
                         0.85, rough=0.90, spec=0.06, translucent=0.0, z_top=0.0,
                         bump_freq=3.0, bump_str=0.45, bump_dist=0.08)

    def make_canopy(kind):
        verts, faces, ids = [], [], []

        def add_limb(p0, p1, r0, r1, bend=0.0, sides=5):
            dx, dy, dz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
            length = (dx * dx + dy * dy + dz * dz) ** 0.5
            if length < 1e-4:
                return
            ux, uy, uz = dx / length, dy / length, dz / length
            if abs(uz) < 0.92:
                rx, ry, rz = -uy, ux, 0.0
            else:
                rx, ry, rz = 1.0, 0.0, 0.0
            rn = (rx * rx + ry * ry + rz * rz) ** 0.5
            rx, ry, rz = rx / rn, ry / rn, rz / rn
            bx, by, bz = uy * rz - uz * ry, uz * rx - ux * rz, ux * ry - uy * rx
            ba = uniform(0, 2 * pi)
            pts = (
                p0,
                (0.5 * (p0[0] + p1[0]) + bend * (cos(ba) * rx + sin(ba) * bx),
                 0.5 * (p0[1] + p1[1]) + bend * (cos(ba) * ry + sin(ba) * by),
                 0.5 * (p0[2] + p1[2]) + bend * (cos(ba) * rz + sin(ba) * bz)),
                p1,
            )
            rads = (r0, 0.5 * (r0 + r1), r1)
            for seg, (pt, rad) in enumerate(zip(pts, rads)):
                start = len(verts)
                for i in range(sides):
                    th = i * 2 * pi / sides
                    ct, st = cos(th), sin(th)
                    verts.append((pt[0] + rad * (ct * rx + st * bx),
                                  pt[1] + rad * (ct * ry + st * by),
                                  pt[2] + rad * (ct * rz + st * bz)))
                    if seg:
                        u_i, v_i = start + i, start + (i + 1) % sides
                        faces.append((u_i - sides, v_i - sides, v_i, u_i))
                        ids.append(1)

        def add_clump(cx, cy, cz, rx, ry, rz):
            sides = 6
            yaw = uniform(0, 2 * pi)
            cyaw, syaw = cos(yaw), sin(yaw)
            top_i = len(verts)
            verts.append((cx + uniform(-0.18, 0.18) * rx, cy + uniform(-0.18, 0.18) * ry, cz + rz * uniform(0.78, 1.28)))
            ring1 = len(verts)
            for i in range(sides):
                th = i * 2 * pi / sides + uniform(-0.24, 0.24)
                rad = uniform(0.58, 1.38)
                lx, ly, lz = rx * rad * cos(th) * 0.88, ry * rad * sin(th) * 0.88, rz * uniform(0.24, 0.58)
                verts.append((cx + lx * cyaw - ly * syaw, cy + lx * syaw + ly * cyaw, cz + lz))
            ring2 = len(verts)
            for i in range(sides):
                th = (i + 0.5) * 2 * pi / sides + uniform(-0.24, 0.24)
                rad = uniform(0.55, 1.36)
                lx, ly, lz = rx * rad * cos(th) * 0.92, ry * rad * sin(th) * 0.92, -rz * uniform(0.18, 0.54)
                verts.append((cx + lx * cyaw - ly * syaw, cy + lx * syaw + ly * cyaw, cz + lz))
            bot_i = len(verts)
            verts.append((cx + uniform(-0.18, 0.18) * rx, cy + uniform(-0.18, 0.18) * ry, cz - rz * uniform(0.68, 1.15)))
            for i in range(sides):
                ni = (i + 1) % sides
                faces.append((top_i, ring1 + i, ring1 + ni))
                faces.append((ring1 + i, ring2 + i, ring2 + ni, ring1 + ni))
                faces.append((ring2 + i, bot_i, ring2 + ni))
                ids.extend((0, 0, 0))

        def add_sprig(cx, cy, cz, r):
            for _ in range(2):
                yaw, tilt = uniform(0, pi), uniform(-0.75, 0.75)
                cyaw, syaw, ct, st = cos(yaw), sin(yaw), cos(tilt), sin(tilt)
                w, h_s = r * uniform(0.65, 1.25), r * uniform(0.75, 1.35)
                k = len(verts)
                for lx, ly, lz in ((0.0, 0.0, h_s), (w, 0.0, uniform(-0.22, 0.28) * h_s),
                                   (0.0, 0.0, -h_s * 0.85), (-w * uniform(0.75, 1.15), 0.0, uniform(-0.28, 0.22) * h_s)):
                    ty, tz = ly * ct - lz * st, ly * st + lz * ct
                    verts.append((cx + lx * cyaw - ty * syaw, cy + lx * syaw + ty * cyaw, cz + tz))
                faces.append((k, k + 1, k + 2, k + 3))
                ids.append(0)

        def dress_bough(tip, n_clumps, n_sprigs, spread, r_lo, r_hi, z_flat=0.86):
            for idx in range(n_clumps):
                th, el = uniform(0, 2 * pi), uniform(-0.65, 0.92)
                dist = spread * (uniform(0.05, 0.55) if idx < 2 else uniform(0.32, 1.05))
                px = tip[0] + dist * cos(th) * cos(el)
                py = tip[1] + dist * sin(th) * cos(el)
                pz = tip[2] + dist * sin(el) * z_flat
                rr = uniform(r_lo, r_hi)
                add_clump(px, py, pz, rr * uniform(0.85, 1.24), rr * uniform(0.82, 1.20), rr * uniform(0.76, 1.16))
            for _ in range(n_sprigs):
                th, el = uniform(0, 2 * pi), uniform(-0.35, 1.05)
                dist = spread * uniform(0.68, 1.32)
                add_sprig(tip[0] + dist * cos(th) * cos(el), tip[1] + dist * sin(th) * cos(el),
                          tip[2] + dist * sin(el) * z_flat, uniform(r_lo * 0.82, r_hi * 0.98))

        if kind == 'hedge':
            for j in range(5):
                bx = (j / 4.0 - 0.5) * 0.92 + uniform(-0.08, 0.08)
                by = uniform(-0.14, 0.14)
                peak = uniform(0.66, 0.94) if 0 < j < 4 else uniform(0.54, 0.82)
                add_limb((bx, by, -0.06), (bx + uniform(-0.12, 0.12), by + uniform(-0.08, 0.08), peak * 0.62),
                         0.026, 0.010, bend=0.04, sides=5)
                dress_bough((bx, by, peak * 0.50), 11, 5, uniform(0.18, 0.27), 0.085, 0.155, z_flat=0.92)
            for _ in range(12):
                rr = uniform(0.09, 0.16)
                add_clump(uniform(-0.56, 0.56), uniform(-0.20, 0.20), uniform(0.08, 0.34), rr * 1.15, rr, rr * 0.95)
        elif kind == 'broad':
            tx, ty = uniform(-0.04, 0.04), uniform(-0.04, 0.04)
            fork = (tx + uniform(-0.04, 0.05), ty + uniform(-0.03, 0.03), uniform(0.30, 0.42))
            add_limb((tx, ty, -0.10), fork, 0.046, 0.028, bend=0.035, sides=6)
            sk = -1.0 if rand.random() < 0.5 else 1.0
            dress_bough((sk * uniform(0.12, 0.26), uniform(-0.08, 0.08), 0.16), 6, 3, 0.14, 0.065, 0.115, z_flat=0.80)
            for j in range(6):
                th = j * (2 * pi / 6) + uniform(-0.32, 0.32)
                reach, bz = uniform(0.24, 0.44), uniform(0.56, 0.86)
                b_end = (fork[0] + reach * cos(th), fork[1] + reach * sin(th) * 0.88, bz)
                add_limb(fork, b_end, 0.024, 0.011, bend=0.04, sides=5)
                th2 = th + uniform(-0.55, 0.55)
                sub_end = (b_end[0] + uniform(0.10, 0.20) * cos(th2), b_end[1] + uniform(0.08, 0.17) * sin(th2),
                           min(0.95, bz + uniform(0.06, 0.18)))
                add_limb(b_end, sub_end, 0.012, 0.006, bend=0.025, sides=4)
                dress_bough(b_end, 6, 3, 0.16, 0.065, 0.120)
                dress_bough(sub_end, 5, 3, 0.13, 0.052, 0.098)
            top_pt = (fork[0] + uniform(-0.06, 0.08), fork[1] + uniform(-0.06, 0.06), uniform(0.76, 0.90))
            add_limb(fork, top_pt, 0.022, 0.009, bend=0.03, sides=5)
            dress_bough(top_pt, 8, 5, 0.18, 0.062, 0.115)
        elif kind == 'tall':
            top_x, top_y = uniform(-0.05, 0.07), uniform(-0.04, 0.04)
            add_limb((0.0, 0.0, -0.10), (top_x * 0.5, top_y * 0.5, 0.42), 0.042, 0.024, bend=0.03, sides=6)
            add_limb((top_x * 0.5, top_y * 0.5, 0.42), (top_x, top_y, 0.84), 0.024, 0.008, bend=0.03, sides=5)
            for j in range(7):
                u = j / 6.0
                taper = 1.0 - 0.58 * (u ** 1.15)
                th = j * 2.39996 + uniform(-0.35, 0.35)
                z0 = 0.24 + 0.58 * u
                origin = (top_x * u, top_y * u, z0)
                reach = uniform(0.16, 0.34) * (0.36 + 0.68 * taper)
                tip = (origin[0] + reach * cos(th), origin[1] + reach * sin(th) * 0.90,
                       min(0.96, z0 + uniform(0.08, 0.18)))
                add_limb(origin, tip, 0.018 * (0.5 + 0.5 * taper), 0.007, bend=0.025, sides=4)
                dress_bough(tip, 7, 4, uniform(0.11, 0.17) * (0.55 + 0.50 * taper), 0.052, 0.105, z_flat=0.95)
            dress_bough((top_x, top_y, 0.90), 8, 5, 0.12, 0.048, 0.092, z_flat=1.05)
        else:
            n_stems = 3 if rand.random() < 0.65 else 2
            stems = [(-0.34, uniform(-0.10, 0.10), uniform(0.66, 0.86)),
                     (0.02, uniform(-0.10, 0.10), 1.0),
                     (0.35, uniform(-0.10, 0.10), uniform(0.58, 0.82))][:n_stems]
            for sx_c, sy_c, h_c in stems:
                fk = (sx_c + uniform(-0.04, 0.07), sy_c + uniform(-0.04, 0.04), 0.36 * h_c)
                add_limb((sx_c, sy_c, -0.10), fk, 0.038 * (0.7 + 0.3 * h_c), 0.020, bend=0.03, sides=5)
                for j in range(4):
                    th = j * (pi * 0.5) + uniform(-0.45, 0.45)
                    reach = uniform(0.14, 0.28) * (0.75 + 0.25 * h_c)
                    tip = (fk[0] + reach * cos(th), fk[1] + reach * sin(th) * 0.88,
                           min(0.96 * h_c, fk[2] + uniform(0.26, 0.54) * h_c))
                    add_limb(fk, tip, 0.018, 0.007, bend=0.03, sides=4)
                    dress_bough(tip, 6, 3, 0.14 * (0.75 + 0.28 * h_c), 0.056, 0.108)
            dress_bough((uniform(-0.16, 0.16), uniform(-0.08, 0.08), 0.14), 7, 3, 0.20, 0.072, 0.128, z_flat=0.72)

        z_max = max(v[2] for v in verts)
        if z_max > 1e-4:
            inv_z = 1.0 / z_max
            verts = [(vx, vy, vz * inv_z) for vx, vy, vz in verts]
        return mesh(f'Canopy_{kind}', verts, faces, [leaves, wood], ids)

    canopies = {
        'hedge': [make_canopy('hedge') for _ in range(4)],
        'broad': [make_canopy('broad') for _ in range(5)],
        'tall': [make_canopy('tall') for _ in range(4)],
        'cluster': [make_canopy('cluster') for _ in range(5)],
    }

    def treeline_env(x):
        left_band = 2.6 * smoothstep(-228.0, -285.0, x)
        road_dip = 1.0 - 0.35 * exp(-((x + 236.0) / 18.0) ** 2)
        mid_swells = (1.6 * exp(-((x + 150.0) / 30.0) ** 2)
                      + 2.4 * exp(-((x + 8.0) / 22.0) ** 2)
                      + 3.2 * exp(-((x - 102.0) / 36.0) ** 2))
        right_rise = smoothstep(55.0, 235.0, x)
        right_valley = 1.0 - 0.18 * exp(-((x - 178.0) / 24.0) ** 2)
        hero_peak = 9.5 * exp(-((x - 275.0) / 58.0) ** 2)
        far_right = 4.2 * smoothstep(235.0, 385.0, x)
        return max(3.4, ((4.2 + left_band) * road_dip + mid_swells
                         + 9.4 * right_rise + hero_peak + far_right) * right_valley)

    def place_tree(kind, px, py, sx, sy, sz, yaw=None):
        dt_t = unpoint(px, py)
        ob = obj('Hedgerow', rand.choice(canopies[kind]),
                 (px, py, turf(dt_t[0], dt_t[1]) - 0.45))
        ob.scale = (sx, sy, sz)
        ob.rotation_euler = (uniform(-0.04, 0.04), uniform(-0.04, 0.04),
                             uniform(0, pi * 2) if yaw is None else yaw)

    # 4A. Low dark roadside scrub/weeds left of highway behind utility poles (tucked cleanly below crossarms!).
    for t_s in range(42, 390, 16):
        dj = -18.5 - uniform(0.0, 6.5)
        tj = t_s + uniform(-4.0, 4.0)
        px, py, _ = point(dj, tj)
        sh = uniform(1.3, 2.7) * (0.75 + 0.35 * smoothstep(90.0, 240.0, t_s))
        sw = uniform(8.5, 14.5)
        place_tree('hedge', px, py, sw, sw * uniform(0.75, 1.1), sh)

    # 4B. Distant horizon hedgerow + irregular Great Plains oak shelterbelt.
    x_cur = -475.0
    while x_cur <= 475.0:
        px = x_cur + uniform(-2.2, 2.2)
        near_road = abs(px + 236.0) < 16.0
        py = (392.0 + uniform(-8.0, 12.0)) if near_road else (
            346.0 + 16.0 * sin(px * 0.019 + 0.5) + uniform(-16.0, 18.0))
        env = treeline_env(px)
        sh = uniform(5.8, 8.6) if px < -248.0 else (uniform(3.8, 5.2) if near_road else max(5.2, min(13.0, env * uniform(0.60, 0.84))))
        sw = uniform(14.5, 25.0)
        place_tree('hedge', px, py, sw, sw * uniform(0.72, 1.05), sh)
        x_cur += sw * uniform(0.42, 0.62)

    x_cur = -465.0
    while x_cur <= 465.0:
        if -249.0 < x_cur < -220.0:
            x_cur = -218.0
            continue
        in_left = x_cur < -248.0
        in_right = x_cur > 24.0
        prom = uniform(0.80, 1.24)
        cluster_y = 338.0 + 15.0 * sin(x_cur * 0.021 + 0.8) + uniform(-20.0, 18.0)
        n_trees = rand.choice((3, 3, 4, 5, 6)) if in_right else (rand.choice((2, 2, 3, 4)) if in_left else rand.choice((2, 2, 3, 3, 4)))
        cx = x_cur
        for idx in range(n_trees):
            px = cx + uniform(-2.4, 2.4)
            if -249.0 < px < -222.0:
                cx += 5.0
                continue
            py = cluster_y + uniform(-12.0, 12.0)
            local_env = treeline_env(px) * prom
            r_kind = rand.random()
            kind = ('hedge' if r_kind < 0.35 else ('broad' if r_kind < 0.72 else 'cluster')) if in_left else (
                'cluster' if (idx == 0 and n_trees >= 3 and r_kind < 0.42) else (
                    'tall' if r_kind < 0.28 else ('broad' if r_kind < 0.70 else 'cluster')))
            shoulder = 1.0 if idx < max(1, n_trees - 1) else uniform(0.70, 0.92)
            sx = uniform(9.5, 16.0) if kind == 'tall' else (uniform(16.0, 26.0) if kind == 'cluster' else uniform(12.0, 22.0))
            sz = local_env * uniform(0.86, 1.22) * shoulder
            if in_left:
                sz = min(sz, uniform(5.4, 8.2))
                sx = min(sx, uniform(11.0, 17.0))
            sz = max(3.6, min(25.5, sz))
            place_tree(kind, px, py, sx, sx * uniform(0.76, 1.16), sz)
            cx += uniform(5.6, 12.2)
        x_cur = cx + (uniform(12.0, 26.0) if in_right else uniform(10.0, 24.0))

    for ax, ay, akind, aw, ah in (
        (-8.0, 338.0, 'cluster', 17.0, 8.2),
        (132.0, 330.0, 'broad', 19.0, 15.8),
        (258.0, 318.0, 'cluster', 27.0, 24.5),
        (292.0, 324.0, 'broad', 24.0, 22.8),
    ):
        place_tree(akind, ax + uniform(-4.0, 4.0), ay + uniform(-8.0, 8.0),
                   aw * uniform(0.92, 1.10), aw * uniform(0.86, 1.08), ah * uniform(0.94, 1.08))

    # ---- 5. Photoreal Chaotic Grass, Mowed Ditch Turf & Ultra-Fine Warm Golden-Honey Wheat ----
    ditch_greens = [
        foliage_mat('Ditch emerald', (0.022, 0.062, 0.012), (0.105, 0.195, 0.032),
                    0.55, rough=0.66, spec=0.14, translucent=0.32, z_top=0.28, root_dark=0.40, tip_boost=1.24),
        foliage_mat('Ditch lime', (0.075, 0.145, 0.026), (0.285, 0.375, 0.072),
                    0.75, rough=0.62, spec=0.14, translucent=0.38, z_top=0.30, root_dark=0.48, tip_boost=1.34),
    ]
    pasture_greens = [
        foliage_mat('Pasture leaf', (0.038, 0.074, 0.016), (0.165, 0.225, 0.048),
                    0.48, rough=0.70, spec=0.12, translucent=0.36, z_top=0.40, root_dark=0.52, tip_boost=1.26),
        foliage_mat('Sunlit oat grass', (0.095, 0.142, 0.032), (0.310, 0.355, 0.092),
                    0.65, rough=0.68, spec=0.12, translucent=0.40, z_top=0.45, root_dark=0.56, tip_boost=1.30),
    ]
    verge_tan = foliage_mat('Dry verge sedge', (0.105, 0.092, 0.028), (0.315, 0.265, 0.088),
                            0.85, rough=0.74, spec=0.11, translucent=0.32, z_top=0.70, root_dark=0.36, tip_boost=1.26)
    # Authentic warm golden-honey prairie wheat (rich deep shadowed stalks -> warm gold -> sunlit cream-gold tips!)
    straw_amber = foliage_mat('Amber straw', (0.115, 0.068, 0.018), (0.385, 0.255, 0.078),
                              0.95, rough=0.76, spec=0.10, translucent=0.28, z_top=0.95, root_dark=0.26, tip_boost=1.26)
    straw_gold = foliage_mat('Wild rye', (0.195, 0.138, 0.042), (0.555, 0.415, 0.148),
                             0.90, rough=0.74, spec=0.11, translucent=0.32, z_top=1.05, root_dark=0.28, tip_boost=1.30)
    straw_head = foliage_mat('Ripe spikelet', (0.315, 0.245, 0.092), (0.765, 0.635, 0.285),
                             1.45, rough=0.75, spec=0.12, translucent=0.34, z_top=1.18, root_dark=0.42, tip_boost=1.34)

    def blades(mode):
        """Build chaotic, multi-angle, botanically-accurate grass/wheat tufts (ZERO uniform combed rug!)."""
        rye = mode == 'rye'
        wisp = mode == 'wisp'
        mix = mode == 'mix'
        mowed = mode == 'mowed'
        far = mode == 'far'
        verts, faces, ids, gust = [], [], [], []

        if rye:
            # ULTRA-FINE slender dense wheat stalks (240 clumps x 11 = 2640 fine stems per patch!)
            n_clumps, n_per = 220, 11
            mats = [pasture_greens[0], straw_amber, straw_gold, straw_head]
        elif wisp:
            # Sparse, wispy, drooping dry stalks for the broken right foreground margin (X=63-95%).
            n_clumps, n_per = 85, 8
            mats = [pasture_greens[0], pasture_greens[1], straw_amber, straw_gold, straw_head]
        elif mowed:
            # Short, chaotic, multi-directional emerald mowed ditch turf (NEVER combed 1m hair!).
            n_clumps, n_per = 170, 9
            mats = ditch_greens
        elif mode == 'berm_lime':
            # Bright sunlit yellow-lime roadside embankment stripe leading straight to horizon vanishing point!
            n_clumps, n_per = 165, 9
            mats = [ditch_greens[1], ditch_greens[0]]
        elif mix:
            # Shaggy transitional fenceline weeds & mixed green/dry grasses on ditch embankment.
            n_clumps, n_per = 155, 9
            mats = [pasture_greens[0], pasture_greens[1], verge_tan, straw_amber, straw_head]
        else:
            # Low irregular chaotic midground meadow tufts (breaks flat ground without combed needles!).
            n_clumps, n_per = 75, 7
            mats = [pasture_greens[0], pasture_greens[1], verge_tan]

        for _ in range(n_clumps):
            u, v = uniform(-1.0, 1.0), uniform(-1.0, 1.0)
            root = uniform(0.45, 1.35)
            # Clump-level natural lean direction so neighboring tufts tumble organically instead of uniform brush!
            clump_az = uniform(0, pi * 2)
            for _ in range(n_per):
                d_b = u + uniform(-0.075, 0.075)
                t_b = v + uniform(-0.075, 0.075)
                if rye:
                    understory = rand.random() < 0.28
                    length = root * (uniform(0.16, 0.42) if understory else uniform(0.54, 1.18))
                elif wisp:
                    understory = rand.random() < 0.52
                    length = root * (uniform(0.16, 0.36) if understory else uniform(0.36, 0.72))
                elif mowed or mode == 'berm_lime':
                    understory = False
                    length = root * uniform(0.09, 0.25)
                elif mix:
                    understory = False
                    length = root * (uniform(0.30, 0.76) if rand.random() < 0.42 else uniform(0.12, 0.32))
                else:
                    understory = False
                    length = root * uniform(0.14, 0.36)

                # Natural chaotic 360-degree growth + gentle wind bias (breaks synthetic combed-carpet look!).
                az = clump_az + uniform(-1.35, 1.35)
                if rye and not understory:
                    reach = uniform(0.03, 0.16)
                    fan = uniform(0.02, 0.12)  # mostly upright slender wheat with slight chaotic sway
                elif wisp and not understory:
                    reach = uniform(0.10, 0.38)
                    fan = uniform(0.14, 0.38)  # drooping wispy right-side straw
                elif mowed or mode == 'berm_lime':
                    reach = uniform(0.08, 0.36)
                    fan = uniform(0.06, 0.22)
                else:
                    reach = uniform(0.12, 0.45)
                    fan = uniform(0.08, 0.28)

                dx, dy = reach * cos(az), reach * sin(az)
                # Hair-thin realistic stems (rye/wisp ~3-6mm wide, NOT fat 4cm paper spears!).
                if rye or wisp:
                    width = uniform(0.0024, 0.0048) if not understory else uniform(0.0040, 0.0072)
                elif mowed or mode == 'berm_lime':
                    width = uniform(0.0045, 0.0085)
                elif far:
                    width = uniform(0.012, 0.022)
                else:
                    width = uniform(0.0040, 0.0078)
                angle = uniform(0, pi)

                if rye:
                    if understory:
                        mat_i, seed, seed_mat = 0, False, 0
                    else:
                        mat_i = 1 if rand.random() < 0.44 else 2
                        seed = length > 0.44 and rand.random() < 0.72
                        seed_mat = 3
                elif wisp:
                    if understory:
                        mat_i, seed, seed_mat = (0 if rand.random() < 0.58 else 1), False, 0
                    else:
                        mat_i = 2 if rand.random() < 0.48 else 3
                        seed = length > 0.34 and rand.random() < 0.60
                        seed_mat = 4
                elif mowed:
                    mat_i, seed, seed_mat = int(rand.random() < 0.32), False, 1
                elif mode == 'berm_lime':
                    mat_i, seed, seed_mat = int(rand.random() < 0.18), False, 1
                elif mix:
                    rm = rand.random()
                    mat_i = 0 if rm < 0.34 else (1 if rm < 0.62 else (2 if rm < 0.84 else 3))
                    seed = mat_i >= 2 and length > 0.36 and rand.random() < 0.45
                    seed_mat = 4
                else:
                    rm = rand.random()
                    mat_i = 0 if rm < 0.46 else (1 if rm < 0.84 else 2)
                    seed, seed_mat = False, 1

                if seed:
                    # Slender elongated natural rye/wheat seed head (taper max 1.18, NOT fat 2.05 triangle!).
                    profile = ((0.0, 0.82), (0.45, 0.62), (0.76, 0.56), (0.84, 1.18), (0.94, 0.92), (1.0, 0.04))
                elif far or mowed or mode == 'berm_lime':
                    profile = ((0.0, 1.0), (0.58, 0.70), (1.0, 0.03))
                else:
                    profile = ((0.0, 1.0), (0.45, 0.84), (0.76, 0.54), (1.0, 0.02))

                for q, taper in profile:
                    # Subtle chaotic nod at top of wheat stalks (prevents stiff vertical pins).
                    nod = 0.07 * (q ** 3) if (rye and seed) else 0.0
                    x_b = d_b + length * (q * dx + (fan * 0.68 + nod) * q * q)
                    y_b = t_b + length * (q * dy + fan * 0.52 * q * q)
                    z_b = length * (q - 0.26 * (fan + reach) * q ** 3) - 0.048
                    k = len(verts)
                    for w in (-width * taper, width * taper):
                        vx = x_b + w * cos(angle + q * 0.8)
                        vy = y_b + w * sin(angle + q * 0.8)
                        verts.append((vx, vy, z_b))
                        b = length * q * q * (0.42 if rye else 0.68) * (0.84 + 0.28 * sin(t_b * 3.1 + d_b * 1.9))
                        gust.extend((vx + 0.24 * b, vy + 0.14 * b, z_b - 0.10 * b))
                    if q:
                        faces.append((k - 2, k - 1, k + 1, k))
                        ids.append(seed_mat if (seed and q > 0.78) else mat_i)
        return mesh(mode, verts, faces, mats, ids), gust

    def place_patch(name, entry, d, t, sx, sy, sz, jitter_z, animate=True):
        data, gust = entry
        x, y, z = point(d, t, turf(d, t))
        gd = (turf(d + 0.45, t) - turf(d - 0.45, t)) / 0.90
        gt = (turf(d, t + 0.45) - turf(d, t - 0.45)) / 0.90
        gu = gd * cos(jitter_z) + gt * sin(jitter_z)
        gv = -gd * sin(jitter_z) + gt * cos(jitter_z)
        ob = obj(name, data, (x, y, z - 0.020))
        ob.rotation_euler = (atan2(gv, 1.0), -atan2(gu, 1.0), a + jitter_z)
        ob.scale = (sx, sy, sz)
        if animate and not data.shape_keys:
            ob.shape_key_add(name='Rest')
            key = ob.shape_key_add(name='Inflow')
            key.data.foreach_set('co', gust)
            phase = uniform(0, 2 * pi)
            for frame in range(1, s.frame_end + 4, 3):
                q = frame / s.render.fps
                key.value = max(0.06, min(0.96, 0.56 + 0.24 * sin(2.1 * q + phase)
                                          + 0.12 * sin(3.9 * q + phase * 1.9)))
                key.keyframe_insert('value', frame=frame)
        return ob

    mowed_bank = [blades('mowed')     for _ in range(4)]
    berm_bank  = [blades('berm_lime') for _ in range(3)]
    mix_bank   = [blades('mix')       for _ in range(4)]
    rye_bank   = [blades('rye')       for _ in range(6)]
    wisp_bank  = [blades('wisp')      for _ in range(4)]
    far_bank   = [blades('far')       for _ in range(4)]

    # ---- Camera-Frustum-Aware Placement (visible ground starts at y >= 9.0 m!) ----
    # 5A. Short mowed emerald drainage ditch + vivid sunlit yellow-lime embankment stripe (d = 0.6..2.4)!
    # Tighter d_step near road shoulder (d < 0.5) eliminates any tiny bare gaps along the gravel border.
    d_cur = -3.4
    while d_cur <= 3.6:
        t_cur = 8.0
        while t_cur <= 150.0:
            step_t = 1.40 if t_cur < 48.0 else (3.20 if t_cur < 95.0 else 5.80)
            dj = d_cur + uniform(-0.38, 0.38)
            tj = t_cur + uniform(-0.38 * step_t, 0.38 * step_t)
            t_cur += step_t
            if dj < shoulder_edge(tj, 1) + 0.28:
                continue
            x, y, _ = point(dj, tj)
            if y < 8.5 or y > 138.0 or abs(x) > 1.08 * y + 2.0:
                continue
            if y > 50.0 and rand.random() < 0.25:
                continue
            is_outer_berm = dj > 2.35 and rand.random() < smoothstep(2.2, 3.6, dj) * 0.62
            is_sun_stripe = (0.55 < dj < 2.35) and y < 72.0
            if is_outer_berm:
                entry = rand.choice(mix_bank)
            elif is_sun_stripe:
                entry = rand.choice(berm_bank)
            else:
                entry = rand.choice(far_bank if y > 48.0 else mowed_bank)
            dist_sc = 1.0 + 1.45 * smoothstep(38.0, 125.0, y)
            sc = uniform(0.98, 1.36) * dist_sc
            sz = (uniform(0.62, 1.05) if is_outer_berm else uniform(0.80, 1.35)) * (1.0 + 0.35 * smoothstep(45.0, 125.0, y))
            place_patch('ditch', entry, dj, tj, sc, sc, sz, uniform(-pi, pi), animate=(y < 28.0))
        d_cur += (0.95 if d_cur < 0.4 else 1.20)

    # 5B. Transitional unmowed fenceline ridge (d = 3.2..5.4, X=26..36%, y=9.5..58m).
    d_cur = 3.2
    while d_cur <= 5.6:
        t_cur = 8.0
        while t_cur <= 62.0:
            step_t = 1.35 if t_cur < 36.0 else 2.60
            dj = d_cur + uniform(-0.42, 0.42)
            tj = t_cur + uniform(-0.45, 0.45)
            t_cur += step_t
            x, y, _ = point(dj, tj)
            if y < 9.0 or y > 56.0 or abs(x) > 1.08 * y + 2.0:
                continue
            if rand.random() > (1.0 - smoothstep(36.0, 56.0, y)) * 0.88:
                continue
            sc = uniform(0.88, 1.25) * (1.0 + 0.60 * smoothstep(28.0, 52.0, y))
            sz = uniform(0.58, 1.12) * (1.0 - 0.30 * smoothstep(22.0, 50.0, y))
            place_patch('berm_mix', rand.choice(mix_bank), dj, tj, sc, sc, sz, uniform(-pi, pi), animate=(y < 26.0))
        d_cur += 1.10

    # 5C. HERO FOREGROUND GOLDEN WHEAT at X=34..64% (y=9.0..21.5m) with bold uneven crest,
    # breaking into pale wispy straw arching cleanly across bottom-right edge (X=63..96%, y=9.0..16.2m)!
    y_cur = 9.0
    while y_cur <= 22.5:
        x_lo = -0.44 * y_cur
        x_hi = 1.08 * y_cur
        x_cur = x_lo
        while x_cur <= x_hi:
            xj = x_cur + uniform(-0.36, 0.36)
            yj = y_cur + uniform(-0.36, 0.36)
            x_cur += 0.78
            dj, tj = unpoint(xj, yj)
            if dj < 3.6:
                continue
            bearing = xj / max(yj, 1.0)
            w_b = 0.055 * sin(yj * 0.48 + 0.6) + 0.032 * sin(xj * 0.92 - 1.1)
            w_y = 1.65 * sin(bearing * 9.5 + 0.4) + 0.85 * sin(xj * 0.65 - 0.9)

            in_hero_x = smoothstep(-0.34, -0.22, bearing + w_b) * (1.0 - smoothstep(0.16, 0.34, bearing + w_b))
            in_hero_y = 1.0 - smoothstep(16.2, 21.4, yj + w_y)
            hero_rho = in_hero_x * in_hero_y

            # Sparse low drooping straw tufts ONLY at very bottom-right foreground (X=62..90%, y=9.0..14.0m)
            # leaving far-right X=85..100% predominantly dark brooding storm meadow like REF!
            in_right_x = smoothstep(0.16, 0.32, bearing + w_b) * (1.0 - smoothstep(0.68, 0.96, bearing + w_b))
            in_right_y = 1.0 - smoothstep(11.6, 14.4, yj + 0.45 * w_y)
            clump_r = 0.50 + 0.50 * sin(xj * 0.88 + yj * 0.62) * cos(xj * 0.46 - yj * 0.74)
            right_rho = in_right_x * in_right_y * max(0.0, clump_r)

            if hero_rho > 0.08 and rand.random() < min(1.0, (hero_rho ** 0.72) * 1.45):
                # WILDLY UNEVEN, RAGGED organic wheat crest (NO flat rectangular box top!):
                # peaks & dips vary dramatically clump-to-clump while naturally staying well below horizon!
                h_wave = (0.58 + 0.34 * sin(xj * 0.92 - yj * 0.58 + 0.7)
                          + 0.26 * sin(xj * 2.15 + yj * 1.45)
                          + 0.18 * cos(xj * 3.4 - yj * 2.2))
                dist_tap = 1.0 - 0.36 * smoothstep(14.5, 21.0, yj)
                sz_raw = uniform(0.56, 1.24) * (0.55 + 0.55 * hero_rho) * max(0.42, h_wave) * dist_tap
                z_g = turf(dj, tj)
                # Generous safety ceiling only blocks extreme outliers from touching horizon (never flat-chops normal stalks!)
                sz_cap = max(0.40, (1.65 - 0.044 * yj - z_g) / 1.18)
                sz = min(sz_raw, sz_cap)
                sc = uniform(0.76, 1.08)
                entry = rand.choice(mix_bank if (hero_rho < 0.34 and rand.random() < 0.58) else rye_bank)
                place_patch('rye', entry, dj, tj, sc, sc, sz, uniform(-pi, pi), animate=True)
            elif right_rho > 0.16 and rand.random() < right_rho * 0.62:
                # Sparse broken straw wisps on bottom-right edge (40% open dark storm meadow shows right through!)
                sz = uniform(0.45, 0.85) * (0.62 + 0.45 * right_rho) * (1.0 - 0.42 * smoothstep(0.50, 0.90, bearing))
                sc = uniform(0.74, 1.02)
                place_patch('wisp', rand.choice(wisp_bank), dj, tj, sc, sc, sz, uniform(-pi, pi), animate=True)
        y_cur += 0.78

    # 5D. Continuous seamless chaotic meadow turf (y = 8.5..64 m) with ZERO bald corner gaps!
    for y_i in range(9, 66, 2):
        x_lo = -0.35 * y_i
        x_hi = 1.12 * y_i
        step = 1.55 if y_i < 24 else 2.25
        x_cur = x_lo
        while x_cur <= x_hi:
            xj = x_cur + uniform(-0.62, 0.62)
            yj = y_i + uniform(-0.70, 0.70)
            x_cur += step
            dj, tj = unpoint(xj, yj)
            if dj < 2.6:
                continue
            bearing = xj / max(yj, 1.0)
            if yj < 17.5 and -0.25 < bearing < 0.18:
                continue
            if rand.random() < smoothstep(42.0, 66.0, yj):
                continue
            sc = uniform(1.15, 1.65) * (1.0 + 0.45 * smoothstep(22.0, 56.0, yj))
            sz = uniform(0.68, 1.25) * (0.85 + 0.28 * sin(xj * 0.25 + yj * 0.22))
            entry = rand.choice(mowed_bank if (yj < 20.0 and bearing > 0.30 and rand.random() < 0.50) else far_bank)
            place_patch('meadow', entry, dj, tj, sc, sc, sz, uniform(-pi, pi), animate=(yj < 22.0))

    # 5E. Seamless distant meadow clumps (y = 58..155 m) blending invisibly into velvety pasture mesh.
    for y_i in range(58, 158, 7):
        x_lo = -0.60 * y_i
        x_hi = 1.10 * y_i
        x_cur = x_lo
        while x_cur <= x_hi:
            xj = x_cur + uniform(-2.4, 2.4)
            yj = y_i + uniform(-2.6, 2.6)
            x_cur += 6.5
            dj, tj = unpoint(xj, yj)
            if dj < 3.8:
                continue
            if rand.random() < 0.28:
                continue
            sc = uniform(2.4, 3.8)
            sz = uniform(0.75, 1.40) * (1.0 - 0.45 * smoothstep(100.0, 158.0, yj))
            place_patch('Wind across pasture', rand.choice(far_bank), dj, tj, sc, sc, sz, uniform(-pi, pi), animate=False)
