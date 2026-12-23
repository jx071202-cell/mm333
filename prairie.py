"""County road, pasture and wind-shaped verge, in metres. No external assets."""
from math import cos, sin, pi, atan2, exp

import bpy


def build(s, obj, material, shape, rod, cable, rand):
    uniform = rand.uniform
    # Distance across (d) and along (t) the carriageway. Shoulder converges at ~16% width.
    a = atan2(0.66, 1)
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
        # Gentle 1.8 cm drainage crown centered on the carriageway (d = -8.3).
        u = min(1.0, abs(d + 8.3) / 3.9)
        return 0.018 * (1.0 - u * u)

    def shoulder_edge(t, side=1):
        # Organic meandering gravel-to-grass verge width (0.6 m to 1.55 m outside right asphalt).
        wobble = (0.24 * sin(t * 0.13 + 0.5 * side)
                  + 0.16 * sin(t * 0.37 - 1.1 * side)
                  + 0.09 * sin(t * 0.89 + 0.4))
        return (-3.34 + wobble) if side > 0 else (-12.96 - 0.7 * wobble)

    def turf(d, t=0.0):
        # Crisp V-shaped roadside drainage ditch with a sculpted sunlit embankment ridge
        # (d ~ 2.2..3.6) and subtle outer swale crease (d ~ 4.5) matching ref_target.jpg.
        swale_c = -0.15 + 0.18 * sin(t * 0.055 + 0.6) + 0.09 * sin(t * 0.14 - 0.8)
        u_swale = (d - swale_c) / 3.25
        if abs(u_swale) < 1.0:
            v_shape = 0.40 * (0.5 + 0.5 * cos(pi * u_swale)) + 0.60 * (1.0 - abs(u_swale)) ** 1.35
            ditch = -0.82 * v_shape
        else:
            ditch = 0.0

        # Distinct west-facing roadside embankment crest that catches warm western sky light.
        berm_u = (d - 2.65) / 1.35
        berm = 0.24 * exp(-(berm_u * berm_u))
        # Subtle secondary shadow furrow just outside the berm crest before the wheat begins.
        fur_u = (d - 4.45) / 1.05
        outer_furrow = -0.11 * exp(-(fur_u * fur_u))

        u_left = (d + 16.4) / 4.4
        left_dip = -0.22 * (0.5 + 0.5 * cos(pi * u_left)) if abs(u_left) < 1.0 else 0.0

        # Smooth recess beneath the asphalt carriageway so sod never clips the pavement.
        under_road = smoothstep(-12.6, -12.1, d) * (1.0 - smoothstep(-4.5, -4.0, d))
        base_z = -0.038 - 0.024 * under_road

        # Gentle rise onto the unmowed pasture bank outside the ditch.
        bank = 0.15 * smoothstep(2.4, 6.2, d) + berm + outer_furrow

        # Broad, subtle rolling prairie micro-relief away from the roadbed.
        open_fade = smoothstep(4.2, 16.0, d)
        far_fade = 1.0 - smoothstep(260.0, 620.0, t)
        undul = (0.14 * sin(d * 0.048 + t * 0.026 + 0.7)
                 + 0.09 * sin(d * 0.108 - t * 0.039 + 2.1)
                 + 0.05 * sin(t * 0.082 + d * 0.029)) * open_fade * far_fade

        # Subtle earth unevenness inside the drainage swale so shadows break organically.
        ditch_mask = max(0.0, 1.0 - abs(u_swale))
        micro = (0.022 * sin(t * 0.21 + d * 0.65)
                 + 0.015 * sin(t * 0.49 - d * 1.15)) * ditch_mask

        return base_z + ditch + left_dip + bank + undul + micro

    # ---- Procedural Cycles Shader Helpers ----
    def new_math(nt, op, a_in, b_in=None):
        n = nt.nodes.new('ShaderNodeMath')
        n.operation = op
        for idx, val in enumerate((a_in, b_in)):
            if isinstance(val, (int, float)):
                n.inputs[idx].default_value = val
            elif val is not None:
                nt.links.new(val, n.inputs[idx])
        return n.outputs[0]

    def new_vmath(nt, op, a_in, b_in=None):
        n = nt.nodes.new('ShaderNodeVectorMath')
        n.operation = op
        for idx, val in enumerate((a_in, b_in)):
            if isinstance(val, tuple):
                n.inputs[idx].default_value = val
            elif val is not None:
                nt.links.new(val, n.inputs[idx])
        return n.outputs['Value' if op == 'DOT_PRODUCT' else 'Vector']

    def new_noise(nt, vec, freq, detail=5.2, rough=0.7):
        n = nt.nodes.new('ShaderNodeTexNoise')
        n.inputs['Scale'].default_value = freq
        n.inputs['Detail'].default_value = detail
        n.inputs['Roughness'].default_value = rough
        nt.links.new(vec, n.inputs['Vector'])
        return n.outputs['Fac']

    def new_voronoi(nt, vec, freq):
        n = nt.nodes.new('ShaderNodeTexVoronoi')
        n.inputs['Scale'].default_value = freq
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
        n = nt.nodes.new('ShaderNodeMixRGB')
        n.blend_type = blend
        if isinstance(fac, (int, float)):
            n.inputs[0].default_value = fac
        else:
            nt.links.new(fac, n.inputs[0])
        for idx, val in enumerate((c1, c2), start=1):
            if isinstance(val, tuple):
                n.inputs[idx].default_value = (*val, 1.0)
            else:
                nt.links.new(val, n.inputs[idx])
        return n.outputs[0]

    def road_axis_coords(nt, pos):
        d_out = new_vmath(nt, 'DOT_PRODUCT', pos, (c, h, 0.0))
        t_out = new_vmath(nt, 'DOT_PRODUCT', pos, (-h, c, 0.0))
        return d_out, t_out

    def mottled(name, low, high, scale, rough=0.81, emit=0.0, translucent=0.0,
                bump_freq=0.0, bump_str=0.0, bump_dist=0.008):
        m = material(name, low, rough)
        nt = m.node_tree
        link = nt.links.new
        bs = nt.nodes.get('Principled BSDF')
        bs.inputs['Specular IOR Level'].default_value = 0.22
        pos = nt.nodes.new('ShaderNodeNewGeometry').outputs['Position']

        n_blend = new_mix(nt, 0.46, new_noise(nt, pos, scale), new_noise(nt, pos, scale * 17.0))
        tone = new_ramp(nt, n_blend, [(0.36, low), (0.64, high)], 'EASE')
        link(tone, bs.inputs['Base Color'])
        if emit:
            link(tone, bs.inputs['Emission Color'])
            bs.inputs['Emission Strength'].default_value = emit
        if bump_freq > 0 and bump_str > 0:
            bump = nt.nodes.new('ShaderNodeBump')
            bump.inputs['Distance'].default_value = bump_dist
            bump.inputs['Strength'].default_value = bump_str
            link(new_noise(nt, pos, bump_freq, detail=6.0, rough=0.72), bump.inputs['Height'])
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
        m = material('Patchwork pasture', (0.048, 0.072, 0.016), 0.84)
        nt = m.node_tree
        link = nt.links.new
        bs = nt.nodes.get('Principled BSDF')
        bs.inputs['Specular IOR Level'].default_value = 0.14
        pos = nt.nodes.new('ShaderNodeNewGeometry').outputs['Position']
        d_c, t_c = road_axis_coords(nt, pos)

        # Broad wind-swept Great Plains swaths + horizontal cross-field mowing/pasture streaks.
        band_vec = new_vmath(nt, 'MULTIPLY', pos, (0.015, 0.062, 0.08))
        broad = new_noise(nt, band_vec, 1.0, detail=5.5, rough=0.68)
        med = new_noise(nt, pos, 0.22, detail=6.5, rough=0.72)
        fine = new_noise(nt, pos, 3.20, detail=6.5, rough=0.78)
        sep = nt.nodes.new('ShaderNodeSeparateXYZ')
        link(pos, sep.inputs[0])
        comb_f = nt.nodes.new('ShaderNodeCombineXYZ')
        link(new_math(nt, 'MULTIPLY', sep.outputs['X'], 0.018), comb_f.inputs['X'])
        link(new_math(nt, 'MULTIPLY', sep.outputs['Y'], 0.18), comb_f.inputs['Y'])
        comb_f.inputs['Z'].default_value = 0.0
        furrows = new_noise(nt, comb_f.outputs['Vector'], 1.0, detail=5.0, rough=0.66)

        # Photographic rain-washed Great Plains olive-meadow pasture (natural sunlit lime-olive matching REF FieldRGB).
        field_mix = new_mix(nt, 0.44, new_mix(nt, 0.46, broad, furrows), new_mix(nt, 0.48, med, fine))
        base_col = new_ramp(nt, field_mix, [
            (0.20, (0.034, 0.052, 0.014)),   # damp turf & shadow pockets
            (0.44, (0.112, 0.145, 0.038)),   # natural storm-lit prairie meadow green
            (0.68, (0.232, 0.262, 0.074)),   # sunlit lime-olive pasture bands
            (0.86, (0.335, 0.342, 0.112)),   # warm pale-olive wind-swept grass crests
        ], 'EASE')

        # Deep shaded emerald drainage ditch trough beside the highway (d_c ~ -2.8..+1.5).
        ditch_u = new_math(nt, 'MULTIPLY', new_math(nt, 'ABSOLUTE', new_math(nt, 'SUBTRACT', d_c, -0.35)), 0.34)
        ditch_fac = new_ramp(nt, ditch_u, [(0.12, (0.86, 0.86, 0.86)), (0.90, (0.0, 0.0, 0.0))], 'EASE')
        ditch_col = new_ramp(nt, med, [
            (0.26, (0.014, 0.040, 0.008)),
            (0.74, (0.056, 0.118, 0.022)),
        ], 'EASE')
        base_col = new_mix(nt, ditch_fac, base_col, ditch_col)

        # Crisp sunlit golden-lime embankment crest (d_c ~ 1.6..3.4) running cleanly to the vanishing point.
        berm_u = new_math(nt, 'MULTIPLY', new_math(nt, 'ABSOLUTE', new_math(nt, 'SUBTRACT', d_c, 2.55)), 0.62)
        berm_fac = new_ramp(nt, berm_u, [(0.06, (0.72, 0.72, 0.72)), (0.86, (0.0, 0.0, 0.0))], 'EASE')
        berm_col = new_ramp(nt, med, [
            (0.28, (0.155, 0.205, 0.048)),
            (0.72, (0.295, 0.330, 0.095)),
        ], 'EASE')
        base_col = new_mix(nt, berm_fac, base_col, berm_col)

        # Subtle darker grass furrow on the far side of the berm (d_c ~ 3.8..5.2) before the wheat.
        fur_u = new_math(nt, 'MULTIPLY', new_math(nt, 'ABSOLUTE', new_math(nt, 'SUBTRACT', d_c, 4.45)), 0.68)
        fur_fac = new_ramp(nt, fur_u, [(0.10, (0.48, 0.48, 0.48)), (0.88, (0.0, 0.0, 0.0))], 'EASE')
        base_col = new_mix(nt, fur_fac, base_col, (0.028, 0.052, 0.012))

        # Cloud-dappled storm shadow: bright sunlit mid-left meadow shading naturally under the east storm vault.
        cloud_vec = new_vmath(nt, 'MULTIPLY', pos, (0.010, 0.028, 0.05))
        cloud_n = new_noise(nt, cloud_vec, 1.0, detail=4.5, rough=0.64)
        east_dark = new_ramp(nt, new_math(nt, 'MULTIPLY', sep.outputs['X'], 0.0046),
                             [(0.06, (1.04, 1.03, 1.00)), (0.90, (0.50, 0.54, 0.48))], 'EASE')
        dapple = new_ramp(nt, cloud_n, [(0.24, (0.62, 0.66, 0.60)), (0.76, (1.24, 1.20, 1.08))], 'EASE')
        final_col = new_mix(nt, 1.0, base_col, new_mix(nt, 1.0, dapple, east_dark, 'MULTIPLY'), 'MULTIPLY')
        link(final_col, bs.inputs['Base Color'])

        # Moisture & turf roughness variation.
        rough_val = new_ramp(nt, new_mix(nt, 0.45, broad, med),
                             [(0.28, (0.62, 0.62, 0.62)), (0.74, (0.92, 0.92, 0.92))], 'EASE')
        link(rough_val, bs.inputs['Roughness'])

        # Stronger multi-scale turf & clump relief bump so distant pasture reads as lush ruffled grass.
        turf_h = new_mix(nt, 0.45, new_noise(nt, pos, 2.2, detail=6.5, rough=0.72),
                         new_noise(nt, pos, 14.0, detail=6.5, rough=0.78))
        bump = nt.nodes.new('ShaderNodeBump')
        bump.inputs['Distance'].default_value = 0.065
        bump.inputs['Strength'].default_value = 0.82
        link(turf_h, bump.inputs['Height'])
        link(bump.outputs['Normal'], bs.inputs['Normal'])
        return m

    def build_bitumen_mat():
        m = material('Rain-dark bitumen', (0.082, 0.080, 0.074), 0.36)
        nt = m.node_tree
        link = nt.links.new
        bs = nt.nodes.get('Principled BSDF')
        # Authentic rain-damp rural highway tarmac catching silvery storm-sky grazing reflection (REF RoadRGB).
        bs.inputs['Specular IOR Level'].default_value = 0.58
        if 'Coat Weight' in bs.inputs:
            bs.inputs['Coat Weight'].default_value = 0.38
        if 'Coat Roughness' in bs.inputs:
            bs.inputs['Coat Roughness'].default_value = 0.22
        pos = nt.nodes.new('ShaderNodeNewGeometry').outputs['Position']
        d_c, t_c = road_axis_coords(nt, pos)

        # Normalized across-road position [0..1] for realistic 4-wheel-track longitudinal wear.
        u_road = new_math(nt, 'MULTIPLY', new_math(nt, 'ADD', d_c, 12.2), 1.0 / 7.8)
        ruts = new_ramp(nt, u_road, [
            (0.00, (0.14, 0.14, 0.14)),   # dusty rough left road edge
            (0.15, (0.86, 0.86, 0.86)),   # left outer tire track
            (0.26, (0.30, 0.30, 0.30)),   # left lane center
            (0.36, (0.82, 0.82, 0.82)),   # left inner tire track
            (0.50, (0.20, 0.20, 0.20)),   # highway crown centerline
            (0.64, (0.82, 0.82, 0.82)),   # right inner tire track
            (0.74, (0.30, 0.30, 0.30)),   # right lane center
            (0.85, (0.88, 0.88, 0.88)),   # right outer tire track
            (1.00, (0.12, 0.12, 0.12)),   # dusty rough right road edge
        ], 'EASE')

        # Longitudinal damp streaks & weathered tarmac patches along the direction of traffic.
        comb = nt.nodes.new('ShaderNodeCombineXYZ')
        link(new_math(nt, 'MULTIPLY', d_c, 0.42), comb.inputs['X'])
        link(new_math(nt, 'MULTIPLY', t_c, 0.045), comb.inputs['Y'])
        comb.inputs['Z'].default_value = 0.0
        streaks = new_noise(nt, comb.outputs['Vector'], 1.0, detail=5.5, rough=0.66)
        puddles = new_noise(nt, pos, 0.24, detail=5.0, rough=0.64)
        damp = new_mix(nt, 0.46, streaks, puddles)
        wet_wear = new_mix(nt, 0.50, ruts, damp)

        # Fine mineral aggregate grain so wet asphalt shimmers organically, never plastic.
        grit_med = new_noise(nt, pos, 74.0, detail=8.0, rough=0.78)
        grit_fine = new_noise(nt, pos, 225.0, detail=6.0, rough=0.75)
        grit = new_mix(nt, 0.45, grit_med, grit_fine)

        # Weathered country-road pale-grey-taupe asphalt, darker in damp worn wheel tracks.
        asphalt_tone = new_ramp(nt, new_mix(nt, 0.36, wet_wear, grit), [
            (0.22, (0.125, 0.120, 0.110)),   # sun-bleached weathered rural aggregate
            (0.54, (0.080, 0.078, 0.072)),   # damp mid-grey tarmac
            (0.82, (0.048, 0.048, 0.046)),   # wet darkened worn wheel track
        ], 'EASE')
        edge_mask = new_ramp(nt, u_road, [
            (0.00, (0.48, 0.48, 0.48)),
            (0.08, (0.00, 0.00, 0.00)),
            (0.92, (0.00, 0.00, 0.00)),
            (1.00, (0.52, 0.52, 0.52)),
        ], 'EASE')
        link(new_mix(nt, edge_mask, asphalt_tone, (0.105, 0.098, 0.082)), bs.inputs['Base Color'])

        # Realistic damp asphalt roughness (0.24-0.50) catches authentic silvery sky sheen.
        rough_in = new_mix(nt, 0.24, wet_wear, grit_med)
        rough_val = new_ramp(nt, rough_in, [
            (0.22, (0.50, 0.50, 0.50)),
            (0.55, (0.36, 0.36, 0.36)),
            (0.82, (0.24, 0.24, 0.24)),
        ], 'EASE')
        link(rough_val, bs.inputs['Roughness'])

        # Coarse mineral aggregate bump ALWAYS active so reflections stay authentically textured.
        waviness = new_noise(nt, pos, 3.2, detail=4.5, rough=0.62)
        bump_h = new_mix(nt, 0.72, waviness, grit)
        bump = nt.nodes.new('ShaderNodeBump')
        bump.inputs['Distance'].default_value = 0.0062
        bump_str = new_ramp(nt, wet_wear, [(0.26, (0.85, 0.85, 0.85)), (0.80, (0.45, 0.45, 0.45))], 'EASE')
        link(bump_str, bump.inputs['Strength'])
        link(bump_h, bump.inputs['Height'])
        link(bump.outputs['Normal'], bs.inputs['Normal'])
        return m

    def build_gravel_mat():
        m = material('Gravel', (0.125, 0.112, 0.090), 0.76)
        nt = m.node_tree
        link = nt.links.new
        bs = nt.nodes.get('Principled BSDF')
        bs.inputs['Specular IOR Level'].default_value = 0.16
        pos = nt.nodes.new('ShaderNodeNewGeometry').outputs['Position']
        d_c, _ = road_axis_coords(nt, pos)

        peb_a = new_voronoi(nt, pos, 42.0)
        peb_b = new_voronoi(nt, pos, 112.0)
        peb = new_mix(nt, 0.45, peb_a, peb_b)
        dirt_n = new_noise(nt, pos, 3.6, detail=5.5, rough=0.72)

        # Damp dark crushed limestone & dark verge earth so the white fog line pops like REF.
        stone_col = new_ramp(nt, new_mix(nt, 0.48, peb, dirt_n), [
            (0.22, (0.028, 0.025, 0.019)),
            (0.52, (0.072, 0.065, 0.052)),
            (0.80, (0.145, 0.132, 0.106)),
        ], 'EASE')
        mud_col = new_ramp(nt, dirt_n, [
            (0.28, (0.020, 0.022, 0.013)),
            (0.72, (0.056, 0.052, 0.034)),
        ], 'EASE')
        # Distance outward from road centerline (|d + 8.3| from 3.95 to 5.35 m).
        dist_out = new_math(nt, 'ABSOLUTE', new_math(nt, 'ADD', d_c, 8.3))
        verge_u = new_math(nt, 'MULTIPLY', new_math(nt, 'SUBTRACT', dist_out, 3.95), 1.0 / 1.40)
        earth_fac = new_ramp(nt, verge_u, [(0.25, (0.08, 0.08, 0.08)), (0.90, (0.55, 0.55, 0.55))], 'EASE')
        link(new_mix(nt, earth_fac, stone_col, mud_col), bs.inputs['Base Color'])

        rough_val = new_ramp(nt, new_mix(nt, 0.5, dirt_n, peb_a),
                             [(0.28, (0.58, 0.58, 0.58)), (0.76, (0.88, 0.88, 0.88))], 'EASE')
        link(rough_val, bs.inputs['Roughness'])

        bump = nt.nodes.new('ShaderNodeBump')
        bump.inputs['Distance'].default_value = 0.015
        bump.inputs['Strength'].default_value = 0.88
        link(new_mix(nt, 0.32, dirt_n, peb), bump.inputs['Height'])
        link(bump.outputs['Normal'], bs.inputs['Normal'])
        return m

    def build_marking_mat(name, low, high, rough_low, rough_high, scuff=(0.18, 0.17, 0.16)):
        m = material(name, high, rough_low)
        nt = m.node_tree
        link = nt.links.new
        bs = nt.nodes.get('Principled BSDF')
        bs.inputs['Specular IOR Level'].default_value = 0.14
        pos = nt.nodes.new('ShaderNodeNewGeometry').outputs['Position']
        d_c, t_c = road_axis_coords(nt, pos)

        comb = nt.nodes.new('ShaderNodeCombineXYZ')
        link(new_math(nt, 'MULTIPLY', d_c, 3.8), comb.inputs['X'])
        link(new_math(nt, 'MULTIPLY', t_c, 0.22), comb.inputs['Y'])
        comb.inputs['Z'].default_value = 0.0
        wear = new_noise(nt, comb.outputs['Vector'], 1.0, detail=5.5, rough=0.72)
        grit = new_noise(nt, pos, 82.0, detail=7.0, rough=0.75)

        paint_col = new_ramp(nt, new_mix(nt, 0.32, wear, grit), [
            (0.14, scuff),                   # light micro-weathering without swallowing the line
            (0.32, low),
            (0.68, high),
        ], 'EASE')
        link(paint_col, bs.inputs['Base Color'])
        link(new_ramp(nt, wear, [(0.3, (rough_low,) * 3), (0.7, (rough_high,) * 3)], 'EASE'),
             bs.inputs['Roughness'])

        bump = nt.nodes.new('ShaderNodeBump')
        bump.inputs['Distance'].default_value = 0.004
        bump.inputs['Strength'].default_value = 0.36
        link(grit, bump.inputs['Height'])
        link(bump.outputs['Normal'], bs.inputs['Normal'])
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

    # ---- 2. Wet Bitumen Highway, Organic Gravel Shoulder & Weathered Lines ----
    road = build_bitumen_mat()
    gravel = build_gravel_mat()
    paint = build_marking_mat('Scuffed paint', (0.46, 0.45, 0.42), (0.78, 0.77, 0.73),
                              0.48, 0.70, scuff=(0.14, 0.135, 0.125))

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

    # Organic gravel/dirt shoulder on both sides, diving seamlessly into the sculpted turf.
    for side, label in ((1, 'Aggregate shoulder right'), (-1, 'Aggregate shoulder left')):
        def shoulder_row(t, sd=side):
            d_out = shoulder_edge(t, sd)
            if sd > 0:
                d0, d1, d3 = -4.52, -4.24, d_out
                d2 = d1 * 0.52 + d3 * 0.48
                zs = (-0.014, -0.010, -0.008 * 0.5 + turf(d2, t) * 0.5 + 0.006, turf(d3, t) - 0.022)
                ds = (d0, d1, d2, d3)
            else:
                d0, d1, d3 = d_out, -12.36, -12.08
                d2 = d0 * 0.48 + d1 * 0.52
                zs = (turf(d0, t) - 0.022, -0.008 * 0.5 + turf(d2, t) * 0.5 + 0.006, -0.010, -0.014)
                ds = (d0, d2, d1, d3)
            return [point(dv, t, zv) for dv, zv in zip(ds, zs)]
        build_ribbon(label, gravel, shoulder_row)

    # Crowned bitumen carriageway with tiny organic edge wear and rolled outer asphalt lip.
    def road_row(t):
        ew = 0.024 * sin(t * 0.31 + 0.4) + 0.014 * sin(t * 0.87 - 1.2)
        ds = (-12.28 + ew, -12.20 + ew, -10.25, -8.30, -6.35, -4.40 + ew, -4.32 + ew)
        zs = (-0.022, 0.0, road_z(-10.25), road_z(-8.30), road_z(-6.35), 0.0, -0.022)
        return [point(dv, t, zv) for dv, zv in zip(ds, zs)]
    build_ribbon('County highway', road, road_row)

    # Subtle weathered rural edge fog lines matching ref_target.jpg (no bright yellow double divider).
    for sign in (-1, 1):
        d_fog = -8.3 + sign * 3.55
        hw = 0.072 if sign > 0 else 0.062
        build_ribbon('Fog line', paint, lambda t, df=d_fog, w=hw: [
            point(df - w, t, road_z(df - w) + 0.0024),
            point(df + w, t, road_z(df + w) + 0.0024),
        ])

    # ---- 3. Utility Poles & Sagging Power Lines ----
    wood = mottled('Creosote', (0.004, 0.003, 0.002), (0.022, 0.014, 0.007), 4.1)
    pin = material('Weathered insulator', (0.018, 0.022, 0.019), 0.36)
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

    # ---- 4. Distant Dark Treeline & Shelterbelt (Branched Skeleton + Fine Foliage Tufts) ----
    leaves = mottled('Windbreak', (0.008, 0.013, 0.008), (0.032, 0.042, 0.024),
                     0.92, rough=0.88, bump_freq=3.4, bump_str=0.52, bump_dist=0.10)

    def make_canopy(kind):
        """Build realistic branched deciduous canopies with fine crinkled foliage & twig sprigs."""
        verts, faces, ids = [], [], []

        def add_limb(p0, p1, r0, r1, bend=0.0, sides=5):
            # Tapered 2-segment slightly crooked woody trunk or spreading bough (mat id 1).
            dx, dy, dz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
            length = (dx * dx + dy * dy + dz * dz) ** 0.5
            if length < 1e-4:
                return
            ux, uy, uz = dx / length, dy / length, dz / length
            # Orthonormal cross-section frame around the limb axis.
            if abs(uz) < 0.92:
                rx, ry, rz = -uy, ux, 0.0
            else:
                rx, ry, rz = 1.0, 0.0, 0.0
            rn = (rx * rx + ry * ry + rz * rz) ** 0.5
            rx, ry, rz = rx / rn, ry / rn, rz / rn
            bx = uy * rz - uz * ry
            by = uz * rx - ux * rz
            bz = ux * ry - uy * rx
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
            # Compact 14-vert strongly crinkled organic leaf cluster (feathery micro-AO, zero dough).
            sides = 6
            yaw = uniform(0, 2 * pi)
            cyaw, syaw = cos(yaw), sin(yaw)
            top_i = len(verts)
            verts.append((cx + uniform(-0.18, 0.18) * rx,
                          cy + uniform(-0.18, 0.18) * ry,
                          cz + rz * uniform(0.78, 1.28)))
            ring1 = len(verts)
            for i in range(sides):
                th = i * 2 * pi / sides + uniform(-0.24, 0.24)
                rad = uniform(0.58, 1.38)
                lx = rx * rad * cos(th) * 0.88
                ly = ry * rad * sin(th) * 0.88
                lz = rz * uniform(0.24, 0.58)
                verts.append((cx + lx * cyaw - ly * syaw, cy + lx * syaw + ly * cyaw, cz + lz))
            ring2 = len(verts)
            for i in range(sides):
                th = (i + 0.5) * 2 * pi / sides + uniform(-0.24, 0.24)
                rad = uniform(0.55, 1.36)
                lx = rx * rad * cos(th) * 0.92
                ly = ry * rad * sin(th) * 0.92
                lz = -rz * uniform(0.18, 0.54)
                verts.append((cx + lx * cyaw - ly * syaw, cy + lx * syaw + ly * cyaw, cz + lz))
            bot_i = len(verts)
            verts.append((cx + uniform(-0.18, 0.18) * rx,
                          cy + uniform(-0.18, 0.18) * ry,
                          cz - rz * uniform(0.68, 1.15)))
            for i in range(sides):
                ni = (i + 1) % sides
                faces.append((top_i, ring1 + i, ring1 + ni))
                faces.append((ring1 + i, ring2 + i, ring2 + ni, ring1 + ni))
                faces.append((ring2 + i, bot_i, ring2 + ni))
                ids.extend((0, 0, 0))

        def add_sprig(cx, cy, cz, r):
            # Two intersecting tilted irregular leafy diamond cards for fine jagged outer twig tips.
            for _ in range(2):
                yaw = uniform(0, pi)
                tilt = uniform(-0.75, 0.75)
                cyaw, syaw = cos(yaw), sin(yaw)
                ct, st = cos(tilt), sin(tilt)
                w = r * uniform(0.65, 1.25)
                h_s = r * uniform(0.75, 1.35)
                k = len(verts)
                local_pts = (
                    (0.0, 0.0, h_s),
                    (w, 0.0, uniform(-0.22, 0.28) * h_s),
                    (0.0, 0.0, -h_s * 0.85),
                    (-w * uniform(0.75, 1.15), 0.0, uniform(-0.28, 0.22) * h_s),
                )
                for lx, ly, lz in local_pts:
                    ty = ly * ct - lz * st
                    tz = ly * st + lz * ct
                    verts.append((cx + lx * cyaw - ty * syaw,
                                  cy + lx * syaw + ty * cyaw,
                                  cz + tz))
                faces.append((k, k + 1, k + 2, k + 3))
                ids.append(0)

        def dress_bough(tip, n_clumps, n_sprigs, spread, r_lo, r_hi, z_flat=0.86):
            # Cluster fine foliage tufts around a branch tip with wispy outer sprigs & micro-gaps.
            for idx in range(n_clumps):
                th = uniform(0, 2 * pi)
                el = uniform(-0.65, 0.92)
                dist = spread * (uniform(0.05, 0.55) if idx < 2 else uniform(0.32, 1.05))
                px = tip[0] + dist * cos(th) * cos(el)
                py = tip[1] + dist * sin(th) * cos(el)
                pz = tip[2] + dist * sin(el) * z_flat
                rr = uniform(r_lo, r_hi)
                add_clump(px, py, pz, rr * uniform(0.85, 1.24),
                          rr * uniform(0.82, 1.20), rr * uniform(0.76, 1.16))
            for _ in range(n_sprigs):
                th = uniform(0, 2 * pi)
                el = uniform(-0.35, 1.05)
                dist = spread * uniform(0.68, 1.32)
                px = tip[0] + dist * cos(th) * cos(el)
                py = tip[1] + dist * sin(th) * cos(el)
                pz = tip[2] + dist * sin(el) * z_flat
                add_sprig(px, py, pz, uniform(r_lo * 0.82, r_hi * 0.98))

        if kind == 'hedge':
            # Ground-hugging shaggy wild prairie brush & thorn hedgerow (dense, zero dough rolls).
            for j in range(5):
                bx = (j / 4.0 - 0.5) * 0.92 + uniform(-0.08, 0.08)
                by = uniform(-0.14, 0.14)
                peak = uniform(0.66, 0.94) if 0 < j < 4 else uniform(0.54, 0.82)
                add_limb((bx, by, -0.06),
                         (bx + uniform(-0.12, 0.12), by + uniform(-0.08, 0.08), peak * 0.62),
                         0.026, 0.010, bend=0.04, sides=5)
                dress_bough((bx, by, peak * 0.50), 11, 5, uniform(0.18, 0.27),
                            0.085, 0.155, z_flat=0.92)
            # Low ground-filling shrub twigs so horizon base stays 100% dense & ragged.
            for _ in range(12):
                bx = uniform(-0.56, 0.56)
                by = uniform(-0.20, 0.20)
                rr = uniform(0.09, 0.16)
                add_clump(bx, by, uniform(0.08, 0.34), rr * 1.15, rr, rr * 0.95)
        elif kind == 'broad':
            # Mature spreading Great Plains elm / oak: crooked trunk + 5-6 limbs + airy fine crown.
            tx, ty = uniform(-0.04, 0.04), uniform(-0.04, 0.04)
            fork_z = uniform(0.30, 0.42)
            fork = (tx + uniform(-0.04, 0.05), ty + uniform(-0.03, 0.03), fork_z)
            add_limb((tx, ty, -0.10), fork, 0.046, 0.028, bend=0.035, sides=6)
            # Asymmetric base undergrowth on one side so dark trunk & forks subtly peek through.
            sk = -1.0 if rand.random() < 0.5 else 1.0
            dress_bough((sk * uniform(0.12, 0.26), uniform(-0.08, 0.08), 0.16),
                        6, 3, 0.14, 0.065, 0.115, z_flat=0.80)
            n_boughs = 6
            for j in range(n_boughs):
                th = j * (2 * pi / n_boughs) + uniform(-0.32, 0.32)
                reach = uniform(0.24, 0.44)
                bz = uniform(0.56, 0.86)
                b_end = (fork[0] + reach * cos(th), fork[1] + reach * sin(th) * 0.88, bz)
                add_limb(fork, b_end, 0.024, 0.011, bend=0.04, sides=5)
                # Secondary fork shooting higher/wider for organic ragged crown perimeter.
                th2 = th + uniform(-0.55, 0.55)
                sub_end = (b_end[0] + uniform(0.10, 0.20) * cos(th2),
                           b_end[1] + uniform(0.08, 0.17) * sin(th2),
                           min(0.95, bz + uniform(0.06, 0.18)))
                add_limb(b_end, sub_end, 0.012, 0.006, bend=0.025, sides=4)
                dress_bough(b_end, 6, 3, 0.16, 0.065, 0.120)
                dress_bough(sub_end, 5, 3, 0.13, 0.052, 0.098)
            # Upper central crown bough tying the canopy together while keeping micro-cavities.
            top_pt = (fork[0] + uniform(-0.06, 0.08), fork[1] + uniform(-0.06, 0.06), uniform(0.76, 0.90))
            add_limb(fork, top_pt, 0.022, 0.009, bend=0.03, sides=5)
            dress_bough(top_pt, 8, 5, 0.18, 0.062, 0.115)
        elif kind == 'tall':
            # Tall ragged cottonwood / upland oak sentinel: vertical crooked spine + tiered limbs.
            top_x, top_y = uniform(-0.05, 0.07), uniform(-0.04, 0.04)
            add_limb((0.0, 0.0, -0.10), (top_x * 0.5, top_y * 0.5, 0.42), 0.042, 0.024, bend=0.03, sides=6)
            add_limb((top_x * 0.5, top_y * 0.5, 0.42), (top_x, top_y, 0.84), 0.024, 0.008, bend=0.03, sides=5)
            n_tiers = 7
            for j in range(n_tiers):
                u = j / (n_tiers - 1)
                taper = 1.0 - 0.58 * (u ** 1.15)
                th = j * 2.39996 + uniform(-0.35, 0.35)
                z0 = 0.24 + 0.58 * u
                origin = (top_x * u, top_y * u, z0)
                reach = uniform(0.16, 0.34) * (0.36 + 0.68 * taper)
                tip = (origin[0] + reach * cos(th),
                       origin[1] + reach * sin(th) * 0.90,
                       min(0.96, z0 + uniform(0.08, 0.18)))
                add_limb(origin, tip, 0.018 * (0.5 + 0.5 * taper), 0.007, bend=0.025, sides=4)
                dress_bough(tip, 7, 4, uniform(0.11, 0.17) * (0.55 + 0.50 * taper),
                            0.052, 0.105, z_flat=0.95)
            dress_bough((top_x, top_y, 0.90), 8, 5, 0.12, 0.048, 0.092, z_flat=1.05)
        else:
            # 'cluster': 2-3 unequal fused deciduous trees with leaning trunks & feathery foliage.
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
                    tip = (fk[0] + reach * cos(th),
                           fk[1] + reach * sin(th) * 0.88,
                           min(0.96 * h_c, fk[2] + uniform(0.26, 0.54) * h_c))
                    add_limb(fk, tip, 0.018, 0.007, bend=0.03, sides=4)
                    dress_bough(tip, 6, 3, 0.14 * (0.75 + 0.28 * h_c), 0.056, 0.108)
            # Grounded ragged brush skirt along part of the cluster base.
            dress_bough((uniform(-0.16, 0.16), uniform(-0.08, 0.08), 0.14),
                        7, 3, 0.20, 0.072, 0.128, z_flat=0.72)

        # Normalize strictly so highest foliage tip == 1.0 and trunk roots anchor below 0.0.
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
        # Great Plains horizon matching ref_target.jpg: low distant scrub (3.6-6.2 m) across X=18-56%,
        # rising smoothly into lush irregular tall oak & cottonwood groves (16-24 m) across X=68-100%.
        left_band = 2.4 * smoothstep(-228.0, -285.0, x)
        road_dip = 1.0 - 0.35 * exp(-((x + 236.0) / 18.0) ** 2)
        mid_swells = (1.4 * exp(-((x + 150.0) / 30.0) ** 2)
                      + 2.6 * exp(-((x + 8.0) / 22.0) ** 2)
                      + 3.2 * exp(-((x - 102.0) / 36.0) ** 2))
        right_rise = smoothstep(55.0, 235.0, x)
        right_valley = 1.0 - 0.16 * exp(-((x - 178.0) / 24.0) ** 2)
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

    # 4A. 100% Continuous grounded dark hedgerow & low brush anchor across X = -475..+475.
    x_cur = -475.0
    while x_cur <= 475.0:
        px = x_cur + uniform(-2.2, 2.2)
        near_road = abs(px + 236.0) < 16.0
        py = (392.0 + uniform(-8.0, 12.0)) if near_road else (
            346.0 + 16.0 * sin(px * 0.019 + 0.5) + uniform(-16.0, 18.0))
        env = treeline_env(px)
        if px < -248.0:
            sh = uniform(5.8, 8.6)
        elif near_road:
            sh = uniform(3.8, 5.2)
        else:
            sh = max(5.2, min(13.0, env * uniform(0.60, 0.84)))
        sw = uniform(14.5, 25.0)
        place_tree('hedge', px, py, sw, sw * uniform(0.72, 1.05), sh)
        x_cur += sw * uniform(0.42, 0.62)

    # 4B. Clustered main shelterbelt copses (varied widths 9..26 m, airy feathery upper skyline).
    x_cur = -465.0
    while x_cur <= 465.0:
        if -249.0 < x_cur < -220.0:
            x_cur = -218.0
            continue
        in_left = x_cur < -248.0
        in_right = x_cur > 24.0
        prom = uniform(0.80, 1.24)
        cluster_y = 338.0 + 15.0 * sin(x_cur * 0.021 + 0.8) + uniform(-20.0, 18.0)

        if in_right:
            n_trees = rand.choice((3, 3, 4, 5, 6))
        elif in_left:
            n_trees = rand.choice((2, 2, 3, 4))
        else:
            n_trees = rand.choice((2, 2, 3, 3, 4))

        cx = x_cur
        for idx in range(n_trees):
            px = cx + uniform(-2.4, 2.4)
            if -249.0 < px < -222.0:
                cx += 5.0
                continue
            py = cluster_y + uniform(-12.0, 12.0)
            local_env = treeline_env(px) * prom
            r_kind = rand.random()
            if in_left:
                kind = 'hedge' if r_kind < 0.35 else ('broad' if r_kind < 0.72 else 'cluster')
            elif idx == 0 and n_trees >= 3 and r_kind < 0.42:
                kind = 'cluster'
            elif r_kind < 0.28:
                kind = 'tall'
            elif r_kind < 0.70:
                kind = 'broad'
            else:
                kind = 'cluster'

            shoulder = 1.0 if idx < max(1, n_trees - 1) else uniform(0.70, 0.92)
            if kind == 'tall':
                sx = uniform(9.5, 16.0)
                sz = local_env * uniform(0.95, 1.24) * shoulder
            elif kind == 'cluster':
                sx = uniform(16.0, 26.0)
                sz = local_env * uniform(0.88, 1.20) * shoulder
            elif kind == 'hedge':
                sx = uniform(13.0, 21.0)
                sz = local_env * uniform(0.76, 1.04) * shoulder
            else:
                sx = uniform(12.0, 22.5)
                sz = local_env * uniform(0.86, 1.20) * shoulder

            if in_left:
                sz = min(sz, uniform(5.4, 8.2))
                sx = min(sx, uniform(11.0, 17.0))
            sz = max(3.6, min(25.5, sz))
            place_tree(kind, px, py, sx, sx * uniform(0.76, 1.16), sz)
            cx += uniform(5.6, 12.2)

        gap = uniform(12.0, 26.0) if in_right else (uniform(8.0, 18.0) if in_left else uniform(14.0, 30.0))
        x_cur = cx + gap

    # 4C. Subtle mid-right farm grove & oak crowns matching REF silhouette (no isolated broccoli tree at X=31%).
    for ax, ay, akind, aw, ah in (
        (-8.0, 338.0, 'cluster', 17.0, 8.2),
        (132.0, 330.0, 'broad', 19.0, 15.8),
        (258.0, 318.0, 'cluster', 27.0, 24.5),
        (292.0, 324.0, 'broad', 24.0, 22.8),
    ):
        place_tree(akind, ax + uniform(-4.0, 4.0), ay + uniform(-8.0, 8.0),
                   aw * uniform(0.92, 1.10), aw * uniform(0.86, 1.08),
                   ah * uniform(0.94, 1.08))

    # 4D. Staggered front woodland skirt for volumetric depth (right woods & left roadside scrub).
    for x_start, x_end, y_base, h_mul, step_lo, step_hi in (
        (-455.0, -258.0, 298.0, 0.78, 12.0, 22.0),
        (55.0, 455.0, 296.0, 0.68, 11.0, 24.0),
    ):
        x_cur = x_start
        while x_cur <= x_end:
            px = x_cur + uniform(-3.0, 3.0)
            py = y_base + 14.0 * sin(px * 0.023 + 1.1) + uniform(-14.0, 16.0)
            dt_t = unpoint(px, py)
            if -15.5 < dt_t[0] < -2.5:
                x_cur += 12.0
                continue
            env = treeline_env(px)
            kind = rand.choice(('hedge', 'broad', 'cluster'))
            sw = uniform(11.0, 21.0)
            sh = max(4.8, env * h_mul * uniform(0.76, 1.12))
            if px < -250.0:
                sh = min(sh, uniform(5.4, 7.6))
            place_tree(kind, px, py, sw, sw * uniform(0.76, 1.14), sh)
            x_cur += uniform(step_lo, step_hi)

    # ---- 5. Multi-Tone Prairie Grasses & Storm-Inflow Wind Bending (ZERO fake self-emission!) ----
    greens = [
        mottled('Pasture leaf', (0.022, 0.052, 0.012), (0.118, 0.175, 0.044),
                0.58, rough=0.68, emit=0.0, translucent=0.22),
        mottled('Sunlit oat grass', (0.062, 0.105, 0.028), (0.235, 0.285, 0.082),
                0.85, rough=0.66, emit=0.0, translucent=0.24),
    ]
    verge_tan = mottled('Dry verge sedge', (0.075, 0.084, 0.026), (0.265, 0.250, 0.088),
                        0.92, rough=0.72, emit=0.0, translucent=0.20)
    straw = [
        mottled('Wild rye', (0.095, 0.072, 0.024), (0.415, 0.325, 0.108),
                0.88, rough=0.72, emit=0.0, translucent=0.20),
        mottled('Ripe spikelet', (0.185, 0.145, 0.052), (0.645, 0.515, 0.225),
                1.60, rough=0.76, emit=0.0, translucent=0.18),
    ]

    # Tapered wind-bent grass ribbons; shape key bends tips coherently toward the storm updraft.
    def blades(mode):
        rye = mode == 'rye'
        mix = mode == 'mix'
        far = mode == 'far'
        verts, faces, ids, gust = [], [], [], []
        n_clumps = 64 if far else (175 if mix else 195)
        n_per = 7 if far else 10
        if rye:
            mats = [greens[0], straw[0], straw[1]]
        elif mix:
            mats = [greens[0], greens[1], verge_tan, straw[0], straw[1]]
        else:
            mats = greens

        for _ in range(n_clumps):
            u, v = uniform(-1.0, 1.0), uniform(-1.0, 1.0)
            root = uniform(0.52, 1.28)
            for _ in range(n_per):
                d_b = u + uniform(-0.082, 0.082)
                t_b = v + uniform(-0.078, 0.078)
                understory = rye and rand.random() < 0.22
                if rye:
                    length = root * (uniform(0.18, 0.40) if understory else uniform(0.56, 1.24))
                elif mix:
                    tall_stem = rand.random() < 0.46
                    length = root * (uniform(0.36, 0.88) if tall_stem else uniform(0.18, 0.40))
                else:
                    length = root * uniform(0.20, 0.44)

                az = uniform(0, pi * 2)
                reach = uniform(0.05, 0.24) if (rye and not understory) else uniform(0.12, 0.48)
                dx, dy = reach * cos(az), reach * sin(az)
                # Upright crisp golden wheat stalks with gentle natural breeze lean (never flattened mat).
                fan = uniform(0.06, 0.19) if (rye and not understory) else uniform(0.16, 0.44)
                width = uniform(0.0052, 0.0108) * (2.25 if far else 1.0)
                angle = uniform(0, pi)

                if rye:
                    mat_i = 0 if understory else 1
                    seed = (not understory) and length > 0.48 and rand.random() < 0.64
                    seed_mat = 2
                elif mix:
                    r_m = rand.random()
                    mat_i = 0 if r_m < 0.30 else (1 if r_m < 0.56 else (2 if r_m < 0.82 else 3))
                    seed = mat_i >= 2 and length > 0.40 and rand.random() < 0.48
                    seed_mat = 4
                else:
                    mat_i = int(rand.random() < 0.34)
                    seed = False
                    seed_mat = 1

                profile = ((0.0, 1.0), (0.58, 0.74), (1.0, 0.02)) if far else (
                    (0.0, 1.0), (0.41, 0.87), (0.72, 0.58), (1.0, 0.01))
                if seed:
                    profile = ((0.0, 0.78), (0.46, 0.58), (0.81, 0.55), (0.88, 2.05),
                               (0.96, 1.48), (1.0, 0.04))
                for q, taper in profile:
                    x_b = d_b + length * (q * dx + fan * 0.76 * q * q)
                    y_b = t_b + length * (q * dy + fan * 0.65 * q * q)
                    # Sink roots -0.052 m so blades stay 100% grounded even on curved ditch slopes.
                    z_b = length * (q - 0.24 * (fan + reach) * q ** 3) - 0.052
                    k = len(verts)
                    for w in (-width * taper, width * taper):
                        vx = x_b + w * cos(angle + q)
                        vy = y_b + w * sin(angle + q)
                        verts.append((vx, vy, z_b))
                        b = length * q * q * (0.48 if rye else 0.76) * (0.84 + 0.28 * sin(t_b * 3.1 + d_b * 1.9))
                        gust.extend((vx + 0.26 * b, vy + 0.14 * b, z_b - 0.11 * b))
                    if q:
                        faces.append((k - 2, k - 1, k + 1, k))
                        ids.append(seed_mat if (seed and q > 0.81) else mat_i)
        return mesh(mode, verts, faces, mats, ids), gust

    def place_patch(name, entry, d, t, sx, sy, sz, jitter_z, animate=True):
        data, gust = entry
        x, y, z = point(d, t, turf(d, t))
        # Exact terrain-tangent alignment in the jittered local frame: zero floating on slopes.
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
                key.value = max(0.06, min(0.96, 0.58 + 0.24 * sin(2.1 * q + phase)
                                          + 0.12 * sin(3.9 * q + phase * 1.9)))
                key.keyframe_insert('value', frame=frame)
        return ob

    def rye_density(d, t, x, y):
        """Organic density [0..1] centered mid-left (d~5.2, X~34-68%), wildly feathered edges."""
        # Strong low+mid-frequency domain warp eliminates any straight left or upper border.
        w_d = (1.55 * sin(t * 0.15 + 0.5)
               + 0.92 * sin(t * 0.37 - 1.3)
               + 0.48 * sin(t * 0.79 + 2.2)
               + 0.35 * sin(x * 0.41 + y * 0.27))
        w_y = (3.20 * sin(d * 0.23 - 0.6)
               + 1.95 * sin(d * 0.54 + 1.5)
               + 1.05 * sin(x * 0.36 - y * 0.23 + 0.9))

        # Keep left roadside ditch (X=14-32%) lush emerald green; start golden wheat on the far ditch crest.
        left_feather = smoothstep(3.2, 6.8, d + w_d)

        # Zone A: broken, wispy golden/tan stalks tapering down the ditch bank into midground.
        d_bank = 5.4 + 1.15 * sin(t * 0.14 + 0.4) + 0.62 * sin(t * 0.34 - 1.2)
        bank_lat = exp(-((d - d_bank) / 2.45) ** 2)
        bank_far = 1.0 - smoothstep(13.5, 29.0, y + w_y)
        bank_breaks = 0.65 + 0.35 * sin(t * 0.31 + d * 0.27 + 0.8)
        zone_bank = bank_lat * bank_far * smoothstep(2.8, 5.8, d + w_d) * bank_breaks

        # Zone B: tall, bold foreground golden wheat wall (X=34-70%) breaking into scattered lower right tufts.
        right_taper = 0.22 + 0.78 * (1.0 - smoothstep(8.2, 13.5, d + 0.55 * w_d))
        y_back = (7.2 + 5.8 * exp(-((d - 5.6) / 3.4) ** 2)
                  + 1.8 * sin(d * 0.42 + 0.6)
                  + 1.0 * sin(d * 0.91 - 1.1))
        fg_depth = 1.0 - smoothstep(y_back - 2.2, y_back + 3.2, y + 0.55 * w_y)
        zone_fg = left_feather * fg_depth * right_taper * smoothstep(3.4, 4.8, y)

        # Multi-frequency organic clumping keeps core lush while breaking outer margins naturally.
        clump = (0.94 + 0.16 * sin(x * 0.43 + y * 0.35)
                 + 0.13 * sin(x * 1.07 - y * 0.79 + 1.1)
                 + 0.09 * sin(d * 1.55 + t * 1.18))
        return max(0.0, min(1.0, max(zone_bank * 0.90, zone_fg) * clump))

    meadow_bank = [blades('meadow') for _ in range(5)]
    mix_bank = [blades('mix') for _ in range(4)]
    rye_bank = [blades('rye') for _ in range(6)]
    far_bank = [blades('far') for _ in range(4)]

    # 5A. Sparse low verge tufts creeping organically onto the outer gravel shoulder edge.
    for t_i in range(4, 62, 2):
        tj = t_i + uniform(-0.7, 0.7)
        dj = shoulder_edge(tj, 1) + uniform(-0.16, 0.36)
        x, y, _ = point(dj, tj)
        if y < 4.5 or y > 48.0 or abs(x) > 1.06 * y + 2.0:
            continue
        if rand.random() < 0.76:
            sc = uniform(0.62, 0.88)
            place_patch('verge', rand.choice(meadow_bank), dj, tj,
                        sc, sc, uniform(0.42, 0.72), uniform(-0.22, 0.22))

    # 5B. Dense near-foreground meadow grass in V-ditch & close right-side pasture (real 3D turf relief).
    d_cur = -3.2
    while d_cur <= 36.0:
        t_cur = -2.5
        while t_cur <= 32.0:
            dj = d_cur + uniform(-0.48, 0.48)
            tj = t_cur + uniform(-0.48, 0.48)
            t_cur += 1.44
            if dj < shoulder_edge(tj, 1) + 0.14:
                continue
            x, y, _ = point(dj, tj)
            if y < 4.5 or y > 28.5 or abs(x) > 1.08 * y + 2.5:
                continue
            # Smooth fade-out into midground 'far' across y = 19.0..28.5 (zero hard seam).
            if rand.random() < smoothstep(19.0, 28.5, y):
                continue
            # Rich upright ditch grass & patchy meadow tufts on the sunlit berm and right pasture.
            mow = 0.68 + 0.46 * smoothstep(-2.4, 3.0, dj)
            sc = uniform(0.98, 1.24)
            place_patch('meadow', rand.choice(meadow_bank), dj, tj,
                        sc, sc, uniform(0.84, 1.38) * mow, uniform(-0.22, 0.22))
        d_cur += 1.44

    # 5C. Midground 'far' grass overlapping smoothly across wide right pasture so field has real depth.
    for d_i in range(-3, 76, 2):
        for t_i in range(4, 76, 2):
            dj = d_i + uniform(-0.72, 0.72)
            tj = t_i + uniform(-0.72, 0.72)
            if dj < shoulder_edge(tj, 1) + 0.24:
                continue
            x, y, _ = point(dj, tj)
            if y < 16.5 or y > 64.0 + 7.5 * sin(1.3 * x) or abs(x) > 1.08 * y + 2.6:
                continue
            if rand.random() > smoothstep(16.5, 25.0, y):
                continue
            sc = uniform(1.10, 1.42)
            place_patch('far', rand.choice(far_bank), dj, tj,
                        sc, sc, uniform(0.92, 1.52), uniform(-0.26, 0.26), animate=False)

    # 5D. Tall, erect, irregular foreground golden wild wheat (tall hero bank X=35-68%, ragged taper right).
    d_step, t_step = 0.84, 0.84
    d_cur = 1.8
    while d_cur <= 24.0:
        t_cur = -4.5
        while t_cur <= 30.0:
            dj = d_cur + uniform(-0.46, 0.46)
            tj = t_cur + uniform(-0.46, 0.46)
            x, y, _ = point(dj, tj)
            t_cur += t_step
            if y < 4.0 or y > 24.0 or abs(x) > 1.08 * y + 2.4:
                continue
            rho = rye_density(dj, tj, x, y)
            if rho < 0.06:
                continue
            if rand.random() > min(1.0, (rho ** 0.76) * 1.60):
                continue
            far_right_fg = smoothstep(8.8, 15.0, dj)
            mix_prob = 0.68 if rho < 0.40 else (0.14 + 0.56 * far_right_fg)
            is_mix = rand.random() < mix_prob
            entry = rand.choice(mix_bank if is_mix else rye_bank)
            # Strong natural organic height waves (zero ruler-flat top edge!) with horizon safety ceiling V<=12.6%.
            h_wave = 0.68 + 0.36 * sin(dj * 0.92 - tj * 0.60 + 0.7) + 0.24 * sin(x * 1.65 + y * 1.02)
            hero_crest = 0.72 + 0.48 * exp(-((dj - 6.0) / 3.8) ** 2)
            dist_taper = 1.0 - 0.50 * smoothstep(9.5, 20.0, y)
            right_low = 1.0 - 0.48 * smoothstep(9.0, 16.5, dj)
            sz_raw = uniform(0.84, 1.36) * (0.46 + 0.68 * rho) * h_wave * hero_crest * dist_taper * right_low
            z_ground = turf(dj, tj)
            # Safety cap ONLY prevents outlier tips from approaching horizon V=15% (never flattens normal stalks).
            max_tip_z = 1.65 - 0.056 * y - z_ground
            sz_cap = max(0.32, max_tip_z / 1.38)
            sz = min(sz_raw, sz_cap)
            sc = uniform(0.84, 1.16) * (0.78 + 0.26 * rho)
            place_patch('mix' if is_mix else 'rye', entry, dj, tj,
                        sc, sc, sz, uniform(-0.24, 0.24))
        d_cur += d_step

    # 5E. Distant wind-swept grass bands overlapping smoothly into the far textured pasture.
    for d_i in range(2, 178, 5):
        for t_i in range(-4, 156, 5):
            dj = d_i + uniform(-1.6, 1.6)
            tj = t_i + uniform(-1.6, 1.6)
            x, y, _ = point(dj, tj)
            if y < 40.0 + uniform(-6.0, 5.0) or y > 138.0 + uniform(-18.0, 18.0) or abs(x) > 1.08 * y + 6.0:
                continue
            far_fade = 1.0 - 0.45 * smoothstep(95.0, 145.0, y)
            place_patch('Wind across pasture', rand.choice(far_bank), dj, tj,
                        uniform(2.4, 3.2), uniform(2.4, 3.3),
                        uniform(0.85, 1.85) * far_fade, uniform(-0.34, 0.34), animate=False)
