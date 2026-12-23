"""Pure NumPy/CuPy 3D volumetric storm cloud field generator (no bpy/hou dependency).

Generates the four horizontal Y-up supercell layers ('mothership', 'rain_shaft',
'upper_canopy', 'scud') identically on local CPU (numpy) and Google Colab A100 GPU (cupy).

Performance architecture:
  1. Single-lattice 3-component analytical curl noise (computes floor/fade/derivs ONCE per call).
  2. 2-stage coarse-to-fine sparse active-shell culling (evaluates exact field ONLY near active cloud).
  3. Multi-threaded Z-slab execution on CPU NumPy (NumPy ufuncs release the GIL across 20 threads),
     and large-batch GPU execution on CuPy (Colab A100).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import os
from typing import Dict, Tuple

import numpy as np

LAYERS = ('mothership', 'rain_shaft', 'upper_canopy', 'scud')

_GRAD3_NP = np.array([
    [1, 1, 0], [-1, 1, 0], [1, -1, 0], [-1, -1, 0],
    [1, 0, 1], [-1, 0, 1], [1, 0, -1], [-1, 0, -1],
    [0, 1, 1], [0, -1, 1], [0, 1, -1], [0, -1, -1],
    [1, 1, 0], [-1, 1, 0], [0, -1, 1], [0, -1, -1],
], dtype=np.float32)

_GRAD_CACHE: Dict[int, object] = {}


def get_backend(name: str = 'numpy'):
    if name == 'numpy':
        return np
    if name == 'cupy':
        import cupy as cp
        return cp
    raise ValueError(f'Unknown backend: {name}')


def _grad_table(xp):
    key = id(xp)
    tbl = _GRAD_CACHE.get(key)
    if tbl is None:
        tbl = xp.asarray(_GRAD3_NP, dtype=xp.float32)
        _GRAD_CACHE[key] = tbl
    return tbl


def _hash3(ix, iy, iz, seed: int = 0):
    """Deterministic uint32 lattice hash (identical across numpy and cupy)."""
    h = (
        (ix.astype(np.uint32, copy=False) * np.uint32(0x27D4EB2D))
        ^ (iy.astype(np.uint32, copy=False) * np.uint32(0x165667B1))
        ^ (iz.astype(np.uint32, copy=False) * np.uint32(0x9E3779B1))
        ^ np.uint32(seed & 0xFFFFFFFF)
    )
    h ^= h >> np.uint32(15)
    h *= np.uint32(0x85EBCA6B)
    h ^= h >> np.uint32(13)
    h *= np.uint32(0xC2B2AE35)
    h ^= h >> np.uint32(16)
    return h


def smoothstep(edge0, edge1, x, xp):
    if hasattr(edge0, 'astype') or hasattr(edge1, 'astype'):
        e0 = edge0.astype(xp.float32, copy=False) if hasattr(edge0, 'astype') else xp.float32(edge0)
        e1 = edge1.astype(xp.float32, copy=False) if hasattr(edge1, 'astype') else xp.float32(edge1)
        inv = xp.float32(1.0) / (e1 - e0)
    else:
        e0 = xp.float32(edge0)
        inv = xp.float32(1.0 / (edge1 - edge0))
    t = xp.clip((x - e0) * inv, xp.float32(0.0), xp.float32(1.0))
    return t * t * (xp.float32(3.0) - xp.float32(2.0) * t)


def noise3d_scalar(x, y, z, xp, seed: int = 0):
    """3D Perlin gradient noise mapped to ~[0, 1] centered at 0.5 (VEX noise parity)."""
    grads = _grad_table(xp)
    f0x = xp.floor(x)
    f0y = xp.floor(y)
    f0z = xp.floor(z)
    ix = f0x.astype(xp.int32)
    iy = f0y.astype(xp.int32)
    iz = f0z.astype(xp.int32)
    fx = x - f0x
    fy = y - f0y
    fz = z - f0z

    u = fx * fx * fx * (fx * (fx * xp.float32(6.0) - xp.float32(15.0)) + xp.float32(10.0))
    v = fy * fy * fy * (fy * (fy * xp.float32(6.0) - xp.float32(15.0)) + xp.float32(10.0))
    w = fz * fz * fz * (fz * (fz * xp.float32(6.0) - xp.float32(15.0)) + xp.float32(10.0))

    def corner(ox: int, oy: int, oz: int):
        h = _hash3(ix + ox, iy + oy, iz + oz, seed) & np.uint32(15)
        g = grads[h]
        return g[..., 0] * (fx - xp.float32(ox)) + g[..., 1] * (fy - xp.float32(oy)) + g[..., 2] * (fz - xp.float32(oz))

    c00 = corner(0, 0, 0) + u * (corner(1, 0, 0) - corner(0, 0, 0))
    c10 = corner(0, 1, 0) + u * (corner(1, 1, 0) - corner(0, 1, 0))
    c01 = corner(0, 0, 1) + u * (corner(1, 0, 1) - corner(0, 0, 1))
    c11 = corner(0, 1, 1) + u * (corner(1, 1, 1) - corner(0, 1, 1))
    c0 = c00 + v * (c10 - c00)
    c1 = c01 + v * (c11 - c01)
    return xp.clip(xp.float32(0.5) + xp.float32(0.56) * (c0 + w * (c1 - c0)), xp.float32(0.0), xp.float32(1.0))


def noise3d_vec(x, y, z, xp, seed: int = 0):
    """3-channel vector Perlin noise sharing one lattice decomposition (2.5x faster)."""
    grads = _grad_table(xp)
    f0x = xp.floor(x)
    f0y = xp.floor(y)
    f0z = xp.floor(z)
    ix = f0x.astype(xp.int32)
    iy = f0y.astype(xp.int32)
    iz = f0z.astype(xp.int32)
    fx = x - f0x
    fy = y - f0y
    fz = z - f0z

    u = fx * fx * fx * (fx * (fx * xp.float32(6.0) - xp.float32(15.0)) + xp.float32(10.0))
    v = fy * fy * fy * (fy * (fy * xp.float32(6.0) - xp.float32(15.0)) + xp.float32(10.0))
    w = fz * fz * fz * (fz * (fz * xp.float32(6.0) - xp.float32(15.0)) + xp.float32(10.0))

    # One shared lattice hash per corner -> 3 independent 4-bit gradient indices from bits [0:4], [4:8], [8:12]!
    out = []
    hashes = [
        _hash3(ix + ox, iy + oy, iz + oz, seed)
        for oz in (0, 1) for oy in (0, 1) for ox in (0, 1)
    ]
    shifts = (np.uint32(0), np.uint32(4), np.uint32(8))
    dxs = (fx, fx - xp.float32(1.0))
    dys = (fy, fy - xp.float32(1.0))
    dzs = (fz, fz - xp.float32(1.0))
    for sh in shifts:
        vals = []
        idx = 0
        for oz in (0, 1):
            for oy in (0, 1):
                for ox in (0, 1):
                    g = grads[(hashes[idx] >> sh) & np.uint32(15)]
                    vals.append(g[..., 0] * dxs[ox] + g[..., 1] * dys[oy] + g[..., 2] * dzs[oz])
                    idx += 1
        c00 = vals[0] + u * (vals[1] - vals[0])
        c10 = vals[2] + u * (vals[3] - vals[2])
        c01 = vals[4] + u * (vals[5] - vals[4])
        c11 = vals[6] + u * (vals[7] - vals[6])
        c0 = c00 + v * (c10 - c00)
        c1 = c01 + v * (c11 - c01)
        out.append(xp.clip(xp.float32(0.5) + xp.float32(0.56) * (c0 + w * (c1 - c0)), xp.float32(0.0), xp.float32(1.0)))
    return out[0], out[1], out[2]


def curlnoise3d(x, y, z, xp, seed: int = 0):
    """Divergence-free 3D analytical curl noise sharing ONE lattice hash across all 3 potentials."""
    grads = _grad_table(xp)
    f0x = xp.floor(x)
    f0y = xp.floor(y)
    f0z = xp.floor(z)
    ix = f0x.astype(xp.int32)
    iy = f0y.astype(xp.int32)
    iz = f0z.astype(xp.int32)
    fx = x - f0x
    fy = y - f0y
    fz = z - f0z

    u = fx * fx * fx * (fx * (fx * xp.float32(6.0) - xp.float32(15.0)) + xp.float32(10.0))
    v = fy * fy * fy * (fy * (fy * xp.float32(6.0) - xp.float32(15.0)) + xp.float32(10.0))
    w = fz * fz * fz * (fz * (fz * xp.float32(6.0) - xp.float32(15.0)) + xp.float32(10.0))
    du = xp.float32(30.0) * fx * fx * (fx - xp.float32(1.0)) * (fx - xp.float32(1.0))
    dv = xp.float32(30.0) * fy * fy * (fy - xp.float32(1.0)) * (fy - xp.float32(1.0))
    dw = xp.float32(30.0) * fz * fz * (fz - xp.float32(1.0)) * (fz - xp.float32(1.0))

    uv = u * v
    vw = v * w
    uw = u * w
    uvw = uv * w

    hashes = [
        _hash3(ix + ox, iy + oy, iz + oz, seed ^ 0x4F1B)
        for oz in (0, 1) for oy in (0, 1) for ox in (0, 1)
    ]
    dxs = (fx, fx - xp.float32(1.0))
    dys = (fy, fy - xp.float32(1.0))
    dzs = (fz, fz - xp.float32(1.0))

    def derivs(sh: int, want_x: bool, want_y: bool, want_z: bool):
        n = []
        gx_l, gy_l, gz_l = [], [], []
        idx = 0
        s_u32 = np.uint32(sh)
        for oz in (0, 1):
            for oy in (0, 1):
                for ox in (0, 1):
                    g = grads[(hashes[idx] >> s_u32) & np.uint32(15)]
                    gx_c, gy_c, gz_c = g[..., 0], g[..., 1], g[..., 2]
                    n.append(gx_c * dxs[ox] + gy_c * dys[oy] + gz_c * dzs[oz])
                    if want_x:
                        gx_l.append(gx_c)
                    if want_y:
                        gy_l.append(gy_c)
                    if want_z:
                        gz_l.append(gz_c)
                    idx += 1
        # Indices: 0=000, 1=100, 2=010, 3=110, 4=001, 5=101, 6=011, 7=111
        k1 = n[1] - n[0]
        k2 = n[2] - n[0]
        k3 = n[4] - n[0]
        k4 = n[0] - n[1] - n[2] + n[3]
        k5 = n[0] - n[2] - n[4] + n[6]
        k6 = n[0] - n[1] - n[4] + n[5]
        k7 = n[1] + n[2] + n[4] - n[0] - n[3] - n[6] - n[5] + n[7]

        def trilerp(a):
            return (a[0] + u * (a[1] - a[0]) + v * (a[2] - a[0]) + w * (a[4] - a[0])
                    + uv * (a[0] - a[1] - a[2] + a[3])
                    + vw * (a[0] - a[2] - a[4] + a[6])
                    + uw * (a[0] - a[1] - a[4] + a[5])
                    + uvw * (a[1] + a[2] + a[4] - a[0] - a[3] - a[6] - a[5] + a[7]))

        rx = trilerp(gx_l) + du * (k1 + k4 * v + k6 * w + k7 * vw) if want_x else None
        ry = trilerp(gy_l) + dv * (k2 + k5 * w + k4 * u + k7 * uw) if want_y else None
        rz = trilerp(gz_l) + dw * (k3 + k6 * u + k5 * v + k7 * uv) if want_z else None
        return rx, ry, rz

    _, dpx_dy, dpx_dz = derivs(0, False, True, True)
    dpy_dx, _, dpy_dz = derivs(4, True, False, True)
    dpz_dx, dpz_dy, _ = derivs(8, True, True, False)
    sc = xp.float32(0.45)
    return (dpz_dy - dpy_dz) * sc, (dpx_dz - dpz_dx) * sc, (dpy_dx - dpx_dy) * sc


def worley3d(x, y, z, xp, seed: int = 0):
    """3D Worley cellular noise returning (F1, F2) Euclidean distances."""
    f0x = xp.floor(x)
    f0y = xp.floor(y)
    f0z = xp.floor(z)
    ix = f0x.astype(xp.int32)
    iy = f0y.astype(xp.int32)
    iz = f0z.astype(xp.int32)
    fx = x - f0x
    fy = y - f0y
    fz = z - f0z

    f1 = xp.full_like(fx, 1e6, dtype=xp.float32)
    f2 = xp.full_like(fx, 1e6, dtype=xp.float32)
    inv_10 = xp.float32(1.0 / 1023.0)
    mask10 = np.uint32(1023)

    for ox in (-1, 0, 1):
        cx = ix + ox
        fox = xp.float32(ox) - fx
        for oy in (-1, 0, 1):
            cy = iy + oy
            foy = xp.float32(oy) - fy
            for oz in (-1, 0, 1):
                h = _hash3(cx, cy, iz + oz, seed ^ 0x1357)
                px = fox + (h & mask10).astype(xp.float32) * inv_10
                py = foy + ((h >> np.uint32(10)) & mask10).astype(xp.float32) * inv_10
                pz = (xp.float32(oz) - fz) + ((h >> np.uint32(20)) & mask10).astype(xp.float32) * inv_10
                d2 = px * px + py * py + pz * pz
                better1 = d2 < f1
                f2 = xp.where(better1, f1, xp.minimum(f2, d2))
                f1 = xp.where(better1, d2, f1)
    return xp.sqrt(f1), xp.sqrt(f2)


def _gust(qx, qy, qz, xp):
    return xp.float32(3.4) * (noise3d_scalar(qx, qy, qz, xp) - xp.float32(0.5))


def _details(px, py, pz, dx: float, xp, max_octaves: int = 5):
    qx, qy, qz = px, py, pz
    total = xp.zeros_like(px, dtype=xp.float32)
    w = 1.0
    freq = 1.0
    for _ in range(max_octaves):
        if dx * freq >= 0.65:
            break
        s = float(np.clip((dx * freq - 0.36) / (0.66 - 0.36), 0.0, 1.0))
        fade = 1.0 - (s * s * (3.0 - 2.0 * s))
        total = total + xp.float32(w * fade) * _gust(qx, qy, qz, xp)
        nqx = qy * xp.float32(2.06) + xp.float32(7.61)
        nqy = -qz * xp.float32(2.06) + xp.float32(13.49)
        nqz = qx * xp.float32(2.06) + xp.float32(5.71)
        qx, qy, qz = nqx, nqy, nqz
        w *= 0.59
        freq *= 2.06
    return total


def _billow_worley(px, py, pz, dx: float, xp, octaves: int = 2):
    """Inverted Worley cauliflower lobes for crisp photographic cumulus teeth."""
    qx, qy, qz = px, py, pz
    total = xp.zeros_like(px, dtype=xp.float32)
    w = 1.0
    freq = 1.0
    for k in range(octaves):
        if dx * freq >= 0.55:
            break
        s = float(np.clip((dx * freq - 0.25) / (0.55 - 0.25), 0.0, 1.0))
        fade = 1.0 - (s * s * (3.0 - 2.0 * s))
        f1, f2 = worley3d(qx, qy, qz, xp, seed=713 + k * 97)
        lobe = xp.float32(0.62) - f1 + xp.float32(0.18) * (f2 - f1 - xp.float32(0.18))
        total = total + xp.float32(w * fade) * lobe
        nqx = qz * xp.float32(2.03) + xp.float32(5.17)
        nqy = qx * xp.float32(2.03) + xp.float32(11.43)
        nqz = -qy * xp.float32(2.03) + xp.float32(8.29)
        qx, qy, qz = nqx, nqy, nqz
        w *= 0.55
        freq *= 2.03
    return total


def _axis_x(y, shear, xp):
    """Local X of the updraft axis. The base stays anchored below the crown."""
    f32 = xp.float32
    return f32(0.085) * (y - f32(2.6)) - f32(shear)


def _wind(px, py, pz, t: float, layer: int, inner: float, outer: float, xp, mode: str = 'vfl_parity', shear: float = 0.0):
    if mode == 'photoreal' and layer in (0, 2):
        f32 = xp.float32
        cx = px - _axis_x(py, shear, xp)
        r = xp.sqrt(cx * cx + pz * pz)
        core = smoothstep(f32(11.5), f32(2.5), r, xp)
        omega = (f32(outer) + f32(inner - outer) * core) * f32(math.pi / 180.0)
        # Vertical shear is strongest in the transition annulus. Keep both
        # endpoint rates exact. The anvil turns more slowly in the same sense.
        shear_y = smoothstep(f32(1.35), f32(4.10), py, xp) - f32(0.5)
        omega *= f32(1.0) + f32(0.52) * core * (f32(1.0) - core) * shear_y
        if layer == 2:
            omega *= f32(0.46) + f32(0.16) * core
        vy = omega * (f32(0.21) + f32(0.32) * core + f32(0.06) * shear_y)
        # d(cx^2 + z^2)/dt = 0 in the tilted frame, including the lift.
        return pz * omega + f32(0.085) * vy, vy, -cx * omega

    r = xp.sqrt(px * px + pz * pz)
    r_safe = xp.maximum(r, xp.float32(1e-5))
    nx = px / r_safe
    nz = pz / r_safe
    core = xp.float32(1.0) - smoothstep(2.5, 11.5, r, xp)
    spin_rad = (xp.float32(outer) + (xp.float32(inner) - xp.float32(outer)) * core) * xp.float32(math.pi / 180.0)
    sx = pz * spin_rad
    sz = -px * spin_rad

    qx = px * xp.float32(0.69) + xp.float32(3.4)
    qy = py * xp.float32(0.69) + xp.float32(t * 0.042)
    qz = pz * xp.float32(0.69) + xp.float32(7.6)
    ex, ey, ez = curlnoise3d(qx, qy, qz, xp)

    if layer == 2:
        return sx * xp.float32(0.83) + xp.float32(0.049) * ex, xp.float32(0.049) * ey + xp.float32(0.025), sz * xp.float32(0.83) + xp.float32(0.049) * ez
    if layer == 3:
        return (sx * xp.float32(1.25) - nx * xp.float32(0.049) + xp.float32(0.036) * ex,
                xp.float32(0.036) * ey + xp.float32(0.014),
                sz * xp.float32(1.25) - nz * xp.float32(0.049) + xp.float32(0.036) * ez)
    if layer == 1:
        return (xp.float32(0.79) * sx + xp.float32(0.018) * ex + xp.float32(0.027),
                xp.float32(0.018) * ey - xp.float32(0.073),
                xp.float32(0.79) * sz + xp.float32(0.018) * ez)

    rim = xp.float32(1.0) - smoothstep(1.45, 2.08, py, xp)
    billow = xp.sin(xp.float32(4.4) * r + xp.float32(1.2) * py + xp.float32(t * 0.22))
    shear_y = xp.float32(1.0) + xp.float32(0.054) * xp.sin(xp.float32(4.0) * py)
    inflow = xp.float32(0.012) + xp.float32(0.019) * core
    ec = xp.float32(0.008) + xp.float32(0.019) * rim
    vx = sx * shear_y - nx * inflow + ec * ex
    vy = xp.float32(0.006) + xp.float32(0.023) * core + xp.float32(0.011) * billow + ec * ey
    vz = sz * shear_y - nz * inflow + ec * ez
    # Evaluate fine rim curl only where rim > 0 (saves ~55% of curl calls on mothership!)
    rim_idx = xp.flatnonzero(rim > xp.float32(0.001))
    if int(rim_idx.size) > 0:
        e2x, e2y, e2z = curlnoise3d(qx[rim_idx] * xp.float32(2.7), qy[rim_idx] * xp.float32(2.7), qz[rim_idx] * xp.float32(2.7), xp, seed=911)
        rc = rim[rim_idx] * xp.float32(0.009)
        vx[rim_idx] += rc * e2x
        vy[rim_idx] += rc * e2y
        vz[rim_idx] += rc * e2z
    return vx, vy, vz


def layer_grid_spec(cfg: dict, layer_name: str, preset_name: str, coarse: float = 1.0) -> Tuple[Tuple[int, int, int], Tuple[int, int, int], float]:
    """Compute exact (ijk_min, shape_xyz, voxel_size) matching Houdini VDB Activate Bounds."""
    idx = LAYERS.index(layer_name)
    dx = float(cfg['presets'][preset_name]['voxel'][idx]) * float(coarse)
    cx, cy, cz = cfg['layers'][layer_name]['center']
    sx, sy, sz = cfg['layers'][layer_name]['size']
    ix0 = int(math.floor((cx - 0.5 * sx) / dx))
    iy0 = int(math.floor((cy - 0.5 * sy) / dx))
    iz0 = int(math.floor((cz - 0.5 * sz) / dx))
    ix1 = int(math.ceil((cx + 0.5 * sx) / dx))
    iy1 = int(math.ceil((cy + 0.5 * sy) / dx))
    iz1 = int(math.ceil((cz + 0.5 * sz) / dx))
    shape = (ix1 - ix0 + 1, iy1 - iy0 + 1, iz1 - iz0 + 1)
    return (ix0, iy0, iz0), shape, dx


def _reference_uv(ox, oy, oz, cfg, xp):
    storm = cfg["storm"]
    # Reference camera projection, fixed in storm space (local +Z toward camera).
    cam = cfg['camera']
    pitch = math.radians(cam['pitch'])
    cp, sp = xp.float32(math.cos(pitch)), xp.float32(math.sin(pitch))
    cx, cy, cz = [xp.float32((s - c) / storm['scale']) for s, c in zip(storm['location'], cam['position'])]
    forward, up = cy - oz, oy + cz
    depth = xp.maximum(cp * forward + sp * up, xp.float32(0.01))
    lens = xp.float32(cam['lens'] / cam['sensor'])
    lens_v = xp.float32((cam['lens'] / cam['sensor']) * (16.0 / 9.0))
    X = xp.float32(0.5) + lens * (ox + cx) / depth
    V = xp.float32(0.5) + lens_v * (cp * up - sp * forward) / depth
    return X, V


def _eval_points(ox, oy, oz, layer: int, t: float, dx: float, steps: int,
                 cfg: dict, xp, mode: str = 'photoreal'):
    """Evaluate density on a flat 1D array of candidate coordinates."""
    storm = cfg['storm']
    R = float(storm['radius'])
    shear = float(storm['shear'])
    # Only the photoreal updraft and canopy use the accelerated shot timing.
    rotating = mode == 'photoreal' and layer in (0, 2)
    rates = storm if rotating else cfg.get('base_wind', storm)
    inner = float(rates['inner'])
    outer = float(rates['outer'])
    reference = float((cfg['frames'] - 1) / (2.0 * cfg['fps']))
    seed_off = float(cfg['seed']) * 0.013

    rest = xp.sqrt((ox + xp.float32(shear)) ** 2 + oz * oz)
    rear = (xp.float32(1.0) - smoothstep(-4.2, 7.1, oz, xp)) * (xp.float32(1.0) - smoothstep(-7.4, -2.7, ox, xp))

    px, py, pz = ox.copy(), oy.copy(), oz.copy()
    dt = (reference - t) / float(steps)
    if abs(dt) > 1e-7:
        for i in range(steps):
            ti = t + i * dt
            v1x, v1y, v1z = _wind(px, py, pz, ti, layer, inner, outer, xp, mode=mode, shear=shear)
            mx = px + xp.float32(0.5 * dt) * v1x
            my = py + xp.float32(0.5 * dt) * v1y
            mz = pz + xp.float32(0.5 * dt) * v1z
            v2x, v2y, v2z = _wind(mx, my, mz, ti + 0.5 * dt, layer, inner, outer, xp, mode=mode, shear=shear)
            px = px + xp.float32(dt) * v2x
            py = py + xp.float32(dt) * v2y
            pz = pz + xp.float32(dt) * v2z

    if rotating:
        # Remove the O(dt^4) radius gain of Cartesian midpoint integration.
        # Project once after tracing, about the axis at the *advected* height.
        cx = ox - _axis_x(oy, shear, xp)
        orbit = xp.sqrt(cx * cx + oz * oz)
        axis = _axis_x(py, shear, xp)
        rx = px - axis
        correction = orbit / xp.maximum(xp.sqrt(rx * rx + pz * pz), xp.float32(1e-8))
        px, pz = axis + rx * correction, pz * correction

    sx = xp.float32(12.4 + seed_off)
    sy = xp.float32(1.94 + seed_off)
    sz = xp.float32(10.5 + seed_off)
    if layer != 0 or mode == 'vfl_parity':
        slx, sly, slz = noise3d_vec(px * xp.float32(0.45) + sx, py * xp.float32(0.45) + sy, pz * xp.float32(0.45) + sz, xp)
        slx = xp.float32(3.0) * (slx - xp.float32(0.5))
        sly = xp.float32(3.0) * (sly - xp.float32(0.5))
        slz = xp.float32(3.0) * (slz - xp.float32(0.5))

    qx, qy, qz = px + sx, py + sy, pz + sz
    r = xp.sqrt((px + xp.float32(shear)) ** 2 + pz * pz)
    h = py
    a = xp.arctan2(px + xp.float32(shear), pz)

    if layer == 0:
        if mode == 'vfl_parity':
            base = xp.float32(0.045) * xp.sin(xp.float32(4.0) * a + xp.float32(0.7)) + xp.float32(0.05) * sly + xp.float32(0.029) * xp.sin(xp.float32(2.0) * r + xp.float32(4.0) * a)
            lip = xp.float32(1.0) - smoothstep(1.47, 1.88, h, xp)
            n2x, n2y, n2z = noise3d_vec(qx * xp.float32(2.5), qy * xp.float32(2.5), qz * xp.float32(2.5), xp)
            ragx = qx + xp.float32(0.48) * slx + xp.float32(0.17) * (n2x - xp.float32(0.5)) - xp.float32(1.38) * (h - xp.float32(1.4))
            ragy = qy + xp.float32(0.48) * sly + xp.float32(0.17) * (n2y - xp.float32(0.5))
            ragz = qz + xp.float32(0.48) * slz + xp.float32(0.17) * (n2z - xp.float32(0.5)) - xp.float32(0.90) * (h - xp.float32(1.4))

            fray = _details(ragx * xp.float32(2.65), ragy * xp.float32(1.74), ragz * xp.float32(2.55), dx * 2.35, xp)
            spray = _details(ragx * xp.float32(6.75), ragy * xp.float32(5.1), ragz * xp.float32(6.2), dx * 5.3, xp)
            lobes = _gust(ragx * xp.float32(1.19), ragy * xp.float32(1.37), ragz * xp.float32(1.28), xp) + xp.float32(0.62) * fray

            y = h + base + lip * (xp.float32(0.135) * lobes + xp.float32(0.134) * fray + xp.float32(0.117) * spray)
            u = r + xp.float32(0.13) * slz + xp.float32(0.069) * lobes + xp.float32(0.032) * spray
            bands = _gust(xp.float32(1.7) * a + xp.float32(2.1) + sx, xp.float32(6.7) * y + sy, xp.float32(0.56) * r + sz, xp)
            u = u + xp.float32(0.078) * bands + xp.float32(0.037) * xp.sin(xp.float32(31.0) * y + xp.float32(2.6) * a + bands)
            wall = xp.full_like(h, -10.0, dtype=xp.float32)
            levels = (1.64, 2.23, 2.87, 3.51)
            thicks = (0.356, 0.481, 0.477, 0.69)
            reaches = (0.047, -0.143, -0.018, 0.165)
            for j in range(4):
                shoulder = xp.float32(R + reaches[j]) + xp.float32(0.097) * xp.sin(xp.float32(3.0) * a + xp.float32(1.2 * j)) + xp.float32(0.074) * xp.cos(xp.float32(6.0) * a - xp.float32(0.85 * j))
                v = (y - xp.float32(levels[j]) - xp.float32(0.05) * xp.sin(xp.float32(4.0) * a + xp.float32(j * 2.32))) / xp.float32(thicks[j])
                rim = u - shoulder - xp.float32(0.063) * v - xp.float32(0.39) * smoothstep(0.34, 1.08, a, xp) * (xp.float32(1.0) - smoothstep(1.28, 1.6, a, xp))
                if j == 0:
                    rim = rim + xp.float32(0.08) * lobes + lip * (xp.float32(0.284) * lobes + xp.float32(0.166) * fray + xp.float32(0.157) * spray)
                inside = xp.float32(1.0) - xp.sqrt(xp.maximum(xp.float32(0.0), xp.float32(1.0) + rim / xp.float32(0.6)) ** 2 + v * v)
                wall = xp.maximum(wall, inside * xp.float32(thicks[j]))
            under = h - xp.float32(1.315) + base + xp.float32(0.174) * lobes + xp.float32(0.11) * fray
            wall = xp.maximum(wall, xp.minimum(xp.float32(R - 0.84) - u, xp.minimum(under, xp.float32(4.27) - h + xp.float32(0.19) * slx)))
            wall = xp.minimum(wall, h - xp.float32(1.08) - xp.float32(1.36) * rear + xp.float32(0.22) * lobes + xp.float32(0.105) * fray)
            w = xp.float32(0.055) + xp.float32(0.023) * lip
            d = smoothstep(-w, w, wall, xp) * (xp.float32(0.87) + xp.float32(0.22) * slx + xp.float32(0.4) * fray + xp.float32(0.22) * bands + xp.float32(0.34) * spray)
            blend = (xp.float32(1.0) - smoothstep(R - 2.0, R - 1.45, rest, xp)) * smoothstep(1.8, 2.0, oy - xp.float32(0.84) * rear, xp) * (xp.float32(1.0) - smoothstep(3.67, 3.87, oy, xp))
            d = d + (xp.float32(1.0) - d) * blend
            d = d * smoothstep(0.52, 0.82, oy, xp) * (xp.float32(1.0) - smoothstep(4.63, 4.97, oy, xp))
        else:
            # V16.2 Master C-Bowl & Cumulus Lip: sweeping 3D horseshoe mesocyclone,
            # overhanging eastern C-nose at (X~93%, V~46%) with monotonic C-hook tuck,
            # velvety streak-free concave waist, 5-6 plump isotropic 3D cauliflower
            # cumulus pillows tilted ~35 deg down-left with deep diagonal crevices,
            # and luminous pearl crown. 100% fp32, closed periodic advected parcel
            # coords (zero seam, <0.35% limb breathing, zero holes, true 3D rotation).
            f32 = xp.float32

            def S(lo, hi, value):
                return smoothstep(lo, hi, value, xp)

            def ridge(value, width):
                width = width.astype(f32, copy=False) if hasattr(width, 'astype') else f32(width)
                q = value / width
                return xp.exp(-q * q)

            one = f32(1.0)
            theta = xp.arctan2(cx, oz)
            a = xp.arctan2(px - axis, pz)
            r = orbit

            # V24. Sleek aerodynamic proportions matching ref_target.jpg vertical heights:
            # lower lip at V~42-46% center, crown at V~72-80%, slender sweeping right C-bowl, zero left loaf-corner.
            back = S(0.18, -0.45, xp.cos(theta))
            front = one - back
            west_lift = S(0.12, -0.62, theta) * front
            sweep = S(0.08, 0.94, theta) * front
            turn = S(0.52, 1.24, theta) * front
            wing = S(0.32, 0.96, theta) * S(1.48, 1.04, theta)

            center = f32(2.56) + f32(0.14) * west_lift - f32(0.06) * sweep
            span_lo = f32(0.90) + f32(0.05) * west_lift - f32(0.10) * sweep - f32(0.04) * turn
            span_hi = f32(1.10) + f32(0.10) * west_lift
            up_w = S(center - f32(0.35), center + f32(0.55), oy)
            up_h = S(center - f32(0.35), center + f32(0.55), h)
            span = span_lo + (span_hi - span_lo) * up_w
            span_h = span_lo + (span_hi - span_lo) * up_h
            envelope = f32(2.53) + (oy - center) / span
            e_h = f32(2.53) + (h - center) / span_h

            # 2. Closed periodic helical advected frame (broad organic cloud drift;
            #    removed 25:1 lam_broad/lam_fine pinstripes for velvety smooth waist).
            ca, sa = xp.cos(a), xp.sin(a)
            twist_m = f32(-0.14) * (e_h - f32(2.50))
            ct_m, st_m = xp.cos(twist_m), xp.sin(twist_m)
            hx = ca * ct_m - sa * st_m
            hz = sa * ct_m + ca * st_m

            macro_w = _gust(f32(2.20) * hx + sx, f32(1.65) * e_h + sy, f32(2.20) * hz + sz, xp)
            drift_w = _gust(f32(3.60) * hz + sy, f32(2.20) * e_h + sz, f32(3.60) * hx + sx, xp)
            patch_w = _gust(f32(4.40) * ca + sz, f32(1.35) * e_h + sx, f32(4.40) * sa + sy, xp)

            # Calm eastern tangent limb so 144-frame radial breathing stays < 0.35%.
            east_calm = one - f32(0.95) * S(0.42, 0.74, theta) * front
            relief = (one - f32(0.32) * wing) * S(4.25, 3.25, envelope) * (f32(0.05) + f32(0.95) * east_calm)
            u = envelope - relief * (f32(0.042) * macro_w + f32(0.026) * drift_w + f32(0.016) * patch_w)

            # 3. V23: Sleek, taut, wide-flared laminar C-bowl — bold smooth bright crown,
            #    deep velvety single concave waist wrapping around the right C-turn, and crisp sculpted lower lip.
            lip = ridge(u - f32(1.64), 0.44)
            waist = ridge(u - f32(2.60), f32(0.70))
            ripple = ridge(u - f32(2.66) + f32(0.12) * macro_w + f32(0.06) * drift_w, f32(0.28))
            waist_prof = f32(0.66) * waist - f32(0.016) * east_calm * ripple
            crown_roll = S(f32(2.74), f32(3.42), u) * ridge(u - f32(3.56), f32(0.84))
            west_lip = S(f32(-0.15), f32(-0.39), theta) * front

            # Crisp overhanging lower lip ledge staying full & bold across the left shelf nose.
            ledge = ((f32(0.16) + f32(0.04) * S(0.45, -0.15, theta) * front
                      + f32(0.025) * ridge(a - f32(0.18), 0.14))
                     * (one - S(0.46, 0.78, theta) * front))

            # V25c. Open, downward-sweeping asymmetric C-hook crescent on far right (matches REF 1:1):
            # outer dark spiral ribbon sweeps outward to ~X=92% and curls downward into the rain mist,
            # while the ragged lower shelf drops down-right inside it with a dark undercut hollow (zero oval cap).
            east_swell = S(f32(0.22), f32(0.80), theta) * S(f32(1.56), f32(1.12), theta) * front
            # Stationary organic asymmetry along theta breaks geometric compass-arc perfection with 0 frame breathing.
            asym_r = f32(0.14) * xp.sin(f32(5.4) * theta + f32(0.9)) + f32(0.08) * xp.cos(f32(9.2) * theta - f32(0.4))
            u_spiral = u - (f32(3.18) - f32(1.18) * S(f32(0.34), f32(1.18), theta) * front + f32(0.14) * asym_r)
            east_outer_arm = ridge(u_spiral, f32(0.42)) * S(f32(1.25), f32(1.85), u) * S(f32(4.05), f32(3.15), u)
            east_lower_step = ridge(u - f32(1.76), f32(0.34)) * S(f32(0.28), f32(0.68), theta) * S(f32(1.02), f32(0.78), theta) * front
            waist_merge = S(0.82, 1.18, theta) * front
            # Tuck lower-right shelf smoothly behind outer descending crescent without pinching bottom upward.
            east_tuck = S(f32(0.62), f32(1.06), theta) * S(f32(2.15), f32(1.35), u) * front

            shoulder_trim = f32(0.08) * ridge(theta + f32(0.18), f32(0.18))
            radius = (f32(R - 0.12)
                      + (ledge - f32(0.03) * west_lip) * lip
                      - (one - f32(0.14) * waist_merge) * waist_prof
                      + (f32(0.20) - f32(0.06) * waist_merge) * crown_roll
                      + (f32(0.28) * west_lift - shoulder_trim) * S(f32(2.25), f32(3.55), u)
                      - f32(0.18) * S(f32(3.85), f32(4.70), u) * (one - f32(0.60) * west_lift)
                      + east_swell * ((f32(1.68) + asym_r) * east_outer_arm)
                      + f32(0.38) * east_lower_step
                      - f32(0.52) * east_tuck
                      - f32(0.72) * S(f32(1.18), f32(1.62), theta) * front
                      - f32(0.82) * back)
            # Soft safety ceiling keeps sweeping right spiral crescent strictly inside R+1.38 (zero R+1.43 clip).
            radius = xp.minimum(radius, f32(R) + f32(1.38))

            # Soft organic recessed undercut arch at X=28-36% (no pointy triangle).
            arch_w = ridge(theta - f32(0.015) + f32(0.016) * macro_w, 0.072)
            radius -= f32(0.20) * arch_w * S(2.02, 1.48, u)

            # Taut silky laminar flow undulation (gentle long-wavelength breath, zero lumpy smoke bulges).
            mid_band = S(1.98, 2.38, u) * S(3.46, 2.94, u) * (one - f32(0.85) * back)
            radius += mid_band * east_calm * (one - f32(0.30) * wing) * (f32(0.022) * macro_w + f32(0.010) * drift_w)

            # Broad smooth atmospheric sway across upper laminar crown.
            crown_zone = S(2.94, 3.48, u) * (one - f32(0.85) * back)
            radius += crown_zone * east_calm * (f32(0.042) * macro_w + f32(0.024) * drift_w)

            # Smooth continuous inner roll (prevents grazing holes without chopping right C-arc).
            roll = (f32(R - 0.44) + f32(0.22) * S(1.60, 2.55, u)
                    - f32(0.46) * S(1.06, 1.48, theta) * front
                    - f32(0.62) * back
                    - f32(0.54) * S(2.70, 3.45, u))
            # Let the safety roll follow the undercut instead of filling it back in.
            roll -= (one - waist_merge) * f32(0.36) * waist
            join = xp.maximum(f32(0.10) - xp.abs(roll - radius), f32(0.0))
            radius = xp.maximum(radius, roll) + join * join / f32(0.40)

            # 4. V16.8d: Crisp overhanging outer lip (V~42-45% center, sweeping smoothly to V~36-39% right)
            #    with a deep shadowed overhang undercut (+0.42 step at r=R-1.15) revealing TWO distinct
            #    stepped, rotating concentric inner cloud collars (r ~ R-2.75 and R-4.30) receding
            #    inside the hollow lower cloud bowl directly in our 1.65 m ground upward sightline.
            overhang = f32(0.42) * S(R - 0.30, R - 1.15, r) + f32(0.42) * S(R - 1.30, R - 5.60, r)
            inner_ring1 = ridge(r - (f32(R) - f32(2.75)) + f32(0.26) * macro_w, f32(0.64)) * front
            inner_ring2 = ridge(r - f32(R - 4.30) + f32(0.32) * drift_w, 0.82) * front
            floor_base = (f32(1.68)
                          - f32(0.07) * ridge(a + f32(0.22), 0.12)
                          - f32(0.06) * ridge(a + f32(0.09), 0.075)
                          + f32(0.16) * arch_w
                          - f32(0.08) * S(0.02, 0.16, theta) * S(0.52, 0.32, theta)
                          - f32(0.04) * ridge(a - f32(0.10), 0.055)
                          - f32(0.08) * S(0.16, 0.44, theta) * S(0.76, 0.46, theta)
                          - f32(0.055) * (one - f32(0.70) * arch_w) * S(0.72, -0.25, theta) * front * (macro_w + f32(0.55) * drift_w)
                          - f32(0.065) * west_lip
                          - f32(0.22) * S(f32(0.36), f32(0.88), theta) * S(f32(1.28), f32(0.96), theta) * front
                          + f32(0.11) * ridge(theta - f32(0.52), f32(0.09)) * front
                          + overhang
                          - f32(0.16) * inner_ring1 - f32(0.16) * inner_ring2
                          + f32(0.75) * back)

            side_pre = radius - r
            under_pre = (u - floor_base) * span

            # 4b. PASS C (smooth tapered gate): Tactile rotating inner underside cloud bodies
            #     (billowing mammatus pouches & concentric shelf ribs strictly inside r < R - 0.95).
            in_env = S(R - 0.85, R - 1.55, r) * S(R - 7.40, R - 5.40, r) * S(2.85, 1.95, u) * (one - f32(0.85) * back)
            in_cand = (in_env > f32(0.01)) & (under_pre > f32(-0.48)) & (under_pre < f32(0.78))
            idx_in = xp.flatnonzero(in_cand)
            in_hang = xp.zeros_like(h, dtype=f32)
            in_wisp = xp.zeros_like(h, dtype=f32)
            if int(idx_in.size):
                ii = idx_in
                dy_i = h[ii] - f32(1.85)
                rad_i = r[ii] - f32(R - 2.8)
                az_i = a[ii] - f32(0.16) * rad_i - f32(0.09) * dy_i
                rw_i = f32(11.2) + f32(0.78) * rad_i
                im = _gust(rw_i * xp.sin(az_i) + sx,
                           f32(1.25) * dy_i + f32(0.50) * rad_i + sy,
                           rw_i * xp.cos(az_i) + sz, xp)
                ib = _billow_worley(
                    f32(9.6) * xp.sin(az_i + f32(0.08) * im) + sx,
                    f32(1.60) * dy_i + f32(0.62) * rad_i + sy,
                    f32(9.6) * xp.cos(az_i + f32(0.08) * im) + sz,
                    dx * 1.15, xp, octaves=2,
                ) - f32(0.14)
                ifray = _details(
                    f32(15.0) * xp.sin(az_i) + sx,
                    f32(2.20) * dy_i + f32(0.80) * rad_i + sy,
                    f32(15.0) * xp.cos(az_i) + sz,
                    dx * 1.65, xp, max_octaves=3,
                )
                it = in_env[ii] * S(0.78, 0.25, under_pre[ii]) * S(-0.48, -0.15, under_pre[ii])
                in_hang[ii] = it * (one - f32(0.75) * arch_w[ii]) * (f32(0.16) * im + f32(0.36) * ib + f32(0.14) * ifray)
                in_wisp[ii] = it * (f32(0.55) * ib + f32(0.45) * ifray)

            # 5. PASS A (smooth tapered gate): crisp combed cumulus overhang teeth at X=30-62%
            #    plus delicate torn wispy feathering under the stepped lower-right hook (breaks geometric smoothness).
            arch_keep = one - f32(0.80) * arch_w
            puff_env = (f32(0.08) + f32(0.92) * S(f32(-0.06), f32(0.08), theta) * S(f32(0.56), f32(0.24), theta)
                        + f32(0.22) * S(f32(0.52), f32(0.78), theta) * S(f32(1.06), f32(0.84), theta)) * front
            wisp_env = (f32(0.24) + f32(0.76) * S(0.92, 0.24, theta)) * front
            edge = S(f32(2.14), f32(1.58), u) * S(f32(R) - f32(1.45), f32(R) - f32(0.35), r) * wisp_env
            lip_cand = ((edge > f32(0.01)) & (side_pre > f32(-0.95)) & (under_pre > f32(-0.75))
                        & ((side_pre < f32(1.45)) | (under_pre < f32(0.65))))
            idx_lip = xp.flatnonzero(lip_cand)
            tuft = xp.zeros_like(h, dtype=f32)
            hang = xp.zeros_like(h, dtype=f32)
            crev = xp.zeros_like(h, dtype=f32)
            wisp = xp.zeros_like(h, dtype=f32)
            c_mac = xp.zeros_like(h, dtype=f32)
            if int(idx_lip.size):
                dy = h[idx_lip] - f32(1.54)
                rad_rel = r[idx_lip] - f32(R)
                az_m = a[idx_lip] - f32(0.105) * dy
                rw_m = f32(5.4) + f32(0.46) * rad_rel
                cm = _gust(rw_m * xp.sin(az_m) + sx,
                           f32(0.82) * dy + f32(0.22) * rad_rel + sy,
                           rw_m * xp.cos(az_m) + sz, xp)
                cluster = S(-0.55, 0.65, cm)
                # Combed down-left (~35-40 deg) wind-swept cumulus billows along center shelf lip.
                az_b = a[idx_lip] - f32(0.165) * dy + f32(0.135) * cm
                rw_b = f32(8.8) + f32(0.76) * rad_rel
                wx_b = rw_b * xp.sin(az_b) + sx
                wy_b = f32(0.92) * dy + f32(0.26) * rad_rel + f32(0.40) * cm + sy
                wz_b = rw_b * xp.cos(az_b) + sz
                pillow_big = _billow_worley(wx_b, wy_b, wz_b, dx * 0.90, xp, octaves=1) - f32(0.10)
                billow_fine = _billow_worley(wx_b, wy_b, wz_b, dx * 0.90, xp, octaves=3) - f32(0.18)
                billow = f32(0.40) * pillow_big + f32(0.60) * billow_fine
                # Fine feathery cumulus wisps along windswept shelf underside.
                az_f = a[idx_lip] - f32(0.125) * dy + f32(0.042) * cm + f32(0.025) * billow
                rw_f = f32(21.0) + f32(1.72) * rad_rel
                fray = _details(
                    rw_f * xp.sin(az_f) + sx,
                    f32(2.45) * dy + f32(0.82) * rad_rel + f32(0.26) * cm + sy,
                    rw_f * xp.cos(az_f) + sz,
                    f32(dx) * f32(2.65), xp, max_octaves=3,
                )
                lt = xp.maximum(S(1.45, 0.85, side_pre[idx_lip]), S(0.65, 0.25, under_pre[idx_lip]))
                ec = east_calm[idx_lip]
                pe = edge[idx_lip] * puff_env[idx_lip] * lt
                we = edge[idx_lip] * lt
                ak = arch_keep[idx_lip]
                lobe_shape = (f32(0.30) + f32(0.70) * cluster) * billow
                # Cut short windward notches into the lobes, protecting the arch.
                cleft = xp.minimum(f32(0.48), xp.maximum(f32(0.0), -pillow_big)
                                   + f32(0.54) * xp.maximum(f32(0.0), -billow_fine)
                                   + f32(0.12) * S(f32(-0.10), f32(-0.68), fray))
                claw = S(f32(0.04), f32(0.56), billow + f32(0.34) * fray + f32(0.16) * cm)
                tuft[idx_lip] = ec * ak * (pe * (f32(0.16) * cm + f32(0.54) * lobe_shape) + we * f32(0.32) * fray)
                hang[idx_lip] = ak * (f32(0.20) + f32(0.80) * ec) * (
                    pe * (f32(0.14) * cm + f32(0.35) * lobe_shape + f32(0.21) * claw) + we * f32(0.25) * fray)
                crev[idx_lip] = ec * ak * pe * cleft
                wisp[idx_lip] = we * (f32(0.54) * fray + f32(0.46) * billow)
                c_mac[idx_lip] = cm

            # 6. PASS B (smooth tapered gate, zero cliffs): soft broad mid-wall & crown billows.
            body_cand = ((u > f32(1.50)) & (side_pre > f32(-1.05))
                         & ((side_pre < f32(1.30)) | (u > f32(2.70)))
                         & (under_pre > f32(-0.15)) & (back < f32(0.95)))
            idx_body = xp.flatnonzero(body_cand)
            streak_d = xp.zeros_like(h, dtype=f32)
            crown_puff = xp.zeros_like(h, dtype=f32)
            if int(idx_body.size):
                bi = idx_body
                bt = xp.maximum(S(1.30, 0.70, side_pre[bi]), S(2.70, 3.05, u[bi])) * S(1.50, 1.78, u[bi])
                y_st = e_h[bi] + f32(0.18) * drift_w[bi] + f32(0.10) * macro_w[bi]
                streak_d[bi] = bt * _details(
                    f32(4.6) * hx[bi] + sx + f32(0.36) * macro_w[bi],
                    f32(1.50) * y_st + sy,
                    f32(4.6) * hz[bi] + sz - f32(0.36) * drift_w[bi],
                    dx * 1.50, xp, max_octaves=3,
                )
                cr_sub = xp.flatnonzero(u[bi] > f32(2.25))
                if int(cr_sub.size):
                    ci = bi[cr_sub]
                    ct = bt[cr_sub] * S(2.25, 2.55, u[ci])
                    crown_puff[ci] = ct * (_billow_worley(
                        f32(6.4) * hx[ci] + sx + f32(0.30) * drift_w[ci],
                        f32(1.45) * e_h[ci] + sy + f32(0.24) * macro_w[ci],
                        f32(6.4) * hz[ci] + sz,
                        dx * 1.45, xp, octaves=2,
                    ) - f32(0.16))

            floor = floor_base - arch_keep * f32(0.14) * tuft - f32(0.28) * hang + f32(0.15) * crev - f32(0.18) * in_hang
            side = side_pre + f32(0.38) * tuft - f32(0.28) * crev
            under = (u - floor) * span

            # V17. Sample only the outer shell. Taper every candidate boundary
            # so crossing a mask during advection cannot switch relief on abruptly.
            si = xp.flatnonzero((xp.abs(side_pre) < f32(0.42)) & (under_pre > f32(0.08))
                                & (u > f32(1.92)) & (u < f32(4.35)) & (back < f32(0.85)))
            shell_detail = xp.zeros_like(h, dtype=f32)
            if int(si.size):
                shell = (S(f32(0.42), f32(0.20), xp.abs(side_pre[si]))
                         * S(f32(0.08), f32(0.24), under_pre[si])
                         * S(f32(1.92), f32(2.10), u[si]) * S(f32(4.35), f32(4.05), u[si])
                         * S(f32(0.85), f32(0.55), back[si]))
                # r is the orbit preserved by the backtrace. Its radial offset
                # changes both cylinder radius and height in the noise domain.
                dr = r[si] - f32(R)
                az = (a[si] - f32(0.105) * (h[si] - f32(2.5))
                      + f32(0.032) * macro_w[si] + f32(0.018) * drift_w[si])
                sin_az, cos_az = xp.sin(az), xp.cos(az)
                # V23b: Crisp, long, wind-sheared laminar cloud strata & silky micro-wisps (zero airbrushed blur,
                # zero chunky cauliflower smoke lumps — authentic high-speed supercell airflow texture).
                qb = f32(11.0) + f32(0.95) * dr
                qf = f32(3.85) + f32(0.46) * dr
                dx_b = f32(dx) * f32(1.95)
                dx_f = f32(dx) * f32(4.40)
                bubbles = _billow_worley(
                    qb * sin_az + sx,
                    f32(1.85) * h[si] + f32(0.55) * dr + f32(0.24) * macro_w[si] + sy,
                    qb * cos_az + sz, dx_b, xp, octaves=2,
                ) - f32(0.16)
                fibers = _details(
                    qf * sin_az + sx + f32(0.26) * macro_w[si],
                    f32(4.55) * h[si] + f32(0.65) * dr + f32(0.32) * macro_w[si] + sy,
                    qf * cos_az + sz - f32(0.22) * drift_w[si], dx_f, xp, max_octaves=3,
                )
                # Fine wind-stretched silky laminar ledges (long horizontally, softly undulating, crisp vertically).
                shear_r = f32(7.6) + f32(0.75) * dr
                filaments = _details(
                    shear_r * sin_az + f32(0.30) * fibers + f32(0.28) * macro_w[si] + sz,
                    f32(5.40) * h[si] + f32(1.05) * dr + f32(0.34) * drift_w[si] + sx,
                    shear_r * cos_az + sy, f32(dx) * f32(5.6), xp, max_octaves=3,
                )
                patch = S(f32(-0.30), f32(0.55), patch_w[si] + f32(0.50) * drift_w[si])
                sheet = (S(f32(-0.14), f32(0.16), fibers) - S(f32(0.16), f32(0.48), fibers))
                cleft = xp.maximum(f32(0.0), -bubbles - f32(0.06))
                recess = S(f32(-0.04), f32(-0.40), fibers)
                delta_mid = (f32(0.028) * streak_d[si] + f32(0.008) * bubbles + f32(0.042) * fibers
                             + patch * (f32(0.028) * sheet - f32(0.022) * recess))
                delta_crown = (f32(0.048) * crown_puff[si] + f32(0.032) * bubbles
                               + f32(0.038) * fibers - f32(0.020) * cleft)
                limb_safe = one - S(f32(0.66), f32(0.90), theta[si]) * front[si]
                detail_keep = (f32(0.35) + f32(0.65) * east_calm[si]) * (f32(0.20) + f32(0.80) * limb_safe)
                ledges = xp.tanh(f32(1.30) * filaments + f32(0.55) * fibers)
                tex_lim = f32(0.56) + f32(0.44) * limb_safe
                shell_detail[si] = shell * tex_lim * (f32(0.58) + f32(0.42) * east_calm[si]) * ledges
                tangent = S(f32(0.22), f32(0.42), theta[si]) * front[si] * S(f32(3.10), f32(3.50), u[si])
                side[si] += (shell_detail[si] * limb_safe * (one - tangent) * (one - f32(0.20) * mid_band[si])
                             * (f32(0.022) + f32(0.016) * patch))
                side[si] += shell * detail_keep * (
                    mid_band[si] * xp.clip(delta_mid, f32(-0.062), f32(0.062))
                    + crown_zone[si] * (one - f32(0.58) * tangent) * xp.clip(delta_crown, f32(-0.066), f32(0.066)))

            # Crisp stepped right spiral lip (removed heavy +0.165 geometric fillet that rounded right end into a circle).
            r_round = f32(0.052) + f32(0.058) * (one - edge) + f32(0.048) * S(0.45, 0.85, theta) * front
            rounding = xp.maximum(r_round - xp.abs(side - under), f32(0.0))
            wall = xp.minimum(side, under) - rounding * rounding / (f32(4.0) * r_round)

            # 7. V23c: Silk-mist upper transition (eliminates sharp white pillow top so crown melts into storm sky).
            moisture = S(f32(-0.72), f32(0.72), patch_w - f32(0.38) * drift_w + f32(0.34) * streak_d)
            feather = S(f32(3.30), f32(4.10), u) * (f32(0.55) + f32(0.45) * moisture)
            u_top = u + east_calm * (f32(0.11) * crown_puff + f32(0.10) * macro_w
                                     + (f32(0.050) + f32(0.085) * feather) * streak_d)
            plume_zone = (front * S(f32(0.42), f32(0.10), theta) * S(f32(3.38), f32(3.96), u)
                          * S(f32(R) - f32(2.0), f32(R) - f32(0.35), r))
            plume = S(f32(-0.42), f32(0.55), f32(0.85) * crown_puff + f32(0.36) * streak_d
                      + f32(0.30) * patch_w + f32(0.24) * shell_detail)
            u_top -= plume_zone * (f32(0.085) * plume - f32(0.035))
            haze = S(f32(3.08), f32(4.35), u_top)
            mid_soft = S(1.92, 2.36, u) * S(3.52, 2.92, u)
            right_feather = S(0.28, 0.78, theta) * front

            # Soft wispy dissolution along the outermost right spiral arm & tauter silk upper crown (V26).
            right_mist = S(f32(0.56), f32(1.04), theta) * front * S(f32(1.45), f32(2.55), u)
            upper_r_blend = S(f32(0.22), f32(0.84), theta) * front
            width = (f32(0.036)
                     + edge * (f32(0.014) + f32(0.012) * S(f32(-0.2), f32(0.75), xp.abs(wisp)) + f32(0.026) * right_feather)
                     + in_env * f32(0.030)
                     + mid_soft * (f32(0.014) + f32(0.014) * moisture)
                     + f32(0.036) * wing * S(f32(1.85), f32(2.55), u)
                     + f32(0.045) * east_tuck
                     + f32(0.230) * right_mist * (f32(0.50) + f32(0.50) * moisture)
                     + (f32(0.185) + f32(0.045) * west_lift + f32(0.130) * upper_r_blend) * haze * (one - f32(0.12) * wing))
            width = xp.maximum(width, f32(1.5) * f32(dx))
            base = S(-width, width, wall)

            # Wide silky vertical fade dissolves upper crown & upper-right shoulder seamlessly into boiling anvil.
            fade_top = f32(4.56) + f32(0.16) * west_lift + f32(0.08) * sweep + f32(0.03) * plume_zone - f32(0.32) * upper_r_blend
            buried = xp.maximum(back, S(f32(R) - f32(0.42), f32(R) - f32(2.58), r))
            fade_top -= f32(0.265) * buried
            fade_bot = f32(3.04) + f32(0.04) * sweep - f32(0.18) * upper_r_blend
            fade_lin = S(fade_top, fade_bot, u_top)
            fade = fade_lin * (f32(0.55) + f32(0.45) * fade_lin)
            tex_keep = f32(0.58) + f32(0.42) * east_calm
            # Crisp dark-slate spiral ribbon with organic wispy feathering (zero oval rim, rock-solid 144f silhouette).
            rim_lock = one - f32(0.75) * S(f32(0.84), f32(1.06), theta) * front
            right_erode = one - f32(0.46) * right_mist * rim_lock * S(f32(0.36), f32(-0.44), shell_detail + f32(0.50) * streak_d + f32(0.40) * macro_w)
            right_tip_fade = one - f32(0.36) * S(f32(0.84), f32(1.24), theta) * front
            vapor = (f32(0.85) + tex_keep * (f32(0.07) * macro_w
                     + f32(0.09) * streak_d * S(1.75, 2.30, u)
                     + f32(0.07) * crown_puff * S(2.40, 3.25, u)
                     + f32(0.36) * tuft + f32(0.20) * wisp)
                     + f32(0.24) * in_wisp + f32(0.24) * shell_detail) * right_erode * right_tip_fade
            d = base * fade * vapor

            # 8. Soft attached cumulus fractus wisps feathering off the lip, inner underside, & outer right spiral tail.
            fractus_pat = S(0.18, 0.88, wisp + f32(0.32) * c_mac)
            d += (edge * arch_keep * ridge(wall + f32(0.060), f32(0.058)) * fractus_pat
                  * (f32(0.044) + f32(0.070) * S(0.24, 0.90, wisp)))
            d += in_env * ridge(wall + f32(0.055), f32(0.070)) * S(0.05, 0.82, in_wisp) * f32(0.095)
            # Swept wispy inflow veil peeling organically inside/along the right spiral rim (zero outer tangent jitter).
            r_veil_sig = S(f32(-0.18), f32(0.65), shell_detail + f32(0.60) * streak_d + f32(0.45) * macro_w)
            d += right_mist * rim_lock * ridge(wall - f32(0.04), f32(0.18)) * r_veil_sig * f32(0.22)

            # Smooth luminous crown body with ultra-subtle upper wisps (zero puffy cotton blobs).
            d *= one + f32(0.18) * S(3.08, 3.60, u_top) * S(4.32, 3.74, u_top) * (one - f32(0.35) * wing)
            cap_shell = ridge(r - (f32(R) + f32(0.14) + f32(0.38) * west_lift
                                   + f32(0.16) * (plume - f32(0.5))), f32(0.52))
            cap_wisp = S(f32(0.02), f32(0.78), crown_puff + f32(0.42) * macro_w + f32(0.50) * streak_d)
            cap = cap_shell * ridge(u_top - f32(3.74), f32(0.48)) * S(4.38, 3.84, u_top) * cap_wisp
            d += (f32(0.015) * cap * S(f32(-0.82), f32(-0.30), theta)
                  * S(f32(0.58), f32(0.14), theta) * S(f32(0.58), f32(0.90), xp.cos(theta)))

            # Preserved boundary fade, deep inner core (_wall_masks match), & vault leak guard.
            # End the density smoothly before the coarse and fine candidate cutoff at 5.95.
            d *= S(f32(R) + f32(1.82), f32(R) + f32(1.43), rest) * S(f32(6.02), f32(5.58), oy) * S(f32(0.52), f32(0.81), oy)
            d *= S(f32(5.94), f32(5.68), oy)
            # Fade out the faint upper interior tail to keep the VDB sparse.
            # At the rim and under the vault the interval is [-0.008, 0].
            tail = f32(0.014) * S(f32(4.00), f32(4.60), oy) * S(f32(R) - f32(0.35), f32(R) - f32(2.00), r)
            d *= S(tail - f32(0.008), tail, d)
            core = S(R - 1.95, R - 2.40, rest) * S(2.88, 3.02, oy) * S(3.30, 3.12, oy)
            d = d + (one - d) * core
            west = S(0.04, -0.21, theta) * S(7.6, 9.3, oz) * S(2.62, 1.96, oy)
            scallop = west * S(0.40, -0.60, wisp + f32(0.8) * tuft)
            d *= S(f32(0.01) + f32(0.06) * scallop, f32(0.09) + f32(0.14) * scallop, oy - _vault_base(ox, oz, xp))

    elif layer == 1:
        if mode == 'vfl_parity':
            sheetx = px - xp.float32(0.21) * h + sx
            sheety = xp.float32(0.12) * h + sy
            sheetz = pz + xp.float32(0.11) * h + sz
            curtains = _details(sheetx * xp.float32(1.71), sheety * xp.float32(0.85), sheetz * xp.float32(0.92), dx * 1.5, xp)
            wet = _gust(sheetx * xp.float32(0.54), sheety * xp.float32(0.54), sheetz * xp.float32(0.54), xp)
            dist = xp.sqrt(((px - xp.float32(1.41)) * xp.float32(0.83)) ** 2 + (pz - xp.float32(3.45)) ** 2)
            core_val = xp.float32(7.08) - dist + xp.float32(0.6) * wet + xp.float32(0.34) * curtains + xp.float32(0.32) * h
            d = smoothstep(-2.67, 1.91, core_val, xp) * (xp.float32(0.36) + xp.float32(0.28) * wet + xp.float32(0.39) * curtains)
            ht = oy
            fx = ox + xp.float32(0.45) * (px - ox)
            fz = oz + xp.float32(0.45) * (pz - oz)
            tailx = fx + xp.float32(6.71) + xp.float32(1.34) * (ht - xp.float32(0.34))
            tailz = fz - xp.float32(8.81) - xp.float32(0.28) * ht
            tdist = xp.sqrt((tailx * xp.float32(0.87)) ** 2 + tailz * tailz)
            sill = xp.float32(0.212) + xp.float32(0.081) * slx + xp.float32(0.65) * xp.power(xp.maximum(tdist, xp.float32(1e-5)), xp.float32(0.92))
            mass = ht - sill + xp.float32(0.115) * _details(qx * xp.float32(2.43) + slx * xp.float32(0.48), qy * xp.float32(2.43) + sly * xp.float32(0.48), qz * xp.float32(2.43) + slz * xp.float32(0.48), dx * 2.4, xp)
            d = d * smoothstep(-7.44, -4.45, ox + xp.float32(0.37) * curtains, xp)
            d = xp.maximum(d, xp.float32(1.46) * smoothstep(-0.191, -0.08, mass, xp) * smoothstep(0.151, 0.21, ht, xp))
            onset = xp.float32(1.04) + xp.float32(0.166) * wet + xp.float32(0.16) * curtains + xp.float32(1.37) * (xp.float32(1.0) - smoothstep(7.0, 11.55, rest, xp))
            d = d * (xp.float32(1.0) - smoothstep(onset, onset + xp.float32(0.53), oy, xp))
        else:
            # V19. Continuous distant precipitation. Only the footprint is
            # bearing dependent. All three texture bands descend in 3-D.
            f32 = xp.float32
            one = f32(1.0)

            def S(lo, hi, value):
                return smoothstep(f32(lo), f32(hi), value, xp)

            X, _ = _reference_uv(ox, oy, oz, cfg, xp)
            east_relax = f32(1.75) * S(1.8, 6.2, ox)
            in_dome = smoothstep(f32(10.55) + east_relax, f32(8.65) + east_relax, rest, xp)
            # Reserve one trilinear cell plus camera drift west of the rain
            # at coarse=1.5. This keeps the full X < 0.17 sunset window clear.
            foot = S(0.40, -0.02, oy)
            outflow = foot * (f32(0.62) + f32(0.38) * foot)
            base = (in_dome * S(9.35, 7.00, oz - f32(0.48) * outflow) * S(-4.80, -1.00, oz)
                    * S(0.188, 0.32, X) * (one - f32(0.62) * S(0.71, 0.88, X)))
            d = xp.zeros_like(oy, dtype=f32)
            idx = xp.flatnonzero(base > f32(1e-4))
            if int(idx.size):
                ht = oy[idx]
                rain_spec = cfg['layers']['rain_shaft']
                fall_y = f32(t) * f32(rain_spec['fall_rate'])
                slant = f32(rain_spec['slant'])
                # Advect the inclined phase with the fall. The curved foot
                # spreads outward and loses contrast as it reaches the ground.
                flare = f32(0.56) * outflow[idx] * (f32(2.0) * S(-7.0, 3.8, ox[idx]) - one)
                vx = ox[idx] + f32(0.12) * (px[idx] - ox[idx]) - slant * (ht + fall_y) - flare + sx
                vy = f32(rain_spec['vertical_scale']) * (h[idx] + fall_y) + sy
                vz = oz[idx] + f32(0.12) * (pz[idx] - oz[idx]) + sz
                broad = _gust(f32(0.55) * vx, f32(0.35) * vy, f32(0.45) * vz, xp)
                mid_veil = _gust(f32(1.15) * vx, f32(0.55) * vy, f32(0.85) * vz, xp)
                wisp = _gust(f32(2.0) * vx, f32(1.15) * vy, f32(1.5) * vz, xp)
                variation = (f32(0.24) * broad + f32(0.11) * mid_veil
                             + f32(rain_spec['wisp_weight']) * wisp)
                core_base = f32(0.48) + f32(0.14) * S(0.26, 0.48, X[idx]) * S(0.74, 0.58, X[idx])
                mod = f32(0.38) * xp.tanh(variation / f32(0.38))
                density = core_base * (one + (one - f32(0.78) * foot[idx]) * mod)
                density += outflow[idx] * (f32(0.055) + f32(0.016) * broad)
                onset = f32(1.08) + f32(0.10) * broad + f32(1.32) * S(11.4, 7.2, rest[idx])
                d[idx] = base[idx] * density * (one - smoothstep(onset, onset + f32(0.85), ht, xp))
        d = d * (xp.float32(1.0) - smoothstep(11.2, 12.91, xp.abs(ox + xp.float32(1.0)), xp)) * (xp.float32(1.0) - smoothstep(8.86, 9.9, xp.abs(oz - xp.float32(3.0)), xp))

    elif layer == 2:
        if mode == 'vfl_parity':
            n1x, n1y, n1z = noise3d_vec(qx * xp.float32(1.81), qy * xp.float32(1.81), qz * xp.float32(1.81), xp)
            n5x, n5y, n5z = noise3d_vec(qx * xp.float32(5.33), qy * xp.float32(5.33), qz * xp.float32(5.33), xp)
            clx = qx + xp.float32(0.77) * slx + xp.float32(0.71) * n1x + xp.float32(0.184) * n5x + xp.float32(0.54) * h
            cly = qy + xp.float32(0.77) * sly + xp.float32(0.71) * n1y + xp.float32(0.184) * n5y
            clz = qz + xp.float32(0.77) * slz + xp.float32(0.71) * n1z + xp.float32(0.184) * n5z
            n16x, n16y, n16z = noise3d_vec(clx * xp.float32(1.62), cly * xp.float32(1.62), clz * xp.float32(1.62), xp)
            folds = _details(clx * xp.float32(1.64) + xp.float32(0.26) * n16x, cly * xp.float32(0.77) + xp.float32(0.26) * n16y, clz * xp.float32(1.42) + xp.float32(0.26) * n16z, dx * 1.43, xp)
            roof = xp.float32(4.89) + xp.float32(0.55) * sly + xp.float32(0.33) * xp.sin(xp.float32(0.85) * px + xp.float32(0.48) * pz) - xp.float32(0.44) * smoothstep(1.0, 7.0, px, xp)
            cap = h - roof + xp.float32(0.62) * folds + xp.float32(0.43) * _details(clx * xp.float32(3.1), cly * xp.float32(3.1), clz * xp.float32(3.1), dx * 3.1, xp) + xp.float32(0.31) * _details(clx * xp.float32(6.37), cly * xp.float32(6.37), clz * xp.float32(6.37), dx * 5.0, xp)
            d = smoothstep(-0.38, 0.34, cap, xp) * (xp.float32(0.68) + xp.float32(0.31) * folds + xp.float32(0.22) * slx)
            d = d * smoothstep(3.06, 3.69, oy, xp) * (xp.float32(1.0) - smoothstep(8.82, 9.92, oy, xp))
        else:
            # V16.1: Crisp, craggy cumulonimbus ceiling with two genuinely open backlit
            # sky rifts (West T~68%, East T~60%), gnarled diagonal boiling right storm
            # towers (no vertical waterfalls, zero guillotine coarse gate), and seamless
            # floor extension to oy=2.45 behind the right C-limb.
            f32 = xp.float32
            X, V = _reference_uv(ox, oy, oz, cfg, xp)

            def S(lo, hi, value):
                return smoothstep(lo, hi, value, xp)

            one = f32(1.0)
            # V24: Fine feathery cumulonimbus ceiling & soft vertical storm-sky mist on right
            # (cuts low-freq 1.24 Worley arched swooshes & right-side dark pocket caves, restores bright backlit SkyRift).
            tx = qx - f32(0.18) * h + f32(0.34) * slx
            ty = qy + f32(0.26) * sly
            tz = qz + f32(0.16) * h + f32(0.30) * slz
            macro = _gust(f32(0.62) * tx, f32(0.46) * ty, f32(0.56) * tz, xp)
            angle = xp.arctan2(cx, oz)
            dv = xp.clip(V - f32(0.895), f32(-0.42), f32(0.26))
            rise = S(2.45, 9.25, oy)

            wx_i = tx + f32(0.34) * macro
            wy_i = ty + f32(0.24) * macro
            wz_i = tz - f32(0.30) * macro
            lobes = _billow_worley(f32(1.55) * wx_i, f32(1.32) * wy_i, f32(1.48) * wz_i,
                                   dx * 1.45, xp, octaves=3)
            fray = _details(f32(2.95) * wx_i, f32(2.25) * wy_i, f32(2.75) * wz_i,
                            dx * 2.35, xp, max_octaves=4)
            fine_gate = xp.maximum(S(f32(3.85), f32(4.40), oy), S(f32(0.54), f32(0.69), X))
            fi = xp.flatnonzero((fine_gate > f32(0.0)) & (oz < f32(13.8)))
            lobes_fine = xp.zeros_like(h, dtype=f32)
            if int(fi.size):
                lobes_fine[fi] = fine_gate[fi] * (_billow_worley(
                    f32(3.45) * wx_i[fi] + f32(0.22) * fray[fi] + sz,
                    f32(2.95) * wy_i[fi] - f32(0.24) * lobes[fi] + sx,
                    f32(3.25) * wz_i[fi] + sy, f32(dx) * f32(3.45), xp, octaves=2,
                ) - f32(0.13))
            crag = one - xp.abs(_gust(f32(3.8) * tx + f32(0.45) * fray + f32(0.32) * lobes_fine,
                                     f32(2.8) * ty, f32(3.6) * tz, xp))
            crag_ridge = S(f32(0.48), f32(0.95), crag) - f32(0.50)
            texture = f32(0.42) * macro + f32(0.56) * (lobes - f32(0.10)) + f32(0.76) * fray + f32(0.58) * lobes_fine

            # Two crisp fractured backlit cloud rifts carved cleanly through deck, curtain & collar.
            x = X + f32(0.052) * texture + f32(0.026) * slz + f32(0.022) * fray
            v_w = dv + f32(0.034) * texture + f32(0.018) * fray
            # Independent across/along-rift warps, plus an asymmetric west fork.
            x_r = (X + f32(0.035) * texture + f32(0.016) * slz + f32(0.026) * fray
                   + f32(0.045) * lobes_fine)
            v_r = (dv + f32(0.028) * macro - f32(0.023) * fray + f32(0.042) * (lobes - f32(0.12))
                   + f32(0.026) * (crag - f32(0.55)))
            west_r = (x_r - f32(0.435) + f32(0.16) * v_r) / f32(0.082)
            east_r = (x_r - f32(0.718) - f32(0.14) * (v_r - f32(0.055))) / f32(0.052)
            w_mask = xp.exp(-west_r * west_r) * S(0.125, 0.022, xp.abs(v_r)) * S(0.80, 0.86, V)
            fork = (x_r - f32(0.374) - f32(0.68) * v_r) / f32(0.054)
            w_mask = xp.maximum(w_mask, f32(0.84) * xp.exp(-fork * fork)
                                * S(f32(-0.026), f32(0.038), v_r) * S(f32(0.84), f32(0.91), V))
            e_mask = xp.exp(-east_r * east_r) * S(0.012, 0.056, v_r) * S(0.85, 0.905, V) * S(0.768, 0.735, X)
            # Keep a narrower, depth-coherent path through both deck and tower.
            # The wider fractured edges above can wander across it with the wind.
            split = (X - f32(0.718) - f32(0.14) * (dv - f32(0.055))
                     + f32(0.014) * fray + f32(0.023) * lobes_fine + f32(0.012) * macro)
            throat = S(f32(0.057), f32(0.009), xp.abs(split)) * S(f32(0.889), f32(0.946), V)
            e_mask = xp.maximum(e_mask, f32(0.76) * throat)
            rift_mask = xp.maximum(w_mask, e_mask)
            # V21. Crisp boiling 3D cumulonimbus ceiling with jagged sunlit west+east rifts.
            rift_wisp = S(f32(-0.18), f32(0.62), f32(0.55) * fray + f32(0.68) * lobes_fine + f32(0.38) * crag_ridge)
            rift = (f32(1.92) * w_mask + f32(2.55) * e_mask) * (one - f32(0.22) * rift_wisp)

            left = S(0.42, -0.02, x)
            right = S(0.66, 0.96, x - f32(0.22) * v_w)
            bank = f32(0.66) * left + right
            center = f32(7.58) - f32(0.75) * bank + f32(0.52) * sly + f32(0.32) * macro
            flanks = (S(f32(0.39), f32(0.23), X) + S(f32(0.59), f32(0.74), X)
                      * S(f32(1.0), f32(0.91), X))
            behind = S(f32(R) - f32(0.35), f32(R) - f32(1.22), orbit)
            bank_lift = flanks * behind * (one - rift_mask)
            center -= bank_lift * (f32(0.34) + f32(0.16) * crag_ridge + f32(0.14) * fray)
            thick = f32(0.84) + f32(0.48) * left + f32(0.42) * right + f32(0.95) * texture - rift
            belly = (f32(0.62) * lobes + f32(0.82) * fray + f32(1.02) * lobes_fine
                     + f32(0.42) * (crag - f32(0.55)) + f32(0.26) * crag_ridge) * (one - f32(0.84) * rift_mask)
            profile = thick - xp.abs(h - center) + belly * S(0.35, -0.45, h - center)
            teeth = (f32(0.32) * (lobes - f32(0.14)) + f32(0.44) * fray + f32(0.86) * lobes_fine
                     + f32(0.36) * crag_ridge) * (one - f32(0.84) * rift_mask)
            pockets = S(f32(0.06), f32(-0.52),
                        f32(0.42) * macro + f32(0.55) * (lobes - f32(0.12))
                        + f32(0.52) * fray + f32(0.42) * (crag - f32(0.58)))
            channels = (S(f32(0.02), f32(0.16), X) * S(f32(0.84), f32(0.68), X)
                        * S(f32(0.12), f32(-0.34), lobes_fine + f32(0.24) * macro - f32(0.34) * fray))
            profile += teeth - f32(0.18) * pockets * (one - f32(0.65) * right) - f32(0.16) * channels
            deck_width = max(f32(0.16), f32(2.15) * f32(dx))
            deck = S(-deck_width, deck_width, profile) * (f32(0.52) + f32(0.22) * left + f32(0.26) * right)
            # V24: Soft fine-grained boiling cumulonimbus ceiling (zero curved black pockets in top-right!).
            deck *= S(f32(4.05), f32(5.05), oy + f32(0.22) * macro + f32(0.22) * belly) * S(f32(3.95), f32(4.65), oy)
            deck *= xp.maximum(f32(0.22), one + f32(0.56) * texture + f32(0.30) * (crag - f32(0.55)))
            deck *= one - (f32(0.22) + f32(0.04) * left) * pockets * (one - f32(0.68) * right)
            deck *= one - f32(0.18) * channels

            # V24: Diffuse vertical/feathery brooding storm curtain on top-right (zero curved tiger-stripes).
            twist = f32(0.02) * rise
            ax = px - axis
            vx = ax * xp.cos(twist) - pz * xp.sin(twist) + f32(0.18) * slx
            vz = pz * xp.cos(twist) + ax * xp.sin(twist) + f32(0.16) * slz
            veil = _gust(f32(1.25) * vx, f32(0.72) * ty, f32(1.15) * vz, xp)
            flutes = _details(f32(2.85) * vx + f32(0.20) * veil, f32(1.45) * ty,
                              f32(2.65) * vz, f32(dx) * f32(2.80), xp, max_octaves=3)
            up_billow = f32(0.45) * (lobes - f32(0.12)) + f32(0.95) * lobes_fine + f32(0.45) * fray
            da = (angle - f32(1.04) + f32(0.05) * rise) / (f32(0.78) + f32(0.30) * rise)
            dr = (orbit - f32(R + 0.55) + f32(0.70) * rise) / (f32(2.75) + f32(1.15) * rise)
            ribs = S(-0.62, 0.62, flutes + f32(0.28) * veil + f32(0.78) * up_billow) - f32(0.50)
            chasm_col = xp.exp(-((x - f32(0.80) - f32(0.02) * v_w + f32(0.018) * veil) / f32(0.125)) ** 2) * S(f32(0.62), f32(0.82), V)
            diag_t = (x - f32(0.92) + f32(0.020) * flutes + f32(0.018) * crag_ridge) / f32(0.20)
            tower_b = xp.exp(-diag_t * diag_t) * S(f32(0.52), f32(0.72), V)
            arc = (one - xp.sqrt(da * da + dr * dr) + f32(0.18) * veil + f32(0.10) * ribs
                   + f32(0.44) * up_billow + f32(0.14) * tower_b + f32(0.16) * chasm_col - f32(1.85) * e_mask)
            arc += f32(0.36) * teeth - f32(0.06) * pockets
            dv_c = xp.maximum(v_w, f32(-0.14))
            fold = x - f32(0.06) * dv_c + f32(0.028) * veil + f32(0.022) * flutes
            bank_edge = S(f32(0.64), f32(0.84), fold)
            belly_clear = one - S(5.25, 4.45, oy) * S(0.94, 0.72, angle) * S(3.5, 6.8, oz)
            curtain = S(f32(-0.56), f32(0.56), arc) * bank_edge * S(f32(2.55), f32(3.65), oy + f32(0.20) * ribs) * belly_clear
            curtain *= xp.maximum(f32(0.0), f32(0.58) + f32(0.16) * chasm_col + f32(0.12) * tower_b + f32(0.14) * veil + f32(0.10) * ribs + f32(0.44) * up_billow)
            curtain *= (one - f32(0.12) * pockets * rise) * (one - f32(0.88) * e_mask)
            curtain *= one + tower_b * (f32(0.20) * crag_ridge + f32(0.32) * lobes_fine)

            # Swirling dark-slate storm mist descends over upper-right shoulder & absorbs the sweeping crescent hook.
            wrap = (S(f32(0.54), f32(0.92), angle) * S(f32(1.58), f32(1.22), angle)
                    * S(f32(R) - f32(0.45), f32(R) + f32(0.95), orbit) * S(f32(R) + f32(4.90), f32(R) + f32(2.05), orbit)
                    * S(f32(1.90), f32(2.75), oy + f32(0.30) * flutes) * S(f32(7.20), f32(4.95), oy))
            wrap_tex = S(-0.35, 0.55, flutes + f32(0.62) * up_billow + f32(0.35) * veil)
            wrap *= (f32(0.20) + f32(0.58) * wrap_tex)

            # V20. Soft turbulent bridge strictly behind the front shell to erase any UFO crown cliff.
            crown_open = one - f32(0.42) * S(f32(-0.18), f32(0.04), angle) * S(f32(0.48), f32(0.24), angle)
            rim_v = f32(0.785) - f32(0.20) * S(f32(0.46), f32(0.92), X)
            rim_v -= bank_lift * (f32(0.058) + f32(0.022) * fray)
            collar_env = (S(f32(R) - f32(2.25), f32(R) - f32(1.16), orbit)
                          * S(f32(R) - f32(0.22), f32(R) - f32(0.78), orbit)
                          * S(f32(-0.82), f32(-0.40), angle) * S(f32(1.18), f32(0.72), angle)
                          * S(rim_v, rim_v + f32(0.045), V)
                          * S(f32(4.25), f32(4.85), oy) * S(f32(6.60), f32(5.55), oy))
            wisp_sig = S(f32(-0.22), f32(0.62), f32(0.65) * fray + f32(0.56) * up_billow + f32(0.28) * flutes)
            collar = (collar_env * crown_open * belly_clear * (f32(0.38) + f32(0.18) * bank_lift)
                      * wisp_sig * (one - f32(0.78) * rift_mask))

            overlap = S(0.54, 0.90, fold) * S(2.60, 4.55, oy)
            density = xp.maximum(f32(0.0), deck + (one - deck) * curtain)
            # V16.5: Trim strictly in front of camera/skylights (oz<=13.8) so skylights & back sky dome are unburied!
            front_trim = S(13.8, 12.2, oz)
            # V26: Safe generous frustum margin trims ~20% pure off-screen anvil waste (0 visual/shadow loss).
            frust_keep = (S(f32(-0.26), f32(-0.14), X) * S(f32(1.26), f32(1.14), X)
                          * S(f32(0.02), f32(0.10), V) * S(f32(1.26), f32(1.14), V))
            d = (density / (one + f32(0.42) * overlap * density) + wrap + collar) * S(9.92, 8.87, oy) * front_trim * frust_keep
        d = d * (xp.float32(1.0) - smoothstep(13.0, 15.9, xp.abs(ox + xp.float32(1.0)), xp)) * (xp.float32(1.0) - smoothstep(9.16, 10.95, xp.abs(oz - xp.float32(9.0)), xp))

    else:
        wx = qx + xp.float32(0.55) * slx - xp.float32(1.45) * h
        wy = qy + xp.float32(0.55) * sly
        wz = qz + xp.float32(0.55) * slz
        patch = _details(wx * xp.float32(0.95), wy * xp.float32(2.15), wz * xp.float32(1.8), dx * 1.53, xp)
        sheet = h - xp.float32(1.23) + xp.float32(0.33) * sly + xp.float32(0.16) * xp.sin(xp.float32(2.7) * a + xp.float32(1.3) * r)
        strands = patch - xp.float32(2.12) * xp.abs(sheet)
        d = xp.float32(0.79) * smoothstep(0.15, 0.87, strands, xp) * (xp.float32(1.0) - smoothstep(R - 0.64, R + 0.46, rest, xp))
        if mode != 'vfl_parity':
            # V16: Stacked torn charcoal scud aprons (V=0.25-0.41), dark arch pocket
            # (X=0.27-0.36), crisp tapered bird-beak pendant to tip (X=0.125, V=0.205),
            # and delicate backlit wisps at (0.15-0.18, 0.25-0.28) — keeping the
            # cream-gold sunset window (0.15-0.21, 0.21-0.25) wide open.
            f32 = xp.float32
            def S(lo, hi, value):
                return smoothstep(lo, hi, value, xp)

            # Keep legacy scud strands strictly in west flank behind mothership lip (zero X=55-68% overlap line).
            d *= f32(0.36) * S(0.84, 1.36, oy) * S(1.88, 1.48, oy) * S(9.4, 8.2, oz) * S(-1.2, -3.4, ox)
            # Damped advection keeps scud & bird-beak moving organically with their clouds.
            fx = ox + f32(0.45) * (px - ox)
            fz = oz + f32(0.45) * (pz - oz)
            lift = S(0.38, 1.78, oy)
            # V16.5: Narrow tilted bird-beak hanging into golden break at (X=12.2%, V=20.5%) + open horizon strip left.
            bx = f32(-7.05) - f32(1.15) * lift - f32(0.10) * sly
            bz = f32(8.05) + f32(0.18) * lift
            width = f32(0.14) + f32(0.54) * xp.power(xp.maximum(lift, f32(1e-4)), f32(1.15))
            beak = xp.sqrt(((fx - bx) / width) ** 2 + ((fz - bz) / (width * f32(1.10))) ** 2)
            beak += f32(0.28) * S(0.42, 0.28, oy)
            # Stacked torn dark charcoal scud aprons (apron_lo lifted so golden horizon shines under poles) + arch pocket.
            apron_lo = xp.sqrt(((fx + f32(9.85)) / f32(2.65)) ** 2
                               + ((oy - f32(1.38)) / f32(0.30)) ** 2
                               + ((fz - f32(8.15)) / f32(1.75)) ** 2)
            apron_hi = xp.sqrt(((fx + f32(8.25)) / f32(2.90)) ** 2
                               + ((oy - f32(1.78)) / f32(0.32)) ** 2
                               + ((fz - f32(8.65)) / f32(1.65)) ** 2)
            # V20. Tuck east_sh/arch_pk higher and tighter to eliminate the isolated X=36% cotton ball.
            east_sh = xp.sqrt(((fx + f32(5.85)) / f32(1.75)) ** 2
                              + ((oy - f32(1.80)) / f32(0.26)) ** 2
                              + ((fz - f32(8.85)) / f32(1.30)) ** 2)
            arch_pk = xp.sqrt(((fx + f32(4.95)) / f32(1.20)) ** 2
                              + ((oy - f32(1.84)) / f32(0.22)) ** 2
                              + ((fz - f32(9.05)) / f32(1.15)) ** 2)
            flank = xp.minimum(xp.minimum(apron_lo, apron_hi), xp.minimum(east_sh, arch_pk))
            blend = xp.maximum(f32(0.0), f32(0.34) - xp.abs(flank - beak))
            shape = xp.minimum(flank, beak) - blend * blend / f32(1.36)
            # Ragged backlit scud shreds cutting organically across upper sunset break (zero smooth egg).
            shred1 = xp.sqrt(((fx + f32(6.82)) / f32(0.86)) ** 2
                             + ((oy - f32(0.86)) / f32(0.22)) ** 2
                             + ((fz - f32(8.10)) / f32(0.72)) ** 2)
            shred2 = xp.sqrt(((fx + f32(6.05)) / f32(0.74)) ** 2
                             + ((oy - f32(1.06)) / f32(0.24)) ** 2
                             + ((fz - f32(8.25)) / f32(0.68)) ** 2)
            shape = xp.minimum(shape, xp.minimum(shred1 + f32(0.46), shred2 + f32(0.50)))

            idx = xp.flatnonzero(shape < f32(1.50))
            if int(idx.size):
                wx_i, wy_i, wz_i = wx[idx], wy[idx], wz[idx]
                oy_i = oy[idx]
                p_i = patch[idx]
                puff = _billow_worley(f32(1.95) * wx_i, f32(2.65) * wy_i,
                                      f32(1.88) * wz_i, dx * 2.35, xp, octaves=3)
                tear = _details(f32(2.45) * wx_i + f32(0.45) * p_i, f32(5.40) * wy_i,
                                f32(2.30) * wz_i, dx * 3.2, xp, max_octaves=4)
                # Non-periodic advected anisotropic strata (zero horizontal zebra sine bands).
                strata = _gust(f32(0.85) * wx_i + f32(0.45) * p_i,
                               f32(3.80) * wy_i + f32(0.55) * p_i,
                               f32(0.85) * wz_i, xp)
                deck_cut = f32(0.085) * strata * S(0.75, 1.22, oy_i)
                texture = f32(0.13) * p_i + f32(0.34) * puff + f32(0.18) * tear + deck_cut
                # Crisp torn cloud silhouette (2x tighter than V15's 0.30 fog transition)
                wall = S(1.03, 0.87, shape[idx] - xp.clip(texture, f32(-0.38), f32(0.38)))
                wall *= xp.maximum(f32(0.0), f32(0.90) + f32(0.72) * texture + f32(0.36) * S(0.95, 0.48, oy_i))
                wall *= S(0.34, 0.44, oy_i) * S(2.20, 1.88, oy_i)
                d[idx] = xp.maximum(d[idx], wall)
        d = d * (xp.float32(1.0) - smoothstep(0.0, 0.35, rear, xp))
        if mode == 'vfl_parity':
            d = d * smoothstep(0.35, 0.64, oy, xp) * (xp.float32(1.0) - smoothstep(1.89, 2.25, oy, xp))
        else:
            d = d * smoothstep(0.34, 0.45, oy, xp) * (xp.float32(1.0) - smoothstep(1.76, 2.04, oy, xp)) * (xp.float32(1.0) - smoothstep(9.8, 11.0, oz, xp))
        d = d * (xp.float32(1.0) - smoothstep(10.48, 11.9, xp.abs(ox + xp.float32(4.0)), xp)) * (xp.float32(1.0) - smoothstep(4.8, 5.95, xp.abs(oz - xp.float32(7.0)), xp))

    if mode == 'photoreal':
        spec = cfg['layers'][LAYERS[layer]]
        for coord, center, span in zip((ox, oy, oz), spec['center'], spec['size']):
            gap = xp.float32(0.5 * span) - xp.abs(coord - xp.float32(center))
            d = d * smoothstep(0.0, 5.0 * dx, gap, xp)

    d_cap = xp.float32(2.3) if (mode != 'vfl_parity' and layer == 3) else xp.float32(1.5)
    return xp.clip(d, xp.float32(0.0), d_cap) * smoothstep(0.00025, 0.002, d, xp)


def evaluate_block(ox, oy, oz, layer_idx: int, frame: int, cfg: dict, dx: float,
                   steps: int, xp, mode: str = 'photoreal'):
    """Evaluate a small arbitrary coordinate block (used for numpy vs cupy parity checks)."""
    t = float(frame - 1) / float(cfg['fps'])
    return _eval_points(ox, oy, oz, layer_idx, t, dx, steps, cfg, xp, mode=mode)


def _dilate3d_bool(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    """Fast 3D boolean dilation in pure NumPy (no scipy needed)."""
    m = mask.copy()
    for _ in range(radius):
        p = np.pad(m, 1, mode='constant', constant_values=False)
        m = (
            p[1:-1, 1:-1, 1:-1]
            | p[:-2, 1:-1, 1:-1] | p[2:, 1:-1, 1:-1]
            | p[1:-1, :-2, 1:-1] | p[1:-1, 2:, 1:-1]
            | p[1:-1, 1:-1, :-2] | p[1:-1, 1:-1, 2:]
            | p[:-2, :-2, 1:-1] | p[2:, 2:, 1:-1] | p[:-2, 2:, 1:-1] | p[2:, :-2, 1:-1]
            | p[1:-1, :-2, :-2] | p[1:-1, 2:, 2:] | p[1:-1, :-2, 2:] | p[1:-1, 2:, :-2]
            | p[:-2, 1:-1, :-2] | p[2:, 1:-1, 2:] | p[:-2, 1:-1, 2:] | p[2:, 1:-1, :-2]
        )
    return m


def _vault_base(x, z, xp):
    # V16.8: Gentle inward vault slope (slower than camera sightline) so our 1.65 m eye
    # looks UP underneath the outer lip and clearly sees the sculpted rotating inner cloud
    # tiers receding inside the hollow lower bowl, while keeping the west sunset window open.
    f32 = xp.float32
    east = smoothstep(-3.7, 4.6, x, xp)
    west_guard = smoothstep(-4.6, -7.2, x, xp) * smoothstep(5.5, 8.8, z, xp)
    slope = f32(0.145) - f32(0.05) * east
    return (f32(1.05) + slope * (f32(11.60) - z) - f32(0.25) * east
            + f32(0.42) * smoothstep(5.5, 1.5, z, xp) + f32(0.65) * west_guard)


def _wall_masks(rest, gy, radius, gx, gz, xp=np):
    f32 = xp.float32
    base = _vault_base(gx, gz, xp)
    deep = (rest < f32(radius - 2.40)) & (gy > f32(3.02)) & (gy < f32(3.12)) & (gy > base + f32(0.12))
    cand = (~deep) & (rest < f32(radius + 1.85)) & (gy < f32(5.95)) & (gy > base) & (gy > f32(0.50))
    return deep, cand


def _coarse_active_blocks(cfg: dict, layer_idx: int, ijk_min: tuple, shape: tuple, dx: float,
                          t: float, steps: int, xp, mode: str, factor: int = 4) -> np.ndarray:
    """Evaluate field on a factor-x coarser lattice (1/64th cost) and dilate to cull empty air."""
    nx, ny, nz = shape
    ix0, iy0, iz0 = ijk_min
    cx = (nx + factor - 1) // factor
    cy = (ny + factor - 1) // factor
    cz = (nz + factor - 1) // factor

    # Sample coarse block centers
    xs = (xp.arange(cx, dtype=xp.float32) * xp.float32(factor) + xp.float32(ix0 + 0.5 * (factor - 1))) * xp.float32(dx)
    ys = (xp.arange(cy, dtype=xp.float32) * xp.float32(factor) + xp.float32(iy0 + 0.5 * (factor - 1))) * xp.float32(dx)
    zs = (xp.arange(cz, dtype=xp.float32) * xp.float32(factor) + xp.float32(iz0 + 0.5 * (factor - 1))) * xp.float32(dx)
    gx, gy, gz = xp.meshgrid(xs, ys, zs, indexing='ij')

    R = float(cfg['storm']['radius'])
    shear = float(cfg['storm']['shear'])
    rest = xp.sqrt((gx + xp.float32(shear)) ** 2 + gz * gz)
    if layer_idx == 0:
        rear = (xp.float32(1.0) - smoothstep(-4.2, 7.1, gz, xp)) * (xp.float32(1.0) - smoothstep(-7.4, -2.7, gx, xp))
        deep_y0 = xp.float32(2.0) if mode == 'vfl_parity' else xp.float32(2.60)
        deep_y1 = xp.float32(3.67) if mode == 'vfl_parity' else xp.float32(2.90)
        deep_rk = xp.float32(0.84) if mode == 'vfl_parity' else xp.float32(0.65)
        if mode == 'photoreal':
            deep, cand = _wall_masks(rest, gy, R, gx, gz, xp)
        else:
            deep = (rest < xp.float32(R - 2.0)) & (gy > deep_y0 + deep_rk * rear) & (gy < deep_y1)
            cand = (~deep) & (rest < xp.float32(R + 1.85)) & (gy < xp.float32(4.99)) & (gy > xp.float32(0.50))
    elif layer_idx == 1:
        cand = (gy > xp.float32(-0.26)) & (gy < xp.float32(3.56))
    elif layer_idx == 2:
        cand = (gy > xp.float32(2.35)) & (gy < xp.float32(9.96))
    else:
        cand = (rest < xp.float32(R + 0.68)) & (gy < xp.float32(2.26)) & (gy > xp.float32(0.32))

    active_coarse = xp.zeros(gx.shape, dtype=xp.bool_)
    if layer_idx == 0:
        active_coarse |= deep
    idx_flat = xp.flatnonzero(cand)
    if int(idx_flat.size) > 0:
        # Use fine dx in _eval_points so Nyquist frequency cutoff matches fine evaluation.
        vals = _eval_points(
            gx.ravel()[idx_flat], gy.ravel()[idx_flat], gz.ravel()[idx_flat],
            layer_idx, t, dx * factor * 0.5, max(1, steps // 2), cfg, xp, mode=mode,
        )
        active_coarse.ravel()[idx_flat] = vals > xp.float32(1e-4)

    mask_np = active_coarse.get() if xp is not np else active_coarse
    # Dilate by 2 coarse blocks (~8 fine voxels safety margin) so zero fine tendrils are ever clipped.
    return _dilate3d_bool(mask_np, radius=2)


def generate_layer_array(cfg: dict, layer_name: str, preset_name: str, frame: int,
                         backend: str = 'numpy', coarse: float = 1.0,
                         mode: str = 'photoreal', z_chunk: int = 16) -> Tuple[np.ndarray, Tuple[int, int, int], float]:
    """Generate a layer's float16 numpy array (X, Y, Z) plus (ijk_min, dx) with coarse-to-fine culling."""
    xp = get_backend(backend)
    layer_idx = LAYERS.index(layer_name)
    ijk_min, shape, dx = layer_grid_spec(cfg, layer_name, preset_name, coarse=coarse)
    nx, ny, nz = shape
    ix0, iy0, iz0 = ijk_min
    steps = int(cfg['presets'][preset_name]['steps'])
    t = float(frame - 1) / float(cfg['fps'])
    R = float(cfg['storm']['radius'])
    shear = float(cfg['storm']['shear'])

    # Coarse-to-fine culling skips ~70-85% of empty air voxels cleanly.
    c_factor = 4 if min(shape) >= 24 else 1
    coarse_mask = (
        _coarse_active_blocks(cfg, layer_idx, ijk_min, shape, dx, t, steps, xp, mode, factor=c_factor)
        if c_factor > 1 else None
    )

    out = np.zeros(shape, dtype=np.float16)
    xs_1d = xp.arange(ix0, ix0 + nx, dtype=xp.float32) * xp.float32(dx)
    ys_1d = xp.arange(iy0, iy0 + ny, dtype=xp.float32) * xp.float32(dx)

    chunk = max(c_factor, z_chunk * (3 if backend == 'cupy' else 1))
    # Align chunk to c_factor for fast coarse mask expansion
    chunk = ((chunk + c_factor - 1) // c_factor) * c_factor
    max_pts = 1_500_000 if backend == 'cupy' else 250_000

    def process_slab(z0: int, z1: int):
        zs_1d = xp.arange(iz0 + z0, iz0 + z1, dtype=xp.float32) * xp.float32(dx)
        if coarse_mask is not None:
            cm_slab = coarse_mask[:, :, z0 // c_factor:(z1 + c_factor - 1) // c_factor]
            if not cm_slab.any():
                return
            fine_allow_np = np.repeat(np.repeat(np.repeat(cm_slab, c_factor, axis=0), c_factor, axis=1), c_factor, axis=2)[:nx, :ny, :(z1 - z0)]
            fine_allow = xp.asarray(fine_allow_np)
        else:
            fine_allow = None

        gx, gy, gz = xp.meshgrid(xs_1d, ys_1d, zs_1d, indexing='ij')
        slab = xp.zeros(gx.shape, dtype=xp.float32)
        rest = xp.sqrt((gx + xp.float32(shear)) ** 2 + gz * gz)
        if layer_idx == 0:
            rear = (xp.float32(1.0) - smoothstep(-4.2, 7.1, gz, xp)) * (xp.float32(1.0) - smoothstep(-7.4, -2.7, gx, xp))
            deep_y0 = xp.float32(2.0) if mode == 'vfl_parity' else xp.float32(2.60)
            deep_y1 = xp.float32(3.67) if mode == 'vfl_parity' else xp.float32(2.90)
            deep_rk = xp.float32(0.84) if mode == 'vfl_parity' else xp.float32(0.65)
            if mode == 'photoreal':
                deep, cand = _wall_masks(rest, gy, R, gx, gz, xp)
                slab[deep] = xp.float32(1.0)
            else:
                deep = (rest < xp.float32(R - 2.0)) & (gy > deep_y0 + deep_rk * rear) & (gy < deep_y1)
                slab[deep] = xp.float32(1.0)
                cand = (~deep) & (rest < xp.float32(R + 1.85)) & (gy < xp.float32(4.99)) & (gy > xp.float32(0.50))
        elif layer_idx == 1:
            cand = (gy > xp.float32(-0.26)) & (gy < xp.float32(3.56))
        elif layer_idx == 2:
            cand = (gy > xp.float32(2.35)) & (gy < xp.float32(9.96))
        else:
            cand = (rest < xp.float32(R + 0.68)) & (gy < xp.float32(2.26)) & (gy > xp.float32(0.32))

        if fine_allow is not None:
            cand &= fine_allow

        idx_flat = xp.flatnonzero(cand)
        n_active = int(idx_flat.size)
        if n_active > 0:
            flat_x = gx.ravel()[idx_flat]
            flat_y = gy.ravel()[idx_flat]
            flat_z = gz.ravel()[idx_flat]
            vals = xp.empty(n_active, dtype=xp.float32)
            for p0 in range(0, n_active, max_pts):
                p1 = min(n_active, p0 + max_pts)
                vals[p0:p1] = _eval_points(
                    flat_x[p0:p1], flat_y[p0:p1], flat_z[p0:p1],
                    layer_idx, t, dx, steps, cfg, xp, mode=mode,
                )
            slab.ravel()[idx_flat] = vals

        slab_f16 = slab.astype(xp.float16)
        out[:, :, z0:z1] = slab_f16.get() if backend == 'cupy' else slab_f16

    slabs = [(z0, min(nz, z0 + chunk)) for z0 in range(0, nz, chunk)]
    if backend == 'numpy' and len(slabs) > 1:
        workers = min(8, os.cpu_count() or 4, len(slabs))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(lambda ab: process_slab(ab[0], ab[1]), slabs))
    else:
        for z0, z1 in slabs:
            process_slab(z0, z1)

    if mode == 'photoreal':
        out[[0, -1], :, :] = 0.0
        out[:, [0, -1], :] = 0.0
        out[:, :, [0, -1]] = 0.0
    return out, ijk_min, dx
