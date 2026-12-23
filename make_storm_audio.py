"""Procedural 6-second cinema soundscape synthesizer for StormEye_V2.

Reads timing and lightning geometry from D:\\StormEye_V2\\storm.json and generates
a 48 kHz, 16-bit PCM stereo WAV at D:\\StormEye_V2\\work\\audio\\storm_audio.wav
using only NumPy and the Python standard library.
"""

from __future__ import annotations

import json
import math
import wave
from pathlib import Path

import numpy as np

ROOT_DIR = Path(r"D:\StormEye_V2")
STORM_JSON = ROOT_DIR / "storm.json"
OUT_WAV = ROOT_DIR / "work" / "audio" / "storm_audio.wav"

SR = 48000
TARGET_PEAK_DBFS = -1.5
FADE_MS = 80.0


def butter_band_mask(
    freqs: np.ndarray,
    f_lo: float | None = None,
    f_hi: float | None = None,
    order_lo: int = 4,
    order_hi: int = 4,
) -> np.ndarray:
    """Smooth zero-ringing Butterworth-like magnitude response for rfft grids."""
    mask = np.ones_like(freqs, dtype=np.float64)
    if f_lo is not None and f_lo > 0.0:
        safe_f = np.maximum(freqs, 1e-6)
        mask /= np.sqrt(1.0 + (f_lo / safe_f) ** (2 * order_lo))
        mask[freqs == 0.0] = 0.0
    if f_hi is not None and f_hi > 0.0:
        mask /= np.sqrt(1.0 + (freqs / f_hi) ** (2 * order_hi))
    return mask


def fft_bandpass(
    x: np.ndarray,
    sr: int,
    f_lo: float | None = None,
    f_hi: float | None = None,
    order_lo: int = 4,
    order_hi: int = 4,
    slope_exp: float = 0.0,
) -> np.ndarray:
    """Apply smooth frequency-domain shaping (bandpass + optional 1/f^slope_exp)."""
    n = x.shape[-1]
    spec = np.fft.rfft(x, axis=-1)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    mask = butter_band_mask(freqs, f_lo, f_hi, order_lo, order_hi)
    if slope_exp != 0.0:
        ref_f = f_lo if (f_lo and f_lo > 0.0) else 100.0
        safe_f = np.maximum(freqs, 1.0)
        mask *= (ref_f / safe_f) ** slope_exp
        mask[0] = 0.0
    return np.fft.irfft(spec * mask, n=n, axis=-1)


def normalize_rms(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    rms = float(np.sqrt(np.mean(x * x)))
    return x / max(rms, eps)


def pan_gains(pan: float) -> tuple[float, float]:
    """Constant-power stereo pan gains for pan in [-1.0 (L), +1.0 (R)]."""
    p = max(-1.0, min(1.0, float(pan)))
    ang = (p + 1.0) * (math.pi * 0.25)
    return math.cos(ang), math.sin(ang)


def apply_phase_offset(x: np.ndarray, sr: int, degrees: float, f_lo: float, f_hi: float) -> np.ndarray:
    """Apply subtle constant phase shift within a band for wide sub envelopment."""
    n = x.shape[-1]
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    band = butter_band_mask(freqs, f_lo, f_hi, order_lo=2, order_hi=2)
    rad = math.radians(degrees) * band
    return np.fft.irfft(spec * np.exp(1j * rad), n=n)


def smooth_control(rng: np.random.Generator, n: int, sr: int, cutoff_hz: float) -> np.ndarray:
    """Generate a smooth random organic LFO normalized to [0, 1]."""
    raw = rng.standard_normal(n)
    low = fft_bandpass(raw, sr, f_lo=None, f_hi=cutoff_hz, order_hi=4)
    lo_v, hi_v = float(np.min(low)), float(np.max(low))
    if hi_v - lo_v < 1e-12:
        return np.full(n, 0.5, dtype=np.float64)
    return (low - lo_v) / (hi_v - lo_v)


def ola_time_varying_bandpass(
    x: np.ndarray,
    sr: int,
    fc_curve: np.ndarray,
    bw_ratio: float,
    guard_lo: float,
    guard_hi: float,
    win_len: int = 2048,
    hop: int = 512,
) -> np.ndarray:
    """Vectorized overlap-add time-varying smooth bandpass filter."""
    n = len(x)
    pad = win_len
    x_pad = np.pad(x, (pad, pad), mode="reflect")
    fc_pad = np.pad(fc_curve, (pad, pad), mode="edge")

    total_len = len(x_pad)
    n_frames = 1 + (total_len - win_len) // hop
    idx = np.arange(win_len)[None, :] + (np.arange(n_frames) * hop)[:, None]
    frames = x_pad[idx]

    # Periodic sqrt-Hann on analysis & synthesis gives exact unity COLA at 75% overlap.
    hann = 0.5 - 0.5 * np.cos(2.0 * math.pi * np.arange(win_len) / win_len)
    win = np.sqrt(hann)
    spec = np.fft.rfft(frames * win[None, :], axis=1)

    freqs = np.fft.rfftfreq(win_len, d=1.0 / sr)[None, :]
    centers = fc_pad[np.arange(n_frames) * hop + win_len // 2][:, None]
    f_lo = np.maximum(centers / bw_ratio, guard_lo)
    f_hi = np.minimum(centers * bw_ratio, guard_hi)

    safe_f = np.maximum(freqs, 1e-6)
    bp = 1.0 / np.sqrt(1.0 + (f_lo / safe_f) ** 6)
    bp /= np.sqrt(1.0 + (freqs / f_hi) ** 6)
    guard = butter_band_mask(freqs[0], guard_lo, guard_hi, order_lo=4, order_hi=4)[None, :]
    h = bp * guard
    h[:, 0] = 0.0

    # Parseval RMS normalization keeps loudness consistent as center frequency sweeps.
    h_rms = np.sqrt(np.mean(h * h, axis=1, keepdims=True))
    h /= np.maximum(h_rms, 1e-8)

    y_frames = np.fft.irfft(spec * h, n=win_len, axis=1) * win[None, :]

    out = np.zeros(total_len, dtype=np.float64)
    w_sum = np.zeros(total_len, dtype=np.float64)
    win_sq = win * win
    for i in range(n_frames):
        s = i * hop
        out[s : s + win_len] += y_frames[i]
        w_sum[s : s + win_len] += win_sq

    out /= np.maximum(w_sum, 1e-8)
    return out[pad : pad + n]


def synthesize_mesocyclone_sub(rng: np.random.Generator, n: int, sr: int, t: np.ndarray) -> np.ndarray:
    """Layer A: 22-75 Hz infrasonic mesocyclone barometric rumble & vortex swirl."""
    core = normalize_rms(fft_bandpass(rng.standard_normal(n), sr, 22.0, 72.0, 4, 4, slope_exp=0.45))
    side_l = normalize_rms(fft_bandpass(rng.standard_normal(n), sr, 24.0, 75.0, 4, 4, slope_exp=0.35))
    side_r = normalize_rms(fft_bandpass(rng.standard_normal(n), sr, 24.0, 75.0, 4, 4, slope_exp=0.35))

    # Subtle inter-channel phase shift (+18/-18 deg) + slow rotational pressure LFO.
    core_l = apply_phase_offset(core, sr, -18.0, 22.0, 75.0)
    core_r = apply_phase_offset(core, sr, +18.0, 22.0, 75.0)

    # Gradual ominous build across the 6s shot + slow barometric breathing.
    arc = 0.72 + 0.28 * np.sin(math.pi * np.clip(t / 6.0, 0.0, 1.0) * 0.85)
    swell_l = arc * (0.76 + 0.16 * np.sin(2.0 * math.pi * 0.23 * t + 0.4) + 0.08 * np.sin(2.0 * math.pi * 0.41 * t))
    swell_r = arc * (0.76 + 0.16 * np.sin(2.0 * math.pi * 0.23 * t + 0.95) + 0.08 * np.sin(2.0 * math.pi * 0.39 * t + 0.6))

    # Deep sub-harmonic vortex throb (29-42 Hz) adding oppressive physical weight.
    vortex = normalize_rms(fft_bandpass(rng.standard_normal(n), sr, 26.0, 46.0, 4, 4))
    vortex_env = 0.65 + 0.35 * smooth_control(rng, n, sr, 0.45)

    left = (0.70 * core_l + 0.24 * side_l + 0.32 * vortex * vortex_env) * swell_l
    right = (0.70 * core_r + 0.24 * side_r + 0.32 * vortex * vortex_env) * swell_r
    return np.stack([left, right], axis=1)


def synthesize_plains_inflow_wind(rng: np.random.Generator, n: int, sr: int, t: np.ndarray) -> np.ndarray:
    """Layer B: 120-1800 Hz Great Plains inflow gusts + grass rustle + subtle wire whistle."""
    # Organic gust velocity profile sweeping across the open highway.
    base_gust = smooth_control(rng, n, sr, 0.65)
    # Shape macro surges around ~1.5s, ~3.1s, ~4.7s for cinematic tension.
    macro = (
        0.52
        + 0.20 * np.exp(-0.5 * ((t - 1.55) / 0.65) ** 2)
        + 0.28 * np.exp(-0.5 * ((t - 3.15) / 0.80) ** 2)
        + 0.24 * np.exp(-0.5 * ((t - 4.75) / 0.70) ** 2)
    )
    gust_l = np.clip(0.30 + 0.45 * base_gust + 0.35 * (macro - 0.52), 0.15, 1.0)
    # Wind rushes slightly left-to-right into the storm's inflow (~160 ms travel lag).
    lag_samples = int(0.16 * sr)
    gust_r = np.roll(gust_l, lag_samples)
    gust_r[:lag_samples] = gust_l[0]

    # 1) Main inflow wind body (120-1200 Hz, center sweeps 210 -> 640 Hz with gusts).
    fc_l = 210.0 + 430.0 * (gust_l ** 1.2)
    fc_r = 210.0 + 430.0 * (gust_r ** 1.2)
    w_src_l = rng.standard_normal(n)
    w_src_r = 0.35 * w_src_l + math.sqrt(1.0 - 0.35 ** 2) * rng.standard_normal(n)

    body_l = normalize_rms(ola_time_varying_bandpass(w_src_l, sr, fc_l, bw_ratio=1.75, guard_lo=120.0, guard_hi=1350.0))
    body_r = normalize_rms(ola_time_varying_bandpass(w_src_r, sr, fc_r, bw_ratio=1.75, guard_lo=120.0, guard_hi=1350.0))
    body_l *= 0.45 + 0.75 * gust_l
    body_r *= 0.45 + 0.75 * gust_r

    # 2) Dry roadside grass / scrub turbulence (520-1800 Hz, nonlinear surge in gusts).
    g_fc_l = 680.0 + 620.0 * gust_l
    g_fc_r = 680.0 + 620.0 * gust_r
    grass_l = normalize_rms(
        ola_time_varying_bandpass(rng.standard_normal(n), sr, g_fc_l, bw_ratio=1.55, guard_lo=480.0, guard_hi=1800.0)
    )
    grass_r = normalize_rms(
        ola_time_varying_bandpass(rng.standard_normal(n), sr, g_fc_r, bw_ratio=1.55, guard_lo=480.0, guard_hi=1800.0)
    )
    grass_l *= 0.25 + 0.85 * (gust_l ** 1.65)
    grass_r *= 0.25 + 0.85 * (gust_r ** 1.65)

    # 3) Subtle roadside power-line Aeolian whistle (narrowband SSB turbulent noise).
    def aeolian_wire(f_base: float, f_span: float, gust_env: np.ndarray, bw_hz: float) -> np.ndarray:
        drift = smooth_control(rng, n, sr, 0.9) - 0.5
        f_inst = f_base + f_span * gust_env + 24.0 * drift
        phase = 2.0 * math.pi * np.cumsum(f_inst) / sr
        ni = normalize_rms(fft_bandpass(rng.standard_normal(n), sr, None, bw_hz, order_hi=3))
        nq = normalize_rms(fft_bandpass(rng.standard_normal(n), sr, None, bw_hz, order_hi=3))
        tone = ni * np.cos(phase) - nq * np.sin(phase)
        # Emerges gently only when wind gusts crest.
        crest = np.clip((gust_env - 0.36) / 0.64, 0.0, 1.0) ** 1.75
        return normalize_rms(fft_bandpass(tone, sr, 300.0, 1750.0, 3, 3)) * crest

    wire1 = aeolian_wire(430.0, 210.0, gust_l, bw_hz=14.0)
    wire2 = aeolian_wire(710.0, 280.0, gust_r, bw_hz=18.0)

    w1_l, w1_r = pan_gains(-0.22)  # Highway power line slightly left of viewer
    w2_l, w2_r = pan_gains(+0.12)

    left = 0.72 * body_l + 0.30 * grass_l + 0.075 * (w1_l * wire1 + 0.65 * w2_l * wire2)
    right = 0.66 * body_r + 0.30 * grass_r + 0.075 * (w1_r * wire1 + 0.65 * w2_r * wire2)
    return np.stack([left, right], axis=1)


def synthesize_distant_rain_curtain(rng: np.random.Generator, n: int, sr: int, t: np.ndarray) -> np.ndarray:
    """Layer C: 800-7500 Hz steady distant heavy rain shaft, gently panned right."""
    # Pink-to-brown spectral tilt (1/f^0.82) with distant air-absorption softening above 4.8 kHz.
    rain_l = normalize_rms(fft_bandpass(rng.standard_normal(n), sr, 820.0, 6800.0, 4, 3, slope_exp=0.82))
    rain_r = normalize_rms(fft_bandpass(rng.standard_normal(n), sr, 820.0, 6800.0, 4, 3, slope_exp=0.82))

    # Add fine velvety curtain density in 1.4-4.2 kHz (distant rain sheet roar).
    sheet_l = normalize_rms(fft_bandpass(rng.standard_normal(n), sr, 1300.0, 4400.0, 3, 3, slope_exp=0.55))
    sheet_r = normalize_rms(fft_bandpass(rng.standard_normal(n), sr, 1300.0, 4400.0, 3, 3, slope_exp=0.55))

    # Subtle downburst shimmer (~+-1.2 dB) so the rain shaft feels vast and alive.
    shimmer_l = 0.90 + 0.14 * smooth_control(rng, n, sr, 0.55) + 0.04 * np.sin(2.0 * math.pi * 0.18 * t)
    shimmer_r = 0.90 + 0.14 * smooth_control(rng, n, sr, 0.55) + 0.04 * np.sin(2.0 * math.pi * 0.21 * t + 1.1)

    bed_l = (0.76 * rain_l + 0.36 * sheet_l) * shimmer_l
    bed_r = (0.76 * rain_r + 0.36 * sheet_r) * shimmer_r

    # Match right-side main rain shaft with gentle right bias (~+2.5 dB on R) while staying wide.
    gl, gr = pan_gains(+0.18)
    return np.stack([bed_l * (gl * 1.414), bed_r * (gr * 1.414)], axis=1)


def _attack_decay_env(t: np.ndarray, t0: float, attack_s: float, decay_s: float) -> np.ndarray:
    """Smooth asymmetric exponential rise/fall envelope starting at t0."""
    dt = t - t0
    active = dt > 0.0
    env = np.zeros_like(t)
    d = dt[active]
    rise = 1.0 - np.exp(-d / max(attack_s, 1e-4))
    fall = np.exp(-d / max(decay_s, 1e-4))
    env[active] = rise * fall
    peak = float(np.max(env))
    if peak > 1e-12:
        env /= peak
    return env


def synthesize_intra_cloud_thunder(
    rng: np.random.Generator,
    n: int,
    sr: int,
    t: np.ndarray,
    cfg: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Layer D: Deep muffled rolling intra-cloud thunder synced to storm.json lightning.

    Returns (stereo_thunder, hero_duck_curve) where hero_duck_curve slightly dips
    ambiance during the massive frame-77+0.35s low-end thunder wave.
    """
    fps = float(cfg["fps"])
    storm_loc = cfg["storm"]["location"]
    storm_scale = float(cfg["storm"]["scale"])
    events = cfg["lightning"]

    max_watts = max(float(ev["watts"]) for ev in events)
    out = np.zeros((n, 2), dtype=np.float64)
    duck_curve = np.ones(n, dtype=np.float64)

    # Pre-build rich decorrelated band-limited thunder textures (sub, body, muffled crack).
    def make_stereo_band(f_lo: float, f_hi: float, slope: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
        a = normalize_rms(fft_bandpass(rng.standard_normal(n), sr, f_lo, f_hi, 4, 4, slope_exp=slope))
        b = normalize_rms(fft_bandpass(rng.standard_normal(n), sr, f_lo, f_hi, 4, 4, slope_exp=slope))
        return a, 0.45 * a + math.sqrt(1.0 - 0.45 ** 2) * b

    for idx, ev in enumerate(events):
        start_frame = int(ev["start"])
        pulses = [float(p) for p in ev["pulse"]]
        watts = float(ev["watts"])
        local = ev["local"]

        strength = (watts / max_watts) ** 0.72
        peak_offset = int(np.argmax(pulses))
        peak_frame = start_frame + peak_offset
        t_start = start_frame / fps
        t_peak = peak_frame / fps

        # Derive subtle right-biased stereo pan directly from 3D world lightning azimuth.
        wx = float(storm_loc[0]) + float(local[0]) * storm_scale
        wy = float(storm_loc[1]) + float(local[1]) * storm_scale
        azimuth = math.atan2(wx, max(wy, 1.0))
        pan = max(-0.5, min(0.5, azimuth / 1.15))
        gl, gr = pan_gains(pan)
        # Wide reverberant tail relaxes slightly toward center for cavernous sky envelopment.
        gl_tail, gr_tail = pan_gains(pan * 0.55)

        sub_l, sub_r = make_stereo_band(24.0, 68.0, slope=0.45)
        body_l, body_r = make_stereo_band(58.0, 210.0, slope=0.65)
        mid_l, mid_r = make_stereo_band(170.0, 520.0, slope=0.85)

        # Irregular undulating roll texture simulating multi-branch cloud echoes.
        roll_mod = 0.52 + 0.48 * smooth_control(rng, n, sr, 3.2)
        deep_mod = 0.62 + 0.38 * smooth_control(rng, n, sr, 1.8)

        # Immediate audiovisual feedback: muffled intra-cloud rumble locked to pulse strokes.
        env_sub = np.zeros(n, dtype=np.float64)
        env_body = np.zeros(n, dtype=np.float64)
        env_mid = np.zeros(n, dtype=np.float64)

        for k, amp in enumerate(pulses):
            if amp < 0.25:
                continue
            tk = (start_frame + k) / fps + 0.09
            env_sub += amp * _attack_decay_env(t, tk, 0.14, 1.35)
            env_body += amp * _attack_decay_env(t, tk, 0.08, 0.85)
            env_mid += (amp ** 1.3) * _attack_decay_env(t, tk, 0.04, 0.34)

        # Normalize per-event stroke sums cleanly, then add trailing rolling echo crests.
        for env_arr in (env_sub, env_body, env_mid):
            pk = float(np.max(env_arr))
            if pk > 1e-12:
                env_arr /= pk

        # Trailing intra-cloud rumble waves (continuous distant roll without muddying later flashes).
        env_sub = np.maximum(
            env_sub,
            0.76 * _attack_decay_env(t, t_peak + 0.18, 0.12, 1.05)
            + 0.38 * _attack_decay_env(t, t_peak + 0.58, 0.18, 0.85),
        )
        env_body = np.maximum(
            env_body,
            0.66 * _attack_decay_env(t, t_peak + 0.16, 0.08, 0.72)
            + 0.32 * _attack_decay_env(t, t_peak + 0.50, 0.12, 0.60),
        )

        # Clear, unmistakable rolling presence for all 3 lightning flashes (strongest on hero).
        event_gain = 0.96 * strength * (1.06 if idx == 2 else 1.0)
        ev_l = event_gain * (
            0.90 * sub_l * env_sub * deep_mod * gl_tail
            + 0.56 * body_l * env_body * roll_mod * gl
            + 0.24 * mid_l * env_mid * gl
        )
        ev_r = event_gain * (
            0.90 * sub_r * env_sub * deep_mod * gr_tail
            + 0.56 * body_r * env_body * roll_mod * gr
            + 0.24 * mid_r * env_mid * gr
        )
        out[:, 0] += ev_l
        out[:, 1] += ev_r

        # Strongest flash (frame 77): massive sub-bass rolling shockwave at t_peak + 0.35s!
        if abs(watts - max_watts) < 1e-3:
            t_hero = t_peak + 0.35

            hero_sub_l, hero_sub_r = make_stereo_band(22.0, 58.0, slope=0.35)
            hero_low_l, hero_low_r = make_stereo_band(48.0, 145.0, slope=0.60)
            hero_dark_l, hero_dark_r = make_stereo_band(120.0, 340.0, slope=0.80)

            # Primary slam hits immediately at t_hero (3.558s), then rolls & decays before flash #3.
            e_sub = (
                1.00 * _attack_decay_env(t, t_hero, 0.032, 0.72)
                + 0.44 * _attack_decay_env(t, t_hero + 0.34, 0.075, 0.68)
                + 0.24 * _attack_decay_env(t, t_hero + 0.74, 0.11, 0.55)
            )
            e_low = (
                1.00 * _attack_decay_env(t, t_hero, 0.024, 0.54)
                + 0.46 * _attack_decay_env(t, t_hero + 0.29, 0.060, 0.52)
                + 0.24 * _attack_decay_env(t, t_hero + 0.66, 0.095, 0.48)
            )
            e_dark = (
                1.00 * _attack_decay_env(t, t_hero, 0.018, 0.28)
                + 0.38 * _attack_decay_env(t, t_hero + 0.26, 0.045, 0.26)
            )
            e_sub /= max(float(np.max(e_sub)), 1e-12)
            e_low /= max(float(np.max(e_low)), 1e-12)
            e_dark /= max(float(np.max(e_dark)), 1e-12)

            # Tactile downward pitch-swept seismic pressure boom (56 Hz -> 26 Hz) buried under noise.
            dt_h = np.maximum(t - t_hero, 0.0)
            f_boom = 26.0 + 30.0 * np.exp(-dt_h / 0.22)
            boom_phase = 2.0 * math.pi * np.cumsum(f_boom * (t >= t_hero)) / sr
            boom = np.sin(boom_phase) * _attack_decay_env(t, t_hero, 0.025, 0.52)

            hero_roll = 0.62 + 0.38 * smooth_control(rng, n, sr, 2.8)

            # Onset slightly right-panned to match right rain shaft flash, tail widens across sky.
            out[:, 0] += 1.65 * (
                0.88 * hero_sub_l * e_sub * gl_tail
                + 0.34 * boom * gl_tail
                + 0.74 * hero_low_l * e_low * hero_roll * gl
                + 0.32 * hero_dark_l * e_dark * gl
            )
            out[:, 1] += 1.65 * (
                0.88 * hero_sub_r * e_sub * gr_tail
                + 0.34 * boom * gr_tail
                + 0.74 * hero_low_r * e_low * hero_roll * gr
                + 0.32 * hero_dark_r * e_dark * gr
            )

            # Subtle acoustic masking dip (~2 dB) on ambient wind/rain during peak thunder surge.
            duck_curve *= 1.0 - 0.22 * _attack_decay_env(t, t_hero, 0.035, 0.65)

    return out, duck_curve


def master_and_export(stereo: np.ndarray, sr: int, out_path: Path) -> dict:
    """Apply sub-20Hz safety filter, tanh soft limiting, -1.5 dBFS normalization, 80ms fades, and export WAV."""
    n = stereo.shape[0]

    # Clean sub-18Hz DC/infrasonic guard so headroom isn't wasted below audible range.
    cleaned = np.stack(
        [
            fft_bandpass(stereo[:, 0], sr, f_lo=19.0, f_hi=None, order_lo=4),
            fft_bandpass(stereo[:, 1], sr, f_lo=19.0, f_hi=None, order_lo=4),
        ],
        axis=1,
    )

    # Gentle bus soft-limiting (tanh): transparent on ambiance, warm cinema glue on thunder peaks.
    pre_peak = float(np.max(np.abs(cleaned)))
    if pre_peak > 1e-12:
        cleaned = cleaned / pre_peak
    drive = 1.45
    limited = np.tanh(cleaned * drive) / math.tanh(drive)

    # Peak normalize to exactly -1.5 dBFS.
    target_lin = 10.0 ** (TARGET_PEAK_DBFS / 20.0)
    peak = float(np.max(np.abs(limited)))
    mastered = limited * (target_lin / max(peak, 1e-12))

    # 80 ms raised-cosine fade-in / fade-out (C1-smooth, click-free).
    fade_n = round((FADE_MS / 1000.0) * sr)
    ramp = 0.5 * (1.0 - np.cos(math.pi * np.arange(fade_n, dtype=np.float64) / fade_n))
    mastered[:fade_n, :] *= ramp[:, None]
    mastered[-fade_n:, :] *= ramp[::-1, None]

    # Safety validation before writing.
    if not np.all(np.isfinite(mastered)):
        raise ValueError("Non-finite values (NaN/Inf) detected in mastered audio.")

    pcm = np.round(mastered * 32767.0).clip(-32767, 32767).astype("<i2")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    # Independent read-back verification from disk.
    with wave.open(str(out_path), "rb") as rf:
        ch = rf.getnchannels()
        sw = rf.getsampwidth()
        fr = rf.getframerate()
        nf = rf.getnframes()
        raw = rf.readframes(nf)

    rb = np.frombuffer(raw, dtype="<i2").reshape(-1, ch).astype(np.float64) / 32767.0
    rb_peak = float(np.max(np.abs(rb)))
    rb_rms = float(np.sqrt(np.mean(rb * rb)))
    peak_dbfs = 20.0 * math.log10(max(rb_peak, 1e-12))
    rms_dbfs = 20.0 * math.log10(max(rb_rms, 1e-12))
    clipped = int(np.sum(np.abs(np.frombuffer(raw, dtype="<i2")) >= 32767))
    nan_inf = int(np.sum(~np.isfinite(rb)))

    return {
        "path": str(out_path),
        "duration_s": nf / fr,
        "sample_rate": fr,
        "channels": ch,
        "sampwidth_bytes": sw,
        "n_samples": nf,
        "file_size_bytes": out_path.stat().st_size,
        "peak_dbfs": peak_dbfs,
        "rms_dbfs": rms_dbfs,
        "clipped_samples": clipped,
        "nan_inf_count": nan_inf,
    }


def main() -> None:
    with STORM_JSON.open("r", encoding="utf-8") as f:
        cfg = json.load(f)

    fps = int(cfg["fps"])
    frames = int(cfg["frames"])
    seed = int(cfg.get("seed", 417))
    duration = frames / fps
    n_samples = round(duration * SR)
    t = np.arange(n_samples, dtype=np.float64) / SR
    rng = np.random.default_rng(seed)

    layer_sub = synthesize_mesocyclone_sub(rng, n_samples, SR, t)
    layer_wind = synthesize_plains_inflow_wind(rng, n_samples, SR, t)
    layer_rain = synthesize_distant_rain_curtain(rng, n_samples, SR, t)
    layer_thunder, duck = synthesize_intra_cloud_thunder(rng, n_samples, SR, t, cfg)

    # Cinema soundstage mix balance: oppressive low weight, visceral plains wind,
    # velvety right-biased distant rain curtain, and towering intra-cloud thunder.
    mix = (
        0.24 * layer_sub
        + (0.21 * layer_wind + 0.14 * layer_rain) * duck[:, None]
        + 0.44 * layer_thunder
    )

    stats = master_and_export(mix, SR, OUT_WAV)

    print("=== StormEye_V2 Audio Synthesis Report ===")
    print(f"Output File  : {stats['path']}")
    print(f"Duration     : {stats['duration_s']:.3f} s ({stats['n_samples']} samples @ {fps} fps x {frames} f)")
    print(f"Format       : {stats['sample_rate']} Hz, {stats['channels']} ch, {stats['sampwidth_bytes'] * 8}-bit PCM")
    print(f"File Size    : {stats['file_size_bytes']:,} bytes ({stats['file_size_bytes'] / 1024:.1f} KiB)")
    print(f"Peak dBFS    : {stats['peak_dbfs']:.2f} dBFS")
    print(f"RMS dBFS     : {stats['rms_dbfs']:.2f} dBFS")
    print(f"NaN/Inf/Clip : nan_inf={stats['nan_inf_count']}, clipped={stats['clipped_samples']}")

    assert abs(stats["duration_s"] - 6.0) < 1e-6, f"Expected 6.000s, got {stats['duration_s']}"
    assert stats["sample_rate"] == 48000, f"Expected 48000 Hz, got {stats['sample_rate']}"
    assert stats["channels"] == 2, f"Expected 2 channels, got {stats['channels']}"
    assert -1.8 <= stats["peak_dbfs"] <= -1.2, f"Peak out of range: {stats['peak_dbfs']}"
    assert stats["nan_inf_count"] == 0, "Found NaN/Inf"
    assert stats["clipped_samples"] == 0, "Found clipped samples"
    print("Status       : ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
