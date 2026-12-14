"""Synthesise the promo soundtrack (music bed + effects), timed to the scenes in promo.html.

Everything is generated here from sine waves and noise, so there are no third-party audio rights.
Usage:  python sound.py [out.wav]
"""
import sys
import wave

import numpy as np
from scipy.signal import butter, sosfilt

SR = 44100
DUR = 43.0
N = int(SR * DUR)
rng = np.random.default_rng(7)

# Scene starts, copied from S in promo.html.
SCENES = [0, 1.3, 2.7, 3.9, 5.1, 7.1, 8.7, 10.6, 11.9, 19.4, 22.8, 26.7, 30.5, 35.8, 39.6]


def t_axis(sec):
    return np.arange(int(SR * sec)) / SR


def env(n, a, r):
    """Attack / exponential release envelope, a and r in seconds."""
    t = np.arange(n) / SR
    e = np.minimum(1, t / max(a, 1e-4)) * np.exp(-np.maximum(0, t - a) / r)
    return e


def lp(x, hz):
    return sosfilt(butter(2, hz, "low", fs=SR, output="sos"), x)


def hp(x, hz):
    return sosfilt(butter(2, hz, "high", fs=SR, output="sos"), x)


def bp(x, lo, hi):
    return sosfilt(butter(2, [lo, hi], "band", fs=SR, output="sos"), x)


def add(buf, at, sig, gain=1.0):
    i = int(at * SR)
    j = min(len(buf), i + len(sig))
    if i < len(buf):
        buf[i:j] += sig[: j - i] * gain


def hz(note):
    return 440 * 2 ** ((note - 69) / 12)


# ---------------- music bed: modern tech, 120 BPM ----------------
music = np.zeros(N)
BPM = 120
beat = 60 / BPM
bar = beat * 4
GRID0 = SCENES[1]            # the beat starts with scene 2
END = SCENES[-1]             # and stops on the closing logo
# F#m - D - A - E, one bar each
ROOTS = [42, 38, 45, 40]
CHORDS = [[54, 57, 61, 64], [50, 54, 57, 62], [49, 52, 57, 61], [52, 56, 59, 64]]


def chord_at(t):
    return int(max(0, t - GRID0) // bar) % 4


def saw(f, tt, detune=(0.995, 1.0, 1.005)):
    out = np.zeros(len(tt))
    for d in detune:
        ph = (f * d * tt + rng.uniform()) % 1.0
        out += 2 * ph - 1
    return out / len(detune)


# drums
kt = t_axis(0.4)
kick = np.sin(2 * np.pi * (45 + 120 * np.exp(-kt * 35)) * kt) * env(len(kt), 0.001, 0.16)
kick += 0.4 * bp(rng.standard_normal(len(kt)), 2000, 6000) * env(len(kt), 0.0005, 0.004)
cn = int(SR * 0.25)
clap = bp(rng.standard_normal(cn), 900, 5000)
clap *= sum(env(cn, 0.001, 0.012) * (np.arange(cn) >= int(SR * d)) for d in (0, 0.011, 0.022)) + env(cn, 0.03, 0.09) * 0.6
hn = int(SR * 0.05)
hat = hp(rng.standard_normal(hn), 8000) * env(hn, 0.0005, 0.012)
ohat = hp(rng.standard_normal(int(SR * 0.2)), 7000) * env(int(SR * 0.2), 0.001, 0.07)

sidechain = np.ones(N)
demo = (SCENES[8], SCENES[9])          # the typing demo: drums thin out so clicks read
steps = int((END - GRID0) / (beat / 4))
for i in range(steps):
    t = GRID0 + i * beat / 4
    in_demo = demo[0] <= t < demo[1]
    if i % 4 == 0:
        if not in_demo:
            add(music, t, kick, 0.55)
        j = int(t * SR)
        k = min(N, j + int(SR * beat))
        sidechain[j:k] = np.minimum(sidechain[j:k], 0.35 + 0.65 * np.minimum(1, np.arange(k - j) / (SR * 0.22)))
    if i % 8 == 4 and not in_demo:
        add(music, t, clap, 0.22)
    if i % 4 == 2:
        add(music, t, ohat, 0.05)
    elif not in_demo:
        add(music, t, hat, 0.035 if i % 2 else 0.05)

# sub bass on the off-beats, following the root
for i in range(int((END - GRID0) / (beat / 2))):
    t = GRID0 + i * beat / 2
    if i % 2 == 0:
        continue
    tt = t_axis(beat / 2 * 0.9)
    f = hz(ROOTS[chord_at(t)])
    note = (np.sin(2 * np.pi * f * tt) + 0.5 * lp(saw(f, tt, (1.0,)), 400)) * env(len(tt), 0.005, 0.12)
    add(music, t, note, 0.22)

# pumping pad
padbuf = np.zeros(N)
t0 = GRID0
while t0 < END:
    sec = min(bar, END - t0) + 0.3
    tt = t_axis(sec)
    s = sum(saw(hz(n), tt) for n in CHORDS[chord_at(t0)])
    s *= np.minimum(1, tt / 0.05) * np.minimum(1, (sec - tt) / 0.3)
    add(padbuf, t0, s, 0.05)
    t0 += bar
padbuf = lp(padbuf, 1800)
music += padbuf * sidechain

# filtered pluck arpeggio, 16ths, filter opens over the piece
arp = np.zeros(N)
pattern = [0, 1, 2, 3, 2, 1, 3, 2]
for i in range(steps):
    t = GRID0 + i * beat / 4
    ch = CHORDS[chord_at(t)]
    tt = t_axis(0.18)
    f = hz(ch[pattern[i % 8] % 4] + 12)
    s = (saw(f, tt, (1.0,)) * 0.6 + np.sin(2 * np.pi * f * tt)) * env(len(tt), 0.002, 0.05)
    add(arp, t, s, 0.035 if i % 2 else 0.05)
# brighten gradually
half = N // 2
arp = np.concatenate([lp(arp[:half], 1500), lp(arp[half:], 3200)])
music += arp * sidechain

# riser into the closing logo
rs = 2.0
rn = int(SR * rs)
rise = np.zeros(rn)
noise = rng.standard_normal(rn)
for c in range(16):
    a2, b2 = c * rn // 16, (c + 1) * rn // 16
    f0 = 400 + 6000 * (c / 16) ** 2
    rise[a2:b2] = bp(noise[a2:b2], f0, f0 * 1.6)
add(music, END - rs, rise * np.linspace(0, 1, rn) ** 2, 0.18)

# closing chord, held over the logo
tt = t_axis(DUR - END)
final = sum(saw(hz(n), tt) for n in [54, 57, 61, 66]) + np.sin(2 * np.pi * hz(30) * tt)
final = lp(final * np.minimum(1, tt / 0.02) * np.exp(-tt / 1.8), 2500)
add(music, END, final, 0.07)

# ---------------- effects ----------------
fx = np.zeros(N)


def whoosh(sec=0.45, lo=300, hi=3000):
    n = int(SR * sec)
    noise = rng.standard_normal(n)
    sweep = np.linspace(0, 1, n)
    out = np.zeros(n)
    # sweep a band upwards in 8 chunks
    for c in range(8):
        a, b = c * n // 8, (c + 1) * n // 8
        f0 = lo + (hi - lo) * sweep[a]
        out[a:b] = bp(noise[a:b], f0, f0 * 1.8)
    return out * np.sin(np.pi * sweep) ** 2


def pop(f=900, sec=0.12):
    tt = t_axis(sec)
    return np.sin(2 * np.pi * f * tt * (1 + 0.4 * np.exp(-tt * 40))) * env(len(tt), 0.002, 0.03)


def click(sec=0.03):
    n = int(SR * sec)
    return bp(rng.standard_normal(n), 1800, 6000) * env(n, 0.0005, 0.006)


def chime(notes, sec=1.6, spread=0.06):
    out = np.zeros(int(SR * (sec + spread * len(notes))))
    for i, note in enumerate(notes):
        tt = t_axis(sec)
        f = hz(note)
        s = np.sin(2 * np.pi * f * tt) + 0.4 * np.sin(2 * np.pi * 2.76 * f * tt) * np.exp(-tt * 6)
        s *= env(len(tt), 0.003, 0.45)
        a = int(i * spread * SR)
        out[a:a + len(s)] += s
    return out


def impact(sec=1.4):
    tt = t_axis(sec)
    boom = np.sin(2 * np.pi * (40 + 60 * np.exp(-tt * 8)) * tt) * env(len(tt), 0.003, 0.45)
    air = lp(rng.standard_normal(len(tt)), 1200) * env(len(tt), 0.002, 0.25)
    return boom + 0.3 * air


add(fx, 0.0, impact(), 0.55)                      # «حقوقك»
for s in SCENES[1:]:
    add(fx, s - 0.25, whoosh(), 0.10)             # scene changes
for k in range(11):                                # documents popping in
    add(fx, 1.3 + k * 0.05 + 0.08, pop(700 + 40 * k, 0.08), 0.05)
add(fx, 2.7, pop(520, 0.18), 0.14)                 # «اسأل عنها بكلامك»
add(fx, 5.1 + 0.95, chime([74, 78, 81]), 0.10)     # logo
for k in range(14):                                # counter rising to 238
    add(fx, 7.1 + 1.1 * (1 - (1 - k / 14) ** 3), click(), 0.12)
for i in range(5):                                 # amendment timeline nodes
    add(fx, 8.7 + 0.3 + i * 0.24 + 0.15, pop(600 + 80 * i), 0.10)
add(fx, 10.6, pop(440, 0.25), 0.12)                # «وين تلقى جوابك؟»
q_len = 26                                         # typing the question
for c in range(q_len):
    add(fx, 11.9 + 0.3 + 2.0 * c / q_len + rng.uniform(-0.015, 0.015), click(), 0.16)
add(fx, 11.9 + 2.45, pop(300, 0.1), 0.25)          # send button
add(fx, 11.9 + 4.4, chime([69, 74, 78], 1.4), 0.08)  # answer appears
add(fx, 11.9 + 5.3, chime([86], 1.2), 0.08)        # article chip
for a in (0, 1.3, 2.6):                            # three steps
    add(fx, 22.8 + a, pop(820, 0.12), 0.12)
for i in range(3):                                 # orbit nodes
    add(fx, 26.7 + 0.3 + i * 0.18 + 0.15, pop(700 + 120 * i), 0.10)
for i in range(5):                                 # feature pills
    add(fx, 30.5 + i * 1.0, pop(900, 0.1), 0.10)
for i in range(4):                                 # sample answers
    add(fx, 35.8 + 0.4 + i * 0.45, whoosh(0.3, 800, 4000), 0.07)
add(fx, 39.6, impact(), 0.30)                      # closing logo
add(fx, 39.75, chime([62, 69, 74, 78, 81], 2.8, 0.09), 0.12)

# ---------------- mix ----------------
mix = music + fx
fade = np.ones(N)
fade[: int(0.05 * SR)] = np.linspace(0, 1, int(0.05 * SR))
fade[-int(1.5 * SR):] = np.linspace(1, 0, int(1.5 * SR))
mix *= fade
mix = np.tanh(mix * 1.2) / np.tanh(1.2)            # gentle limiter
mix *= 0.89 / np.max(np.abs(mix))
# light stereo width: delay a copy by 12 ms on the right
right = np.concatenate([np.zeros(int(0.012 * SR)), mix])[:N] * 0.35 + mix * 0.65
left = mix
stereo = (np.stack([left, right], 1) * 32767).astype(np.int16)

out = sys.argv[1] if len(sys.argv) > 1 else "soundtrack.wav"
with wave.open(out, "wb") as w:
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes(stereo.tobytes())
print("wrote", out)
