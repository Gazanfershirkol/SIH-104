"""VEYLIX Phase 1D - TRACK C: RTC CHANNEL-STRESS HARNESS (research-only).

Implements tests/research/rtc_channel_stress_harness_spec.md (design contract).
Rules enforced:
  - INPUT = DEV rows path-excluded from FINAL_TEST (Dev Kathbath m4a + LibriSeVoc
    *_gen.wav whose src speaker is NOT in the FINAL_TEST speaker set).
  - FINAL_TEST (locked, 2050) is NEVER transformed or touched.
  - No modification to RawGAT-ST weights / adapter. No new threshold (tau remains
    the Phase 2B research config 6.1036 -- reference only).
  - Every output row carries parent_sample_id + parent_sha256 + seed.
Outputs:
  - research/results/phase1d/rtc_stress.csv            (TSCV-style, spec columns)
  - research/results/phase1d/rtc_stress_cohort_manifest.csv
  - research/results/phase1d/rtc_stress_analysis.md
"""
from __future__ import annotations

import csv
import hashlib
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

PROJECT = Path(r"E:\Voice detection SIH")
MANIFEST = PROJECT / "research" / "data" / "calibration" / "manifest.csv"
OUT_DIR = PROJECT / "research" / "results" / "phase1d"
TMP = OUT_DIR / "rtc_stress" / "work"
LIBRI = Path(r"E:\LibriSeVoc\LibriSeVoc")

SEED = 20260923
SR = 16000
FFMPEG = None
for cand in [shutil.which("ffmpeg"),
             r"C:\Users\GAZANFER SHIRKOL\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg.Shared_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-9.0.1-full_build-shared\bin\ffmpeg.exe"]:
    if cand and Path(cand).exists():
        FFMPEG = cand
        break
assert FFMPEG, "ffmpeg not found"

# transformation grid (spec section 2)
AAC = [32, 64, 96, 128]
OPUS = [16, 24, 32, 48]
MP3 = [24, 48, 96]
PL = [2, 5, 10, 20]
JIT = [30, 60, 120, 250]
NOISE = [20, 12, 6]
REV = [0.3, 0.6, 1.0]
AGC = [6, 12]
ECHO = [40, 80]
NAC = False  # NAC is Track B; not part of RTC channel stress


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def ffmpeg_decode_to_wav(src: Path, out: Path, extra_args=None):
    cmd = [FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-i", str(src)]
    if extra_args:
        cmd += extra_args
    cmd += ["-ar", str(SR), "-ac", "1", "-c:a", "pcm_s16le", str(out)]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0 or not out.exists():
        raise RuntimeError(r"ffmpeg decode fail: " + r.stderr.decode(errors="replace")[:200])


def codec_roundtrip(src: Path, codec: str, bitrate: int) -> np.ndarray:
    enc = TMP / "src.wav"
    enc_dst = TMP / f"enc_{codec}.{codec}"
    out = TMP / f"dec_{codec}_{bitrate}.wav"
    ffmpeg_decode_to_wav(src, enc)  # uniform 16k pcm wav first
    ccodec = {"opus": "libopus", "aac": "aac", "mp3": "libmp3lame"}[codec]
    subprocess.run([FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-i", str(enc),
                    "-c:a", ccodec, "-b:a", f"{bitrate}k", str(enc_dst)], check=True)
    ffmpeg_decode_to_wav(enc_dst, out)
    return read_pcm16(out)


def read_pcm16(p: Path) -> np.ndarray:
    import wave
    with wave.open(str(p), "rb") as w:
        n = w.getnframes()
        raw = w.readframes(n)
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def write_pcm16(p: Path, y: np.ndarray):
    import wave
    y = (np.clip(y, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(y.tobytes())


def load_audio(src: Path) -> np.ndarray:
    w = TMP / "load.wav"
    ffmpeg_decode_to_wav(src, w)
    return read_pcm16(w)


def apply_packet_loss(y: np.ndarray, loss_pct: float, rng: random.Random, burst: float = 0.0):
    n = len(y)
    fr = int(0.020 * SR)
    nfr = n // fr
    keep = np.ones(nfr, dtype=bool)
    if burst > 0:
        pl = np.zeros(nfr, dtype=bool)
        k = 0
        while k < nfr:
            if rng.random() < rng.random() and rng.random() < 0.5:  # occasional burst start
                b = int(nfr * burst / 100.0)
                pl[k:k + b] = True
                k += b
            else:
                k += 1
        keep = ~pl
    else:
        for i in range(nfr):
            if rng.random() * 100 < loss_pct:
                keep[i] = False
    y2 = y.copy()
    for i in np.where(~keep)[0]:
        y2[i * fr:(i + 1) * fr] = 0.0
    return y2


def apply_jitter(y: np.ndarray, delay_ms: float, rng: random.Random):
    fr = int(0.020 * SR)
    n = len(y)
    nfr = n // fr
    idx = list(range(nfr))
    rng.shuffle(idx)
    # reorder within a sliding window proportional to delay, then sparse duplication (hold buffer)
    win = max(2, int(delay_ms / 20.0))
    for start in range(0, nfr - win, win):
        seg = idx[start:start + win]
        rng.shuffle(seg)
        idx[start:start + win] = seg
    out = np.zeros(n, dtype=np.float32)
    pos = 0
    for f in idx:
        blk = y[f * fr:(f + 1) * fr]
        if pos + len(blk) <= n:
            out[pos:pos + len(blk)] = blk
            pos += len(blk)
    return out, (n / SR) - (pos / SR)  # net duration change reported


def pink_noise(n: int, rng: np.random.Generator):
    white = rng.standard_normal(n)
    b = np.fft.rfft(white, n)
    freqs = np.fft.rfftfreq(n, 1.0 / SR)
    freqs[0] = 1e-6
    b *= 1.0 / np.sqrt(np.maximum(freqs, 1e-6))
    return np.fft.irfft(b, n)


def apply_noise(y: np.ndarray, snr_db: float, rng: np.random.Generator):
    n = len(y)
    noise = pink_noise(n, rng)
    noise /= (np.sqrt(np.mean(noise ** 2)) + 1e-12)
    pow_sig = np.mean(y ** 2) + 1e-12
    target_pow = pow_sig / (10.0 ** (snr_db / 10.0))
    return y + noise * np.sqrt(target_pow)


def apply_reverb(y: np.ndarray, rt60: float, rng):
    n = len(y)
    decay = rt60 * SR
    imp_len = min(n, int(decay))
    imp = rng.standard_normal(imp_len) * np.exp(-np.arange(imp_len) / (0.4 * decay))
    y2 = np.convolve(y, imp[: int(0.3 * decay)])
    n2 = min(n, len(y2))
    wet = y2[:n2]
    return y * 0.6 + wet * 0.4


def apply_agc(y: np.ndarray, gain_db: float, ratio: float = 2.0):
    g = 10.0 ** (gain_db / 20.0)
    yg = y * g
    peak = np.max(np.abs(yg)) + 1e-9
    if peak > 1.0:
        yg = yg / peak
    # 2:1 soft compression above -12 dBFS
    mask = np.abs(yg) > 0.25
    yg[mask] = np.sign(yg[mask]) * (0.25 + (np.abs(yg[mask]) - 0.25) / ratio)
    yg[mask] = np.clip(yg[mask], -1.0, 1.0)
    return yg.astype(np.float32)


def apply_echo(y: np.ndarray, delay_ms: float):
    d = int(delay_ms / 1000.0 * SR)
    out = y.copy()
    if d < len(y):
        out[d:] += 0.3 * y[:-d]
    return np.clip(out / 1.3, -1.0, 1.0).astype(np.float32)


def transforms_for(rng, y, src) -> list[dict]:
    out = []
    base = {"parent": src, "control": y}
    for b in AAC:
        for codec in ["aac"]:
            out.append({"transformation": f"codec_aac_{b}kbps", "codec": codec, "bitrate": b,
                        "packet_loss": "", "jitter": "", "noise_snr": "", "reverb_rt60": "",
                        "agc_gain": "", "agc_ratio": "", "echo_ms": "", "y": codec_roundtrip_full(src, codec, b)})
    for b in OPUS:
        out.append({"transformation": f"codec_opus_{b}kbps", "codec": "opus", "bitrate": b,
                    "packet_loss": "", "jitter": "", "noise_snr": "", "reverb_rt60": "",
                    "agc_gain": "", "agc_ratio": "", "echo_ms": "", "y": codec_roundtrip_full(src, "opus", b)})
    for b in MP3:
        out.append({"transformation": f"codec_mp3_{b}kbps", "codec": "mp3", "bitrate": b,
                    "packet_loss": "", "jitter": "", "noise_snr": "", "reverb_rt60": "",
                    "agc_gain": "", "agc_ratio": "", "echo_ms": "", "y": codec_roundtrip_full(src, "mp3", b)})
    grng = np.random.default_rng(SEED * 3)
    for pl in PL:
        yl = apply_packet_loss(y, pl, rng)
        out.append({"transformation": f"packet_loss_{pl}", "codec": "", "bitrate": "",
                    "packet_loss": pl, "jitter": "", "noise_snr": "", "reverb_rt60": "",
                    "agc_gain": "", "agc_ratio": "", "echo_ms": "", "y": yl})
    for jm in JIT:
        yj, _ = apply_jitter(y, jm, rng)
        out.append({"transformation": f"jitter_{jm}ms", "codec": "", "bitrate": "",
                    "packet_loss": "", "jitter": jm, "noise_snr": "", "reverb_rt60": "",
                    "agc_gain": "", "agc_ratio": "", "echo_ms": "", "y": yj})
    for snr in NOISE:
        out.append({"transformation": f"noise_snr_{snr}", "codec": "", "bitrate": "",
                    "packet_loss": "", "jitter": "", "noise_snr": snr, "reverb_rt60": "",
                    "agc_gain": "", "agc_ratio": "", "echo_ms": "", "y": apply_noise(y, snr, grng)})
    for rt in REV:
        out.append({"transformation": f"reverb_{rt}", "codec": "", "bitrate": "",
                    "packet_loss": "", "jitter": "", "noise_snr": "", "reverb_rt60": rt,
                    "agc_gain": "", "agc_ratio": "", "echo_ms": "", "y": apply_reverb(y, rt, grng)})
    for g in AGC:
        out.append({"transformation": f"agc_{g}db", "codec": "", "bitrate": "",
                    "packet_loss": "", "jitter": "", "noise_snr": "", "reverb_rt60": "",
                    "agc_gain": g, "agc_ratio": 2.0, "echo_ms": "", "y": apply_agc(y, g)})
    for ms in ECHO:
        out.append({"transformation": f"echo_{ms}ms", "codec": "", "bitrate": "",
                    "packet_loss": "", "jitter": "", "noise_snr": "", "reverb_rt60": "",
                    "agc_gain": "", "agc_ratio": "", "echo_ms": ms, "y": apply_echo(y, ms)})
    return out


def codec_roundtrip_full(src: Path, codec: str, bitrate: int):
    return codec_roundtrip(src, codec, bitrate)


def collect_parents():
    import re
    rows = list(csv.DictReader(open(MANIFEST, encoding="utf-8-sig")))
    fin = {r["speaker_id"].strip() for r in rows
           if r["split"] == "FINAL_TEST" and r["speaker_id"].strip()}
    langs = ["bengali", "hindi", "kannada", "tamil", "telugu", "odia"]
    rng = random.Random(SEED + 1)
    parents = []
    for ln in langs:
        pool = [r for r in rows if r["split"].startswith("DEV")
                and r.get("speaker_group", "").startswith("kathbath")
                and r["language"] == ln]
        rng.shuffle(pool)
        r = pool[0]
        parents.append({"sample": f"rtc_{ln}", "speaker": r["speaker_id"].strip(),
                        "lang": ln, "path": r["audio_path"],
                        "cohort": "dev_kathbath_pathdisjoint", "ind": "speaker_shared_with_final_test"})
    pat = re.compile(r"^(\d+)_")
    byspk = {}
    for fam in ["diffwave", "genforward", "univnet", "hifigan"]:
        d = LIBRI / fam
        if not d.is_dir():
            continue
        for p in d.glob("*_gen.wav"):
            m = pat.match(p.stem)
            if m and m.group(1) not in fin:
                byspk.setdefault(m.group(1), []).append(p)
    for spk in sorted(byspk)[:4]:
        parents.append({"sample": f"rtc_eng_{spk}", "speaker": spk, "lang": "english",
                        "path": str(byspk[spk][0]),
                        "cohort": "english_librisevoc_speakerdisjoint", "ind": "speaker_disjoint_verified"})
    return parents


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(PROJECT))
    sys.path.insert(0, str(PROJECT / "tests"))
    sys.path.insert(0, str(PROJECT / "tests" / "research"))
    from rawgat_st_adapter import RawGATAdapter

    adapter = RawGATAdapter().load()
    print("adapter:", adapter.model_path, "device:", adapter.device)

    parents = collect_parents()
    print("parents:", len(parents))

    cols = ["rtc_sample_id", "parent_sample_id", "parent_sha256", "label", "language", "split",
            "transformation", "codec", "bitrate", "packet_loss", "jitter", "noise_snr",
            "reverb_rt60", "agc_gain", "agc_ratio", "echo_ms", "seed", "rawgat_score",
            "rawgat_label_hint", "decode_ok", "error", "cohort", "independence"]
    all_rows = []
    cohort_manifest = []

    for pi, p in enumerate(parents, start=1):
        src = Path(p["path"])
        if not src.exists():
            continue
        parent_id = p["sample"]
        sha = sha256_file(src)
        cohort_manifest.append({"parent_sample_id": parent_id, "parent_sha256": sha,
                                "language": p["lang"], "cohort": p["cohort"], "independence": p["ind"],
                                "path": str(src)})
        rng = random.Random(SEED + pi)
        y = load_audio(src)
        ctrl_path = TMP / f"{parent_id}_none.wav"
        write_pcm16(ctrl_path, y)
        ctrl = adapter.predict_file(ctrl_path)["spoof_score"]

        def emit(tf, y, tag=None):
            wav = TMP / f"{parent_id}_{tf['transformation']}.wav"
            write_pcm16(wav, y)
            try:
                sc = adapter.predict_file(wav)["spoof_score"]
                ok = 1
                err = ""
            except Exception as e:
                sc = ""
                ok = 0
                err = str(e)[:80]
            all_rows.append({
                "rtc_sample_id": f"rtc_{pi:03d}_{tf['transformation'].replace('/', '_')}",
                "parent_sample_id": parent_id, "parent_sha256": sha, "label": "genuine",
                "language": p["lang"], "split": "DEV_CALIBRATION" if "dev_kathbath" in p["cohort"] else "DEV_LIBRISEVOC",
                "transformation": tf["transformation"], "codec": tf["codec"], "bitrate": tf["bitrate"],
                "packet_loss": tf["packet_loss"], "jitter": tf["jitter"], "noise_snr": tf["noise_snr"],
                "reverb_rt60": tf["reverb_rt60"], "agc_gain": tf["agc_gain"], "agc_ratio": tf["agc_ratio"],
                "echo_ms": tf["echo_ms"], "seed": SEED + pi,
                "rawgat_score": "" if sc == "" else round(float(sc), 6),
                "rawgat_label_hint": "" if sc == "" else ("spoof" if float(sc) > 6.1036 else "bonafide"),
                "decode_ok": ok, "error": err,
                "cohort": p["cohort"], "independence": p["ind"]})

        emit({"transformation": "none", "codec": "", "bitrate": "", "packet_loss": "",
              "jitter": "", "noise_snr": "", "reverb_rt60": "", "agc_gain": "", "agc_ratio": "",
              "echo_ms": ""}, y)
        for tf in transforms_for(rng, y, src):
            emit(tf, tf["y"])
        print(f"[{pi}/{len(parents)}] {parent_id} ({p['lang']}) control={ctrl:+.3f} done")

    with open(OUT_DIR / "rtc_stress.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(all_rows)
    with open(OUT_DIR / "rtc_stress_cohort_manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(cohort_manifest[0].keys()) if cohort_manifest else [])
        w.writeheader()
        w.writerows(cohort_manifest)
    print(f"\nWROTE rtc_stress.csv ({len(all_rows)} rows) + cohort manifest in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()