"""Tool layer: thin, deterministic ffmpeg/ffprobe wrappers. The model never shells out itself;
it can only call these functions through the harness."""
import json, os, subprocess, re, shutil
import numpy as np

FFMPEG = os.environ.get("FFMPEG", shutil.which("ffmpeg") or "ffmpeg")
FFPROBE = os.environ.get("FFPROBE", shutil.which("ffprobe") or "ffprobe")

PLATFORMS = {
    # name: (width, height, max_seconds, note)
    "shorts_9x16": dict(w=720, h=1280, max_s=59.0, label="YouTube Shorts / Reels / TikTok (9:16)"),
    "youtube_16x9": dict(w=1280, h=720, max_s=3600.0, label="YouTube (16:9)"),
    "square_1x1": dict(w=720, h=720, max_s=90.0, label="Feed post (1:1)"),
}


class ToolError(RuntimeError):
    pass


_HW = None


def hw():
    """Hardware decode/encode if this machine has it (Apple VideoToolbox, NVIDIA NVENC), else software."""
    global _HW
    if _HW is None:
        enc = subprocess.run([FFMPEG, "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
        acc = subprocess.run([FFMPEG, "-hide_banner", "-hwaccels"], capture_output=True, text=True).stdout
        mode = os.environ.get("VIDEO_HW", "auto")
        if mode != "off" and "h264_videotoolbox" in enc:
            _HW = dict(dec=["-hwaccel", "videotoolbox"] if "videotoolbox" in acc else [],
                       enc=["-c:v", "h264_videotoolbox", "-b:v", "5M", "-allow_sw", "1"], name="videotoolbox")
        elif mode != "off" and "h264_nvenc" in enc and "cuda" in acc and shutil.which("nvidia-smi") and \
                subprocess.run(["nvidia-smi", "-L"], capture_output=True).returncode == 0:  # ffmpeg lists NVENC even without a GPU
            _HW = dict(dec=["-hwaccel", "cuda"], enc=["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "23"], name="nvenc")
        else:
            _HW = dict(dec=[], enc=None, name="cpu")
    return _HW


def run(cmd, timeout=900):
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if p.returncode != 0:
        raise ToolError(f"{cmd[0]} failed: {p.stderr[-1500:]}")
    return p


def probe(path):
    p = run([FFPROBE, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", path])
    j = json.loads(p.stdout)
    v = next((s for s in j["streams"] if s["codec_type"] == "video"), None)
    a = next((s for s in j["streams"] if s["codec_type"] == "audio"), None)
    return dict(
        duration=float(j["format"].get("duration", 0)),
        has_video=v is not None, has_audio=a is not None,
        width=int(v["width"]) if v else 0, height=int(v["height"]) if v else 0,
        fps=_fps(v) if v else 0,
    )


def _fps(v):
    try:
        n, d = v["avg_frame_rate"].split("/")
        return round(float(n) / float(d), 2)
    except Exception:
        return 0


def extract_audio_wav(src, dst, sr=16000):
    run([FFMPEG, "-y", "-v", "error", "-i", src, "-vn", "-ac", "1", "-ar", str(sr), dst])
    return dst


def load_pcm(path, sr=16000):
    p = subprocess.run([FFMPEG, "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"],
                       capture_output=True)
    if p.returncode != 0:
        raise ToolError(p.stderr.decode()[-500:])
    return np.frombuffer(p.stdout, dtype=np.int16).astype(np.float32) / 32768.0


def rms_frames(pcm, sr=16000, hop=0.01):
    n = int(sr * hop)
    k = len(pcm) // n
    if k == 0:
        return np.zeros(1)
    return np.sqrt((pcm[: k * n].reshape(k, n) ** 2).mean(axis=1) + 1e-12)


def snap_to_silence(rms, t, lo, hi, hop=0.01):
    """Return the time in [lo, hi] (seconds) with minimum energy, nearest t on ties."""
    a, b = max(0, int(lo / hop)), min(len(rms) - 1, int(hi / hop))
    if b <= a:
        return t
    seg = rms[a:b + 1]
    m = seg.min()
    cands = np.where(seg <= m * 1.05 + 1e-6)[0] + a
    best = min(cands, key=lambda i: abs(i * hop - t))
    return round(best * hop + hop / 2, 3)


def loudness_stats(path):
    """Peak (dBFS) and integrated loudness (LUFS) via ffmpeg ebur128 + volumedetect."""
    p = subprocess.run([FFMPEG, "-hide_banner", "-nostats", "-i", path, "-vn", "-af",
                        "ebur128=peak=true,volumedetect", "-f", "null", "-"], capture_output=True, text=True)
    txt = p.stderr
    I = re.findall(r"\bI:\s+(-?[\d.]+) LUFS", txt)
    tp = re.findall(r"Peak:\s+(-?[\d.]+) dBFS", txt)
    mv = re.findall(r"max_volume:\s+(-?[\d.]+) dB", txt)
    return dict(lufs=float(I[-1]) if I else None,
                true_peak=float(tp[-1]) if tp else (float(mv[-1]) if mv else None),
                max_volume=float(mv[-1]) if mv else None)


def make_music_bed(dst, seconds, seed=0):
    """Royalty-free-by-construction ambient pad synthesised from sine waves (no external music)."""
    roots = [220.0, 196.0, 174.61, 246.94]
    f = roots[seed % len(roots)]
    freqs = [f, f * 1.25, f * 1.5, f * 2]
    expr = "+".join(f"0.18*sin(2*PI*{x}*t)*(0.6+0.4*sin(2*PI*0.07*t+{i}))" for i, x in enumerate(freqs))
    run([FFMPEG, "-y", "-v", "error", "-f", "lavfi", "-i", f"aevalsrc={expr}:s=44100:d={seconds + 1}",
         "-af", "lowpass=f=1800,afade=t=in:d=2,afade=t=out:st=%.2f:d=2" % max(0, seconds - 2), dst])
    return dst


def render(src, segments, overlays, out, platform, caption_dir, focus=0.5, gain_db=0.0,
           music=None, music_db=-26.0, preview=False, has_video=True, ceiling_db=-1.5, frame="fit", progress_path=None):
    """Cut `segments` [{start,end,gain_db}] from src, join them, crop to the platform aspect, burn
    overlays (captions at the bottom, titles at the top) and normalise audio.

    overlays: [{start,end,text,pos:'bottom'|'top'}] in OUTPUT time, drawn as PNGs (no libass needed).
    Segments with gain_db > 0 (faint student questions) are denoised then boosted."""
    from .captions import render_caption_pngs
    P = PLATFORMS[platform]
    W, H = (P["w"], P["h"]) if not preview else (P["w"] // 4 * 2, P["h"] // 4 * 2)
    n = len(segments)
    fc = []
    single_pass = n > int(os.environ.get("SINGLE_PASS_ABOVE", "12"))
    if single_pass:
        # Long edits (a full lecture has hundreds of cuts): decode once at 25 fps and keep the planned
        # ranges with select/aselect, instead of one trim branch per cut (slow, memory-hungry).
        # Cut points already sit at the quietest 10 ms between words, so no per-cut fades are needed.
        keep = "+".join(f"between(t,{sg['start']:.3f},{sg['end']:.3f})" for sg in segments)
        boosts = [sg for sg in segments if sg.get("gain_db", 0) > 0]
        aboost = "".join(f"volume=enable='between(t,{sg['start']:.3f},{sg['end']:.3f})':volume={sg['gain_db']:.1f}dB,"
                         for sg in boosts)
        if boosts:
            aboost = "highpass=f=90," + aboost
        if has_video:
            fc.append(f"[0:v]fps=25,select='{keep}',setpts=N/25/TB[vc]")
        fc.append(f"[0:a]aresample=48000,{aboost}aselect='{keep}',asetpts=N/48000/TB[ac]")
    else:
        if has_video:
            for i, sg in enumerate(segments):
                fc.append(f"[0:v]trim=start={sg['start']:.3f}:end={sg['end']:.3f},setpts=PTS-STARTPTS[v{i}]")
        for i, sg in enumerate(segments):
            d = sg["end"] - sg["start"]
            fd = min(0.02, d / 4)
            boost = ""
            if sg.get("gain_db", 0) > 0:
                boost = f"highpass=f=120,afftdn=nf=-45,volume={sg['gain_db']:.1f}dB,"
            fc.append(f"[0:a]atrim=start={sg['start']:.3f}:end={sg['end']:.3f},asetpts=PTS-STARTPTS,{boost}"
                      f"afade=t=in:d={fd:.3f},afade=t=out:st={max(0, d - fd):.3f}:d={fd:.3f}[a{i}]")
    ar = W / H
    if has_video:
        if not single_pass:
            fc.append("".join(f"[v{i}][a{i}]" for i in range(n)) + f"concat=n={n}:v=1:a=1[vc][ac]")
        if frame == "crop":
            fc.append(f"[vc]crop='min(iw,ih*{ar:.6f})':'min(ih,iw/{ar:.6f})':"
                      f"'(iw-min(iw,ih*{ar:.6f}))*{focus:.3f}':'(ih-min(ih,iw/{ar:.6f}))/2',"
                      f"scale={W}:{H},setsar=1,fps=25,format=yuv420p[vb]")
        else:  # fit: whole frame (slides stay readable) over a blurred fill of the same footage
            fc.append(f"[vc]split[vbg][vfg]")
            w4, h4 = W // 8 * 2, H // 8 * 2  # blur at quarter size, then scale up: same look, ~1/16 the work
            fc.append(f"[vbg]scale={w4}:{h4}:force_original_aspect_ratio=increase,crop={w4}:{h4},boxblur=5:1,"
                      f"eq=brightness=-0.08,scale={W}:{H}[bgb]")
            fc.append(f"[vfg]scale={W}:{H}:force_original_aspect_ratio=decrease[fgs]")
            fc.append(f"[bgb][fgs]overlay=(W-w)/2:(H-h)/2,setsar=1,fps=25,format=yuv420p[vb]")
    else:
        if not single_pass:
            fc.append("".join(f"[a{i}]" for i in range(n)) + f"concat=n={n}:v=0:a=1[ac]")
        fc.append(f"color=c=0x101418:s={W}x{H}:r=25,format=yuv420p[vb]")
    inputs = [FFMPEG, "-y", "-v", "error", "-i", src]
    idx, last = 1, "vb"
    if overlays:
        # all captions/titles pre-composed into one transparent track -> a single overlay layer
        from .captions import compose_overlay_track
        total = sum(sg["end"] - sg["start"] for sg in segments)
        track = compose_overlay_track(overlays, caption_dir, W, H, total)
        if track:
            inputs += ["-f", "concat", "-safe", "0", "-i", track]
            fc.append(f"[{idx}:v]format=rgba[ovt]")
            fc.append(f"[{last}][ovt]overlay=0:0:eof_action=pass:repeatlast=0,format=yuv420p[o0]")
            last, idx = "o0", idx + 1
    if music:
        inputs += ["-i", music]
        fc.append(f"[ac]volume={gain_db:.2f}dB,asplit=2[voice][sc]")
        fc.append(f"[{idx}:a]volume={music_db}dB[m0]")
        fc.append("[m0][sc]sidechaincompress=threshold=0.03:ratio=8:attack=20:release=400[mduck]")
        fc.append("[voice][mduck]amix=inputs=2:duration=first:normalize=0[mix]")
        src_lbl = "mix"
    else:
        fc.append(f"[ac]volume={gain_db:.2f}dB[voice]")
        src_lbl = "voice"
    lim = 10 ** (ceiling_db / 20)
    fc.append(f"[{src_lbl}]loudnorm=I=-16:TP={ceiling_db - 0.5:.1f}:LRA=11,aresample=48000,alimiter=limit={lim:.3f}:level=false[aout]")
    script = out + ".filter.txt"
    with open(script, "w") as f:
        f.write(";\n".join(fc))
    h = hw()
    if h["dec"] and has_video:
        i = inputs.index("-i")  # hardware decode applies to the source (first input) only
        inputs[i:i] = h["dec"]
    venc = h["enc"] or ["-c:v", "libx264", "-preset", "ultrafast" if preview else "veryfast", "-crf", "30" if preview else "23"]
    cmd = inputs + ["-filter_complex", ";".join(fc), "-map", f"[{last}]", "-map", "[aout]"] + venc + [
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
                    "-movflags", "+faststart", "-shortest", out]
    if progress_path:
        cmd[1:1] = ["-progress", progress_path, "-nostats"]
    run(cmd, timeout=1800)
    return out


def waveform(rms, points=900):
    """Downsampled loudness envelope (0..1) for the UI timeline."""
    import numpy as np
    if len(rms) == 0:
        return []
    k = max(1, len(rms) // points)
    m = rms[: len(rms) // k * k].reshape(-1, k).max(axis=1)
    db = 20 * np.log10(np.maximum(m, 1e-5))
    v = np.clip((db + 60) / 60, 0, 1)
    return [round(float(x), 3) for x in v]
