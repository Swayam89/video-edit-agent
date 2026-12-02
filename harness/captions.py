"""Captions come ONLY from the ASR words (never LLM-written text), so the agent cannot put
words in a speaker's mouth. Words the ASR was unsure of are flagged for the human reviewer."""
import os
from PIL import Image, ImageDraw, ImageFont

FONT_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
    "/Library/Fonts/Arial Bold.ttf",
]


DEVANAGARI_FONTS = [
    "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
    "/System/Library/Fonts/Supplemental/ITFDevanagari.ttc",
    "/System/Library/Fonts/Kohinoor.ttc",
]


def _font(size, text=""):
    import re
    from PIL import features
    cands = (DEVANAGARI_FONTS + FONT_CANDIDATES) if re.search(r"[\u0900-\u097F]", text) else FONT_CANDIDATES
    engine = ImageFont.Layout.RAQM if features.check("raqm") else ImageFont.Layout.BASIC
    for p in cands:
        if os.path.exists(p):
            return ImageFont.truetype(p, size, layout_engine=engine)
    try:
        return ImageFont.load_default(size)
    except TypeError:
        return ImageFont.load_default()


def chunk_words(words, max_chars=24, max_words=4, max_gap=0.45):
    """Group timed words into caption phrases. words: [{w,start,end}] in OUTPUT time."""
    caps, cur = [], []

    def flush():
        if cur:
            text = " ".join(x["w"] for x in cur)
            if cur[0].get("spk") == "student":
                text = "Q: " + text
            caps.append(dict(start=cur[0]["start"], end=cur[-1]["end"], text=text, pos="bottom",
                             low_conf=any(x.get("low") for x in cur), speaker=cur[0].get("spk", "lecturer")))
            cur.clear()

    for w in words:
        if cur:
            gap = w["start"] - cur[-1]["end"]
            if (gap > max_gap or w.get("spk") != cur[-1].get("spk") or len(cur) >= max_words
                    or len(" ".join(x["w"] for x in cur) + " " + w["w"]) > max_chars
                    or cur[-1]["w"].rstrip()[-1:] in ".?!।"):
                flush()
        cur.append(w)
    flush()
    for i, c in enumerate(caps):
        # hold a caption until just before the next one so text does not flicker; never overlap
        nxt = caps[i + 1]["start"] if i + 1 < len(caps) else c["end"] + 0.25
        end = max(c["end"], c["start"] + 0.35)
        c["end"] = round(min(end, nxt - 0.01) if nxt - 0.01 > c["start"] else c["end"], 3)
        c["start"] = round(c["start"], 3)
    return caps


def _wrap(text, font, maxw, d):
    lines, cur = [], ""
    for word in text.split():
        t = (cur + " " + word).strip()
        if d.textlength(t, font=font) <= maxw or not cur:
            cur = t
        else:
            lines.append(cur); cur = word
    if cur:
        lines.append(cur)
    return "\n".join(lines)


def render_caption_pngs(captions, outdir, W, H):
    os.makedirs(outdir, exist_ok=True)
    paths = []
    for i, c in enumerate(captions):
        top = c.get("pos") == "top"
        font = _font(max(14, int(min(W, H * 0.75) * (0.045 if top else 0.062))), c["text"])
        d0 = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
        c = dict(c, text=_wrap(c["text"], font, W * 0.86, d0))
        d = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
        bbox = d.multiline_textbbox((0, 0), c["text"], font=font, stroke_width=3, align="center")
        tw, th = int(bbox[2] - bbox[0] + 1), int(bbox[3] - bbox[1] + 1)
        pad = 14
        img = Image.new("RGBA", (int(min(W, tw + 2 * pad)), int(th + 2 * pad)), (0, 0, 0, 0))
        dr = ImageDraw.Draw(img)
        bg = (20, 40, 80, 215) if top else (0, 0, 0, 120)
        fg = (255, 214, 102, 255) if c.get("speaker") == "student" else (255, 255, 255, 255)
        dr.rounded_rectangle([0, 0, img.width - 1, img.height - 1], 14, fill=bg)
        dr.multiline_text((pad - bbox[0], pad - bbox[1]), c["text"], font=font, fill=fg, align="center",
                          stroke_width=0 if top else 3, stroke_fill=(0, 0, 0, 255))
        p = os.path.join(outdir, f"ov_{W}x{H}_{i:04d}.png")
        img.save(p)
        paths.append(p)
    return paths


def _overlay_image(c, W, H):
    """One caption/title as an RGBA image (same look as render_caption_pngs)."""
    top = c.get("pos") == "top"
    font = _font(max(14, int(min(W, H * 0.75) * (0.045 if top else 0.062))), c["text"])
    d0 = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    text = _wrap(c["text"], font, W * 0.86, d0)
    bbox = d0.multiline_textbbox((0, 0), text, font=font, stroke_width=3, align="center")
    tw, th = int(bbox[2] - bbox[0] + 1), int(bbox[3] - bbox[1] + 1)
    pad = 14
    img = Image.new("RGBA", (int(min(W, tw + 2 * pad)), int(th + 2 * pad)), (0, 0, 0, 0))
    dr = ImageDraw.Draw(img)
    bg = (20, 40, 80, 215) if top else (0, 0, 0, 120)
    fg = (255, 214, 102, 255) if c.get("speaker") == "student" else (255, 255, 255, 255)
    dr.rounded_rectangle([0, 0, img.width - 1, img.height - 1], 14, fill=bg)
    dr.multiline_text((pad - bbox[0], pad - bbox[1]), text, font=font, fill=fg, align="center",
                      stroke_width=0 if top else 3, stroke_fill=(0, 0, 0, 255))
    return img


def compose_overlay_track(overlays, outdir, W, H, total):
    """Merge every caption and title into ONE transparent image sequence (ffmpeg concat list), so the
    renderer composites a single overlay layer instead of one per caption. Returns the list path."""
    os.makedirs(outdir, exist_ok=True)
    pts = sorted({0.0, round(total, 3)} | {round(min(max(o["start"], 0), total), 3) for o in overlays}
                 | {round(min(max(o["end"], 0), total), 3) for o in overlays})
    cache, imgs, lines = {}, {}, []
    for a, b in zip(pts, pts[1:]):
        if b - a < 0.001:
            continue
        active = tuple(i for i, o in enumerate(overlays) if o["start"] <= a + 1e-4 and o["end"] >= b - 1e-4)
        if active not in cache:
            canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            for i in active:
                o = overlays[i]
                im = imgs.get(i) or imgs.setdefault(i, _overlay_image(o, W, H))
                y = int(H * 0.06) if o.get("pos") == "top" else int(H * 0.72)
                canvas.alpha_composite(im, ((W - im.width) // 2, min(y, H - im.height)))
            p = os.path.join(outdir, f"track_{W}x{H}_{len(cache):05d}.png")
            canvas.save(p, optimize=False, compress_level=1)
            cache[active] = p
        lines.append(f"file '{cache[active]}'\nduration {b - a:.3f}\n")
    if not lines:
        return None
    lines.append(f"file '{cache[active]}'\n")  # concat demuxer: repeat the last frame
    lst = os.path.join(outdir, f"track_{W}x{H}.txt")
    with open(lst, "w") as f:
        f.write("".join(lines))
    return lst
