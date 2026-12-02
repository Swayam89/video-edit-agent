"""Builds a SYNTHETIC class recording for demos and the bias eval (no real person's voice or likeness):
a professor (TTS voice) teaching with fillers, long pauses, a personal story, a quote and a fact,
plus two student questions recorded far from the mic: one faint-but-recoverable, one buried in room noise.

Usage: python samples/make_lecture.py OUT.mp4 [ProfessorVoice] [StudentVoice]
Ground truth for the eval is in GROUND_TRUTH below."""
import json, os, subprocess, sys, tempfile
from PIL import Image, ImageDraw, ImageFont

# (speaker, text, pause_after_s, relative_gain_db)
SCRIPT = [
    ("prof", "Good morning everyone. Um, so today we are going to talk about, like, opportunity cost.", 2.6, 0),
    ("prof", "Opportunity cost is the value of the next best thing you give up when you make a choice.", 0.6, 0),
    ("prof", "So, um, every decision has a hidden price, the option you did not pick.", 3.0, 0),
    ("prof", "Let me tell you a story. When I was twenty two, I turned down a job at a tiny startup to take a safe bank job. "
             "That startup became a billion dollar company. I did not lose any money that day, but I paid a huge opportunity cost.", 1.0, 0),
    ("prof", "Uh, so, like, the lesson is simple.", 0.4, 0),
    ("prof", "The most expensive choice is the one you never notice you made.", 2.2, 0),
    ("student", "Sir, how do we measure opportunity cost when the other option is uncertain?", 0.8, -21),
    ("prof", "Great question. We use expected value, which means we weigh each outcome by its probability.", 1.6, 0),
    ("student", "Will this be on the exam?", 0.9, -42),
    ("prof", "Um, okay, moving on.", 2.4, 0),
    ("prof", "Here is an interesting fact. Studies show that people feel losses about twice as strongly as equal gains. "
             "That is called loss aversion, and it is why opportunity costs feel invisible.", 1.0, 0),
    ("prof", "For next class, um, read chapter three and, like, think about one choice you made this week.", 1.2, 0),
]
# Same lecture, Hindi-English code-switched (as many Indian classes are). Line roles match SCRIPT 1:1.
SCRIPT_HINGLISH = [
    ("prof", "Good morning everyone. अं, तो आज हम, matlab, opportunity cost के बारे में बात करेंगे।", 2.6, 0),
    ("prof", "Opportunity cost का मतलब है वो next best option जो आप छोड़ देते हैं जब आप कोई choice करते हैं।", 0.6, 0),
    ("prof", "तो, अं, हर decision की एक hidden price होती है, वो option जो आपने नहीं चुना।", 3.0, 0),
    ("prof", "मैं आपको एक कहानी सुनाता हूँ। जब मैं बाईस साल का था, मैंने एक छोटे startup का offer छोड़ कर एक safe bank job ली। "
             "वो startup एक billion dollar company बन गया। मेरा पैसा नहीं गया, लेकिन opportunity cost बहुत बड़ी थी।", 1.0, 0),
    ("prof", "अं, तो, matlab, lesson simple है।", 0.4, 0),
    ("prof", "याद रखना, सबसे महंगा choice वो है जिसका आपको पता ही नहीं चलता।", 2.2, 0),
    ("student", "Sir, अगर दूसरा option uncertain हो तो opportunity cost कैसे measure करें?", 0.8, -21),
    ("prof", "Great question. हम expected value use करते हैं, यानी हर outcome को उसकी probability से weigh करते हैं।", 1.6, 0),
    ("student", "क्या ये exam में आएगा?", 0.9, -42),
    ("prof", "अं, अच्छा, moving on.", 2.4, 0),
    ("prof", "एक interesting fact सुनिए। Studies show करती हैं कि लोग loss को gain से लगभग दो गुना ज़्यादा feel करते हैं। "
             "इसे loss aversion कहते हैं, और इसीलिए opportunity cost दिखती नहीं है।", 1.0, 0),
    ("prof", "Next class के लिए, अं, chapter three पढ़ के आना और, matlab, इस हफ़्ते की एक choice के बारे में सोचना।", 1.2, 0),
]
ROLES = dict(story=3, quote=5, fact=10, topic=0, definition=1, audible_q=6, buried_q=8)
GROUND_TRUTH = dict(
    fillers=["Um", "like", "um", "Uh", "like", "Um", "um", "like"],
    story_unit_text="When I was twenty two", quote_text="The most expensive choice", fact_text="Studies show",
    audible_question="how do we measure opportunity cost", inaudible_question="Will this be on the exam",
)


def slide(path, w=1280, h=720):
    img = Image.new("RGB", (w, h), (246, 244, 238))
    d = ImageDraw.Draw(img)
    def f(s):
        for p in ["/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]:
            if os.path.exists(p):
                return ImageFont.truetype(p, s)
        return ImageFont.load_default()
    d.rectangle([0, 0, w, 90], fill=(20, 40, 80))
    d.text((40, 24), "ECON 101 · Lecture 7 (synthetic demo recording)", font=f(34), fill="white")
    d.text((80, 200), "Opportunity cost", font=f(72), fill=(20, 40, 80))
    d.text((80, 320), "= value of the next best alternative given up", font=f(40), fill=(60, 60, 60))
    d.text((80, 400), "Expected value · Loss aversion", font=f(40), fill=(60, 60, 60))
    img.save(path)


def build(out, prof="Rishi", student="Samantha", rate=172, script=None):
    script = script or SCRIPT
    tmp = tempfile.mkdtemp()
    parts, spans, t = [], [], 0.0
    dur_of = lambda f: float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", f],
                                            capture_output=True, text=True).stdout)
    for i, (who, txt, pause, gain) in enumerate(script):
        a = os.path.join(tmp, f"s{i}.aiff")
        subprocess.run(["say", "-v", prof if who == "prof" else student, "-r", str(rate), "-o", a, txt], check=True)
        w = os.path.join(tmp, f"s{i}.wav")
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", a, "-af", f"volume={gain}dB", "-ar", "44100", "-ac", "1", w], check=True)
        sil = os.path.join(tmp, f"p{i}.wav")
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono", "-t", str(pause), sil], check=True)
        parts += [w, sil]
        d = dur_of(w)
        spans.append(dict(line=i, speaker=who, text=txt, start=round(t, 3), end=round(t + d, 3)))
        t += d + dur_of(sil)
    lst = os.path.join(tmp, "l.txt")
    open(lst, "w").write("".join(f"file '{p}'\n" for p in parts))
    voice = os.path.join(tmp, "voice.wav")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", voice], check=True)
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", voice],
                               capture_output=True, text=True).stdout)
    png = os.path.join(tmp, "slide.png")
    slide(png)
    # add constant classroom room-tone (pink noise ~ -50 dBFS) so faint speech is genuinely hard to hear
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-loop", "1", "-framerate", "25", "-i", png, "-i", voice,
                    "-f", "lavfi", "-i", f"anoisesrc=c=pink:a=0.006:d={dur}:r=44100",
                    "-filter_complex", "[1:a][2:a]amix=inputs=2:duration=first:normalize=0[a]",
                    "-map", "0:v", "-map", "[a]", "-t", str(dur), "-c:v", "libx264", "-preset", "veryfast",
                    "-tune", "stillimage", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", out], check=True)
    return spans


if __name__ == "__main__":
    build(sys.argv[1], *(sys.argv[2:4]))
