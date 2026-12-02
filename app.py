"""ClassCut web app: upload -> agent plans -> human reviews & approves -> agent renders, checks, fixes.
Nothing is ever posted anywhere; outputs are only downloadable after a human approves."""
import os, shutil, threading, time
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel
from harness.memory import Run, ROOT
from harness import agent

app = FastAPI(title="ClassCut")
HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLE = os.path.join(HERE, "samples", "lecture_demo.mp4")
MAX_MB = float(os.environ.get("MAX_UPLOAD_MB", "4000"))
ALLOWED = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".mp3", ".m4a", ".wav", ".aac"}
WORK = threading.Semaphore(int(os.environ.get("WORKERS", "1")))  # heavy jobs run one at a time on small hosts


def _bg(fn, *a):
    def go():
        with WORK:
            fn(*a)
    threading.Thread(target=go, daemon=True).start()


@app.get("/", response_class=HTMLResponse)
def index():
    with open(os.path.join(HERE, "static", "index.html")) as f:
        return f.read()


FAVICON = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">
<stop offset="0" stop-color="#7c6cff"/><stop offset="1" stop-color="#2ee6d6"/></linearGradient></defs>
<rect width="64" height="64" rx="16" fill="url(#g)"/><rect x="14" y="18" width="36" height="28" rx="6" fill="none" stroke="#0b0c14" stroke-width="4"/>
<path d="M28 25v14l11-7z" fill="#0b0c14"/><path d="M10 50l44-36" stroke="#0b0c14" stroke-width="4" stroke-linecap="round" opacity=".9"/></svg>"""


@app.get("/favicon.svg")
@app.get("/favicon.ico")
def favicon():
    from fastapi.responses import Response
    return Response(FAVICON, media_type="image/svg+xml", headers={"Cache-Control": "public, max-age=86400"})


@app.get("/api/health")
def health():
    return dict(ok=True, planner="llm" if os.environ.get("ANTHROPIC_API_KEY") else "heuristic",
                sample=os.path.exists(SAMPLE))


@app.post("/api/runs")
async def create_run(consent: bool = Form(False), use_sample: bool = Form(False), lang: str = Form("auto"),
                     file: UploadFile | None = File(None)):
    run = Run()
    if use_sample:
        if not os.path.exists(SAMPLE):
            raise HTTPException(404, "Sample not available on this deployment.")
        shutil.copy(SAMPLE, run.path("upload.mp4"))
        name, up = "lecture_demo.mp4 (synthetic sample)", "upload.mp4"
    else:
        if file is None or not file.filename:
            raise HTTPException(400, "Choose a recording to upload, or use the sample.")
        ext = os.path.splitext(file.filename)[1].lower()
        if ext not in ALLOWED:
            raise HTTPException(400, f"Unsupported file type {ext}. Allowed: {', '.join(sorted(ALLOWED))}")
        up = "upload" + ext
        size = 0
        with open(run.path(up), "wb") as f:
            while chunk := await file.read(1 << 20):
                size += len(chunk)
                if size > MAX_MB * 1e6:
                    f.close(); shutil.rmtree(run.dir, ignore_errors=True)
                    raise HTTPException(413, f"File larger than {MAX_MB:.0f} MB.")
                f.write(chunk)
        name = file.filename
    run.meta(upload=up, original_name=name, status="queued", lang_mode=lang if lang in ("auto", "en", "hi-en") else "auto",
             consent=dict(basis="institutional access: class recordings are made with the institution's consent "
                                "and are only available to people it gives access to", at=time.time()))
    run.log("consent", "Recording provided through institutional access (sessions are recorded with consent).")
    run.log("queue", f"Received {name}. Queued for analysis.")
    _bg(agent.analyze, run, run.path(up))
    return dict(id=run.id)


def _get(rid):
    if not rid.replace("-", "").isalnum() or not os.path.isdir(os.path.join(ROOT, rid)):
        raise HTTPException(404, "No such run")
    return Run(rid)


def _progress(run, meta):
    a = meta.get("active") or None
    if not a:
        return None
    a = dict(a)
    if a.get("progress_file") and a.get("expected"):
        try:
            txt = open(run.path(a["progress_file"])).read()
            us = [int(x.split("=")[1]) for x in txt.splitlines() if x.startswith("out_time_us=") and x.split("=")[1].isdigit()]
            a["pct"] = round(min(1.0, (us[-1] / 1e6) / a["expected"]), 3) if us else 0.0
        except (OSError, ValueError, IndexError):
            a["pct"] = 0.0
    return a


@app.get("/api/runs/{rid}")
def get_run(rid: str, since: int = 0, full: int = 1):
    run = _get(rid)
    meta = run.meta()
    out = dict(meta=meta, logs=run.logs(since), progress=_progress(run, meta), results=run.load("results.json"))
    if meta.get("status") in ("queued", "analyzing"):
        out["partial"] = run.load("transcript_partial.json")
    if full:
        out.update(plan=run.load("plan.json"), units=run.load("units.json"),
                   words=(run.load("transcript.json") or {}).get("words"), jobs=run.load("jobs.json"),
                   acoustics=run.load("acoustics.json"))
    return out


@app.get("/api/runs/{rid}/estimate")
def estimate(rid: str, max_pause: float = 1.0, drop_fillers: int = 1):
    run = _get(rid)
    if not run.load("jobs.json"):
        raise HTTPException(409, "No plan yet")
    return agent.estimate(run, min(3.0, max(0.5, max_pause)), bool(drop_fillers))


@app.get("/api/runs/{rid}/waveform")
def waveform(rid: str):
    return _get(rid).load("waveform.json") or dict(duration=0, peaks=[])


class Override(BaseModel):
    unit: int
    keep: bool


@app.post("/api/runs/{rid}/override")
def override(rid: str, o: Override):
    run = _get(rid)
    if run.meta().get("status") != "awaiting_approval":
        raise HTTPException(409, "Edits are only possible while the plan is awaiting approval.")
    agent.human_override(run, o.unit, o.keep)
    return dict(ok=True)


class Approval(BaseModel):
    jobs: list[str]
    approver: str = ""
    music: bool = False
    frame: str = "fit"
    max_pause: float = 1.0
    drop_fillers: bool = True


@app.post("/api/runs/{rid}/approve")
def approve(rid: str, a: Approval):
    run = _get(rid)
    m = run.meta()
    if m.get("status") != "awaiting_approval":
        raise HTTPException(409, f"Run is '{m.get('status')}', not awaiting approval.")
    valid = {j["name"] for j in run.load("jobs.json")}
    jobs = [j for j in a.jobs if j in valid]
    if not jobs:
        raise HTTPException(400, "Select at least one output.")
    who = a.approver.strip()[:80] or "the reviewer in ClassCut Studio"
    run.meta(approval=dict(by=who, at=time.time(), jobs=jobs))
    run.log("approval", f"Approved by {who} for: {', '.join(jobs)}. Rendering starts; nothing is posted anywhere.")
    run.meta(status="queued_render")
    _bg(agent.produce, run, jobs, dict(music=a.music, frame=a.frame if a.frame in ("fit", "crop") else "fit",
                                       max_pause=min(3.0, max(0.5, a.max_pause)), drop_fillers=a.drop_fillers))
    return dict(ok=True)


@app.get("/api/runs/{rid}/source")
def source(rid: str):
    run = _get(rid)
    return FileResponse(run.path(run.meta()["upload"]))


@app.get("/api/runs/{rid}/out/{name}")
def output(rid: str, name: str, download: int = 0):
    run = _get(rid)
    if not run.meta().get("approval"):
        raise HTTPException(403, "Outputs are only available after a human approves the plan.")
    if not name.replace("_", "").replace(".mp4", "").isalnum():
        raise HTTPException(400, "bad name")
    p = run.path("out", name)
    if not os.path.exists(p):
        raise HTTPException(404, "Not rendered yet")
    return FileResponse(p, media_type="video/mp4", filename=name if download else None)
