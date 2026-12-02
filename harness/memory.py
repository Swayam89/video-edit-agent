"""Memory: everything the agent decides is written to disk, so every render is reproducible and the
human's corrections carry over to the next job.
  runs/<id>/meta.json        input, consent, settings, status
  runs/<id>/transcript.json  ASR words with timestamps
  runs/<id>/plan.json        keep/drop decisions + reasons (+ which planner)
  runs/<id>/edl_v<N>.json    every EDL version the loop produced (cut points, fixes applied)
  runs/<id>/checks.json      every check result, per iteration
  runs/<id>/log.jsonl        step-by-step run log (what the UI streams)
  memory/prefs.json          long-term editor preferences learned from human overrides
"""
import json, os, time, uuid, hashlib, threading

ROOT = os.environ.get("DATA_DIR", os.path.join(os.path.dirname(os.path.dirname(__file__)), "runs"))
MEM = os.path.join(ROOT, "_memory")
_lock = threading.Lock()


def _jsonable(o):
    return o.item() if hasattr(o, "item") else str(o)


class Run:
    def __init__(self, rid=None):
        self.id = rid or time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        self.dir = os.path.join(ROOT, self.id)
        os.makedirs(os.path.join(self.dir, "out"), exist_ok=True)

    def path(self, *p):
        return os.path.join(self.dir, *p)

    def save(self, name, obj):
        with open(self.path(name), "w") as f:
            json.dump(obj, f, indent=2, default=_jsonable)
        return obj

    def load(self, name, default=None):
        try:
            with open(self.path(name)) as f:
                return json.load(f)
        except FileNotFoundError:
            return default

    def log(self, step, msg, **kw):
        rec = json.loads(json.dumps(dict(t=round(time.time(), 2), step=step, msg=msg, **kw), default=_jsonable))
        with _lock, open(self.path("log.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[{self.id}] {step}: {msg}", flush=True)

    def logs(self, since=0):
        try:
            with open(self.path("log.jsonl")) as f:
                lines = f.readlines()
        except FileNotFoundError:
            return []
        return [json.loads(x) for x in lines[since:]]

    def meta(self, **upd):
        m = self.load("meta.json", {}) or {}
        if upd:
            m.update(upd)
            self.save("meta.json", m)
        return m

    def next_edl_version(self):
        n = 1
        while os.path.exists(self.path(f"edl_v{n}.json")):
            n += 1
        return n


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_prefs():
    try:
        with open(os.path.join(MEM, "prefs.json")) as f:
            return json.load(f)
    except FileNotFoundError:
        return {"notes": [], "drop_fillers": True, "max_pause": 0.45, "music": False}


def save_prefs(p):
    os.makedirs(MEM, exist_ok=True)
    with open(os.path.join(MEM, "prefs.json"), "w") as f:
        json.dump(p, f, indent=2)
