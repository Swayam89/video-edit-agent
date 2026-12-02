"""Records a real end-to-end run of ClassCut Studio (headless Chrome via Playwright): demo/raw.webm
plus demo/marks.json with the timestamp of each step, used by demo/edit_demo.py."""
import glob, json, os, time
from playwright.sync_api import sync_playwright

URL = os.environ.get("APP_URL", "http://localhost:7860")
OUT = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(OUT)
W, H = 1440, 900
marks, T0 = {}, None


def mark(k):
    marks[k] = round(time.time() - T0, 2)
    print(k, marks[k], flush=True)


def status_has(page, txt, timeout):
    page.wait_for_function(f"document.querySelector('#status span').textContent.includes({json.dumps(txt)})", timeout=timeout)


with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome", headless=True, args=["--autoplay-policy=no-user-gesture-required"])
    ctx = b.new_context(viewport={"width": W, "height": H}, record_video_dir=OUT, record_video_size={"width": W, "height": H})
    page = ctx.new_page()
    T0 = time.time()
    page.goto(URL); page.wait_for_timeout(2500); mark("intro")
    page.hover("#drop"); page.wait_for_timeout(700)
    page.click(".consent"); page.wait_for_timeout(700)
    page.hover("#useSample"); page.wait_for_timeout(400)
    page.click("#useSample"); mark("analyze_start")
    page.wait_for_function("location.hash.includes('run=')", timeout=60000)
    RID = page.evaluate("location.hash.split('run=')[1]")
    status_has(page, "awaiting", 300000)
    page.wait_for_timeout(2000); mark("plan_ready")
    # tour the plan: timeline, then the change feed filters
    page.hover("#track"); page.wait_for_timeout(1500)
    for k in ("boost", "remove", "reel", "filler", "all"):
        btn = page.query_selector(f'#filters button[data-k="{k}"]')
        if btn:
            btn.click(); page.wait_for_timeout(1700 if k != "all" else 800)
            if k == "boost":
                item = page.query_selector("#feed .ch")
                if item:
                    item.click(); page.wait_for_timeout(4500)   # jumps to and plays the faint question
                    page.evaluate("document.querySelector('#vid').pause()")
            mark(f"filter_{k}")
    page.click("#approver"); page.keyboard.type("Swayam Jain", delay=70); page.wait_for_timeout(500)
    page.click("#approve"); mark("approve")
    status_has(page, "done", 1200000)
    page.wait_for_timeout(2500); mark("render_done")
    run_dir = os.path.join(ROOT, "runs", RID)
    q_t = 30.0
    for f in sorted(glob.glob(os.path.join(run_dir, "edl_v*.json"))):
        e = json.load(open(f))
        if e["job"] == "clean_lecture":
            qs = [o["start"] for o in e["overlays"] if o["text"].startswith("Q:")]
            q_t = qs[0] - 0.3 if qs else q_t

    def show(tab, t, secs, key):
        page.click(f'#tabs .tab[data-src="{tab}"]'); page.wait_for_timeout(900)
        page.evaluate("t => {const v=document.querySelector('#vid'); v.muted=false; v.currentTime=t; v.play()}", t)
        mark(key); page.wait_for_timeout(int(secs * 1000))
        page.evaluate("document.querySelector('#vid').pause()")
    show("clean_lecture", q_t, 7.0, "out_clean")
    show("reel_1_story", 3.0, 7.0, "out_story")
    show("recap_60s", 0.5, 7.0, "out_recap")
    page.hover("#results"); page.wait_for_timeout(2500); mark("end")
    vid = page.video.path()
    ctx.close(); b.close()
    os.replace(vid, os.path.join(OUT, "raw.webm"))
    json.dump(dict(marks=marks, run_dir=run_dir, q_t=q_t), open(os.path.join(OUT, "marks.json"), "w"), indent=1)
    print("saved raw.webm", flush=True)
