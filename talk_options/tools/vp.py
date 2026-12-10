# Presenting mode at several viewports, compared with the 1920x1080 render.
# usage: uv run --with playwright --with pillow --with numpy python talk_options/tools/vp.py URL OUTDIR slide [slide ...]
import sys, os, numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright
URL, OUT, SLIDES = sys.argv[1], sys.argv[2], sys.argv[3:]
VPS = [(1920, 1080, 1), (960, 540, 2), (1280, 720, 1), (1440, 900, 1), (2560, 1440, 1)]
os.makedirs(OUT, exist_ok=True)
def norm(path, w, h):
    im = Image.open(path).convert("RGB"); W, H = im.size; k = min(W / 1920, H / 1080)   # crop the letterbox, back to 960x540
    cw, ch = round(1920 * k), round(1080 * k); x, y = (W - cw) // 2, (H - ch) // 2
    return np.asarray(im.crop((x, y, x + cw, y + ch)).resize((960, 540), Image.LANCZOS), dtype=float)
with sync_playwright() as p:
    b = p.chromium.launch(executable_path="/usr/bin/chromium", args=["--headless=new"])
    for sl in SLIDES:
        ref = None
        for (w, h, d) in VPS:
            pg = b.new_page(viewport={"width": w, "height": h}, device_scale_factor=d)
            errs = []; pg.on("console", lambda m: errs.append(m.text) if m.type == "error" else None); pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(URL + "#talk/" + sl); pg.wait_for_timeout(2500); pg.keyboard.press("p"); pg.wait_for_timeout(5000)
            framed = pg.evaluate("!!document.querySelector('.t-stage iframe')")
            inner = pg.evaluate("(() => { const f = document.querySelector('.t-stage iframe'); const w = f ? f.contentWindow : window; return [w.innerWidth, w.innerHeight, w.location.hash] })()")
            path = f"{OUT}/{sl}-{w}x{h}.png"; pg.screenshot(path=path)
            a = norm(path, w, h)
            if ref is None: ref = a; diff = 0
            else: diff = np.abs(a - ref).mean()
            print(f"{sl:14s} {w}x{h}@{d} framed={framed} inner={inner} diff={diff:.2f} errs={errs}")
            pg.close()
    b.close()
