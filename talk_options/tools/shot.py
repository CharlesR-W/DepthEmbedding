"""Screenshot talk slides at 1600x900.
usage: uv run --with playwright python talk_options/tools/shot.py <outdir> <base-url> [--wait MS] [--theme light|dark] id...
  base-url e.g. http://depthembedding-515c54.localhost:8771/build/site/index.html  (any build dir under the project works)
"""
import sys, pathlib
from playwright.sync_api import sync_playwright
a = sys.argv[1:]; out = pathlib.Path(a[0]); base = a[1]; ids = a[2:]; wait = 2500; theme = "dark"
if "--wait" in ids: i = ids.index("--wait"); wait = int(ids[i + 1]); del ids[i:i + 2]
if "--theme" in ids: i = ids.index("--theme"); theme = ids[i + 1]; del ids[i:i + 2]
out.mkdir(parents=True, exist_ok=True)
with sync_playwright() as p:
    b = p.chromium.launch(executable_path="/usr/bin/chromium", args=["--headless=new"])
    pg = b.new_page(viewport={"width": 1600, "height": 900}, color_scheme=theme)
    pg.add_init_script("try{localStorage.setItem('de-theme','%s')}catch(e){}" % theme)
    errs = []
    pg.on("console", lambda m: errs.append(m.text) if m.type == "error" else None)
    pg.on("pageerror", lambda e: errs.append(str(e)))
    for k, id in enumerate(ids):
        pg.goto(f"{base}#talk/{id}"); 
        if k == 0: pg.wait_for_timeout(1500)
        pg.evaluate("id => document.getElementById(id)?.scrollIntoView({block:'start'})", id)
        pg.wait_for_timeout(wait)
        pg.screenshot(path=str(out / f"{id}.png"))
    b.close()
    for e in dict.fromkeys(errs): print("console error:", e[:300])
