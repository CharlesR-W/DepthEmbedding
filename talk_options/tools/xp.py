import sys
from playwright.sync_api import sync_playwright
base=sys.argv[1]
with sync_playwright() as p:
    b = p.chromium.launch(executable_path="/usr/bin/chromium", args=["--headless=new"])
    for h in sys.argv[2:]:
        pg = b.new_page(viewport={"width":1440,"height":900})
        errs=[]; pg.on("console", lambda m: errs.append(m.text) if m.type=="error" else None); pg.on("pageerror", lambda e: errs.append(str(e)))
        pg.on("response", lambda r: errs.append(f"{r.status} {r.url}") if r.status>=400 else None)
        pg.goto(base+h); pg.wait_for_timeout(3500)
        pg.screenshot(path=f"{sys.argv[0]}.{h.strip('#').replace('/','_')}.png", full_page=True); print(h, pg.evaluate("document.body.innerText.length"), errs[:5]); pg.close()
