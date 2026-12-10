# Screenshot the logo comparison sheet: uv run --with playwright python talk_options/round8/logo_shot.py [variants] [out.png]
import sys
from playwright.sync_api import sync_playwright

v = sys.argv[1] if len(sys.argv) > 1 else ""
out = sys.argv[2] if len(sys.argv) > 2 else "talk_options/round8/logo_options.png"
url = "http://depthembedding-515c54.localhost:8771/talk_options/round8/logo_options.html" + (f"?v={v}" if v else "")
with sync_playwright() as p:
    b = p.chromium.launch(executable_path="/usr/bin/chromium", args=["--headless=new"])
    pg = b.new_page(viewport={"width": 2100, "height": 900})
    errs = []
    pg.on("console", lambda m: errs.append(m.text) if m.type == "error" else None)
    pg.on("pageerror", lambda e: errs.append(str(e)))
    pg.goto(url)
    pg.wait_for_selector("body[data-ready]")
    pg.locator("#grid").screenshot(path=out)
    print("errors:", errs, "->", out)
    b.close()
