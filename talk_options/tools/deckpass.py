import sys, pathlib, re
from playwright.sync_api import sync_playwright
from PIL import Image
out = pathlib.Path(sys.argv[1]); base = sys.argv[2]
html = pathlib.Path('site/content/talk.html').read_text()
ids = re.findall(r'<section class="tslide[^"]*" id="([^"]+)"', html)
with sync_playwright() as p:
    b = p.chromium.launch(executable_path="/usr/bin/chromium", args=["--headless=new"])
    for theme in ("dark", "light"):
        d = out / theme; d.mkdir(parents=True, exist_ok=True)
        pg = b.new_page(viewport={"width": 1920, "height": 1080}, color_scheme=theme)
        pg.add_init_script("try{localStorage.setItem('de-theme','%s')}catch(e){}" % theme)
        errs = []
        pg.on("console", lambda m: errs.append(m.text + " @ " + (m.location or {}).get("url", "")) if m.type == "error" else None)
        pg.on("pageerror", lambda e: errs.append("PAGEERROR " + str(e)))
        pg.on("requestfailed", lambda r: errs.append("FAILED " + r.url))
        pg.on("response", lambda r: errs.append(f"{r.status} {r.url}") if r.status >= 400 else None)
        for k, id in enumerate(ids):
            pg.goto(f"{base}#talk/{id}")
            if k == 0: pg.wait_for_timeout(2000)
            if not pg.evaluate("document.body.classList.contains('t-present')"): pg.keyboard.press("p")
            pg.wait_for_timeout(2600)
            pg.screenshot(path=str(d / f"{k+1:02d}-{id}.png"))
        pg.close()
        for e in dict.fromkeys(errs): print(theme, "ERR:", e[:260])
        files = sorted(d.glob("*.png")); tw, th, cols = 640, 360, 3
        for s in range(0, len(files), 18):
            chunk = files[s:s+18]; rows = (len(chunk) + cols - 1) // cols
            sheet = Image.new("RGB", (tw*cols, th*rows), "black")
            for i, f in enumerate(chunk):
                sheet.paste(Image.open(f).convert("RGB").resize((tw, th), Image.LANCZOS), ((i % cols)*tw, (i // cols)*th))
            sheet.save(out / f"sheet-{theme}-{s//18+1}.png")
    b.close()
print(len(ids), "slides")
