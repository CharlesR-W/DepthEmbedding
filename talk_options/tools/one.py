import sys
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    b = p.chromium.launch(executable_path="/usr/bin/chromium", args=["--headless=new"])
    for theme in ("dark","light"):
        pg = b.new_page(viewport={"width":1920,"height":1080}, color_scheme=theme)
        pg.add_init_script("try{localStorage.setItem('de-theme','%s')}catch(e){}" % theme)
        errs=[]; pg.on("console", lambda m: errs.append(m.text) if m.type=="error" else None); pg.on("pageerror", lambda e: errs.append(str(e)))
        pg.goto(sys.argv[1]+"#talk/"+sys.argv[2]); pg.wait_for_timeout(2500)
        if not pg.evaluate("document.body.classList.contains('t-present')"): pg.keyboard.press("p")
        pg.wait_for_timeout(2500)
        if len(sys.argv)>4: pg.click(sys.argv[4]); pg.wait_for_timeout(1500)
        pg.screenshot(path=f"{sys.argv[3]}-{theme}.png"); print(theme, errs)
