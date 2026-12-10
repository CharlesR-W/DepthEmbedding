"""Round 6 mock-ups for the Coherent Sets slides (Choices 1-3). Same template trick as make_problem_mocks.py: the site
page with only the mocked slide in the Talk tab; CSS, JS and data load from the build through <base>, so the figures are
the deck's own code (talk_v2_sets.js reads data-src / data-layout from the figure element).
Run: python3 talk_options/round6/make_sets_mocks.py [base]   (default ../../build/r6_sets/)
"""
import pathlib, re, sys
BASE = sys.argv[1] if len(sys.argv) > 1 else "../../build/r6_sets/"
HERE = pathlib.Path(__file__).resolve().parent
TEMPLATE = (HERE.parent.parent / "site" / "index.html").read_text()
MOCK_CSS = """
<style>
.banner { display: none !important; }
.mock-tag { position: fixed; left: 12px; top: 6px; z-index: 50; font: 600 14px/1.3 var(--sans); color: var(--mute); background: var(--surface); border: 1px solid var(--line); border-radius: 8px; padding: 6px 10px; max-width: 46em; }
.mock-tag b { color: var(--fg); }
/* Choice 1 option b: the eigenvectors-to-sets picture as a strip above the depth bands */
#t-seba-supra.st-fold .st-fold-top .tfig-body svg.st-svg { max-height: 230px; }
#t-seba-supra.st-fold .st-fold-main .tfig-body svg.st-svg { max-height: calc(100vh - 470px); }
</style>
"""
fig = lambda name, **a: f'<figure class="tfig" data-tfig="{name}"' + "".join(f' data-{k}="{v}"' for k, v in a.items()) + '><div class="tfig-body"></div></figure>'

def page(title, tag, section, out):
    html = TEMPLATE.replace("<head>", f'<head>\n<base href="{BASE}">', 1).replace("</head>", MOCK_CSS + "</head>", 1)
    html = re.sub(r"<title>.*?</title>", f"<title>{title}</title>", html, count=1)
    for k in ["EMBEDDING", "CONTENT_PRIMER", "CONTENT_EXPERIMENTS", "CONTENT_METHOD", "BUILD_DATE"]:
        html = html.replace("{{" + k + "}}", "")
    html = html.replace("{{CONTENT_TALK}}", section)
    html = html.replace("<body", '<script>if (!location.hash) history.replaceState(null, "", "#talk");</script>\n<body', 1)
    html = html.replace("</body>", f'<div class="mock-tag">{tag}</div>\n</body>', 1)
    (HERE / out).write_text(html)
    print("wrote", HERE / out)

page("Choice 1, option b: Coherent Sets (three slides)",
     "<b>Choice 1 (how many Coherent Sets slides), option b:</b> three slides; “From Eigenvectors to Sets” folded in as a strip above the depth bands. Option a (four slides, the sets idea on its own slide) is in the deck.",
     f'''<section class="tslide st-fold" id="t-seba-supra" data-part="main">
  <h2>Coherent Sets Through Depth</h2>
  <div class="st-fold-top">{fig("seba-intro")}</div>
  <div class="st-fold-main">{fig("seba-supra")}</div>
</section>''', "t-seba-1b.html")

page("Choice 2, option b: t-seba-supra as one stream",
     "<b>Choice 2 (how to draw the sets through depth), option b:</b> one stream: the sets stacked at every layer, so the hand-off from early to late sets reads as one flow; numbers match the image rows. Option a (one row per set) is in the deck.",
     f'''<section class="tslide" id="t-seba-supra" data-part="main">
  <h2>Coherent Sets Through Depth</h2>
  {fig("seba-supra", layout="stream")}
</section>''', "t-seba-supra-2b.html")

page("Choice 3, option b: t-seba-supra at a quarter of the coupling",
     "<b>Choice 3 (which coupling the depth slide shows), option b:</b> t = t*/4, K = 16: narrower bands, and some sets live only in the middle layers (born and die inside the network). Option a (t = t*, the viewer's default; every set early or late) is in the deck.",
     f'''<section class="tslide" id="t-seba-supra" data-part="main">
  <h2>Coherent Sets Through Depth</h2>
  {fig("seba-supra", src="supra_sets_k16_q.json")}
</section>''', "t-seba-supra-3b.html")
