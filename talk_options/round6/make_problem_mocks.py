"""Round 6 mock-ups for t-motivation (Choice 1) and t-coarse (Choice 2).
Each page is the site template with only one slide in the Talk tab; CSS and JS load live from site/ through <base>,
so the figures are the deck's own code (talk_fig_motiv.js / talk_v2_coarse.js export the alternatives).
Run: python3 talk_options/round6/make_problem_mocks.py [base]   (base default ../../site/; e.g. ../../build/r6_problem/ to pin a build)
"""
import pathlib, re, sys
BASE = sys.argv[1] if len(sys.argv) > 1 else "../../site/"

HERE = pathlib.Path(__file__).resolve().parent
SITE = HERE.parent.parent / "site"
TEMPLATE = (SITE / "index.html").read_text()

X, Y, B = r"\textcolor{#9085e9}", r"\textcolor{#199e70}", r"\textcolor{#f59e5b}"
LHS = rf"I_{{\chi^2}}({X}{{X}};{Y}{{Y}}) - I_{{\chi^2}}\big({B}{{B(X)}};{Y}{{Y}}\big)"
RHS = rf"\sum_x \pi(x)\,\big\lVert {Y}{{\Phi(x)}} - {Y}{{\bar\Phi}}_{{{B}{{B(x)}}}} \big\rVert^2"
HYP = rf"<b>Theorem.</b> Let $({X}{{X}},{Y}{{Y}})$ be random variables on finite sets with joint law $p$, ${X}{{X}}\sim\pi$, and let $B$ be a partition of the values of ${X}{{X}}$. Then"
WHERE = rf"where ${Y}{{\Phi(x)}}=(\sigma_r u_r(x))_{{r\ge1}}$, with $\sigma_r, u_r$ the singular values and left singular functions of $g\mapsto\mathbb E[g({Y}{{Y}})\mid {X}{{X}}=\cdot\,]$, and $\bar\Phi_b=\mathbb E[\Phi(X)\mid B(X)=b]$."
COR = rf"<b>Corollary.</b> The optimal $k$-block coarse-graining is the $\pi$-weighted $k$-means partition of $\{{{Y}{{\Phi(x)}}\}}$."
DPI = rf"<span>Data processing inequality</span> $I({B}{{B(X)}};{Y}{{Y}}) \le I({X}{{X}};{Y}{{Y}})$<small>information bottleneck</small>"
HOW = '<details class="t-how"><summary>Precise statement</summary><p>As in the deck (unchanged).</p></details>'
fig = lambda name: f'<figure class="tfig" data-tfig="{name}"><div class="tfig-body"></div></figure>'

MOCK_CSS = """
<style>
.banner { display: none !important; }
.mock-tag { position: fixed; left: 12px; top: 6px; z-index: 50; font: 600 14px/1.3 var(--sans); color: var(--mute); background: var(--surface); border: 1px solid var(--line); border-radius: 8px; padding: 6px 10px; max-width: 46em; }
.mock-tag b { color: var(--fg); }
/* Choice 2 option b: theorem large and central under a strip */
#t-coarse.cg-optb .cg-strip-wrap { margin: 18px 0 6px; }
#t-coarse.cg-optb .cg-strip-wrap svg { width: 100%; max-height: 200px; }
#t-coarse.cg-optb .cg-thm { border-left: 0; border-top: 1.5px solid var(--line); padding: 18px 0 0; max-width: 1060px; margin: 0 auto; font-size: 23px; }
#t-coarse.cg-optb .cg-big { display: grid; grid-template-columns: auto auto; justify-content: center; column-gap: 14px; margin: 14px 0 6px; }
#t-coarse.cg-optb .cg-big .katex { font-size: 30px; }
#t-coarse.cg-optb .cg-big .cg-lab { text-align: center; margin: 2px 0 0; font-size: 18px; }
#t-coarse.cg-optb .cg-where { font-size: 19px; }
#t-coarse.cg-optb .cg-pair { display: grid; grid-template-columns: 1fr 1fr; column-gap: 40px; margin-top: 12px; }
#t-coarse.cg-optb .cg-pair .cg-it { margin-top: 0; border-top: 0; padding-top: 0; }
/* Choice 2 option c: the identity drawn; formula small beneath */
#t-coarse.cg-optc .cg-grid { grid-template-columns: minmax(0, 260px) 26px minmax(0, 320px) 26px minmax(0, 1fr); }
#t-coarse.cg-optc .cg-thm { border-left: 0; padding-left: 0; }
.talk #t-coarse.cg-optc .tfig-body svg.cg-phi { max-height: 440px; width: auto; max-width: 100%; display: block; }
#t-coarse.cg-optc .cg-small { font-size: 16px; color: var(--ink-2); margin-top: 6px; white-space: nowrap; }
#t-coarse.cg-optc .cg-small .katex { font-size: 1.05em; }
#t-coarse.cg-optc .cg-so { font-size: 17px; margin-top: 6px; }
#t-coarse.cg-optc .cg-it { font-size: 16px; margin-top: 8px; }
</style>
"""

def page(title, tag, section, out):
    html = TEMPLATE
    html = html.replace("<head>", f'<head>\n<base href="{BASE}">', 1)
    html = html.replace("</head>", MOCK_CSS + "</head>", 1)
    html = re.sub(r"<title>.*?</title>", f"<title>{title}</title>", html, count=1)
    for k in ["EMBEDDING", "CONTENT_PRIMER", "CONTENT_EXPERIMENTS", "CONTENT_METHOD", "BUILD_DATE"]:
        html = html.replace("{{" + k + "}}", "")
    html = html.replace("{{CONTENT_TALK}}", section)
    # open on the Talk tab without a hash in the link
    html = html.replace("<body", '<script>if (!location.hash) history.replaceState(null, "", "#talk");</script>\n<body', 1)
    html = html.replace("</body>", f'<div class="mock-tag">{tag}</div>\n</body>', 1)
    (HERE / out).write_text(html)
    print("wrote", HERE / out)

page("Choice 1, option b: t-motivation", "<b>Choice 1 (opening slide layout), option b:</b> the slide laid out along the section rail, one column per part of the talk. Option a (three columns, the talk as a vertical route) is in the deck.",
     f'''<section class="tslide" id="t-motivation" data-part="main">
  <h2>The Fundamental Problem of Interpretability</h2>
  {fig("motivation-b")}
</section>''', "t-motivation-1b.html")

page("Choice 2, option b: t-coarse", "<b>Choice 2 (how to show the coarse-graining theorem), option b:</b> the theorem large and central; why and lumping as a strip above. Option a (three stages left to right) is in the deck.",
     f'''<section class="tslide cg-optb" id="t-coarse" data-part="main">
  <h2>Coarse-Graining a Network</h2>
  <div class="cg-strip-wrap">{fig("coarse-strip")}</div>
  <div class="cg-thm">
    <p class="cg-h">What is the optimal coarse-graining?</p>
    <p>{HYP}</p>
    <div class="cg-big"><span>$\\displaystyle {LHS}$</span><span>$\\displaystyle = {RHS}$</span><p class="cg-lab">information lost</p><p class="cg-lab">within-block variance of <span class="cg-yc">Φ</span></p></div>
    <p class="cg-where">{WHERE}</p>
    <div class="cg-pair"><p class="cg-so">{COR}</p><p class="cg-it">{DPI}</p></div>
    {HOW}
  </div>
</section>''', "t-coarse-2b.html")

page("Choice 2, option c: t-coarse", "<b>Choice 2 (how to show the coarse-graining theorem), option c:</b> picture first: the identity drawn as points Φ(x), block means and within-block spread; the formula small beneath. Option a is in the deck.",
     f'''<section class="tslide cg-optc" id="t-coarse" data-part="main">
  <h2>Coarse-Graining a Network</h2>
  <div class="cg-grid">
    <div class="cg-col"><p class="cg-h">Why coarse-grain?</p>{fig("coarse-why")}</div>
    <span class="cg-to" aria-hidden="true"></span>
    <div class="cg-col"><p class="cg-h">Lump points into blocks</p>{fig("coarse-lump")}</div>
    <span class="cg-to" aria-hidden="true"></span>
    <div class="cg-thm">
      <p class="cg-h">What is the optimal coarse-graining?</p>
      {fig("coarse-phi")}
      <p class="cg-small">$I_{{\\chi^2}}(X;Y) - I_{{\\chi^2}}(B(X);Y) = \\sum_x \\pi(x)\\,\\lVert\\Phi(x)-\\bar\\Phi_{{B(x)}}\\rVert^2$</p>
      <p class="cg-so">{COR}</p>
      <p class="cg-it">{DPI}</p>
      {HOW}
    </div>
  </div>
</section>''', "t-coarse-2c.html")
