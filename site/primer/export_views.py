"""Export Primer assets from a served viewer (headless Chrome via playwright-cli)."""

from __future__ import annotations

import argparse
import gzip
import json
import os
import struct
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlencode, urlsplit

from PIL import Image

SITE = Path(__file__).resolve().parents[1]
SCRATCH = Path("/data/tmp/de-primer/export")
DEPTH_NETS = "r20s0.r32s0.r56s0.v16s0"
VIEWS = (
    ("depth-modes", "modes", DEPTH_NETS),
    ("depth-pca", "pca", DEPTH_NETS),
    ("depth-umap", "umap", DEPTH_NETS),
    ("data-modes", "modes", "r20s0.c100-s0.in32-s0.svhn-s0"),
    ("vitb-modes", "modes", "vitb-sup-deit.vitb-dino.vitb-mae.vitb-init"),
    ("arch-modes", "modes", "r50-sup-tv1.cnxt-t-sup.vitb-sup-deit.vits-sup-deit"),
)
N, Q = 2000, 32000
WIDTH, HEIGHT = 1440, 1000

BROWSER_JS = r"""
async page => {
  const config = CONFIG;
  const {url, hash, id, method, nets, dmode, n, q, dir, width, height, task} = config;
  await page.setViewportSize({width, height});
  // Give every hash a fresh document and fit. Changing fragments alone reuses state.
  await page.goto('about:blank');
  await page.goto(url, {waitUntil: 'domcontentloaded'});
  try {
    await page.waitForFunction(() => {
      const e = window.__emb;
      // applyParams sets lastHash after load, refit and the post-fit refresh finish.
      return e && e.lastHash === location.hash && !e.loading && !e.fitting && !e.exporting;
    }, null, {timeout: 120000});
  } catch (error) {
    const status = await page.locator('#emb-status').textContent({timeout: 2000}).catch(() => '');
    throw new Error(`Viewer did not finish at ${hash} (status: ${status}): ${error.message}`);
  }

  const result = await page.evaluate(async ({hash, id, method, nets, dmode, n, q, task}) => {
    const e = window.__emb;
    if (location.hash !== hash) throw new Error(`Expected link ${hash}; got ${location.hash}`);
    const status = document.querySelector('#emb-status');
    const settledStatus = status.textContent;
    await new Promise(resolve => setTimeout(resolve, 150));
    if (status.textContent !== settledStatus || e.loading || e.fitting || e.exporting)
      throw new Error(`Viewer status changed while settling: ${status.textContent}`);

    const legend = [...document.querySelectorAll('#emb-legend [data-key^="net:"]')];
    const shown = legend.map(b => b.dataset.key.slice(4));
    const panels = shown.map(id => e.panels.find(d => d.net.id === id));
    const missing = e.panels.filter(d => d.missing).map(d => [d.net.id, d.error || d.reason]);
    if (shown.length !== nets.length || shown.some((id, i) => id !== nets[i]) ||
        e.refD?.net.id !== nets[0] || e.st.method !== method || e.dm() !== method ||
        e.drawnDmode !== dmode || panels.some(d => !d?.P?.length || !d.map?.length ||
          (d.kind || 'modes') !== method) || legend.some(b => b.getAttribute('aria-pressed') !== 'true'))
      throw new Error(`Expected ${method}/${dmode}, ref ${nets[0]}, nets ${nets}; got ${e.dm()}/${e.drawnDmode}, `
        + `ref ${e.refD?.net.id}, nets ${shown}; missing ${JSON.stringify(missing)}; ${settledStatus}`);

    const {st, refD, scaleAll: scale} = e;
    const fixed = e.fixOn();
    if (e.N !== n || st.layout !== 'grid' || st.ocol !== 'net' || e.th() ||
        st.color !== 'class' || !fixed || !Number.isFinite(scale) || scale <= 0)
      throw new Error(`Unexpected plot state at ${hash}: ${JSON.stringify(st)}, N=${e.N}, scale=${scale}`);
    if (task === 'guide') {
      if (st.depth !== 9) throw new Error(`Expected depth 9; got ${st.depth}`);
      return null;
    }

    const residuals = Object.fromEntries(panels.map(d => [d.net.id, d === refD ? null : d.resid]));
    if (panels.some(d => d !== refD && !Number.isFinite(d.resid)))
      throw new Error(`Missing residual at ${hash}`);
    if (task === 'residuals') return {residuals};

    const La = refD.P.length, sites = refD.net.sites;
    const axes = e.axisNames().slice(0, 2), K = e.kD(), ref = refD.net.id;
    if (La !== sites.length || !axes.every(Boolean)) throw new Error(`Bad site or axis data at ${hash}`);
    const binary = new DataView(new ArrayBuffer(panels.length * La * n * 2 * 2));
    let offset = 0, clipped = 0;
    const saved = st.depth;
    let networks;
    try {
      networks = panels.map(d => {
        const {net, P} = d;
        const dis = d === refD ? [] : Array.from(d.dis);
        const map = Array.from(d.map);
        if (map.length !== La || (d !== refD && dis.length !== La) || P.length !== net.sites.length)
          throw new Error(`Bad metadata lengths for ${net.id} at ${hash}`);
        const b = [], pos = [];
        for (let a = 0; a < La; a++) {
          // The slider input handler writes st.depth before draw(), which calls frame().
          st.depth = a;
          const frame = e.frame(d);
          if (frame.scale !== scale || !Number.isFinite(frame.b) || frame.pts.length !== n * 3)
            throw new Error(`Bad frame for ${net.id} at depth ${a}`);
          b.push(frame.b);
          pos.push(e.siteName(d));
          for (let i = 0; i < n; i++) for (let axis = 0; axis < 2; axis++) {
            const value = Math.round(frame.pts[3 * i + axis] / scale * q);
            if (!Number.isFinite(value)) throw new Error(`Bad coordinate for ${net.id}, depth ${a}, probe ${i}`);
            if (value < -32768 || value > 32767) clipped++;
            binary.setInt16(offset, Math.max(-32768, Math.min(32767, value)), true);
            offset += 2;
          }
        }
        return {id: net.id, label: net.short || net.label, nsites: P.length,
                resid: residuals[net.id], dis, map, b, pos};
      });
    } finally {
      st.depth = saved;
    }
    // Send the binary as a download so large views do not pass through CLI stdout.
    window.__primerDownload = URL.createObjectURL(new Blob([binary.buffer]));
    return {metadata: {id, hash, method, K, ref, sites, n, q, scale, fixed, axes, nets: networks},
            residuals, clipped};
  }, config);

  if (task === 'coordinates') {
    const [download] = await Promise.all([
      page.waitForEvent('download', {timeout: 15000}),
      page.evaluate(() => {
        const link = Object.assign(document.createElement('a'), {href: window.__primerDownload, download: 'points.bin'});
        link.click();
      }),
    ]);
    await download.saveAs(`${dir}/${id}.bin`);
    await page.evaluate(() => URL.revokeObjectURL(window.__primerDownload));
  }
  if (task !== 'guide') return '@@JSON@@' + JSON.stringify(result) + '@@END@@';

  await page.evaluate(async () => {
    await document.fonts.ready;
    window.scrollTo(0, 0);
  });
  const boxes = {};
  for (const theme of ['dark', 'light']) {
    boxes[theme] = await page.evaluate(async theme => {
      document.documentElement.dataset.theme = theme;
      window.dispatchEvent(new CustomEvent('themechange', {detail: theme}));
      await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
      const regions = {
        play: '#emb-play, #emb-depth, #emb-ticks',
        toolbar: '.emb-bar',
        legend: '#emb-legend .emb-netleg',
        presets: '#emb-presets',
        picker: '#emb-nets',
        panel: '#emb-plots .emb-panel:first-child',
      };
      const w = innerWidth, h = innerHeight;
      return Object.fromEntries(Object.entries(regions).map(([name, selector]) => {
        const rects = [...document.querySelectorAll(selector)].map(el => el.getBoundingClientRect());
        if (!rects.length) throw new Error(`Guide region missing: ${selector}`);
        const x = Math.max(0, Math.min(...rects.map(r => r.left)));
        const y = Math.max(0, Math.min(...rects.map(r => r.top)));
        const right = Math.min(w, Math.max(...rects.map(r => r.right)));
        const bottom = Math.min(h, Math.max(...rects.map(r => r.bottom)));
        if (right <= x || bottom <= y) throw new Error(`Guide region outside viewport: ${selector}`);
        return [name, {x: x / w, y: y / h, w: (right - x) / w, h: (bottom - y) / h}];
      }));
    }, theme);
    await page.screenshot({path: `${dir}/viewer-${theme}.png`, fullPage: false, scale: 'css', animations: 'disabled'});
  }
  if (JSON.stringify(boxes.dark) !== JSON.stringify(boxes.light)) throw new Error('Guide boxes differ by theme');
  return '@@JSON@@' + JSON.stringify(boxes.dark) + '@@END@@';
}
"""


def deep_link(method, nets, **extra):
    query = dict(m=method, nets=nets, ref=nets.split(".")[0], lay="grid", oc="net", d3=0, color="class")
    return "#embedding?" + urlencode(query | extra)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def validate_binary(path, metadata, clipped):
    values = len(metadata["nets"]) * len(metadata["sites"]) * N * 2
    contents = gzip.decompress(path.read_bytes())
    if len(contents) != values * 2:
        raise ValueError(f"{path}: got {len(contents)} bytes, expected {values * 2}")
    saturated = sum(v in (-32768, 32767) for (v,) in struct.iter_unpack("<h", contents))
    if clipped > saturated or saturated / values > 0.005:
        raise ValueError(f"{path}: {clipped}/{values} clipped, {saturated}/{values} at int16 limits")
    return values, saturated


def export(base, out, scratch):
    cmd = ["playwright-cli", f"-s=primer-export-{os.getpid()}"]

    def run(*args, timeout=45, check=True):
        result = subprocess.run(cmd + list(args), cwd=scratch, capture_output=True, text=True, timeout=timeout)
        if check and result.returncode:
            raise RuntimeError(f"playwright-cli {args[0]} failed:\n{result.stdout[-3000:]}\n{result.stderr[-3000:]}")
        return result.stdout.strip()

    def browser(task, view_id, method, nets, **extra):
        fragment = deep_link(method, nets, **extra)
        config = dict(url=base + fragment, hash=fragment, id=view_id, method=method, nets=nets.split("."),
                      dmode=extra.get("dm", "dtw"), n=N, q=Q, dir=str(scratch), width=WIDTH, height=HEIGHT, task=task)
        output = run("run-code", BROWSER_JS.replace("CONFIG", json.dumps(config), 1), "--raw", timeout=200)
        try:
            data = json.loads(output)
        except ValueError as exc:
            raise RuntimeError(f"{view_id}: unexpected browser output: {output[-3000:]}") from exc
        if not isinstance(data, str) or not data.startswith("@@JSON@@") or not data.endswith("@@END@@"):
            raise RuntimeError(f"{view_id}: unexpected browser output: {output[-3000:]}")
        return json.loads(data[len("@@JSON@@"):-len("@@END@@")])

    summaries = {}
    try:
        run("open", "about:blank", "--browser=chrome")
        for view_id, method, nets in VIEWS:
            result = browser("coordinates", view_id, method, nets)
            metadata = result["metadata"]
            raw = (scratch / f"{view_id}.bin").read_bytes()
            gz_path = scratch / f"{view_id}.bin.gz"
            json_path = scratch / f"{view_id}.json"
            gz_path.write_bytes(gzip.compress(raw, mtime=0))
            write_json(json_path, metadata)
            count, saturated = validate_binary(gz_path, metadata, result["clipped"])
            residuals = result["residuals"]
            summaries[view_id] = residuals
            print(f"{view_id}: {'.'.join(residuals)} La={len(metadata['sites'])} "
                  f"JSON={json_path.stat().st_size:,} B gzip={gz_path.stat().st_size:,} B "
                  f"clipped={result['clipped']}/{count} ({result['clipped']/count:.4%}) "
                  f"limits={saturated} residuals={residuals}", flush=True)
        frac = browser("residuals", "fractional", "modes", DEPTH_NETS, dm="frac")["residuals"]
        checks = dict(default=summaries["depth-modes"], frac=frac, pca=summaries["depth-pca"], umap=summaries["depth-umap"])
        write_json(scratch / "checks.json", checks)
        print(f"checks.json: {json.dumps(checks)}", flush=True)
        guide = browser("guide", "guide", "modes", DEPTH_NETS, depth=9)
    finally:
        run("close", check=False)

    write_json(scratch / "viewer-guide.json", guide)
    for theme in ("dark", "light"):
        name = f"viewer-{theme}"
        with Image.open(scratch / f"{name}.png") as image:
            if image.size != (WIDTH, HEIGHT):
                raise ValueError(f"{name}: unexpected screenshot size {image.size}")
            path = scratch / f"{name}.webp"
            image.convert("RGB").save(path, quality=90, method=6)
        print(f"{path.name}: {path.stat().st_size:,} B")

    # Publish only after the entire capture and validation have succeeded.
    out.mkdir(parents=True, exist_ok=True)
    for name in [*(f"{view_id}{suffix}" for view_id, _, _ in VIEWS for suffix in (".json", ".bin.gz")), "checks.json"]:
        (out / name).write_bytes((scratch / name).read_bytes())
    for name in ("viewer-dark.webp", "viewer-light.webp", "viewer-guide.json"):
        (out.parent / name).write_bytes((scratch / name).read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8791/", help="served build directory URL")
    parser.add_argument("--out", type=Path, default=SITE / "assets/primer/views",
                        help="view output directory (guide files go in its parent)")
    args = parser.parse_args()
    base = args.base.rstrip("/") + "/"
    url = urlsplit(base)
    if url.scheme not in ("http", "https") or not url.hostname or url.query or url.fragment:
        parser.error("--base must be an HTTP(S) directory URL without query or fragment")
    SCRATCH.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="capture-", dir=SCRATCH) as scratch:
        export(base, args.out.resolve(), Path(scratch))


if __name__ == "__main__":
    main()
