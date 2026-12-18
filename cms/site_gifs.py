"""The two layer-by-layer GIFs for the site's coupling report (site/xsite/gen_rep_coupling.py), redrawn from
figs.gif with plain layer names and the report's notation, then shrunk to animated WebP.
Run from the repo root:  uv run --with numpy --with scipy --with matplotlib --with pillow python cms/site_gifs.py"""
import os, sys, tempfile
from pathlib import Path
sys.path.insert(0, 'cms')
import figs
from PIL import Image

DEST = Path('site/assets/fig/coupling')
TITLE = {'e0': 'Supra-Laplacian at $t = t^*$ (the talk)',
         'e3b': 'Adjacent layers linked by their own walks, symmetric link $M_{l+1}^{1/2} M_l^{1/2}$'}
FILE = {'e0': 'supra.webp', 'e3b': 'adjacent_symmetric.webp'}


def main(width=1000):
    figs.SITES = ['stem'] + [f'residual block {i}' for i in range(1, 10)]
    assert len(figs.SITES) == len(__import__('lib').SITES)
    figs.CONS.update(TITLE)
    figs.NAME.update({'c10-s0': 'CIFAR-10, seed 0 (reference)', 'c10-s1': 'CIFAR-10, second seed', 'in32-s0': 'ImageNet 32 × 32',
                      'c100-s0': 'CIFAR-100', 'svhn-s0': 'SVHN', 'init-s0': 'untrained'})
    src = figs.OUT
    with tempfile.TemporaryDirectory() as tmp:
        for f in src.iterdir():                          # read from cms/out, write into tmp
            os.symlink(f.resolve(), Path(tmp) / f.name)
        figs.OUT = Path(tmp)
        for kind in TITLE:
            for f in (f'gif_{kind}.gif', f'gif_{kind}_first.png'):
                (Path(tmp) / f).unlink(missing_ok=True)
            figs.gif(kind)
            im = Image.open(Path(tmp) / f'gif_{kind}.gif')
            frames, durs = [], []
            for i in range(im.n_frames):
                im.seek(i); fr = im.convert('RGB')
                frames.append(fr.resize((width, round(fr.height * width / fr.width)), Image.LANCZOS)); durs.append(im.info['duration'])
            DEST.mkdir(parents=True, exist_ok=True)
            frames[0].save(DEST / FILE[kind], save_all=True, append_images=frames[1:], duration=durs, loop=0, quality=80, method=4)
            print('wrote', DEST / FILE[kind], (DEST / FILE[kind]).stat().st_size // 1024, 'KB')


if __name__ == '__main__':
    main()
