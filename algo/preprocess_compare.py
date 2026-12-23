"""Comparison of preprocessing of the IR images: CLAHE vs. black top-hat (removing uneven illumination).

  python algo/preprocess_compare.py                 # 3 images with the most uneven illumination
  python algo/preprocess_compare.py --names IR_Case_011.png IR_Case_020.png
  python algo/preprocess_compare.py --se 31 61 --clip 2.0 --tile 8
  python algo/preprocess_compare.py --methods orig clahe+bth61 nlm+clahe+bth61 frangi nlm+clahe+frangi

Output: preprocess_compare.png (or --out) and a table of metrics over all training images.
The other pictures in this folder:
  --out preprocess_combo.png    --methods orig clahe bth31 corr31 clahe+bth31 bth31+clahe
  --out preprocess_combo61.png  --methods orig clahe bth61 corr61 clahe+bth31 clahe+bth61
  --out preprocess_frangi.png   --methods orig clahe+bth61 nlm+clahe+bth61 bilat+clahe+bth61 frangi nlm+clahe+frangi

Methods
- CLAHE: local histogram equalization. Increases the contrast, but only reduces uneven illumination.
- black top-hat(SE): closing(img) - img. Closing with a large element fills the dark vessels -> estimate of the
  background; the difference keeps only dark structures narrower than the SE (bright vessels on black). The slowly
  changing illumination disappears, and with it most of the texture of the retina.
- background correction(SE): img - closing(img) + mean. The same estimate of the background, but the result still
  looks like the image (dark vessels, texture), only the illumination is evened.
- NLM / bilateral: denoising, reduces the grain of the background and keeps the edges of vessels.
- Frangi: vesselness from the Hessian matrix - reacts to an elongated shape, not only to darkness.

Metrics (computed with the vessel masks)
- CNR: |mean of background - mean of vessels| / std of background. Higher = vessels are easier to distinguish.
- unevenness: std of the background means in 8x8 blocks / (p99 - p1) of the whole image. Lower = more even.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parent.parent / "RAVIR Dataset" / "train"


# ---------------------------------------------------------------- methods
def clahe(img, clip=2.0, tile=8):
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(img)


def disk(k):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def black_tophat(img, k):
    return cv2.morphologyEx(img, cv2.MORPH_BLACKHAT, disk(k))


def background_correct(img, k):
    bg = cv2.morphologyEx(img, cv2.MORPH_CLOSE, disk(k)).astype(np.float32)
    out = img.astype(np.float32) - bg + bg.mean()
    return np.clip(out, 0, 255).astype(np.uint8)


def denoise_nlm(img, h=7):
    """Non-local means: averages similar patches around -> reduces the grain, keeps the edges of vessels."""
    return cv2.fastNlMeansDenoising(img, None, h=h, templateWindowSize=7, searchWindowSize=21)


def denoise_bilateral(img, sigma_color=25, sigma_space=5):
    return cv2.bilateralFilter(img, d=0, sigmaColor=sigma_color, sigmaSpace=sigma_space)


def frangi(img, sigmas=(1, 2, 3, 5, 8)):
    """Frangi vesselness: looks for elongated (tubular) dark structures with the Hessian matrix in several
    scales. Round spots and grain are reduced, because they are not elongated.
    sigmas ~ radius of the vessel; the widest vessels have ~31 px -> radius ~15, sigma ~8 is enough."""
    from skimage.filters import frangi as sk_frangi
    out = sk_frangi(img.astype(np.float32) / 255.0, sigmas=sigmas, black_ridges=True)
    return out.astype(np.float32)


def pipeline(spec, args):
    """Chain of steps separated by '+', e.g. "nlm+clahe+bth61"."""
    steps = []
    labels = []
    for s in spec.split("+"):
        if s == "orig":
            steps.append(lambda x: x); labels.append("original")
        elif s == "clahe":
            steps.append(lambda x: clahe(x, args.clip, args.tile)); labels.append("CLAHE")
        elif s == "nlm":
            steps.append(lambda x: denoise_nlm(x, args.nlm_h)); labels.append(f"NLM (h {args.nlm_h})")
        elif s == "bilat":
            steps.append(denoise_bilateral); labels.append("bilateral")
        elif s == "frangi":
            sig = tuple(args.frangi_sigmas)
            steps.append(lambda x: frangi(x, sig)); labels.append(f"Frangi σ≤{max(sig)}")
        elif s.startswith("bth"):
            k = int(s[3:]); steps.append(lambda x, k=k: black_tophat(x, k)); labels.append(f"black top-hat {k}")
        elif s.startswith("corr"):
            k = int(s[4:]); steps.append(lambda x, k=k: background_correct(x, k)); labels.append(f"background correction {k}")
        else:
            raise ValueError(f"unknown step '{s}' (orig, clahe, nlm, bilat, frangi, bthK, corrK)")

    def run(x):
        for f in steps:
            x = f(x)
        return x
    return " → ".join(labels), run


def methods(args):
    if args.methods:
        return [pipeline(s, args) for s in args.methods]
    m = [("original", lambda x: x), (f"CLAHE (clip {args.clip}, {args.tile}x{args.tile})",
                                     lambda x: clahe(x, args.clip, args.tile))]
    for k in args.se:
        m.append((f"black top-hat (SE {k})", lambda x, k=k: black_tophat(x, k)))
    m.append((f"background correction (SE {max(args.se)})", lambda x: background_correct(x, max(args.se))))
    if args.combo:
        # order CLAHE -> top-hat; the opposite order was worse (CLAHE amplifies the noise of the dark background)
        c = lambda x: clahe(x, args.clip, args.tile)  # noqa: E731
        for k in args.combo_se or [min(args.se)]:
            m.append((f"CLAHE → black top-hat (SE {k})", lambda x, k=k: black_tophat(c(x), k)))
    return m


# ---------------------------------------------------------------- metrics
def metrics(img, msk, blocks=8):
    img = img.astype(np.float32)
    vessel = msk > 0
    # background without the edges of vessels (there is a transition zone around them)
    bg = ~cv2.dilate(vessel.astype(np.uint8), disk(7)).astype(bool)
    cnr = abs(img[bg].mean() - img[vessel].mean()) / (img[bg].std() + 1e-6)

    h, w = img.shape
    bh, bw = h // blocks, w // blocks
    means = []
    for i in range(blocks):
        for j in range(blocks):
            sl = (slice(i * bh, (i + 1) * bh), slice(j * bw, (j + 1) * bw))
            b = bg[sl]
            if b.sum() > 0.2 * b.size:
                means.append(img[sl][b].mean())
    rng = np.percentile(img, 99) - np.percentile(img, 1) + 1e-6
    unevenness = float(np.std(means) / rng)
    return cnr, unevenness


# ---------------------------------------------------------------- figure
def stretch(x):
    """Percentile stretch only for the figure (black top-hat has small values)."""
    lo, hi = np.percentile(x, (1, 99.5))
    return np.clip((x.astype(np.float32) - lo) / (hi - lo + 1e-6) * 255, 0, 255).astype(np.uint8)


def load(name):
    return (cv2.imread(str(ROOT / "training_images" / name), 0),
            cv2.imread(str(ROOT / "training_masks" / name), 0))


def main(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = sorted(p.name for p in (ROOT / "training_images").glob("*.png"))
    meths = methods(args)

    # metrics over all images
    table = {t: [] for t, _ in meths}
    uneven_orig = {}
    for n in names:
        img, msk = load(n)
        for t, f in meths:
            table[t].append(metrics(f(img), msk))
        uneven_orig[n] = metrics(img, msk)[1]

    print(f"\nMetrics over {len(names)} training images (mean ± std)")
    print(f"{'method':44s} {'CNR ↑':>14s} {'unevenness ↓':>20s}")
    for t, _ in meths:
        a = np.array(table[t])
        print(f"{t:44s} {a[:, 0].mean():6.2f} ± {a[:, 0].std():4.2f}   {a[:, 1].mean():9.3f} ± {a[:, 1].std():.3f}")

    # figure
    show = args.names or sorted(uneven_orig, key=uneven_orig.get, reverse=True)[:3]
    fig, ax = plt.subplots(len(show), len(meths), figsize=(3.6 * len(meths), 3.8 * len(show)), squeeze=False)
    for r, n in enumerate(show):
        img, msk = load(n)
        for c, (t, f) in enumerate(meths):
            out = f(img)
            cnr, un = metrics(out, msk)
            # top-hat and Frangi have a small range of values -> stretch them for the figure
            last = t.split(" → ")[-1]
            disp = stretch(out) if ("top-hat" in last or last.startswith("Frangi")) else out
            ax[r, c].imshow(disp, cmap="gray", vmin=0, vmax=255)
            ax[r, c].set_title(f"{t}\nCNR {cnr:.2f} | uneven. {un:.3f}", fontsize=9)
            ax[r, c].axis("off")
        ax[r, 0].text(-0.04, 0.5, n.replace(".png", ""), transform=ax[r, 0].transAxes,
                      rotation=90, va="center", ha="right", fontsize=10)
    plt.tight_layout()
    out = Path(__file__).parent / args.out
    plt.savefig(out, dpi=90)
    print(f"\nsaved {out} | images: {', '.join(show)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--names", nargs="*", help="images to show (default: the 3 most uneven ones)")
    p.add_argument("--clip", type=float, default=2.0, help="CLAHE clip limit")
    p.add_argument("--tile", type=int, default=8, help="CLAHE grid of tiles")
    p.add_argument("--se", type=int, nargs="+", default=[31, 61], help="diameters of the round SE for black top-hat")
    p.add_argument("--combo", action="store_true", help="add the combination CLAHE -> black top-hat")
    p.add_argument("--combo-se", type=int, nargs="+", help="SE of the combination (default: the smallest of --se)")
    p.add_argument("--methods", nargs="+",
                   help="own chains of steps, e.g. orig clahe+bth61 nlm+clahe+bth61 frangi "
                        "(steps: orig, clahe, nlm, bilat, frangi, bthK, corrK); overrides --se/--combo")
    p.add_argument("--nlm-h", type=float, default=7, help="strength of the NLM denoising")
    p.add_argument("--frangi-sigmas", type=float, nargs="+", default=[1, 2, 3, 5, 8], help="scales of the Frangi filter")
    p.add_argument("--out", default="preprocess_compare.png")
    main(p.parse_args())
