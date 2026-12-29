# Charts, pictures and tables for report.html. All numbers come from the files in results/.
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "research/night"))
from make_reports import STYLE, code, dots, number, strip, table  # noqa: F401  (page() writes elsewhere, so it is not used)

from analyse import compare, load
from blocks import NAMES

ARM = {"none": "bez bloku", "fixed": "pevné top-haty", "morph": "naučená morfologie", "morph_conv": "morfologie + konvoluce (návrh)",
       "conv": "jen konvoluce", "none+skip": "cesta: jen obrázek", "conv+skip": "cesta: konvoluce", "morph_conv+skip": "cesta: morfologie + konvoluce",
       "blur_conv": "vyhlazení před top-hatem", "again": "jen druhý trénink", "error": "vybrané podle chyby (návrh)", "random": "dvě náhodné",
       "blur": "dvě rozostření", "all": "všech 15 operací"}
KIND = {"morph_conv": "best", "error": "best", "morph_conv+skip": "best", "blur_conv": "best", "none": "cnn", "conv": "cnn", "none+skip": "cnn",
        "conv+skip": "cnn", "again": "cnn", "blur": "cnn"}
SETTING = {(1, 16): "zamrzlý encoder, 16 obrázků", (1, 2048): "zamrzlý encoder, 2 048 obrázků", (0, 16): "doučovaný encoder, 16 obrázků",
           (0, 2048): "doučovaný encoder, 2 048 obrázků"}


def signed(v: float, digits: int = 3) -> str:
    return ("+" if v > 0 else "−" if v < 0 else "") + number(abs(v), digits)


def values(runs: dict, arm: str, setting: tuple, seeds=range(10)) -> list[float]:
    return [runs[(arm, *setting)][s]["dice"] for s in seeds if s in runs.get((arm, *setting), {})]


def chart(runs: dict, arms: list[str], setting: tuple, low: float, high: float, step: float = 0.01) -> str:
    rows = [(ARM[a], KIND.get(a, "choice"), values(runs, a, setting)) for a in arms]
    return f'<h3>{SETTING[setting].capitalize()}</h3><div class="chart">' + dots(rows, low, high, step, "Dice malých objektů na nových obrázcích", "vpravo je lepší") + "</div>"


def condition(runs: dict, proposal: str, others: list[str], settings: list[tuple]) -> str:
    """The first five seeds are the condition, all ten the check."""
    rows = []
    for setting in settings:
        for other in others:
            a, b = runs.get((proposal, *setting)), runs.get((other, *setting))
            if not a or not b:
                continue
            c = compare({s: a[s] for s in range(5)}, b)
            every = compare(a, b)
            rows.append([SETTING[setting], ARM[other], signed(c["mean"]), number(c["sd"]), f"{c['wins']} z {c['n']}", "ano" if c["passed"] else "ne",
                         f"{signed(every['mean'])} ({every['wins']} z {every['n']})"])
    return table(["Nastavení", "Proti čemu", "Rozdíl Dice", "Směr. odch. rozdílu", "Lepší ve startech", "Splněno", "Všechny starty"], rows, 2)


def numbers(runs: dict, arms: list[str], settings: list[tuple]) -> str:
    rows = []
    for setting in settings:
        for a in arms:
            v = values(runs, a, setting)
            if v:
                r = runs[(a, *setting)][0]
                rows.append([SETTING[setting], ARM[a], number(np.mean(v), 4), number(np.std(v, ddof=1), 4), len(v), f"{number(r['lr'])} / {number(r['block_lr'])}", r["parameters"]])
    return table(["Nastavení", "Rameno", "Dice", "Směr. odch.", "Startů", "lr / lr bloku", "Parametry bloku"], rows, 2)


def rgb(image: np.ndarray) -> np.ndarray:
    """Three channels of x', stretched together."""
    low, high = np.percentile(image, (0.5, 99.5))
    return ((image.transpose(1, 2, 0) - low) / (high - low) * 255).clip(0, 255)


def classes(mask: np.ndarray, truth: np.ndarray | None = None) -> np.ndarray:
    """Bright objects orange, dark ones blue; with the truth a missed pixel is red and a false one yellow."""
    out = np.full((*mask.shape, 3), 28.0)
    out[mask == 1], out[mask == 2] = (240, 150, 60), (80, 150, 240)
    if truth is not None:
        out[(truth > 0) & (mask != truth)] = (225, 45, 45)
        out[(truth == 0) & (mask > 0)] = (240, 225, 70)
    return out


def stretch(image: np.ndarray, top: float | None = None) -> np.ndarray:
    return (image / (top or np.percentile(image, 99.7))).clip(0, 1)


SCHEME = """<svg viewBox="0 0 860 250" role="img" aria-label="Schéma: obrázek, blok, předtrénovaná síť" style="min-width:700px">
<defs><marker id="m" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0L8,4L0,8z" fill="var(--soft)"/></marker></defs>
<g fill="none" stroke="var(--soft)" stroke-width="1.6" marker-end="url(#m)"><path d="M112,60H500"/><path d="M112,60C140,60 130,150 158,150"/><path d="M338,150H372"/>
<path d="M432,150C480,150 512,120 512,76"/><path d="M526,60H566"/><path d="M726,60H760"/></g>
<g fill="var(--card)" stroke="var(--rule)" stroke-width="1.5"><rect x="12" y="34" width="100" height="52" rx="7"/><rect x="160" y="112" width="178" height="118" rx="7" stroke="var(--c)"/>
<rect x="374" y="128" width="58" height="44" rx="7" stroke="var(--c)"/><circle cx="512" cy="60" r="14" style="fill:var(--card);fill-opacity:1"/><rect x="568" y="24" width="158" height="72" rx="7"/><rect x="762" y="34" width="88" height="52" rx="7"/></g>
<g text-anchor="middle"><text x="62" y="65">obrázek x</text><text x="249" y="136" font-weight="600">operace F(x) − x</text><text x="249" y="160">x − otevření</text><text x="249" y="180">uzavření − x</text>
<text x="249" y="200">gradient</text><text x="249" y="220">malá konvoluce</text><text x="403" y="155">× s</text><text x="512" y="65">+</text><text x="647" y="55" font-weight="600">předtrénovaná síť</text>
<text x="647" y="76">ResNet18 + decoder</text><text x="806" y="65">maska</text><text x="300" y="48">původní obrázek jde dál beze změny</text><text x="403" y="196">s = 0 na začátku</text><text x="600" y="130">x′ = x + s · op(x)</text></g></svg>"""


def save(title: str, body: str) -> None:
    text = (f'<!DOCTYPE html><html lang="cs"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
            f"<title>{title}</title><style>{STYLE}</style></head><body><main>{body}</main></body></html>")
    (HERE / "report.html").write_text(text)
    print("report.html", f"{len(text) / 1e6:.2f} MB")


def interpretation() -> list[dict]:
    return json.loads((HERE / "results/interpretation.json").read_text())
