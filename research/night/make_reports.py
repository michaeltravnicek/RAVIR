# Description:
# Common tools for the two morning reports: reading of the results, charts, pictures and the page itself.
# The texts are in report_prehled.py and report_podrobny.py. All numbers come from the files with results.
#
# Usage (from the project folder):
#   .venv/bin/python research/night/report_prehled.py
#   .venv/bin/python research/night/report_podrobny.py

import base64
import html
import json
import re
from pathlib import Path

import cv2
import numpy as np
import torch

NIGHT = Path(__file__).resolve().parent
ROOT = NIGHT.parent.parent
TOY = ROOT / "morph_inception"
SEEDS = range(5)
COLORS = {"erosion": (42, 120, 214), "dilation": (235, 104, 52), "convolution": (27, 175, 122)}

NAMES = {
    "plain": "obyčejná CNN (256 parametrů)", "plain_wide": "obyčejná CNN (1 378)", "plain_large": "obyčejná CNN (11 425)",
    "softmax": "původní výběr (SE se softmaxem)", "temperature": "teplota", "gumbel": "náhoda",
    "gumbel_balance": "náhoda + vyvažování", "smooth": "hladká morfologie", "statistics": "víc statistik",
    "temperature_gumbel_statistics": "teplota + náhoda + statistiky", "smooth_statistics": "hladká + statistiky",
    "local": "výběr z okolí 17×17", "smooth_statistics_local": "hladká + statistiky + okolí",
    "pixel": "výběr v pixelu", "smooth_pixel": "hladká + výběr v pixelu", "gated_conv": "výběr v pixelu, jen konvoluce",
    "block_choice": "velký blok s morfologií", "block_gated": "velký blok, jen konvoluce",
}


def load(task: str, variant: str) -> list[dict]:
    files = [TOY / f"results/ideas/{task}_{variant}_{seed}.pt" for seed in SEEDS]
    return [torch.load(file, map_location="cpu") for file in files if file.exists()]


def errors(task: str, variant: str) -> list[float]:
    return [run["error"] for run in load(task, variant)]


def ravir(pattern: str = "night_*") -> dict[str, list[dict]]:
    """Results of the RAVIR runs by arm, one entry per seed."""
    runs = {}
    for file in sorted((ROOT / "research/results").glob(pattern + ".json")):
        run = json.loads(file.read_text())
        runs.setdefault(run["args"]["arm"], []).append(run)
    return runs


def number(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def mean(values: list[float], digits: int = 3) -> str:
    return number(float(np.mean(values)), digits) if values else "zatím není"


# ---------------------------------------------------------------- charts and pictures

def dots(rows: list[tuple], low: float, high: float, step: float, unit: str, better: str, digits: int = 3,
         reference: tuple | None = None) -> str:
    """rows = (name, kind, values), kind is cnn, choice or best. One dot is one random start, the line is the average."""
    rows = [row for row in rows if row[2]]
    left, right, line, top = 250, 60, 28, 26
    width, height = 820, top + line * len(rows) + 40
    x = lambda v: left + (min(max(v, low), high) - low) / (high - low) * (width - left - right)
    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{unit}">']
    for tick in np.arange(low, high + step / 2, step):
        parts.append(f'<line x1="{x(tick):.1f}" x2="{x(tick):.1f}" y1="{top - 6}" y2="{height - 34}" class="grid"/>'
                     f'<text x="{x(tick):.1f}" y="{height - 18}" class="tick">{number(tick, 2)}</text>')
    if reference:
        value, name = reference
        parts.append(f'<line x1="{x(value):.1f}" x2="{x(value):.1f}" y1="{top - 6}" y2="{height - 34}" class="ref"/>'
                     f'<text x="{x(value):.1f}" y="{top - 11}" class="tick">{name}</text>')
    for i, (name, kind, values) in enumerate(rows):
        y = top + line * i + line / 2
        average = float(np.mean(values))
        parts.append(f'<text x="{left - 14}" y="{y + 4}" class="name">{html.escape(name)}</text>')
        for v in values:
            more = " (mimo graf)" if v > high or v < low else ""
            parts.append(f'<circle cx="{x(v):.1f}" cy="{y}" r="5.5" class="{kind}"><title>{number(v, 4)}{more}</title></circle>')
        parts.append(f'<line x1="{x(average):.1f}" x2="{x(average):.1f}" y1="{y - 10}" y2="{y + 10}" class="mean"/>'
                     f'<text x="{width - right + 10}" y="{y + 4}" class="value">{number(average, digits)}</text>')
    parts.append(f'<text x="{left}" y="{height - 2}" class="unit">{unit}, {better}</text></svg>')
    return "".join(parts)


def uri(image: np.ndarray) -> str:
    """Gray 0..1 or RGB 0..255 picture as a PNG inside the page, three times larger without smoothing."""
    if image.ndim == 2:
        image = np.nan_to_num(image * 255).clip(0, 255)
    else:
        image = image[..., ::-1]
    image = cv2.resize(image.astype(np.uint8), None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
    return "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", image)[1]).decode()


def choice_map(weights: np.ndarray) -> np.ndarray:
    """[3 branches, H, W] -> colors of the branches mixed by their weights."""
    return np.tensordot(np.moveaxis(weights, 0, -1), np.array(list(COLORS.values()), dtype=float), axes=1)


def strip(tiles: list[tuple[str, np.ndarray]]) -> str:
    return '<div class="strip">' + "".join(
        f'<figure><img alt="{html.escape(name)}" src="{uri(image)}"><figcaption>{name}</figcaption></figure>'
        for name, image in tiles) + "</div>"


def both_pictures(variant: str = "smooth_pixel", index: int = 0) -> str:
    """One picture with both kinds of noise going through the network of the first random start."""
    p, plain = load("both", variant)[0]["pictures"], load("both", "plain_wide")[0]["pictures"]
    maps, answer = p["maps"][index].numpy(), p["answer"][index, 0].numpy()
    shown = np.repeat(np.nan_to_num(answer)[..., None] * 255, 3, 2)
    shown[np.isnan(answer)] = (232, 197, 71)
    return strip([("vstup", p["input"][index, 0].numpy()), ("výběr ve vrstvě 1", choice_map(maps[0])),
                  ("po vrstvě 1", p["middle"][index, 0].numpy()), ("výběr ve vrstvě 2", choice_map(maps[1])),
                  ("výstup", p["output"][index, 0].numpy()), ("správně", shown),
                  ("CNN podobné velikosti", plain["output"][index, 0].numpy())])


def first_pictures(task: str) -> str:
    """Pictures from the first experiment, one operation per network."""
    d = torch.load(TOY / f"results/{task}_0.pt", map_location="cpu")
    last = d["history"][-1]
    return strip([("vstup", d["input"].numpy()), ("po vrstvě 1", last["middle"].numpy()),
                  ("výstup", last["output"].numpy()), ("správně", d["target"].numpy()),
                  ("obyčejná CNN", d["plain_output"].numpy())])


LEGEND = ('<p class="legend"><span class="key e"></span>eroze <span class="key d"></span>dilatace '
          '<span class="key c"></span>konvoluce <span class="key n"></span>nehodnotí se</p>')


# ---------------------------------------------------------------- code and page

def code(path: str, start: str, lines: int | None = None) -> str:
    """Source code of the definition which begins with `start`, with the name of the file and numbers of lines."""
    text = (ROOT / path).read_text().splitlines()
    first = next(i for i, row in enumerate(text) if row.strip().startswith(start))
    indent = len(text[first]) - len(text[first].lstrip())
    last = first + 1
    while last < len(text) and (not text[last].strip() or len(text[last]) - len(text[last].lstrip()) > indent
                                or text[last].strip().startswith(")")):
        last += 1
    while not text[last - 1].strip():
        last -= 1
    last = min(last, first + lines) if lines else last
    body = "\n".join(row[indent:] for row in text[first:last])
    return (f'<figure class="code"><figcaption>{path}, řádky {first + 1}–{last}</figcaption>'
            f"<pre><code>{html.escape(body)}</code></pre></figure>")


def table(head: list[str], rows: list[list], numeric: int = 99) -> str:
    """Columns from `numeric` on are aligned as numbers."""
    cell = lambda tag, i, v: f'<{tag}{" class=num" if i >= numeric else ""}>{v}</{tag}>'
    return ('<div class="wide"><table><thead><tr>' + "".join(cell("th", i, v) for i, v in enumerate(head)) + "</tr></thead><tbody>"
            + "".join("<tr>" + "".join(cell("td", i, v) for i, v in enumerate(row)) + "</tr>" for row in rows)
            + "</tbody></table></div>")


STYLE = """
:root{--bg:#fbfaf7;--card:#fff;--ink:#1c1b19;--soft:#5f5c55;--rule:#e2dfd7;--e:#2a78d6;--d:#eb6834;--c:#1baf7a;--n:#e8c547;
--yes:#0f7a52;--part:#8a6100;--no:#a83c2b;--code:#f3f1eb}
@media(prefers-color-scheme:dark){:root{--bg:#191816;--card:#22211e;--ink:#eeece6;--soft:#aaa69c;--rule:#3a3833;--yes:#5fd3a4;
--part:#e6b84c;--no:#f08a77;--code:#262521;--e:#5b9df0}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:17px/1.6 "Source Sans 3","Segoe UI",Ubuntu,sans-serif}
main{max-width:900px;margin:0 auto;padding:48px 20px 96px}
h1{font:700 38px/1.15 "Source Serif 4",Georgia,"DejaVu Serif",serif;margin:0 0 8px;text-wrap:balance}
h2{font:700 27px/1.25 "Source Serif 4",Georgia,"DejaVu Serif",serif;margin:64px 0 12px;text-wrap:balance}
h3{font-size:19px;margin:32px 0 6px}p,ul,ol{max-width:70ch}li{margin:4px 0}a{color:var(--e)}
.lead{color:var(--soft);margin:0 0 32px}.answer{background:var(--card);border:1px solid var(--rule);border-radius:10px;padding:8px 24px 12px}
article{border-top:1px solid var(--rule);margin-top:44px;padding-top:4px}article h3{font-size:22px;margin:20px 0 4px}
.verdict{font-weight:600}.yes{color:var(--yes)}.part{color:var(--part)}.no{color:var(--no)}
dl{display:grid;grid-template-columns:130px 1fr;gap:8px 18px;margin:14px 0;max-width:78ch}dt{color:var(--soft)}dd{margin:0}
.wide{overflow-x:auto;margin:16px 0}table{border-collapse:collapse;width:100%;font-size:15.5px}
th{text-align:left;color:var(--soft);font-weight:600;border-bottom:2px solid var(--rule);padding:7px 14px 7px 0;vertical-align:bottom}
td{border-bottom:1px solid var(--rule);padding:8px 14px 8px 0;vertical-align:top}.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
svg{width:100%;min-width:640px;height:auto;margin:10px 0}.chart{overflow-x:auto}
svg text{fill:var(--ink);font:13.5px "Segoe UI",Ubuntu,sans-serif}svg .tick,svg .unit{fill:var(--soft);font-size:12.5px}
svg .tick{text-anchor:middle}svg .name{text-anchor:end}svg .value{font-weight:600}
svg .grid{stroke:var(--rule)}svg .ref{stroke:var(--soft);stroke-dasharray:3 4}svg .mean{stroke:var(--ink);stroke-width:2.5}
circle{fill-opacity:.62}circle.cnn{fill:var(--d)}circle.choice{fill:var(--e)}circle.best{fill:var(--c)}
.strip{display:grid;grid-template-columns:repeat(auto-fit,minmax(104px,1fr));gap:10px;margin:14px 0}
figure{margin:0}.strip img{width:100%;display:block;image-rendering:pixelated;border:1px solid var(--rule)}
figcaption{font-size:13.5px;color:var(--soft);margin-top:4px;line-height:1.35}
.legend{font-size:14.5px;color:var(--soft)}.key{display:inline-block;width:12px;height:12px;border-radius:3px;margin:0 5px 0 12px;vertical-align:-1px}
.key.e{background:var(--e);margin-left:0}.key.d{background:var(--d)}.key.c{background:var(--c)}.key.n{background:var(--n)}
.code{margin:14px 0}.code figcaption{margin:0 0 4px}pre{background:var(--code);border-radius:8px;padding:14px 16px;overflow-x:auto;margin:0;
font:13.5px/1.5 "JetBrains Mono","Ubuntu Mono",monospace}code{font-family:"JetBrains Mono","Ubuntu Mono",monospace;font-size:.92em}
nav ol{columns:2;column-gap:36px}
@media(max-width:640px){h1{font-size:30px}dl{grid-template-columns:1fr;gap:2px}dd{margin-bottom:10px}nav ol{columns:1}}
"""


def page(title: str, body: str, file: str) -> None:
    missing = re.findall(r"\bnan\b", body)
    text = (f'<!DOCTYPE html><html lang="cs"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
            f"<title>{title}</title><style>{STYLE}</style></head><body><main>{body}</main></body></html>")
    (NIGHT / file).write_text(text)
    print(file, f"{len(text) / 1e6:.2f} MB", f"nan: {len(missing)}")
