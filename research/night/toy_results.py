# Results of the two tasks close to vessels, for both reports.

import json

import cv2
import numpy as np

from make_reports import NIGHT, TOY, dots, number, strip, table, uri

VESSELS = {"choice": "morfologie s výběrem v pixelu", "gated": "totéž, jen konvoluce", "lines": "s Open a Close úsečkami",
           "copies": "s kopiemi obrázku místo úseček", "plain": "obyčejná CNN"}
SPREADING = {"geo_limited": "morfologické šíření", "geo_marker": "šíření z vlastních značek", "geo_conv": "šíření váženým průměrem",
             "conv_marker": "vlastní značky, vážený průměr", "geo_morph": "první verze šíření (s chybou)",
             "local": "bez šíření (dosah 17 px)", "unet": "malý U-Net (10 187 parametrů)", "unet_large": "větší U-Net (50 457)",
             "unet_marker": "malý U-Net + šíření", "lift_morph": "šíření zvlášť ve 12 směrech",
             "lift_conv": "12 směrů, vážený průměr"}


def runs(task: str, variant: str, pictures: int) -> list[dict]:
    files = [TOY / f"results/{task}/{variant}_{pictures}_{seed}.json" for seed in range(5)]
    return [json.loads(f.read_text()) for f in files if f.exists()]


def values(task: str, variant: str, pictures: int, key: str = "dice") -> list[float]:
    return [r[key] for r in runs(task, variant, pictures)]


def value(task: str, variant: str, pictures: int, key: str = "dice", digits: int = 3) -> str:
    v = values(task, variant, pictures, key)
    return number(float(np.mean(v)), digits) if v else "zatím není"


def seeds(task: str, names: dict[str, str], keys: dict[str, str]) -> str:
    """Table with all seeds, the first key also seed by seed."""
    rows, first = [], next(iter(keys))
    for pictures in (16, 2048):
        for v, name in names.items():
            r = runs(task, v, pictures)
            if r:
                rows.append([f"{name}<br><code>{v}</code>", pictures, *(number(float(np.mean([x[k] for x in r]))) for k in keys),
                             " ".join(number(x[first]) for x in r)])
    return table(["Varianta", "Obrázků", *keys.values(), "Starty 0 až 4"], rows, numeric=1)


def vessel_pictures(index: int = 1, pictures: int = 16) -> str:
    load = lambda v: np.load(TOY / f"results/vessels/{v}_{pictures}_0.npz")
    d = load("choice")
    return strip([("vstup", d["input"][index]), ("správně", d["answer"][index]), ("morfologie", d["output"][index]),
                  ("jen konvoluce", load("gated")["output"][index]), ("s úsečkami", load("lines")["output"][index])])


def lift_picture() -> str:
    """Three rows: right answer, spreading without and with directions, everything known in advance."""
    rows = np.vsplit(cv2.imread(str(NIGHT / "data/spreading/lift_look.png"))[..., ::-1], 3)
    return "".join(f'<figure><img alt="{name}" style="width:100%;display:block" src="{uri(row)}"><figcaption>{name}</figcaption></figure>'
                   for name, row in zip(("správně", "šíření bez směrů", "šíření ve 12 směrech"), rows))


def spreading_chart(pictures: int, variants=("geo_limited", "geo_marker", "unet_marker", "unet_large", "unet", "geo_conv", "local")) -> str:
    kind = {"geo_limited": "best", "geo_marker": "best", "unet": "cnn", "unet_large": "cnn", "geo_conv": "cnn", "lift_morph": "best", "lift_conv": "cnn"}
    return '<div class="chart">' + dots([(SPREADING[v], kind.get(v, "choice"), values("spreading", v, pictures, "swapped")) for v in variants],
                                        0, 0.45, 0.05, f"podíl prohozených pixelů cév, trénink na {pictures} obrázcích", "vlevo je lepší") + "</div>"


def spreading_pictures(index: int = 0, pictures: int = 16) -> str:
    load = lambda v: np.load(TOY / f"results/spreading/{v}_{pictures}_0.npz")
    paint = np.array([[24, 24, 24], [230, 70, 60], [60, 130, 235]])
    d = load("local")
    return strip([("cévy na vstupu", d["input"][index, 0]), ("třída na vstupu", d["input"][index, 1] / 2 + 0.5),
                  ("správně", paint[d["answer"][index]]),
                  *((name, paint[load(v)["output"][index]]) for v, name in (
                      ("local", "bez šíření"), ("geo_conv", "vážený průměr"), ("geo_limited", "morfologie"), ("unet", "malý U-Net"))
                    if (TOY / f"results/spreading/{v}_{pictures}_0.npz").exists())])
