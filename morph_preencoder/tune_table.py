# Screening of the deeper variants as rows for the report: variant, results on the tuning pictures by seeds.
import json

from figures import HERE, number

NAME = {"none0": "bez pre-encoderu", "morph": "morfologie", "conv": "konvoluce", "choice": "výběr operace v pixelu", "gated": "výběr v pixelu, jen konvoluce"}


def name(variant: str) -> str:
    base, *options = variant.split("+")
    text = NAME.get(base) or ("jen mapy ploch" if base == "conv0" else f"{NAME[base[:-1]]}, {base[-1]} {'blok' if base[-1] == '1' else 'bloky' if base[-1] in '24' else 'bloků'}")
    extra = {"paste": "vkládání objektů", "tree": "mapy ploch", "skip": "cesta kolem", "long": "dvakrát delší trénink"}
    return text + "".join(f" + {extra[o]}" for o in options if not (base == "conv0" and o == "tree"))


def rows() -> list[list]:
    """Seeds 100 and 101 for the learning rate chosen for the variant."""
    runs, out = {}, []
    for file in (HERE / "results/tune4").glob("*.json"):
        d = json.loads(file.read_text())
        runs.setdefault(d["arm"], {}).setdefault((d["lr"], d["block_lr"]), {})[d["seed"]] = d["dice"]
    for variant, options in runs.items():
        v = max(options.values(), key=lambda o: (len(o), o.get(100, 0)))
        out.append((v[100], [name(variant), number(v[100]), number(v[101]) if 101 in v else "–"]))
    return [r for _, r in sorted(out, key=lambda r: -r[0])]
