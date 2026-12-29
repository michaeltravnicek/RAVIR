# Later parts of the report: two improvements, training twice, the deeper pre-encoder and RAVIR.
import json

import numpy as np

from analyse import compare, load
from figures import ARM, HERE, chart, classes, code, condition, dots, number, numbers, signed, stretch, strip, table, values
from tune_table import rows as tried

FIRST, SECOND, TWICE, DEEP = load("final"), load("final2"), load("final3"), load("final4")
F16, F2048, T16 = (1, 16), (1, 2048), (0, 16)
OPS = [f"{name} {k}" for name in ("x − otevření", "uzavření − x", "dilatace − x", "x − eroze", "x − rozostření") for k in (3, 5, 9)]
ARM.update({"none0": "bez pre-encoderu", "none0+paste": "+ vkládání objektů", "conv4+paste": "+ vkládání, 4 bloky konvoluce",
            "morph4+paste": "+ vkládání, 4 bloky morfologie", "morph4": "4 bloky morfologie", "conv4": "4 bloky konvoluce"})
merged = FIRST | SECOND
later = {}


def d(a, b, setting, runs):
    c = compare(runs[(a, *setting)], runs[(b, *setting)])
    return f"{signed(c['mean'])} (lepší v {c['wins']} z {c['n']})"


def m(arm, setting, runs, digits=3):
    return number(np.mean(values(runs, arm, setting)), digits)


later["confirm"] = ("Na nich vyhrál návrh se 16 obrázky nad sítí bez bloku ve 4 z 5 a nad konvolucí v 5 z 5, s 2 048 obrázky dvakrát ve 4 z 5. Směr se tedy potvrdil, ale "
                    "zisk proti síti bez bloku byl na nových startech jen 0,002 a 0,001.")

five = {k: {s: r for s, r in v.items() if s < 5} for k, v in merged.items()}
later["improved"] = f"""<h2>Dvě úpravy bloku</h2>
<p>Hypotézy jsme napsali, než se úpravy trénovaly. Obě běžely se zamrzlým encoderem.</p>
<ul><li><b>Cesta kolem sítě.</b> Mapy operací jdou i mimo U-Net rovnou k výstupu, takže se vůbec nezmenší.</li>
<li><b>Vyhlazení před top-hatem.</b> Maximum a minimum vyberou z okolí nejvíc zašuměný pixel, takže top-hat svítí i na šumu. Malé naučené rozostření šum nejdřív srazí.</li></ul>
{chart(five, ["none", "conv", "morph_conv", "none+skip", "conv+skip", "morph_conv+skip", "blur_conv"], F16, .78, .86, .02)}
{chart(five, ["none", "conv", "morph_conv", "none+skip", "conv+skip", "morph_conv+skip", "blur_conv"], F2048, .91, .94)}
<p><b>Obě úpravy podmínku splnily aspoň v jednom nastavení.</b> Vyhlazení je se 16 obrázky proti síti bez bloku {d('blur_conv', 'none', F16, merged)} a proti konvoluci
{d('blur_conv', 'conv', F16, merged)}. Cesta kolem sítě s morfologií porazila v obou nastaveních stejnou cestu bez operací i s konvolucemi, pokaždé v 5 z 5.</p>
<p>Dvě výhrady. Úpravy jsou druhý a třetí pokus na stejných testovacích obrázcích, takže se spíš může povést náhoda. A se 16 obrázky cesta sama síti škodí, takže část náskoku je slabá kontrola.
Proti obyčejné síti bez bloku je zisk zase jen kolem 0,01.</p>
<p><b>Důležité vedlejší měření:</b> když se kolem sítě vede jen původní obrázek v plném rozlišení, s 2 048 obrázky to skoro nepomůže ({m('none+skip', F2048, five)} proti {m('none', F2048, five)}).
Síť tedy zmenšením o malé objekty skoro nepřichází.</p>"""

P = np.load(HERE / "results/pictures_deep.npz")
OBJ = json.loads((HERE / "results/objects_final4.json").read_text())
obj = lambda arm, key: np.mean([o[key] for o in OBJ if o["arm"] == arm])
ORDER = ["none0", "none0+paste", "conv4+paste", "morph4+paste"]
LR006 = load("final4_lr006")  # the network without a pre-encoder with the other learning rate
alone = [a for a in ("conv4", "morph4") if len(DEEP.get((a, 0, 16), {})) == 10]
depth_row = lambda kind: [kind] + [""] * 4
later["deep"] = f"""<h2>Delší pre-encoder a co nejlepší výsledek</h2>
<p>Teď šlo o to dostat na generovaných obrázcích co nejvíc. Encoder se doučuje a obrázků je 16, podobně málo jako na RAVIR. Před tréninkem jsme prošli literaturu. Nejbližší je
<a href="https://arxiv.org/abs/2103.09950">Talebi a Milanfar 2021</a>: malá síť s reziduálními bloky a zkratkou před předtrénovanou sítí.</p>
<ul><li><b>Delší pre-encoder.</b> 1, 2, 4 nebo 8 reziduálních bloků v plném rozlišení, 32 kanálů. V každém je dilatace, eroze a oba top-haty. Kontrola má stejně velké konvoluce.</li>
<li><b>Co fungovalo včera.</b> Výběr operace v každém pixelu a filtry na max-tree.</li>
<li><b>Vkládání objektů.</b> Z jednoho tréninkového obrázku vyřízneme malé objekty top-hatem a přidáme je do druhého. Síť jich tak uvidí víc a na jiných místech.</li></ul>
{strip([("tréninkový obrázek", P["before"]), ("jeho maska", classes(P["before_mask"])), ("po vložení objektů", P["after"]), ("nová maska", classes(P["after_mask"]))])}
<h3>Konečné srovnání</h3>
<p>Varianty jsme vybírali na ladicích obrázcích. Tohle jsou nové testovací obrázky, které předtím nikdo neviděl, a deset startů.</p>
<div class="chart">{dots([(ARM[a], {"morph4+paste": "best", "morph4": "choice"}.get(a, "cnn"), values(DEEP, a, T16)) for a in ORDER[:1] + alone + ORDER[1:]], .82, .92, .02, "Dice malých objektů na nových obrázcích", "vpravo je lepší")}</div>
<ul><li><b>Celkem se Dice zvedl z {m('none0', T16, DEEP)} na {m('morph4+paste', T16, DEEP)}.</b> Síť najde {number(100 * obj('morph4+paste', 'found'), 0)} % objektů místo
{number(100 * obj('none0', 'found'), 0)} %. Falešných skvrn je ale víc, {number(obj('morph4+paste', 'false'), 1)} místo {number(obj('none0', 'false'), 1)} na obrázek.</li>
<li><b>Většinu udělalo vkládání objektů:</b> {d('none0+paste', 'none0', T16, DEEP)}.</li>
<li><b>Morfologický pre-encoder k tomu přidal</b> {d('morph4+paste', 'none0+paste', T16, DEEP)}. Stejně velká konvoluce jen {d('conv4+paste', 'none0+paste', T16, DEEP)}.</li>
<li><b>Morfologie proti konvoluci:</b> {d('morph4+paste', 'conv4+paste', T16, DEEP)}. Předem jsme chtěli aspoň 9 z 10, takže tady podmínka splněná je.</li>
{{no_paste}}</ul>
{strip([("nový obrázek", P["input"]), ("správně", classes(P["mask"]))] + [(ARM[a].lstrip("+ "), classes(P[f"answer_{a}"], P["mask"])) for a in ORDER])}
<p class="legend">Oranžová je světlý objekt, modrá tmavý, červená přehlédnutý, žlutá vymyšlený. Start 0.</p>
<h3>Co jsme zkoušeli a nepomohlo</h3>
{table(["Varianta (ladicí obrázky)", "Dice, start 100", "Dice, start 101"], tried(), 1)}
<ul><li><b>Hloubka nejspíš pomáhá, ale jen do čtyř bloků.</b> 1, 2 a 4 bloky morfologie daly 0,868, 0,874 a 0,878, každý ale jen v jednom startu. Osm bloků už nepřidalo nic. Podobně to vyšlo i Talebimu a Milanfarovi, víc bloků pomohlo jen některým sítím a málo.</li>
<li><b>Výběr operace v pixelu</b> vyšel bez vkládání stejně dobře jako čtyři obyčejné bloky, s vkládáním nepomohl. Je také asi dvakrát pomalejší.</li>
<li><b>Mapy ploch z max-tree</b> jsou samy skvělý detektor: průměrná přesnost 0,66 proti 0,23 u top-hatu s diskem, protože dlouhá čára má velkou plochu a malý objekt malou. Síti ale skoro nepomohly.
Pravděpodobně proto, že čáry od objektů pozná sama.</li>
<li>Většinu řádků jsme kvůli času pustili jen s jedním startem. Rozdíly kolem 0,01 v téhle tabulce nic neznamenají.</li></ul>
{strip([("nový obrázek", P["input"]), ("světlé skvrny do 24 pixelů", stretch(P["bright24"], .15)), ("tmavé skvrny do 24 pixelů", stretch(P["dark24"], .15)), ("správně", classes(P["mask"]))])}"""

# ---------------------------------------------------------------- without the pasted objects
later["deep"] = later["deep"].replace("{no_paste}", (
    f"<li><b>Bez vkládání objektů pomohl pre-encoder víc.</b> Čtyři bloky morfologie jsou proti síti bez pre-encoderu {d('morph4', 'none0', T16, DEEP)} a proti konvoluci {d('morph4', 'conv4', T16, DEEP)}. "
    f"Objektů najde {number(100 * obj('morph4', 'found'), 1)} % místo {number(100 * obj('none0', 'found'), 1)} %. Zisky se tedy nesčítají, vkládání a pre-encoder pravděpodobně zčásti řeší totéž.</li>"
    if len(alone) == 2 else ""))

# ---------------------------------------------------------------- training twice
TEXT_2048 = "<b>Ani tady to nepomohlo.</b> Výběr podle chyby je proti náhodným operacím {0}, proti dvěma rozostřením {1} a proti druhému tréninku bez operací {2}."
TWICE_ARMS = ["again", "random", "blur", "error", "all"]
if all(len(TWICE.get((a, *F16), {})) == 10 for a in TWICE_ARMS):
    def picks(n):
        rows = []
        for s in range(10):
            f = HERE / f"results/stage1/{n}_{s}.json"
            if f.exists():
                i = json.loads(f.read_text())
                rows.append([s, ", ".join(OPS[k] for k in i["error"]), ", ".join(OPS[k] for k in i["error_from_training_pictures"]), number(max(i["scores"][0]), 4)])
        return rows
    before = number(np.mean([r["before"] for r in TWICE[("again", *F16)].values()]), 3)
    ok = [compare({s: r for s, r in TWICE[("error", *F16)].items() if s < 5}, TWICE[(o, *F16)])["passed"] for o in ("random", "blur", "again")]
    many = picks(2048)
    later["twice"] = f"""<h2>Operace vybrané podle chyby a trénink dvakrát</h2>
<p>Váš nápad: natrénovat síť, podívat se, kde má největší chybu, přidat operaci typu F(x) − x, která na ni sedí, a trénovat znovu.</p>
<p>Gradient chyby podle vstupu říká, jak by se měl obrázek změnit, aby chyba klesla. Pro každou z 15 operací jsme spočítali, jak moc její mapa s tímto gradientem souvisí, a dvě nejlepší přidali
před síť. Gradient jsme počítali na obrázcích, které síť při tréninku neviděla. Zamrzlý encoder, 16 obrázků, deset startů.</p>
<div class="chart">{dots([(ARM[a], {"error": "best", "again": "cnn", "blur": "cnn"}.get(a, "choice"), values(TWICE, a, F16)) for a in TWICE_ARMS], .82, .87, .01, "Dice malých objektů na nových obrázcích", "vpravo je lepší", reference=(float(before.replace(",", ".")), "po prvním tréninku"))}</div>
<p><b>{'Podmínka splněná je.' if all(ok) else 'Nepomohlo to.'}</b> Výběr podle chyby je proti náhodným operacím {d('error', 'random', F16, TWICE)}, proti dvěma rozostřením {d('error', 'blur', F16, TWICE)} a proti
druhému tréninku bez operací {d('error', 'again', F16, TWICE)}. Pomáhá hlavně druhý trénink sám: z {before} na {m('again', F16, TWICE)}.</p>
<p><b>Lepší je nevybírat a dát síti všech 15 operací.</b> To je proti druhému tréninku bez operací {d('all', 'again', F16, TWICE)} a proti výběru podle chyby {d('all', 'error', F16, TWICE)}. Váhy s si pak
nastaví sama učením.</p>
<p><b>Proč (změřeno):</b> výběr je v každém startu jiný. Nejlepší mapa souvisí s gradientem jen na 0,005 až 0,011, a čirá náhoda by dala kolem 0,004. Se 16 obrázky se tedy vybírá skoro ze šumu.</p>
{table(["Start", "Vybrané operace", "Výběr podle tréninkových obrázků", "Skóre první"], picks(16), 3)}""" + (
        f"""<h3>A s 2 048 obrázky?</h3>
<div class="chart">{dots([(ARM[a], {"error": "best", "again": "cnn", "blur": "cnn"}.get(a, "choice"), values(TWICE, a, F2048)) for a in TWICE_ARMS[:4]], .91, .94, .01, "Dice malých objektů na nových obrázcích", "vpravo je lepší")}</div>
<p>{TEXT_2048.format(*(d('error', o, F2048, TWICE) for o in ("random", "blur", "again")))}</p>
{table(["Start", "Vybrané operace", "Výběr podle tréninkových obrázků", "Skóre první"], many, 3)}""" if len(TWICE.get(("error", *F2048), {})) == 10 else "")

# ---------------------------------------------------------------- RAVIR
from ravir_table import load as ravir  # noqa: E402

R, NAME = ravir(), {"none0": "bez pre-encoderu", "conv4": "4 bloky konvoluce", "morph4": "4 bloky morfologie"}
E = json.loads((HERE / "results/ravir_effect.json").read_text())
ratio = lambda v: number(np.mean([E[f"{v}_{s}"][0] / E[f"{v}_{s}"][1] for s in (42, 1, 2)]), 2)
C = {v: np.load(HERE / f"results/ravir_{v}_change.npz") for v in ("morph4", "conv4")}
small = lambda a: a[::4, ::4]
show = lambda c: small(np.clip(np.abs(c - np.median(c)) / 0.08, 0, 1))
rv = lambda v, where: [R[v][s][where]["voted"] for s in (42, 1, 2)]
later["ravir"] = f"""<h2>RAVIR</h2>
<p>Variantu jsme vybrali na generovaných obrázcích: čtyři bloky morfologie před doučeným SLOctolyzerem. Fold 1 jsme vynechali, takže se učí na 14 snímcích a měří na 4. Bez křížové validace, každá síť tři starty.</p>
<div class="chart">{dots([(NAME[v], {"morph4": "best"}.get(v, "cnn"), rv(v, "alone")) for v in NAME], .79, .82, .01, "Dice tepen a žil, 4 vynechané snímky", "vpravo je lepší", digits=4)}</div>
{table(["Před sítí", "Start 42", "Start 1", "Start 2", "Průměr", "Průměr s naší sítí"], [[NAME[v], *(number(x, 4) for x in rv(v, "alone")), number(np.mean(rv(v, "alone")), 4), number(np.mean(rv(v, "with_ours")), 4)] for v in NAME], 1)}
<p><b>Nepomohlo to.</b> Všechny tři sítě jsou stejné do 0,002. Dřívější běhy téže sítě se mezi starty lišily až o 0,007 a testujeme na čtyřech snímcích, takže menší rozdíl ani poznat nejde.
Výchozí model před dalším učením má na stejných snímcích 0,811. Nesrovnáváme s ním férově, protože jeho epocha se vybrala podle stejných snímků.</p>
<p><b>Proč (změřeno):</b> pre-encoder obrázek mění, asi o desetinu kontrastu, ale v cévách jen {ratio('morph4')}krát víc než jinde. Cévy tedy nezvýrazňuje.</p>
{strip([("snímek", small(C["morph4"]["x"])), ("cévy", small((C["morph4"]["mask"] > 0).astype(float))), ("co změnila morfologie", show(C["morph4"]["change"])), ("co změnila konvoluce", show(C["conv4"]["change"]))])}
<p><b>Pravděpodobné:</b> síť cévy najde i bez něj. Zbývající chyby jsou hlavně prohozené tepny a žíly, a to se z malých tvarů u vstupu nepozná. A vkládání objektů, které na hračce pomohlo nejvíc, se na cévy přenést nedá.</p>"""
later["answer"] = f"""<li><b>Operace podle největší chyby?</b> Nepomohlo. Výběr byl v každém startu jiný a nebyl lepší než náhodné operace.</li>
<li><b>Delší pre-encoder?</b> Ano, na generovaných obrázcích. Čtyři bloky morfologie zvedly Dice se 16 obrázky z {m('none0', T16, DEEP)} na {m('morph4', T16, DEEP)}. Stejně velká konvoluce dala {m('conv4', T16, DEEP)}. Morfologie vyhrála ve všech deseti startech.</li>
<li><b>Nejlepší výsledek?</b> <b>{m('morph4+paste', T16, DEEP)}</b>, když se do tréninkových obrázků navíc vkládají další malé objekty. Samotné vkládání dá {m('none0+paste', T16, DEEP)}, takže pre-encoder k němu přidá už jen {d('morph4+paste', 'none0+paste', T16, DEEP)}.</li>"""
settings = [T16]
later["numbers"] = (numbers(SECOND, ["none+skip", "conv+skip", "morph_conv+skip", "blur_conv"], [F16, F2048]) + numbers(DEEP, ORDER[:1] + alone + ORDER[1:], settings)
                    + (numbers(TWICE, TWICE_ARMS, [F16, F2048]) if "twice" in later else ""))
later["code"] = f"""<h3>Delší pre-encoder a vkládání objektů</h3>{code("morph_preencoder/deep.py", "class DeepPreEncoder")}{code("morph_preencoder/deep.py", "def paste")}{code("morph_preencoder/trees.py", "def area_top_hats")}
<h3>Výběr operace podle chyby</h3>{code("morph_preencoder/twice.py", "def choose")}"""
later["mistakes"] = f"""<li>U tréninku dvakrát měla kontrola v mřížce vyšší rychlosti učení než ramena s operacemi, a tím výhodu. Konečné běhy jsme zastavili, mřížku srovnali a pustili znovu.</li>
<li>Prohledávání delších variant jsme kvůli času zkrátili. Většina variant má jen jeden start, takže mezi nimi mohla nějaká lepší uniknout.</li>
<li>S 2 048 obrázky výběr operací dvakrát spadl na paměť grafiky a mřížka zůstala neúplná. Všimli jsme si toho dřív, než se z ní vybíraly konečné běhy. Výpočet jsme přesunuli na procesor a chybějící běhy doplnili.</li>
<li>Síť bez delšího pre-encoderu běžela v konečném srovnání s rychlostí učení, která na ladicích obrázcích byla o 0,003 horší než ta druhá. Kontrolu jsme proto pustili znovu s druhou rychlostí:
{m('none0', T16, LR006)}, místo {m('none0', T16, DEEP)}. Kontrola tedy znevýhodněná nebyla a v grafech zůstává ta lepší.</li>
<li>První spuštění na RAVIR spadlo na nastavení náhody pro augmentace, opraveno před tréninkem.</li>"""
