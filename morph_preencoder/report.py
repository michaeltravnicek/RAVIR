# Makes report.html. The texts are here, the charts and tables in figures.py, all numbers come from results/.
import json
from pathlib import Path

import numpy as np

from figures import (ARM, HERE, NAMES, SCHEME, SETTING, chart, classes, code, condition, dots, interpretation, load, number, numbers, rgb, save,
                     signed, stretch, strip, table, values)

RUNS, IMPROVED, TWICE = load("final"), load("final2"), load("final3")
Z = np.load(HERE / "results/pictures.npz")
OBJECTS = json.loads((HERE / "results/objects.json").read_text())
EMPHASIS = json.loads((HERE / "results/emphasis.json").read_text())
READ = [r for r in interpretation()]
F16, F2048, T16, T2048 = (1, 16), (1, 2048), (0, 16), (0, 2048)
MAIN = ["none", "conv", "fixed", "morph", "morph_conv"]


def avg(arm, setting, runs=RUNS, digits=3):
    return number(np.mean(values(runs, arm, setting)), digits)


def gap(a, b, setting, runs=RUNS, seeds=range(10)):
    ra, rb = runs[(a, *setting)], runs[(b, *setting)]
    d = [ra[s]["dice"] - rb[s]["dice"] for s in seeds if s in ra and s in rb]
    return signed(np.mean(d)), sum(v > 0 for v in d), len(d)


def wins(a, b, setting, runs=RUNS, seeds=range(10)):
    g = gap(a, b, setting, runs, seeds)
    return f"{g[0]} (lepší v {g[1]} z {g[2]})"


def found(arm, setting):
    v = [o["found"] for k, o in OBJECTS.items() if k.startswith("final/") and (o["arm"], o["frozen"], o["pictures"]) == (arm, *setting)]
    return number(100 * np.mean(v), 1) + " %"


def off(arm, pictures):
    rows, runs = [], [r for r in READ if r["arm"] == arm and r["pictures"] == pictures]
    for name in list(NAMES) + [k for k in runs[0]["off"] if k.startswith("všechny") or k.startswith("celá") or k == "všechno"]:
        v = np.mean([r["off"][name] for r in runs], 0)
        rows.append([name, signed(v[0]), signed(v[1])])
    return table(["Vypnutá operace", "Světlé objekty", "Tmavé objekty"], rows, 1)


def emphasis_table():
    rows = []
    for n in (16, 2048):
        for arm in ("fixed", "morph", "morph_conv", "conv"):
            r = [v for v in EMPHASIS["runs"] if v["arm"] == arm and v["pictures"] == n]
            e = np.mean([v["emphasis"] for v in r], 0)
            rows.append([f"{n:,}".replace(",", " "), ARM[arm], *(number(v, 1) + "×" for v in e[1:] / e[0]), number(np.mean([v["ap"] for v in r]), 2)])
    s = EMPHASIS["simple"]
    rows.append(["–", "pro srovnání: větší z top-hatů 5, bez učení", "", "", "", number(s["větší z top-hatů 5"], 2)])
    rows.append(["–", "pro srovnání: náhoda", "", "", "", number(s["náhoda (podíl pixelů objektů)"], 3)])
    return table(["Obrázků", "Blok", "Okraje velkých tvarů", "Tenké čáry", "Malé objekty", "Přesnost jako detektor"], rows, 2)


def pictures(n=16):
    truth = Z["mask"]
    x = [("vstup", Z["input"]), ("správně", classes(truth))]
    for arm, name in (("morph_conv", "návrh"), ("conv", "jen konvoluce")):
        change = Z[f"new_{arm}_{n}"] - Z["input"]
        change = np.abs(change - np.median(change, axis=(1, 2), keepdims=True)).max(0)
        x += [(f"x′, {name}", rgb(Z[f"new_{arm}_{n}"])), (f"co přidal, {name}", stretch(change))]
    answers = [("správně", classes(truth))]
    answers += [(f"odpověď, {ARM[a].split(' (')[0]}", classes(Z[f"answer_{a}_{n}"], truth)) for a in ("none", "conv", "morph_conv")]
    return strip(x[:1] + x[2:]) + strip(answers)


def maps(n=16):
    m = Z[f"maps_morph_{n}"]
    return strip([("vstup", Z["input"])] + [(name, stretch(m[i], 0.25)) for i, name in enumerate(NAMES)])


def elements(n=16):
    tiles = []
    for color, name in (("white", "bílý"), ("black", "černý")):
        for i, k in enumerate((3, 5, 9)):
            w = Z[f"element_{color}_{i}_{n}"]
            tiles.append((f"{name} {k}", np.kron(((w + 0.5) / 0.9).clip(0, 1), np.ones((45 // k, 45 // k)))))
    return strip(tiles)


extra = ""  # sections of the later experiments, see report_later.py
later = {}
if (HERE / "report_later.py").exists():
    from report_later import later, rv

LEGEND = ('<p class="legend">Oranžová je světlý objekt, modrá tmavý. V odpovědích sítě je červená to, co síť přehlédla, a žlutá to, co si '
          "vymyslela. Jeden testovací obrázek, zamrzlý encoder, 16 tréninkových obrázků, start 0.</p>")

body = f"""<h1>Má smysl morfologický blok před předtrénovanou sítí?</h1>
<p class="lead">Hračka s malými objekty, ResNet18 z ImageNetu, 27. 12. 2026. Podrobnosti a kód jsou v druhé části.</p>
<div class="answer"><h3>Krátká odpověď</h3>
<p><b>Na generovaných obrázcích ano, na RAVIR ne.</b> Krátký blok pomohl málo, delší víc.</p>
<ul>
<li><b>Zlepší síť?</b> První verze bloku zvedla se 16 obrázky Dice o {gap('morph_conv', 'none', F16)[0][1:]} a s 2 048 o {gap('morph_conv', 'none', F2048)[0][1:]}. Podmínku, kterou jsme si dali předem, tím těsně nesplnila.
Dvě upravené verze ji splnily, ale zisk zůstal kolem 0,01.</li>
{later.get('answer', '')}
<li><b>Dá se blok číst?</b> Krátký ano. Bílý top-hat pomáhá jen světlým objektům, černý jen tmavým. U konvolučního bloku nic takového vidět není.</li>
<li><b>RAVIR?</b> Bez změny. Dice {number(np.mean(rv('none0', 'alone')))} bez bloku, {number(np.mean(rv('morph4', 'alone')))} s morfologií, {number(np.mean(rv('conv4', 'alone')))} s konvolucí, na čtyřech snímcích a třech startech.</li>
</ul></div>

<h2>Myšlenka</h2>
<p>Předtrénovaná síť zmenší obrázek hned v první vrstvě. Malý slabý objekt se přitom může ztratit. Před síť proto dáme malý blok, který objekty zvýrazní
ještě v plném rozlišení. Blok k obrázku přičte několik operací a sám se naučí, jak silně.</p>
<div class="chart">{SCHEME}</div>
<ul><li><b>Odečtení je zabudované.</b> Operace není eroze nebo dilatace sama, ale rozdíl od původního obrázku. x − otevření je bílý top-hat a nechá jen
malé světlé věci. Uzavření − x je černý top-hat a nechá malé tmavé.</li>
<li><b>Začíná se od nuly.</b> Váhy s jsou na začátku nulové, takže síť nejdřív dělá přesně totéž co bez bloku.</li>
<li><b>Tři kanály.</b> Síť z ImageNetu čeká barevný obrázek. Každá operace má tři váhy a může jít do každého kanálu jinak.</li></ul>

<h2>Co jsme zkusili</h2>
<p>Obrázky mají slabé světlé a tmavé objekty o 2 až 4 pixelech. Ruší je velké tvary se stejným kontrastem, tenké čáry, pomalé změny jasu a šum. Na tenké čáry
top-hat reaguje taky, takže sám o sobě úlohu nevyřeší.</p>
{pictures()}{LEGEND}
{table(["Před sítí", "Proč"], [["nic", "základ"], ["jen konvoluce", "stejný dosah a víc parametrů (660), kontrola, že nejde jen o další vrstvu"],
["pevné top-haty", "tři velikosti, učí se jen váhy s (21)"], ["naučená morfologie", "začne jako top-haty, strukturní elementy se učí (260)"],
["morfologie + konvoluce", "<b>náš návrh</b>, k tomu 8 malých konvolucí (492)"]])}
<p>Decoder se učí vždy. Encoder je buď zamrzlý, nebo se doučuje. <b>Úspěch</b> jsme definovali předem: návrh musí být lepší než síť bez bloku i než konvoluce, a to ve
všech pěti startech, nebo o víc než dvojnásobek rozptylu. Počítá se jen zamrzlý encoder.</p>

<h2>Výsledky</h2>
<p>Jedna tečka je jeden trénink s jiným náhodným začátkem, čára je průměr.</p>
{chart(RUNS, MAIN, F16, .80, .86)}{chart(RUNS, MAIN, F2048, .90, .94)}
<h3>Splnil návrh podmínku?</h3>
<p><b>Ne.</b> V obou nastaveních prohrál v jednom z pěti startů se sítí bez bloku.</p>
{condition(RUNS, "morph_conv", ["none", "conv"], [F16, F2048])}
<p>Ztráta je těsná a na všech deseti startech je návrh v průměru lepší. Naučená morfologie <b>bez</b> konvoluční větve by se 16 obrázky podmínku splnila:
proti síti bez bloku {wins('morph', 'none', F16)}, proti konvoluci {wins('morph', 'conv', F16)}. Předem jsme ale jmenovali variantu s konvolucí. Vybrat si vítěze
dodatečně by nebylo poctivé, takže je to jen nález k ověření.</p>
<h3>Když se encoder doučuje</h3>
<p>Tohle nastavení o úspěchu nerozhodovalo. Se 16 obrázky je návrh proti síti bez bloku {wins('morph_conv', 'none', T16)} a proti konvoluci {wins('morph_conv', 'conv', T16)}.
S 2 048 obrázky {wins('morph_conv', 'none', T2048)} a {wins('morph_conv', 'conv', T2048)}. Po prvních pěti startech vyhrál pokaždé, proto jsme přidali dalších pět na ověření.
{later.get('confirm', 'Ty ještě běží.')}</p>
{chart(RUNS, MAIN, T16, .81, .87)}{chart(RUNS, MAIN, T2048, .91, .95)}

<h2>Proč první verze pomohla jen málo</h2>
<ul>
<li><b>Změřeno: síť malé objekty skoro neztrácí.</b> Bez bloku jich s 2 048 obrázky najde {found('none', F2048)}. S 2 048 obrázky dá zamrzlý encoder {avg('none', F2048)} a doučovaný {avg('none', T2048)}. Zamrzlá síť, která se nemůže přizpůsobit, tedy zaostává jen nepatrně a není skoro co opravovat.</li>
<li><b>Změřeno: víc obrázků pomůže mnohem víc než blok.</b> Ze 16 na 2 048 obrázků se Dice bez bloku zvedne z {avg('none', F16)} na {avg('none', F2048)}. Blok se 16 obrázky přidá necelou setinu.</li>
<li><b>Změřeno: rozptyl je skoro stejně velký jako zisk.</b> Když se stejný trénink bloku jen zopakuje, Dice se změní o 0,005.</li>
<li><b>Pravděpodobné: proto pomáhá hlavně s málo obrázky.</b> Top-hat má „hledej věci menší než disk“ v sobě. Síť se to jinak musí naučit z dat a ze 16 obrázků to jde hůř.</li>
</ul>

<h2>Co blok zvýrazňuje</h2>
<p>Tady má morfologie jasnou výhodu. Každou operaci jsme v hotové síti vypnuli a změřili, o kolik klesne Dice. V tabulce jsou pevné top-haty, 16 obrázků, průměr deseti startů.</p>
{off("fixed", 16)}
<p>Top-hat velikosti 5 je největší pomocník, což sedí na objekty o 2 až 4 pixelech. Bílý pomáhá světlým objektům a tmavým ne, černý naopak.</p>
<h3>Zvýrazňuje správná místa?</h3>
<p>Změřili jsme, kolikrát silněji blok mění obrázek na různých místech než v obyčejném pozadí. Poslední sloupec říká, jak dobře by samotné zvýraznění fungovalo jako detektor
malých objektů (1 je dokonalé).</p>
{emphasis_table()}
<p>Morfologické bloky mění nejvíc malé objekty, ale zabírají i tenké čáry. Samotný blok tedy objekty nenajde, to rozhoduje síť za ním. Konvoluční blok objekty skoro nezvýrazňuje.</p>
<p><b>Pozor na výklad.</b> Vidíme, co zvýrazňuje blok. Nevidíme, co hledá síť za ním. Kontrola, že blok svítí na správném objektu, proto není kontrola celé sítě.</p>
{maps()}<p class="legend">Mapy operací z naučené morfologie (16 obrázků, start 0). Všechny mají stejnou stupnici.</p>
<h3>Naučené strukturní elementy se číst nedají</h3>
{elements()}<p class="legend">Začaly jako čisté disky. Po učení jsou zašuměné, světlejší je vyšší hodnota.</p>
<p>Čitelné tedy zůstává „která operace a jak velká“, ne tvar elementu.</p>
{later.get('improved', '')}
{later.get('twice', '')}
{later.get('deep', '')}

{later.get('ravir', '')}

<h2>Omezení</h2>
<ul><li>Je to jedna hračka a jedna síť (ResNet18 s U-Netem). U detektorů nebo transformerů, které zmenšují víc, to může vyjít jinak.</li>
<li>Na RAVIR je to jedno rozdělení, 14 snímků na učení a 4 na měření. Malé zlepšení by na nich nebylo poznat. Rychlost učení bloku jsme tam neladili.</li>
<li>Obrázky jsme vymysleli sami a víme, jak velké jsou objekty. Velikosti top-hatů i ploch jsou podle toho zvolené.</li>
<li>Rychlosti učení jsme vybírali jen na jednom nebo dvou startech. Výběr je tedy zčásti náhodný, ale u všech ramen stejně.</li>
<li>Zisk kolem 0,01 Dice je na hranici toho, co se s deseti starty dá poznat.</li>
<li>Interpretace platí pro obrázky, kde víme, co je malý objekt. Na sítnici to tak čisté není.</li></ul>

<h2>Co dál</h2>
<ul><li>Na RAVIR nejdřív hledat, jak nahradit chybějící data. Na hračce pomohlo vkládání objektů víc než pre-encoder.</li>
<li>Delší morfologický pre-encoder zkusit na skutečné úloze s malými objekty, například na mikroaneurysmatech nebo malých cílech v infračervených snímcích.</li>
<li>Pro diplomku je zajímavá čitelnost krátkého bloku: která operace pomáhá které třídě. U delšího jsme ji neměřili.</li></ul>

<h2 id="detail">Podrobná část</h2>
<h3>Knihovny</h3>
<p>PyTorch 2.11 (učení, konvoluce), segmentation_models_pytorch 0.5 (U-Net), váhy ResNet18 z torchvision, OpenCV 5 (kreslení hračky a kontrola top-hatů), Higra 0.6 (max-tree), scikit-learn (průměrná přesnost).
Morfologické operace v PyTorchi hotové nejsou, píšeme je sami jako maximum a minimum.</p>
<h3>Blok</h3>
{code("morph_preencoder/blocks.py", "class TopHats")}{code("morph_preencoder/blocks.py", "class PreEncoder")}
<h3>Síť za blokem</h3>{code("morph_preencoder/train.py", "class Network")}
{later.get('code', '')}
<h3>Hračka</h3>{code("morph_preencoder/toy.py", "def picture")}
<h3>Nastavení</h3>
<ul><li>Obrázky 128×128, dávka 16, 1 500 kroků, Adam, OneCycle, náhodné otočení o 90° a převrácení. Chyba je křížová entropie + Dice.</li>
<li>Batch normalizace encoderu zůstává předtrénovaná. Doučovaný encoder má desetinu rychlosti učení decoderu.</li>
<li>Rychlost učení: šest možností pro každé rameno i nastavení, dva starty (100, 101) a 128 vlastních obrázků. Konečné srovnání má jiné starty (0 až 9) a jiných 256 obrázků. Delší varianty mají dvě možnosti a další, nové testovací obrázky.</li>
<li>RAVIR: 768×768, 30 epoch, síť 0,00002, nový blok 0,001, strukturní elementy 20krát víc, bez výběru nejlepší epochy.</li></ul>
<h3>Všechna čísla</h3>
{numbers(RUNS, MAIN, [F16, F2048, T16, T2048])}
{later.get('numbers', '')}
<h3>Nalezené objekty</h3>
{table(["Nastavení"] + [ARM[a].split(" (")[0] for a in MAIN], [[SETTING[s]] + [found(a, s) for a in MAIN] for s in (F16, F2048, T16, T2048)], 1)}
<p class="legend">Objekt je nalezený, když má aspoň polovina jeho pixelů správnou třídu. Na testu je 3 732 objektů.</p>
<h3>Kontroly</h3>
<ul><li>Pevné top-haty se shodují s OpenCV přesně (rozdíl 0).</li><li>Síť s blokem dá na začátku totéž co bez bloku (rozdíl 0), i u delších verzí.</li><li>Plošné otevření se shoduje se scikit-image (rozdíl 7e-9).</li>
<li>Výběr operace podle chyby: když jsme gradient složili ze dvou známých map a šumu, vrátil ve 4 ze 4 případů právě ty dvě.</li>
<li>Každá kontrola se něco naučila: konvoluční blok po vypnutí zhorší Dice o 0,03 až 0,04, takže ho síť používá.</li>
<li>Stejný trénink dvakrát: bez bloku vyjde stejně na všechna místa. S blokem ne, protože karta sčítá gradient pokaždé v jiném pořadí. Pět opakování návrhu dalo 0,821 až 0,833, pět
opakování konvoluce 0,818 až 0,834. Proto má konečné srovnání deset startů místo pěti.</li></ul>
<h3>Chyby cestou</h3>
<ul><li>První mřížka rychlostí učení končila na 0,01 a síť bez bloku byla nejlepší právě na kraji. Kontrola by byla nedoučená a blok by vypadal lépe. Mřížku jsme posunuli dřív, než se trénoval první blok.</li>
<li>První měření zvýraznění počítalo i stálou změnu jasu celého obrázku. To znevýhodnilo konvoluci, proto ji teď odečítáme.</li>
<li>Skript na interpretaci nejdřív bral i sítě s doučovaným encoderem. Zastavili jsme ho a pustili znovu.</li>
{later.get('mistakes', '')}</ul>
<h3>Literatura</h3>
<p>Uvedené pasáže jsme otevřeli a přečetli.</p>
<ul>
<li><a href="https://arxiv.org/abs/2303.11267">Ning a kol. 2023, Rethinking the backbone architecture for tiny object detection</a>: předtrénované sítě zmenšují obrázek příliš brzy a drobné objekty se mohou ztratit dřív,
než je síť zpracuje. Jako příklad uvádějí ResNet. Naše hračka to pro ResNet18 a segmentaci nepotvrdila.</li>
<li><a href="https://arxiv.org/abs/2103.09950">Talebi a Milanfar 2021, Learning to resize images</a>: malá síť s reziduálními bloky a zkratkou před předtrénovanou sítí zlepšila klasifikaci. Větší pomohla
jen dvěma sítím ze čtyř a mírně.</li>
<li><a href="https://arxiv.org/abs/2304.02859">MULLER, Tu a kol. 2023</a>: k obrázku přičítá rozdíly od rozostření s naučenou vahou. Je to náš vzorec, jen s rozostřením místo morfologie, a stačí mu pár parametrů.</li>
<li><a href="https://digitalcommons.isical.ac.in/journal-articles/4916">Morph-UNet, Ghosh a Das 2024</a>: naučené otevření, uzavření a gradient ve více měřítkách uvnitř U-Netu. Četli jsme jen abstrakt.</li>
<li><a href="https://arxiv.org/abs/2511.16322">ChangeDINO 2025</a>: naučené otevření a uzavření (elementy 3 a 5) za sítí, na výstupní masce, s naučenou vahou proti původnímu výstupu. Je to stejný typ
zkratky, ale na opačném konci sítě. Bez tohoto modulu jim výsledky na dvou datasetech klesly.</li>
<li><a href="https://arxiv.org/abs/1212.2546">Masci, Angulo, Schmidhuber 2012</a>: síť se naučí bílý i černý top-hat, když se výsledek odečte od vstupu.</li>
<li><a href="https://arxiv.org/abs/2610.18276">Přehled hledání malých cílů v infračervených snímcích (2026)</a>: top-hat je tam klasická metoda. Popisuje i práci Zeng a kol. 2006, kde strukturní element top-hatu
učila neuronová síť. Samotnou práci Zenga jsme nečetli.</li></ul>
<p>Naučený morfologický blok <b>před</b> předtrénovanou sítí jsme v několika krátkých hledáních nenašli. To neznamená, že ho nikdo neudělal.</p>
<h3>Soubory</h3>
<p>Vše je ve složce <code>morph_preencoder/</code>. Deník s hypotézami je <code>LOG.md</code>, čísla jsou v <code>results/</code>, tento report vyrobí <code>report.py</code>.</p>"""
save("Morfologický blok před předtrénovanou sítí", body)
