# The detailed morning report: libraries, implementation, settings, all numbers, checks, mistakes and literature.

import json
import re

from make_reports import LEGEND, NAMES, NIGHT, both_pictures, code, load, mean, number, page, ravir, table
from ravir_results import RAVIR_DETAILS
from toy_results import SPREADING, VESSELS, seeds, spreading_chart, spreading_pictures, vessel_pictures

SECTIONS = []


def section(title: str, body: str) -> None:
    key = f"s{len(SECTIONS) + 1}"
    SECTIONS.append((key, title, f'<h2 id="{key}">{len(SECTIONS) + 1}. {title}</h2>{body}'))


section("Prostředí a knihovny", "<p>Všechno běželo na jedné grafice NVIDIA RTX 3060 Ti (8 GB) v Pythonu 3.10 "
        "s CUDA 13.0, ve virtuálním prostředí <code>.venv</code>. Žádnou novou knihovnu noční pokusy nepotřebovaly.</p>" + table(
    ["Knihovna", "Verze", "K čemu"], [
        ["PyTorch", "2.11.0", "sítě, gradienty, trénink; <code>torch.compile</code> zrychluje morfologii na grafice"],
        ["OpenCV", "5.0.0", "správné odpovědi hračky a nezávislá kontrola naší eroze a dilatace"],
        ["NumPy", "2.2.6", "výroba obrázků, míchání výsledků"],
        ["segmentation_models_pytorch", "0.5.0", "kostra SLOctolyzeru (U-Net) pro RAVIR"],
        ["albumentations", "2.0.8", "augmentace při tréninku na RAVIR"],
        ["scikit-learn", "1.7.2", "rozdělení na foldy (KFold, seed 42)"],
        ["scikit-image, SciPy", "0.25.2, 1.15.3", "kostra cév a hlasování po úsecích při vyhodnocení"],
        ["Matplotlib", "3.10.8", "obrázky ve složce <code>morph_inception/results</code>"]]))

section("Data a úlohy", """
<h3>Hračka</h3>
<p>Obrázek 64×64 má tmavé pozadí, šedé obdélníky a kruhy, a k tomu šum: tečky 1 až 3 pixely a čáry široké 1 pixel. Každý běh se učí na
2 048 obrázcích a hodnotí na 64 jiných. Správné odpovědi počítá OpenCV s kosočtvercem 5×5 (13 pixelů). Síť název operace nikdy nedostane.</p>
""" + table(["Úloha", "Co je v obrázku", "Správná odpověď"], [
    ["<code>opening</code>, <code>closing</code>", "bílý i černý šum", "Open, nebo Close celého obrázku"],
    ["<code>cnn</code>", "totéž", "dvě pevné konvoluce s ReLU: svislé hrany a rozmazání"],
    ["<code>mixed</code>", "jen bílý, nebo jen černý šum", "bílý → Open, černý → Close"],
    ["<code>both</code>", "náhodná čára, na jedné straně bílý, na druhé černý šum", "na bílé straně Open, na černé Close"]]) + """
<p>U <code>both</code> se nehodnotí pás 3 pixely od dělicí čáry. Druhá operace tam sahá přes čáru, kde první dělala něco jiného, a dvě vrstvy by to přesně nezvládly.
Open a pak Close celého obrázku jsme nepoužili, protože potřebuje čtyři operace.</p>
<h3>RAVIR</h3>
<p>18 snímků s maskou v <code>RAVIR Dataset/train_cv</code>, foldy 1 a 2 (8 validačních snímků), rozlišení 768×768. Sady <code>own_test</code> a <code>test</code>
jsme v noci nepoužili.</p>""")

section("Architektura", """
<p>Hračka má dvě stejné vrstvy a mezi nimi ReLU. Vrstva spočítá tři větve, výběr jim dá váhy se součtem 1 a výsledek je jejich vážený součet:</p>
<pre><code>             ┌─ eroze      (element 5×5) ─┐
vstup ───────┼─ dilatace   (element 5×5) ─┼── váhy větví × větve ── součet ── výstup vrstvy
             └─ konvoluce  (filtr 5×5)   ─┘
                         │
                         └── výběr: celý obrázek, okolí, nebo každý pixel</code></pre>
<p>Dilatace je <code>max(x(p − q) + w(q))</code>, eroze <code>min(x(p + q) − w(q))</code>. Hodnota elementu 0 znamená, že pixel do elementu patří,
hodně záporná, že ne. Elementy začínají jako skoro plný čtverec (−0,05 až 0).</p>""" + table(
    ["Varianta", "Parametry", "Výběr", "Operace"], [
        ["<code>softmax</code>", "270", "průměry větví → normalizace → 8 neuronů → softmax", "tvrdé maximum"],
        ["<code>temperature</code>, <code>gumbel</code>", "270", "totéž s teplotou nebo se šumem", "tvrdé maximum"],
        ["<code>smooth</code>", "270", "jako softmax", "vážený průměr, ostrost 10 → 50"],
        ["<code>statistics</code>", "414", "navíc maximum, minimum a směrodatná odchylka", "tvrdé maximum"],
        ["<code>local</code>", "270", "průměry z okolí 17×17", "tvrdé maximum"],
        ["<code>pixel</code>", "1 366", "dvě konvoluce 5×5 (3 → 4 → 3 kanály)", "tvrdé maximum"],
        ["<code>smooth_pixel</code>", "1 366", "jako pixel", "vážený průměr"],
        ["<code>gated_conv</code>", "1 370", "jako pixel", "tři konvoluce, žádná morfologie"],
        ["<code>block_choice</code>, <code>block_gated</code>", "11 417", "jako pixel, každý z 8 kanálů zvlášť", "blok pro RAVIR s morfologií a bez ní"],
        ["<code>plain</code>, <code>plain_wide</code>, <code>plain_large</code>", "256, 1 378, 11 425", "žádný", "obyčejná CNN se dvěma vrstvami"]]))

section("Implementace morfologie", """
<p>Na hračce je dilatace napsaná přímo přes okna obrázku. Okolí mimo obrázek má hodnotu −10 000, takže nikdy nevyhraje:</p>"""
        + code("morph_inception/network.py", "def dilate") + code("morph_inception/network.py", "def erode") + """
<p>Hladká verze nahradí maximum váženým průměrem. Pro velkou ostrost je stejná jako maximum, při 10 000 se liší o 0,00003 (změřeno):</p>"""
        + code("morph_inception/ideas.py", "def smooth_dilate") + """
<p>V rozlišení 768×768 by si PyTorch pamatoval 25 posunutých kopií každého obrázku. Vlastní gradient si proto pamatuje jen to, který pixel vyhrál, jeden bajt na pixel:</p>"""
        + code("morph_network.py", "class _Dilation(Function)") + "<p>Smyčky přes 25 posunů spojí <code>torch.compile</code> do jedné operace, "
        "na grafice je to asi 40× rychlejší. Hladká verze na RAVIR neběžela: potřebovala by kolem 1 GB na každou operaci.</p>")

section("Implementace výběru", """<p>Jedna třída umí všechny druhy výběru. <code>where</code> určuje, jestli se vybírá pro obrázek, okolí nebo pixel:</p>"""
        + code("morph_inception/ideas.py", "class Choice(nn.Module)")
        + "<p>Teplota a ostrost se mění podle toho, jaká část tréninku už proběhla:</p>" + code("morph_inception/ideas.py", "def progress")
        + "<p>Do sítě pro RAVIR jde stejný nápad s více kanály. S <code>morphological=False</code> je to kontrola se stejným počtem parametrů:</p>"
        + code("morph_network.py", "class ChoiceBlock"))

tuning = table(["Nastavení", "Chyba při ladění", "Zvoleno"], [
    ["teplota 5 / 10 / 30, pokles přes polovinu tréninku", "0,041 / 0,043 / 0,046", "5"],
    ["teplota 30, pokles přes čtvrtinu", "0,043", ""],
    ["bez teploty", "0,040", "referenční"],
    ["ostrost 10 → 50, sama / se statistikami", "0,032 / 0,016", "ano"],
    ["ostrost 20 stále", "0,031 / 0,020", ""],
    ["ostrost 20 → 50", "0,032 / 0,021", ""],
    ["ostrost 20 → 100", "0,032 / 0,019", ""],
    ["ostrost 10 → 100", "0,033 / 0,020", ""],
    ["ostrost 5 → 100", "0,038 / 0,019", ""]])
section("Trénink a volba nastavení", """
<p>Hračka: 4 000 kroků, dávka 8, Adam s rychlostí 0,01 klesající podle kosinu, střední kvadratická chyba. Pět náhodných startů (0 až 4) určuje začátek sítě, trénovací obrázky i jejich pořadí.</p>
<p>Teplota a ostrost se volily na startech 100 až 102 a na 64 jiných obrázcích (seed 20 000), takže testovací obrázky výběr nastavení neovlivnily:</p>""" + tuning
        + "<p>Kromě ostrosti 5 → 100 jsou rozdíly mezi ostrostmi v šumu. Hranice čistého řešení (chyba pod 0,015 pro oba druhy šumu) byla daná předem.</p>")


def seeds_table(task: str, variants: list[str]) -> str:
    rows = []
    for v in variants:
        runs = load(task, v)
        if runs:
            e = [r["error"] for r in runs]
            rows.append([NAMES[v] + f"<br><code>{v}</code>", mean(e), " ".join(number(x) for x in e), mean([r["sides"][0] for r in runs]),
                         mean([r["sides"][1] for r in runs]), mean([r["constant"] for r in runs]) if "constant" in runs[0] else "–"])
    return table(["Varianta", "Průměr", "Starty 0 až 4", "Bílý", "Černý", "Pevné váhy"], rows, numeric=1)


ORDER = ["plain", "plain_wide", "plain_large", "softmax", "temperature", "gumbel", "gumbel_balance", "smooth", "statistics",
         "temperature_gumbel_statistics", "smooth_statistics", "local", "smooth_statistics_local", "gated_conv", "pixel", "smooth_pixel",
         "block_gated", "block_choice"]
section("Výsledky na hračce", """<p>Chyba je odmocnina ze střední kvadratické chyby. <b>Pevné váhy</b> = chyba, když výběr nahradí jeho průměr přes všechny
obrázky. Když je stejná jako běžná chyba, výběr na obrázku nezávisí.</p><h3>Bílý nebo černý šum (<code>mixed</code>)</h3>"""
        + seeds_table("mixed", ORDER) + "<h3>Bílý i černý šum v jednom obrázku (<code>both</code>)</h3>" + seeds_table("both", ORDER)
        + "<p>Jeden start <code>gated_conv</code> se nenaučil nic (0,144), proto je jeho průměr zavádějící. Bez něj je 0,028.</p>"
        + "".join(both_pictures(index=i) for i in range(3)) + LEGEND + """
<h3>První dva pokusy</h3><p>Samostatné sítě, chyba pro starty 0 až 4: Open 0,002, 0,028, 0,001, 0,004, 0,001; Close 0,010, 0,052, 0,025, 0,030, 0,001;
dvouvrstvá CNN 0,009, 0,038, 0,036, 0,007, 0,003. Jedna síť pro oba šumy s původním SE: 0,044, 0,045, 0,047, 0,043, 0,045.
S normalizovaným vstupem SE: 0,045, 0,049, 0,035, 0,045, 0,041.</p>""")

section("Hračky s cévami", """
<h3>Hledání cév (<code>vessels</code>)</h3><p>Dvě až čtyři zakřivené cévy široké 1 až 5 pixelů, 15 až 30 teček stejně tmavých jako cévy, šum 0,05
a nerovné pozadí. Trénink 2 000 kroků s křížovou entropií, náhodná otočení a překlopení, Adam 0,01 (obyčejná CNN 0,003). Hodnotí se Dice na 128 jiných
obrázcích. Sítě mají 11 417 až 11 449 parametrů.</p>""" + seeds("vessels", VESSELS, {"dice": "Dice", "train_dice": "Dice na trénovacích"})
        + vessel_pictures() + code("morph_inception/vessels.py", "def line_filters") + """
<h3>Šíření třídy (<code>spreading</code>)</h3><p>Tři až pět cév začíná u levého okraje a každá je tepna, nebo žíla. Třída jde poznat jen na prvních
7 pixelech, dál ji síť musí donést sama, i přes křížení. Šíření je 80× opakovaná dilatace omezená pravděpodobností cévy, tedy morfologická rekonstrukce.
Sítě se šířením mají 8 053 parametrů, z toho samotné šíření 20, malý U-Net 10 187 a větší 50 457.</p>
<ul><li><code>geo_morph</code>: první verze. Cena kroku se mohla naučit kladná a pak se obě třídy nafoukly na maximum.</li>
<li><code>geo_limited</code>: cena je nejvýš nula, zůstat na místě je zadarmo. Šíří se z míst, kde si je síť jistá třídou.</li>
<li><code>geo_marker</code>: odkud šířit (značky) a kudy šířit (céva) jsou oddělené výstupy sítě.</li>
<li><code>geo_conv</code>, <code>conv_marker</code>: totéž, ale místo maxima vážený průměr sousedů uvnitř cévy.</li>
<li><code>lift_morph</code>, <code>lift_conv</code>: šíření zvlášť ve 12 směrech po 15°, 8 287 parametrů. Síť má pro každý směr jeden výstup navíc.
Krok jde jen podél směru, přechod do sousedního směru něco stojí a na konci se bere maximum přes směry.</li></ul>"""
        + seeds("spreading", SPREADING, {"swapped": "Prohozené", "dice": "Dice", "vessels": "Cévy bez tříd"}) + spreading_chart(16) + spreading_chart(2048)
        + "<p>Šíření trénované na 16 obrázcích, pak totéž na 2 048:</p>" + spreading_pictures() + spreading_pictures(pictures=2048)
        + code("research/finetune.py", "class GeodesicSpreading") + code("morph_inception/spreading.py", "class MarkerSpreading")
        + code("morph_inception/spreading.py", "class LiftedSpreading") + """
<h3>Strop šíření bez tréninku</h3><p>Cévy, jejich začátky i směry jsou ze správné odpovědi, šíří se s pevnou cenou. Směry jsou z Open úsečkou dané délky.
Měřeno na 64 obrázcích mimo testovací sadu, skript <code>data/spreading/lift_oracle.py</code>.</p>""" + table(
            ["Směry", "Otevřených směrů z 12", "Prohozené"], [
                ["bez směrů", "12,0", "13,5 %"], ["úsečka 9", "5,2", "13,7 %"], ["úsečka 13", "3,3", "13,6 %"], ["úsečka 17", "2,5", "12,5 %"],
                ["úsečka 9, céva rozšířená o pixel", "9,2", "13,4 %"], ["úsečka 13, rozšířená", "6,6", "13,0 %"],
                ["úsečka 17, rozšířená", "5,0", "13,3 %"]], numeric=1) + "<p>S vyšší cenou za změnu směru (0,2) vychází 12,8 až 14,3 %.</p>")

section("RAVIR", RAVIR_DETAILS)

section("Kontroly správnosti", "<ul>" + "".join(f"<li>{x}</li>" for x in [
    "Eroze, dilatace, Open i Close se na testovacích obrázcích shodují s OpenCV přesně (rozdíl 0,0), na hračce i v bloku pro RAVIR.",
    "Ručně nastavené elementy a výběr mají chybu 0,0000 na obou úlohách, hladká verze 0,0004. Správné řešení tedy v síti existuje.",
    "Nejlepší jeden výběr pro celý obrázek má na <code>both</code> chybu 0,093, takže úloha výběr v pixelu opravdu vyžaduje.",
    "Přidání nových variant nezměnilo starší: síť <code>pixel</code> uložená dřív dá v novém kódu stejnou chybu na všechna místa.",
    "Data čtyř starších úloh jsou po přidání <code>both</code> bit po bitu stejná.",
    "Bloky pro RAVIR s morfologií a bez ní mají oba 23 601 parametrů a na začátku tréninku dávají přesně stejný výstup jako původní SLOctolyzer.",
    "Šíření s nulovou cenou dává stejný výsledek jako <code>skimage.morphology.reconstruction</code> (rozdíl 3e-8).",
    "Šíření za SLOctolyzerem má na začátku váhu nula, takže výstup je přesně stejný jako bez něj, a gradient do něj jde.",
    "Všechny parametry bloku dostávají gradient a váhy větví mají součet 1.",
]) + "</ul>")

section("Co udělali subagenti", "<p>Subagent je samostatný pomocník, který dostane zadání a vrátí zprávu. V jednu chvíli běžel nejvýš jeden. Ostatní "
        "pokusy, reporty a vyhodnocení dělal hlavní Claude.</p>" + table(["Zadání", "Co udělal", "Kde to je"], [
            ["Čtvrtá úloha s bílým a černým šumem (před nocí)", "Úloha <code>mixed</code> a první zjištění, že původní SE výběr nepřepne.",
             "<code>morph_inception/data.py</code>, <code>results/mixed.png</code>"],
            ["Pět nápadů z literatury", "Teplota, náhoda, hladká morfologie, víc statistik a výběr v pixelu. Ladění na startech 100 až 102, pak 115 "
             "tréninků. Přidal úlohu <code>both</code>, ručně nastavené správné řešení a pokutu za nerovnoměrné větve. Pokusy 3 až 7 v přehledu.",
             "<code>morph_inception/ideas.py</code>, <code>results/ideas.md</code>"],
            ["Četba článku PDE-G-CNN", "Doslova přečetl oddíly 1 až 4.2 včetně důvodu, proč se mají cévy na křížení rozdělit podle směrů. Tabulku výsledků "
             "získal jen ze strojového souhrnu, proto ji nepoužíváme.", "pokus 12 v přehledu"]]))

section("Chyby cestou a změny plánu", table(["Co se stalo", "Jak to dopadlo"], [
    ["Pětkrát vyšší rychlost učení elementů (první pokus)", "Open i Close se zhoršily na 0,062, vrátili jsme se k běžné."],
    ["Elementy začínaly náhodně mezi −0,5 a 0", "Často skončily posunuté a uříznuté, protože Open i Close jsou pro posunutý element stejné. Pomohl začátek plným čtvercem."],
    ["První verze úlohy <code>both</code> hodnotila i dělicí čáru", "I ručně nastavené řešení tam mělo chybu 0,029. Pás u čáry se nehodnotí, žádný konečný běh starou verzi nepoužil."],
    ["Teplota 30 podle článku a ostrost 5 → 100", "V ladění horší, vyměněno před konečnými běhy."],
    ["Statistiky + náhoda (0,026) a statistiky + náhoda + hladká (0,019)", "Zkoušené jen při ladění, v konečných bězích se neopakovaly."],
    ["Kreslení grafů spadlo na uvozovkách v Pythonu 3.10", "Opraveno, tréninků se to netýkalo."],
    ["První spuštění na RAVIR spadlo", "Funkce <code>set_seed</code> nebere číslo. Opraveno, všech devět běhů se pustilo znovu. Záznam je v <code>data/ravir/crashed_seed_argument</code>."],
    ["Pět běhů obyčejné CNN na cévách spadlo na paměť grafiky", "Vedle nich běžel RAVIR. Spuštěné znovu, záznam je v <code>data/vessels/crashed_memory</code>."],
    ["Šíření se v 7 z 10 běhů nic nenaučilo", "Cena kroku se v prvních 250 krocích naučila kladná (+0,02 až +0,03), obě třídy dorostly k maximu a rozdíl i gradient byly nula. Opraveno omezením ceny. Staré běhy zůstaly v tabulce jako <code>geo_morph</code>."],
    ["Ladění šíření ukázalo vlastní značky jako jasně lepší", "Srovnání nebylo férové: jeden ladicí skript běžel bez augmentace, druhý s ní. V konečných bězích jsou obě verze podobné."],
    ["Malé sítě na RAVIR dvakrát spadly na paměť grafiky", "Nejdřív osm, pak jedenáct běhů hned na začátku, protože jich běželo moc najednou. Po změření spotřeby (1,6 až 2,0 GB na běh) se pustily znovu po dvou. Záznamy jsou v <code>data/small/crashed_memory</code> a <code>crashed_memory_2</code>."],
    ["Malé sítě měly mít 150 epoch", "Kvůli času jich mají 100. Ladicí start se 150 dal stejné pořadí."],
    ["Velká obyčejná CNN (<code>plain_large</code>) je horší než menší", "Nejspíš moc vysoká rychlost učení pro 224 kanálů. Závěry se o ni neopírají."],
    ["Obyčejná CNN měla v prvním kole 0,062 a teď 0,055", "Stejná data, jiné náhodné pořadí. Její starty hodně kolísají (0,038 až 0,075)."],
]))

section("Jak to zopakovat", """<pre><code>cd ~/RAVIR
source .venv/bin/activate

python morph_inception/train.py opening            # nebo closing, cnn, mixed
python morph_inception/plots.py
python morph_inception/ideas.py both smooth_pixel --seed 0
python morph_inception/ideas_plots.py

python research/finetune.py --arm input_choice --seed 42 --name night_input_choice_42
python research/finetune.py --arm input_gated  --seed 42 --name night_input_gated_42
python morph_inception/vessels.py choice --pictures 16 --seed 0
python morph_inception/spreading.py geo_limited --pictures 16 --seed 0
python morph_inception/spreading.py lift_morph --pictures 2048 --seed 0
python research/finetune.py --arm trace_morph --seed 42 --name night_trace_morph_42
python research/small_spreading.py local_morph --seed 0 --epochs 100

python research/night/report_prehled.py            # znovu vyrobí reporty z výsledků
python research/night/report_podrobny.py</code></pre>
<p>Jeden běh hračky trvá asi půl minuty, u velkých bloků déle. Trénink na grafice není do poslední číslice opakovatelný.</p>""" + table(["Kde", "Co tam je"], [
    ["<code>morph_inception/</code>", "hračka: síť, data, trénink, nápady, obrázky"],
    ["<code>morph_inception/results/ideas.md</code>", "poznámky agenta ke všem nápadům a váhy všech startů"],
    ["<code>morph_network.py</code>", "morfologické vrstvy a blok pro RAVIR"],
    ["<code>research/finetune.py</code>", "pokusy na RAVIR se SLOctolyzerem"],
    ["<code>research/small_spreading.py</code>", "malé sítě na RAVIR od nuly"],
    ["<code>research/night/data/</code>", "výpisy všech běhů, ladění a pomocné skripty"],
    ["<code>research/night/LOG.md</code>", "deník s hypotézami zapsanými předem"]]))

L = lambda i, name: f'<a href="https://arxiv.org/abs/{i}">{name}</a>'
section("Literatura", "<p>Sloupec vpravo říká, z čeho jsme opravdu vycházeli. Celé články jsme nečetli, jen uvedené pasáže.</p>" + table(["Článek", "Co z něj používáme", "Co jsme četli"], [
    [L("1709.01507", "Hu a kol.: Squeeze-and-Excitation Networks, 2017"), "výběr větví z průměrů", "princip, bez ověřování v textu"],
    [L("1903.06586", "Li a kol.: Selective Kernel Networks, 2019"), "softmax mezi větvemi", "popis výběru"],
    [L("1912.03458", "Chen a kol.: Dynamic Convolution, 2020"), "teplota: rovnoměrný výběr na začátku", "oddíl 4.2 a tabulku teplot"],
    [L("1711.11503", "Veit, Belongie: Adaptive Inference Graphs, 2018"), "náhoda ve výběru, vyvažování", "oddíl o bráně a cílové četnosti"],
    [L("2102.10038", "Kirszenberg a kol.: Going beyond p-convolutions, 2021"), "hladká morfologie SMorph; ostrost se u nich učí, u nás je daná", "definici SMorph"],
    [L("2403.12975", "Blusseau: Training morphological neural networks, 2024"), "proč se elementy zasekávají, začátek od nul, blok u vstupu", "praktické důsledky"],
    [L("1807.06521", "Woo a kol.: CBAM, 2018"), "maximum vedle průměru", "oddíl o kanálové pozornosti"],
    [L("1903.10829", "Lee a kol.: SRM, 2019"), "směrodatná odchylka", "definici statistik"],
    [L("2103.04026", "Li a kol.: Morphological Operation Residual Blocks, 2021"), "morfologie v paralelních větvích podle Inception", "metodu a výsledky"],
    [L("1709.05495", "Sazak a kol.: Multiscale Bowler-Hat Transform, 2018"), "Open úsečkami v 10 až 12 směrech, delšími než tloušťka cévy", "metodu a doporučené nastavení"],
    ['<a href="https://doi.org/10.1109/83.931095">Zana, Klein: Segmentation of vessel-like patterns, 2001</a>', "původní nápad s úsečkami pro cévy", "jen popis v jiných článcích"],
    [L("2001.09046", "Smets a kol.: PDE-based Group Equivariant CNNs, 2020"), "šíření zvlášť podle směru, dilatace jako vrstva", "oddíly 1 až 4.2; tabulku výsledků jen ve strojovém souhrnu"],
    [L("2402.03166", "Morano a kol.: RRWNet, 2024"), "popis prohozených úseků jako hlavní chyby sítí", "abstrakt a úvod"],
    [L("1903.01330", "Joint segmentation and classification of retinal arteries/veins, 2019"), "šíření třídy po stromu cév po síti", "jen souhrn z vyhledávače"],
    ['<a href="https://bmvc2022.mpi-inf.mpg.de/480/">Velasco-Forero, Rhim, Angulo: Fixed Point Layers, BMVC 2022</a>', "morfologická rekonstrukce jako vrstva", "jen souhrn, text nešel stáhnout"],
    [L("2605.12528", "Hu a kol.: MorphOPC, 2026"), "naučená brána mezi dilatací a erozí, pro srovnání", "bránu a tabulku vlivu částí"],
    [L("2505.09710", "Fotopoulos, Maragos: Deep Morphological Neural Networks, 2025"), "řídké gradienty v morfologických sítích", "úvod a oddíl o gradientech"]]))

toc = "<nav><ol>" + "".join(f'<li><a href="#{key}">{title}</a></li>' for key, title, _ in SECTIONS) + "</ol></nav>"
page("Noční výzkum: podrobný report", f"""
<h1>Výběr morfologické operace: podrobný report</h1>
<p class="lead">Noc 26. prosince 2026. Krátké shrnutí je v <a href="report_prehled.html">přehledném reportu</a>.</p>{toc}""" + "".join(b for *_, b in SECTIONS),
     "report_podrobny.html")
