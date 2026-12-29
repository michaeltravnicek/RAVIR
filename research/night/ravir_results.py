# Texts and numbers about RAVIR for both reports.

import json

import numpy as np

from make_reports import ROOT, code, dots, number, ravir, table

ARMS = {"none": "beze změny (jen delší trénink)", "input_gated": "blok jen s konvolucemi", "input_choice": "blok s morfologií"}
SPREAD = {"none": "beze změny (jen delší trénink)", "trace_morph": "morfologické šíření", "trace_conv": "šíření váženým průměrem",
          "marker_morph": "šíření z vlastních značek", "marker_conv": "značky, vážený průměr", "marker_local": "jen značky, bez šíření"}
SMALL = {"local": "malá CNN (dosah 17 px)", "local_morph": "malá CNN + šíření", "local_conv": "malá CNN + vážený průměr",
         "unet": "malý U-Net", "unet_morph": "malý U-Net + šíření"}
KIND = {"none": "choice", "input_gated": "cnn", "input_choice": "best", "trace_morph": "best", "marker_morph": "best",
        "trace_conv": "cnn", "marker_conv": "cnn", "marker_local": "cnn"}


def dice(arm: str, key: str = "with_ours", what: str = "voted") -> list[float]:
    return [run[key][what] for run in ravir().get(arm, [])]


def average(arm: str, key: str = "with_ours", what: str = "voted", digits: int = 3) -> str:
    v = dice(arm, key, what)
    return number(float(np.mean(v)), digits) if v else "zatím není"


def starts(arms) -> str:
    n = min(len(dice(arm)) for arm in arms)
    return {0: "ještě běží", 1: "1 start"}.get(n, f"{n} starty")


STARTS, SPREAD_STARTS = starts(ARMS), starts(SPREAD)
swapped = lambda arm: number(100 * float(np.mean(dice(arm, what="swapped"))), 1) + " %" if dice(arm) else "zatím není"



def small(variant: str, key: str = "swapped", pictures: str = "validation") -> list[float]:
    files = [ROOT / f"research/results/small_{variant}_{seed}.json" for seed in range(3)]
    return [json.loads(f.read_text())[pictures][key] for f in files if f.exists()]


def small_share(variant: str, pictures: str = "validation") -> str:
    v = small(variant, "swapped", pictures)
    return number(100 * float(np.mean(v)), 1) + " %" if v else "zatím není"


def small_chart() -> str:
    kind = {"local_morph": "best", "unet_morph": "best", "local_conv": "cnn"}
    return '<div class="chart">' + dots([(name, kind.get(v, "choice"), small(v)) for v, name in SMALL.items()], 0.1, 0.4, 0.05,
                                        "podíl prohozených pixelů cév na RAVIR", "vlevo je lepší") + "</div>"


RAVIR_ANSWER = f"""<p><b>Na jednoduchých úlohách ano, na skutečných snímcích to nepomohlo.</b></p>
<ul><li>Síť si sama najde Open i Close. Aby vybírala podle obrázku, musí vidět víc než průměr, nebo vybírat v každém pixelu.</li>
<li>Výběr operace má výhodu jen u velmi malé sítě na úloze, která je z morfologie vyrobená. Ve větší síti se skoro ztratí.</li>
<li>Nejslibnější je jiné použití: šíření třídy podél cévy. Na hračce se 16 obrázky prohodí méně cév než větší U-Net,
a ještě méně, když se šíří zvlášť v každém směru cévy.</li>
<li>Na RAVIR nepomohl výběr operace ani šíření. Výběr: Dice {average('input_choice')} s morfologií,
{average('input_gated')} s konvolucemi, {average('none')} beze změny ({STARTS}).</li></ul>"""

SMALL_VERDICT = '<span class="verdict no">ne</span>'
RAVIR_ROWS = [["13. Výběr v pixelu na RAVIR", '<a href="https://arxiv.org/abs/2403.12975">Blusseau 2024</a> (blok u vstupu)',
               f"Dice {average('input_choice')}, s konvolucemi {average('input_gated')}, beze změny {average('none')}",
               '<span class="verdict no">ne</span>'],
              ["14. Šíření třídy za SLOctolyzerem", "pokus 11",
               f"prohozeno {swapped('trace_morph')}, beze změny {swapped('none')}", '<span class="verdict no">ne</span>'],
              ["15. Šíření na RAVIR s malou sítí", "pokus 11",
               f"prohozeno {small_share('local_morph')}, bez šíření {small_share('local')}, malý U-Net {small_share('unet')}", SMALL_VERDICT]]


def chart(arms: dict[str, str] = ARMS) -> str:
    return '<div class="chart">' + dots([(name, KIND[arm], dice(arm)) for arm, name in arms.items()], 0.77, 0.81, 0.01,
                                        "Dice společně s našimi sítěmi, po hlasování", "vpravo je lepší",
                                        reference=(0.7895, "bez bloku 0,7895")) + "</div>"


SMALL_WHY = (
    "Na hračce je třída vidět na začátku cévy a jinde nic, takže se šíří správná informace. Na RAVIR má síť slabé a často chybné odhady všude: "
    "ve 35 % úseků malé CNN jsou jisté pixely obou tříd zároveň (změřeno). Dilatace bere nejsilnější odhad, i když je špatný, a roznese ho dál "
    "(pravděpodobné). U-Net se šířením prohazuje o něco méně, ale najde méně cév, takže jeho Dice klesl.")


def starts_small() -> str:
    n = min(len(small(v)) for v in SMALL)
    return {0: "běží", 1: "1 start"}.get(n, f"{n} starty")


def RAVIR_CARDS(card, YES, PART, NO, A):
    return [card("13. Výběr v pixelu na skutečných snímcích RAVIR", NO,
                 "Tenké i tlusté cévy jsou v jednom snímku vedle sebe, takže by se operace měla volit podle místa.",
                 f"{A['blu']} čeká, že se morfologie nejlíp učí blízko vstupu, proto je blok úplně na začátku sítě.",
                 "Dva bloky před doučeným SLOctolyzerem, 23 601 parametrů, foldy 1 a 2 (8 snímků). Kontroly: stejný blok jen s konvolucemi "
                 f"a síť bez bloku. {STARTS.capitalize()} pro každou variantu.",
                 f"Dice {average('input_choice')} s morfologií, {average('input_gated')} s konvolucemi, {average('none')} beze změny. "
                 "Podmínka pro spuštění všech pěti foldů (zlepšení o 0,01) nesplněná.",
                 "SLOctolyzer už cévy najít umí a zbylé chyby jsou jinde: v přesné hranici a v záměně tepen a žil. Ani jedno filtr u vstupu "
                 "neopraví (pravděpodobné). Stejně dopadla i hračka s cévami.", chart()),
            card("14. Šíření třídy za SLOctolyzerem", NO,
                 "Prohozené úseky jsou na RAVIR druhá největší chyba. Šíření na hračce fungovalo s málo snímky a RAVIR jich má 18.",
                 "Pokus 11.",
                 "Šíření na konci doučeného SLOctolyzeru, buď z míst, kde si je síť jistá, nebo z vlastních značek. Kontroly: vážený průměr a "
                 f"stejné značky bez šíření. {SPREAD_STARTS.capitalize()} pro každou variantu, foldy 1 a 2.",
                 f"Dice {average('trace_morph')} se šířením, {average('trace_conv')} s váženým průměrem, {average('none')} beze změny. "
                 f"Vlastní značky mají {average('marker_morph')} se šířením i {average('marker_local')} bez něj. Prohozených pixelů je {swapped('trace_morph')}, beze změny {swapped('none')}.",
                 "Síť šíření skoro nepoužívá, jeho naučená váha zůstala u nuly (0,02). Na trénovacích snímcích má totiž jen 1,8 % prohozených "
                 "pixelů, na nových 5,7 %, takže se při doučování nemá co opravovat. Když váhu vynutíme, Dice klesne z 0,791 až na 0,760, "
                 "protože se šíří i chyby: skoro polovinou prohozených pixelů si je síť hodně jistá (vše změřeno).",
                 chart({k: v for k, v in SPREAD.items() if dice(k)})),
            card("15. Šíření na RAVIR s malou sítí bez předtrénování", SMALL_VERDICT,
                 "SLOctolyzer je velký a předtrénovaný. Na hračce šíření pomohlo malé síti s málo daty, tak jsme stejné podmínky zopakovali na RAVIR.",
                 "Pokus 11.",
                 "Stejné malé sítě jako na hračce, učené od nuly na 14 až 15 snímcích, rozlišení 384×384, foldy 1 a 2, "
                 f"{starts_small()} pro každou variantu. Jde jen o to, kdy šíření pomáhá, na dobrý Dice jsou sítě moc malé.",
                 f"Prohozených pixelů: malá CNN {small_share('local')}, se šířením {small_share('local_morph')}, s váženým průměrem "
                 f"{small_share('local_conv')}, malý U-Net {small_share('unet')}, U-Net se šířením {small_share('unet_morph')}.",
                 SMALL_WHY, small_chart())]


def small_table() -> str:
    rows = [[f"{name}<br><code>{v}</code>", small_share(v), small_share(v, "training"), number(float(np.mean(small(v, "voted"))), 3),
             number(float(np.mean(small(v, "vessels"))), 3), " ".join(number(100 * x, 1) for x in small(v))] for v, name in SMALL.items() if small(v)]
    return table(["Varianta", "Prohozené", "Prohozené na trénovacích", "Dice", "Cévy bez tříd", "Starty 0 až 2 v %"], rows, numeric=1) if rows else ""


def details() -> str:
    rows = []
    for arm, name in {**ARMS, **SPREAD}.items():
        for run in ravir().get(arm, []):
            a, w = run["alone"], run["with_ours"]
            rows.append([f"{name}<br><code>{arm}</code>", run["args"]["seed"], number(a["plain"], 4), number(a["voted"], 4), number(w["voted"], 4),
                         f"{number(100 * w['swapped'], 1)} %", number(w["vessels"], 4)])
    return """<p>Začínáme od doučených modelů SLOctolyzeru z křížové validace, fold <i>k</i> vždy z foldu <i>k</i>, takže síť nikdy neviděla své validační
snímky. Trénink: 30 epoch, dávka 1 s akumulací 2, AdamW, rychlost učení 0,00002 pro původní síť a 0,001 pro nový blok (elementy 20× víc), OneCycle,
16bitová přesnost. Hodnotí se vždy poslední epocha, nic se nevybírá podle validace.</p>
<p>Blok se přičítá ke vstupu a jeho poslední vrstva začíná od nuly, takže síť na začátku počítá přesně totéž co předtím. <b>Samotná</b> = jen tato síť,
<b>společně</b> = průměr s našimi sítěmi ResNet34, vše po hlasování po úsecích cévy.</p>""" + table(
        ["Varianta", "Seed", "Samotná, bez hlasování", "Samotná", "Společně", "Prohozené", "Cévy bez tříd"], rows, numeric=1) + chart({**ARMS, **SPREAD}) + (
        "<h3>Proč šíření nic nezměnilo</h3><p>Skript <code>data/ravir/why_spreading.py</code>, jen diagnóza na foldech 1 a 2. Šíření přidané "
        "k hotovému SLOctolyzeru s vynucenou váhou:</p>" + table(["Váha", "Dice po hlasování", "Prohozené", "Cévy bez tříd"], [
            ["0", "0,7906", "7,1 %", "0,855"], ["0,02", "0,7906", "7,1 %", "0,855"], ["0,05", "0,7896", "7,2 %", "0,855"],
            ["0,1", "0,7877", "7,2 %", "0,853"], ["0,2", "0,7814", "7,4 %", "0,848"], ["0,5", "0,7600", "7,7 %", "0,826"]], numeric=1) +
        "<p>Naučené váhy: 0,021 a 0,021 (<code>trace_morph</code>, seed 42, dva foldy), 0,001 a −0,006 (<code>marker_morph</code>). Rozdíl pravděpodobnosti "
        "tepny a žíly má medián 0,99 u správných a 0,75 u prohozených pixelů, 46 % prohozených má přes 0,8.</p>" + code("research/finetune.py", "class MarkerHead") +
        "<h3>Malé sítě od nuly</h3><p>AdamW 0,005, OneCycle, 100 epoch, dávka 2, rozlišení 384×384, vyhodnocení v 768×768. "
        "Skript <code>research/small_spreading.py</code>.</p>" + small_table() + small_chart() +
        "<p>Běh <code>none</code> se seedem 42 dal na čtyři desetinná místa stejný výsledek jako stejný běh z minulého výzkumu, takže měření jde zopakovat.</p>")


RAVIR_DETAILS = details()
