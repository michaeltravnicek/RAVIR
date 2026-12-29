# The clear morning report: what was tried, the idea, where it comes from, the result and why it did not work.

import numpy as np

from make_reports import (LEGEND, NAMES, both_pictures, dots, errors, first_pictures, mean, number, page, table)
from ravir_results import RAVIR_ANSWER, RAVIR_CARDS, RAVIR_ROWS
from toy_results import lift_picture, spreading_chart, spreading_pictures, value, values, vessel_pictures

A = {
    "se": '<a href="https://arxiv.org/abs/1709.01507">Squeeze-and-Excitation, Hu 2017</a>',
    "dy": '<a href="https://arxiv.org/abs/1912.03458">Dynamic Convolution, Chen 2020</a>',
    "aig": '<a href="https://arxiv.org/abs/1711.11503">ConvNet-AIG, Veit a Belongie 2018</a>',
    "smorph": '<a href="https://arxiv.org/abs/2102.10038">SMorph, Kirszenberg 2021</a>',
    "blu": '<a href="https://arxiv.org/abs/2403.12975">Blusseau 2024</a>',
    "cbam": '<a href="https://arxiv.org/abs/1807.06521">CBAM, Woo 2018</a>',
    "srm": '<a href="https://arxiv.org/abs/1903.10829">SRM, Lee 2019</a>',
    "sk": '<a href="https://arxiv.org/abs/1903.06586">Selective Kernel, Li 2019</a>',
    "inc": '<a href="https://arxiv.org/abs/2103.04026">morfologické bloky v 3D U-Netu, Li 2021</a>',
}
YES, PART, NO = ('<span class="verdict yes">ano</span>', '<span class="verdict part">zčásti</span>',
                 '<span class="verdict no">ne</span>')
M, B = (lambda v: mean(errors("mixed", v))), (lambda v: mean(errors("both", v)))


def card(title: str, verdict: str, idea: str, source: str, tried: str, result: str, why: str, extra: str = "") -> str:
    return (f"<article><h3>{title}</h3><p>Pomohlo to? {verdict}</p><dl><dt>Myšlenka</dt><dd>{idea}</dd><dt>Odkud</dt><dd>{source}</dd>"
            f"<dt>Co jsme zkusili</dt><dd>{tried}</dd><dt>Výsledek</dt><dd>{result}</dd><dt>Proč to tak je</dt><dd>{why}</dd></dl>{extra}</article>")


def chart(task: str, variants: list[tuple[str, str]], reference=None) -> str:
    return '<div class="chart">' + dots([(NAMES[v], kind, errors(task, v)) for v, kind in variants], 0, 0.08, 0.02,
                                        "chyba na nových obrázcích", "vlevo je lepší", reference=reference) + "</div>"


def S(variant: str, pictures: int = 16) -> str:
    v = values("spreading", variant, pictures, "swapped")
    return number(100 * float(np.mean(v)), 1) + "&nbsp;%" if v else "zatím není"


LIFT = PART
LIFT16 = f"{S('lift_morph')} proti {S('geo_limited')} bez směrů" if values("spreading", "lift_morph", 16) else "ještě běží"
SPREAD_ROW = [f"prohozeno {S('geo_limited')}, větší U-Net {S('unet_large')} (16 obrázků); s 2 048 obrázky {S('geo_limited', 2048)} proti {S('unet_large', 2048)}", PART]
SPREAD_CARD = card(
    "11. Šíření třídy podél cévy", PART,
    "Jestli je céva tepna, nebo žíla, jde někdy poznat jen na kousku. Morfologická rekonstrukce tu informaci roznese po celé cévě: "
    "opakuje dilataci, ale nepustí ji mimo cévu.",
    'Prohazování úseků popisuje jako hlavní chybu <a href="https://arxiv.org/abs/2402.03166">RRWNet, Morano 2024</a>. Rekonstrukci jako '
    'vrstvu sítě má <a href="https://bmvc2022.mpi-inf.mpg.de/480/">Velasco-Forero 2022</a> (četli jsme jen souhrn).',
    "Tepny a žíly, které se kříží a jejichž třída je vidět jen na prvních 7 pixelech. Síť s dosahem 17 pixelů a za ní 80 kroků šíření. "
    "Kontroly: totéž s váženým průměrem místo maxima a dva U-Nety. Pět startů, trénink na 16 a na 2 048 obrázcích.",
    f"Se 16 obrázky prohodí šíření {S('geo_limited')} pixelů cév, malý U-Net {S('unet')} a větší U-Net {S('unet_large')}. Lepší bylo ve "
    f"všech pěti startech. S 2 048 obrázky se pořadí otočí: šíření {S('geo_limited', 2048)}, větší U-Net {S('unet_large', 2048)}. "
    f"Vážený průměr nefunguje v žádném případě ({S('geo_conv')} a {S('geo_conv', 2048)}).",
    "Šíření má pravidlo „jedna céva, jedna třída“ zabudované, U-Net se ho musí naučit z dat. S málo obrázky to nestihne, s mnoha ano. "
    "Šíření naopak s více daty skoro nezlepší, protože na křížení třída přeteče do druhé cévy (vidět na obrázcích). První verze se v 7 z 10 "
    "běhů nenaučila nic, protože se cena kroku naučila kladná a obě třídy zaplavily všechno (změřeno). Pomohlo cenu omezit na nejvýš nulu.",
    spreading_chart(16) + spreading_chart(2048) + spreading_pictures()
    + '<p class="legend">Červená a modrá jsou dvě třídy. Obrázky jsou ze sítí trénovaných na 16 obrázcích.</p>')
LIFT_ROW = ["12. Šíření zvlášť pro každý směr cévy", '<a href="https://arxiv.org/abs/2001.09046">PDE-G-CNN, Smets 2020</a>',
            f"prohozeno {S('lift_morph', 2048)}, bez směrů {S('geo_limited', 2048)}, větší U-Net {S('unet_large', 2048)} (2 048 obrázků)", LIFT]
LIFT_CARD = card(
    "12. Šíření zvlášť pro každý směr cévy", LIFT,
    "Na křížení mají dvě cévy různý směr. Když se třída šíří v každém směru zvlášť, neměla by přetéct do druhé cévy.",
    '<a href="https://arxiv.org/abs/2001.09046">PDE-G-CNN, Smets 2020</a>. Píšou, že metody přímo na obrázku na kříženích cév selhávají a že '
    "pomůže rozdělit obrázek podle směrů. Dilatace je u nich také vrstva sítě.",
    "12 směrů po 15 stupních. Síť řekne, které směry v pixelu platí, a dilatace jde jen podél nich. Kontrola: totéž s váženým průměrem. "
    "Pět startů, 2 048 obrázků, šíření ve směrech i na 16.",
    f"Prohozeno {S('lift_morph', 2048)} se směry, {S('geo_limited', 2048)} bez nich, {S('lift_conv', 2048)} s váženým průměrem, "
    f"{S('unet', 2048)} malý U-Net a {S('unet_large', 2048)} větší U-Net. Se 16 obrázky {LIFT16}.",
    "Na dvou cévách křížených pod 45 stupni funguje rozdělení bez chyby. Většina chyb ale vzniká, když se cévy dotknou pod malým úhlem nebo "
    "běží přes sebe, a tam je směr skoro stejný (vidět na obrázcích). Se směry ručně spočítanými ze správné odpovědi zůstává kolem 13 % prohozených (změřeno), "
    "naučené směry jsou lepší. Pravidlo pro souběžné cévy ale šíření nemá a větší U-Net se ho z dat naučí.",
    lift_picture() + '<p class="legend">Osm nejhorších obrázků, vše kromě šíření převzaté ze správné odpovědi.</p>'
    + spreading_chart(16, ("geo_limited", "lift_morph", "unet", "unet_large"))
    + spreading_chart(2048, ("geo_limited", "lift_morph", "lift_conv", "unet", "unet_large")))

overview = table(["Pokus", "Odkud", "Výsledek", "Pomohlo?"], [
    ["1. Síť se sama naučí Open a Close", A["inc"] + ", " + A["se"], "správné pořadí v 10 z 10 startů", YES],
    ["2. SE pozná podle obrázku, co má dělat", A["se"], "chyba 0,045, výběr se nepřepíná", NO],
    ["3. Rovnoměrný výběr na začátku (teplota)", A["dy"], f"{M('softmax')} → {M('temperature')}", NO],
    ["4. Náhoda ve výběru", A["aig"], f"{M('softmax')} → {M('gumbel')}", NO],
    ["5. Hladká morfologie", A["smorph"], f"{M('softmax')} → {M('smooth')}", PART],
    ["6. Víc statistik pro SE", A["cbam"] + ", " + A["srm"], f"{M('softmax')} → {M('statistics')}", YES],
    ["7. Výběr v každém pixelu", "úprava " + A["sk"], f"{B('softmax')} → {B('smooth_pixel')} (oba šumy v obrázku)", YES],
    ["8. Kontrola: stejný výběr bez morfologie", "vlastní", f"{B('gated_conv')} s jedním selháním, s morfologií {B('pixel')}", PART],
    ["9. Drží náskok i ve větší síti?", "vlastní", f"{B('block_choice')} s morfologií, {B('block_gated')} bez ní", NO],
    ["10. Hledání cév, i s málo obrázky", '<a href="https://arxiv.org/abs/1709.05495">bowler-hat, Sazak 2018</a>',
     f"Dice {value('vessels', 'choice', 16)}, jen konvoluce {value('vessels', 'gated', 16)} (16 obrázků)", NO],
    ["11. Šíření třídy podél cévy", '<a href="https://arxiv.org/abs/2402.03166">RRWNet, Morano 2024</a> (problém)', *SPREAD_ROW],
    LIFT_ROW,
    *RAVIR_ROWS])

cards = "".join([
    card("1. Naučí se síť Open a Close sama?", YES,
         "Dát síti v každé vrstvě na výběr erozi, dilataci a konvoluci a nechat ji, ať si vybere podle dat.",
         f"Paralelní větve jako u Inception: {A['inc']}. Výběr: {A['se']}. Přesně tuhle kombinaci jsme v literatuře nenašli.",
         "Dvě vrstvy, elementy 5×5, tři úlohy: Open, Close a dvouvrstvá CNN. Pět startů na úlohu.",
         "U Open vybrala erozi a pak dilataci, u Close naopak, pokaždé správně. U Open našla i tvar elementu, kosočtverec. "
         "Chyba prvního startu je 0,002 a 0,010, obyčejná CNN má 0,047 a 0,058.",
         "Open i Close se z erozí a dilatací dají složit přesně, takže správné řešení v síti je. SE tu ale obrázek nevnímá: pevná "
         "čísla místo něj dají stejnou chybu (změřeno), protože každá síť řeší jen jednu úlohu.",
         "<p>Síť, která se naučila Open:</p>" + first_pictures("opening")),
    card("2. Jedna síť pro bílý i černý šum", NO,
         "Když je v obrázku bílý šum, je správně Open, u černého Close. SE to musí poznat z obrázku.",
         A["se"] + ". Úloha je vlastní.", "Stejná síť, půlka obrázků s bílým a půlka s černým šumem, pět startů.",
         "Výběr se nepřepnul v žádném z pěti startů. Síť našla jeden kompromis pro oba šumy, chyba 0,045.",
         "Informace v síti je: z průměrů, které SE dostává, jde druh šumu v první vrstvě poznat na 100 % (změřeno). Trénink ji "
         "nevyužije, protože se průměry mezi obrázky liší jen málo a kompromis najde dřív (pravděpodobné)."),
    card("3. Rovnoměrný výběr na začátku", NO,
         "Když síť vybírá ostře hned od začátku, ostatní větve se skoro neučí. Teplota výběr nejdřív zrovnoměrní.",
         A["dy"] + ", tam teplota 30.", "Teplota 5, která v první polovině tréninku klesá na 1. Zkoušeli jsme i 10 a 30, byly horší.",
         f"Chyba {M('temperature')}, bez teploty {M('softmax')}. Rozdíl je v šumu.",
         "Černý šum měl správný výběr vždy, u bílého zůstala první vrstva směsí (změřeno). Větve se naučily, ale průměr pořád říká "
         "o obrázku málo (pravděpodobné)."),
    card("4. Náhoda ve výběru", NO,
         "Bez náhody se výběr zhroutí na stejný pro všechny obrázky. Šum v tréninku tomu má zabránit.",
         A["aig"], "Gumbelův šum jen při tréninku. Navíc varianta s pokutou, aby se větve používaly rovnoměrně.",
         f"Chyba {M('gumbel')}, s pokutou {M('gumbel_balance')}, tedy hůř.",
         "Výběr je rozhodný, ale často špatně: u bílého šumu vybral třikrát konvoluci (změřeno). Náhoda přidá rozhodnost, ne "
         "informaci. Pokuta tlačí ke třetině pro každou větev, jenže správné řešení konvoluci nepoužívá."),
    card("5. Hladká morfologie", PART,
         "U tvrdého maxima se učí jen pixel elementu, který vyhrál. Ostatní se zaseknou. Vážený průměr učí všechny.",
         f"{A['smorph']}, příčinu zasekávání vysvětluje {A['blu']}.",
         "Průměr vážený ostrostí, která během tréninku roste z 10 na 50, takže se na konci skoro rovná maximu.",
         f"Sama jen {M('smooth')}. Společně s ostatními nápady ale pokaždé zlepší výsledek.",
         "Jeden ze šumů je skoro přesně, pro druhý výběr sáhne po konvoluci (změřeno). Opravuje elementy, ne výběr."),
    card("6. Víc statistik pro SE", YES,
         "Pár bílých teček průměr obrázku skoro nezmění, ale maximum hned. SE proto dostane i maximum, minimum a rozptyl.",
         f"Maximum {A['cbam']}, směrodatná odchylka {A['srm']}, minimum jsme přidali kvůli černým tečkám.",
         "Čtyři čísla místo jednoho pro každou větev, samostatně i v kombinacích.",
         f"Chyba klesla z {M('softmax')} na {M('statistics')}, s hladkou morfologií na {M('smooth_statistics')}. Výběr se přepíná ve 4 z 5, "
         "v kombinaci v 5 z 5 startů.",
         "Chyběla informace, ne trénink. Zbytek chyby je v nepřesných elementech: ideální výběr by ji ve čtyřech dobrých startech "
         "zmenšil nejvýš o 0,002 (změřeno). Úplně čistý (pod 0,015) není žádný běh.",
         chart("mixed", [("plain", "cnn"), ("plain_wide", "cnn"), ("softmax", "choice"), ("temperature", "choice"),
                         ("gumbel", "choice"), ("gumbel_balance", "choice"), ("smooth", "choice"), ("statistics", "choice"),
                         ("temperature_gumbel_statistics", "choice"), ("smooth_statistics", "best")])
         + '<p class="legend">Jedna tečka je jeden náhodný start, svislá čára průměr. Úloha s bílým nebo černým šumem.</p>'),
    card("7. Výběr v každém pixelu", YES,
         "Když jsou v jednom obrázku oba šumy, jedna váha pro celý obrázek nestačí. Každý pixel si vybere sám.",
         f"Výběr větví je {A['sk']}, ale tam platí pro celý obrázek. Výběr morfologické operace v pixelu jsme v krátké rešerši nenašli.",
         "Dvě malé konvoluce spočítají váhy větví pro každý pixel. Obrázek dělí náhodná čára, na jedné straně je bílý a na druhé černý šum.",
         f"Chyba {B('pixel')}, s hladkou morfologií {B('smooth_pixel')}. Výběr pro celý obrázek {B('softmax')}, CNN podobné velikosti "
         f"{B('plain_wide')}.",
         "Výběr pro celý obrázek správné řešení ani nemůže vyjádřit. Síť si ale našla vlastní trik: vybírá jen v první vrstvě, druhá "
         "dělá všude totéž (změřeno v 9 z 10 startů). Není jisté, že by trik fungoval i bez výrazných osamocených teček.",
         both_pictures() + LEGEND),
    card("8. Pomohla morfologie, nebo jen výběr?", PART,
         "Obyčejná CNN žádný výběr nemá. Férová kontrola je tatáž síť, kde jsou všechny tři větve konvoluce.",
         "Vlastní kontrola.", "Úloha s oběma šumy, stejný výběr v pixelu, stejně velká síť, pět startů.",
         f"CNN {B('plain_wide')} → výběr s konvolucemi 0,028 (čtyři starty, pátý selhal s chybou 0,144) → s morfologií {B('pixel')} → "
         f"s hladkou morfologií {B('smooth_pixel')}.",
         "Asi polovinu zlepšení proti CNN dělá samotný výběr, zbytek morfologie. Rozsahy startů se nepřekrývají (změřeno).",
         chart("both", [("plain", "cnn"), ("plain_wide", "cnn"), ("softmax", "choice"), ("statistics", "choice"), ("local", "choice"),
                        ("gated_conv", "cnn"), ("pixel", "choice"), ("smooth_pixel", "best")])
         + '<p class="legend">Oranžově sítě bez morfologie. Selhaný start leží mimo graf u pravého okraje a zvedá průměr.</p>'),
    card("9. Drží náskok i ve větší síti?", NO,
         "Větší konvoluční síť by mohla Open a Close napodobit i bez morfologie. Pak by hračka o RAVIR nic neříkala.",
         "Vlastní kontrola.", "Přesně ten blok, který jde do sítě pro RAVIR: 8 kanálů na větev, 11 417 parametrů.",
         f"S morfologií {B('block_choice')}, bez ní {B('block_gated')}, stejně velká obyčejná CNN {B('plain_large')}.",
         "Rozdíl 0,002 je v šumu a ve dvou z pěti startů vyhrála síť bez morfologie (změřeno). Větší konvoluční síť se Open a Close "
         "naučí napodobit skoro stejně dobře. Obyčejná CNN má nejspíš moc vysokou rychlost učení, dobrá kontrola to není.",
         chart("both", [("plain_large", "cnn"), ("block_gated", "cnn"), ("block_choice", "best")])),
    card("10. Hledání cév místo teček", NO,
         "Dosud byla správná odpověď vyrobená morfologií. Tady jsou tmavé zakřivené cévy, tečky, šum a nerovné pozadí a hledá se maska cév.",
         'Úsečky v mnoha směrech jsou klasika pro cévy: <a href="https://doi.org/10.1109/83.931095">Zana a Klein 2001</a>, '
         '<a href="https://arxiv.org/abs/1709.05495">bowler-hat, Sazak 2018</a>.',
         "Morfologie s výběrem v pixelu, úsečky ve 12 směrech jako další vstup a jejich kontroly. Trénink na 2 048 i jen na 16 obrázcích.",
         f"Se 16 obrázky: morfologie {value('vessels', 'choice', 16)}, jen konvoluce {value('vessels', 'gated', 16)}, úsečky "
         f"{value('vessels', 'lines', 16)}, kopie místo úseček {value('vessels', 'copies', 16)}. S 2 048 obrázky mají všechny 0,930 až 0,931.",
         "Všechny čtyři sítě jsou stejně dobré (změřeno), takže konvoluce si potřebné filtry najdou samy i z 16 obrázků. Omezuje je "
         "nejspíš šum a nejasné okraje, ne druh filtru.", vessel_pictures()),
    SPREAD_CARD,
    LIFT_CARD,
    *RAVIR_CARDS(card, YES, PART, NO, A)])

page("Noční výzkum: umí si síť vybrat morfologickou operaci?", f"""
<h1>Umí si síť sama vybrat morfologickou operaci?</h1>
<p class="lead">Přehled nočních pokusů z 26. prosince 2026. Podrobnosti, kód a všechna čísla jsou v <a href="report_podrobny.html">podrobném reportu</a>.</p>
<div class="answer">{RAVIR_ANSWER}</div>
<h2>Všechny pokusy najednou</h2>
<p>Hračka je obrázek 64×64 s tvary, tečkami a čarami. Čísla jsou průměrná chyba na nových obrázcích z pěti náhodných startů, menší je lepší.
Rozdíly do 0,003 jsou šum. Pokusy 10 až 15 mají vlastní měřítka, jsou napsaná v tabulce. Obrázek beze změny má chybu 0,15.</p>
{overview}
<h2>Pokus po pokusu</h2>
<p>U každého vysvětlení je napsané, jestli je <b>změřené</b>, nebo jen <b>pravděpodobné</b>.</p>
{cards}
""", "report_prehled.html")
