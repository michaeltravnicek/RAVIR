# Deník noci 26. 12. 2026

Plán a pravidla jsou v [PLAN.md](PLAN.md). U každého pokusu: nápad, proč by měl fungovat, nastavení, výsledek, závěr.

## Výchozí stav (3:30)

Úloha `mixed` na hračce: v obrázku je buď bílý šum (správně Open), nebo černý (správně Close). Průměrná chyba z 5 startů:

| Síť | Chyba | Přepíná se výběr podle šumu? |
|---|---|---|
| původní SE | 0,045 | ne |
| SE s normalizovaným vstupem | 0,043 | jasně ve 2 z 5 |
| totéž se softmaxem | 0,041 | ve 4 z 5, ale nikdy čisté Open |
| obyčejná CNN | 0,062 | – |

## Pokus 1: pět nápadů z literatury (běží od 3:07, subagent)

Teplota výběru, náhoda ve výběru, hladká morfologie, víc statistik pro SE a výběr v každém pixelu.

**Výsledek (3:35, 115 tréninků, podrobnosti v `morph_inception/results/ideas.md`).** Podmínku splnil výběr v pixelu.

| Úloha | Nejlepší | Chyba | Původní výběr | Podobně velká CNN |
|---|---|---|---|---|
| bílý nebo černý šum | hladká morfologie + víc statistik | 0,020 | 0,041 | 0,036 (3× víc parametrů) |
| bílý i černý v jednom obrázku | hladká morfologie + výběr v pixelu | 0,019 | 0,054 | 0,035 |

- Teplota ani náhoda samy nepomohly. Úplně čisté Open i Close (chyba pod 0,015) nemá žádný běh.
- Správné řešení v síti existuje (ručně nastavené má chybu 0,0000), chyba je tedy v tréninku.

## Pokus 2: pomohla morfologie, nebo samotný výběr? (3:45, vlastní nápad)

- **Proč:** srovnávací CNN neměla žádný výběr větví. Přidávám stejnou síť, kde jsou všechny tři větve konvoluce
  (`gated_conv`) a výběr v pixelu zůstává.
- **Hypotéza:** když pomáhá morfologie, bude `gated_conv` jasně horší než `pixel` (0,025 a 0,022) ve všech pěti startech.
- **Co by ji vyvrátilo:** stejná chyba. Pak by pomáhal jen výběr a morfologie by byla zbytečná.

## Pokus 3: výběr v pixelu na RAVIR (3:45)

- **Nápad:** blok s erozí, dilatací a konvolucí a s výběrem v každém pixelu u vstupu doučeného SLOctolyzeru (`input_choice`).
- **Proč by měl fungovat:** Blusseau 2024 čeká nejlepší učení morfologie blízko vstupu. V jednom snímku jsou tenké i tlusté
  cévy, takže by se operace měla volit podle místa.
- **Kontroly:** `none` (jen delší trénink) a `input_gated` (tři konvoluce se stejným výběrem a stejným počtem vrstev).
- **Hypotéza:** o 0,01 lepší než obě kontroly na foldech 1 a 2. **Můj odhad předem: spíš ne**, na vstupu nejsou tepny a žíly
  tvarem odlišné a prohozené úseky tvoří velkou část chyb.
- Používá tvrdé maximum. Hladká verze by na snímku 768 × 768 potřebovala asi 1 GB na každou operaci.

**Pokus 2, výsledek (3:40): morfologie pomáhá, ale asi polovinu zlepšení dělá samotný výběr.** Chyba na úloze s oběma šumy:
podobně velká CNN 0,035 → výběr mezi třemi konvolucemi 0,028 → výběr s morfologií 0,022 → hladká morfologie 0,019.
Rozsahy startů se nepřekrývají (0,027–0,029 proti 0,020–0,024). Jeden start `gated_conv` selhal úplně (0,144) a v průměru
0,028 není. Na úloze s jedním šumem je rozdíl menší: 0,029 proti 0,025.

**Pokus 3, průběh:** první spuštění spadlo hned na začátku (`set_seed` nebere číslo, moje chyba), opraveno. Místo jednoho
běhu jedou tři starty pro každou ze tří variant, stejné foldy.

## Pokus 4: udrží si morfologie náskok ve větší síti? (3:45, vlastní nápad)

- **Proč:** na hračce měla každá větev jeden kanál, blok pro RAVIR jich má 16. Větší konvoluční síť se může Open a Close
  přiblížit i bez morfologie, a pak by výsledek z hračky o RAVIR nic neříkal.
- **Nastavení:** dva bloky `ChoiceBlock` z `morph_network.py`, tedy přesně ty z RAVIR, s 8 kanály na větev. Kontroly: stejné
  bloky s konvolucemi a obyčejná CNN se stejným počtem parametrů. Úloha s oběma šumy, pět startů.
- **Hypotéza:** morfologie zůstane lepší, ale s menším rozdílem.

## Pokus 5: cévy místo teček a málo dat (3:50)

- **Nápad:** nová úloha `vessels`. Tmavé zakřivené cévy různé tloušťky, k tomu tmavé tečky, šum a nerovnoměrné pozadí. Síť má
  najít masku cév. Správná odpověď tedy **není** vyrobená morfologií jako u Open a Close.
- **Proč:** dosud měla morfologie výhodu na úlohách, které se z ní dají přesně složit. Cévy takové nejsou.
- **Dvě otázky:** (a) pomůže blok s výběrem i tady, (b) pomůže víc, když je jen 16 trénovacích obrázků místo 2 048?
- **Přidaná varianta `lines`:** síť dostane i Close a Open úsečkami ve 12 směrech. Zdroj: Zana a Klein 2001, bowler-hat Sazak
  a kol. 2018 (úsečky v 10 až 12 směrech, delší než tloušťka cévy). Kontrola má místo nich kopie obrázku, stejný počet
  parametrů.
- **Hypotéza:** učené elementy 5×5 nepomůžou, úsečky pomůžou, hlavně při málu dat.
- **Co proti ní mluví předem:** přidané kanály (CLAHE, black top-hat) nám na RAVIR dřív nepomohly.

**Poznámka k pokusu 4:** velká obyčejná CNN (`plain_large`) vychází hůř než menší `plain_wide` (0,065 proti 0,035). Nejspíš má na
svou šířku moc vysokou rychlost učení, takže to není dobrá kontrola. Hlavní srovnání je blok s morfologií proti bloku bez ní.

**Pokus 4, výsledek (4:00): hypotéza nevyšla, náskok se ve větší síti skoro ztratil.** Chyba 0,0205 s morfologií, 0,0225 bez ní,
starty se překrývají a ve dvou z pěti (3 a 4) je síť bez morfologie lepší. Rozdíl 0,002 je v šumu.

**Pokus 5, výsledek (4:00): na cévách nepomohlo nic z toho.** Dice, průměr 5 startů:

| Varianta | 16 obrázků | 2 048 obrázků |
|---|---|---|
| morfologie s výběrem v pixelu | 0,899 | 0,930 |
| totéž jen s konvolucemi | 0,903 | 0,930 |
| s úsečkami ve 12 směrech | 0,902 | 0,930 |
| s kopiemi obrázku místo úseček | 0,901 | 0,930 |

Obě části hypotézy vyvrácené: nepomáhají ani úsečky, ani málo dat. Pět běhů obyčejné CNN spadlo na paměť grafiky (běžel vedle
RAVIR), pouštějí se znovu. Hlavního srovnání se to netýká.

## Pokus 6: šíření třídy podél cévy (4:10)

- **Nápad:** třída (tepna nebo žíla) je jistá jen na začátku cévy a musí se rozšířit po celé její délce. Úloha `spreading`.
- **Proč:** prohozené úseky jsou na RAVIR větší chyba, kterou morfologie aspoň v principu řešit umí. Geodetická dilatace se šíří
  jen uvnitř cévy a dosáhne libovolně daleko, konvoluce ne.
- **Zdroj:** vrstvy s morfologickou rekonstrukcí Velasco-Forero, Rhim, Angulo (BMVC 2022). Šíření třídy po stromu cév jako
  oprava záměn: arXiv 1903.01330 a RRWNet (arXiv 2402.03166).
- **Kontroly:** stejné šíření váženým průměrem místo maxima a malý U-Net, který má velký dosah a podobně parametrů.
- **Hypotéza:** morfologické šíření předčí obě kontroly, víc při 16 obrázcích. **Slabina předem:** na křížení cév se třída
  přelije i do druhé cévy.
- Když splní podmínku, na RAVIR už je připravené (`geo_morph`, `geo_conv` ve `finetune.py`).

**Pokus 6, výsledek (4:15): v průměru prohra, ale ve třech z deseti běhů funguje výborně.** Podíl prohozených pixelů cév:

| Varianta | 16 obrázků, průměr (starty) | 2 048 obrázků, průměr (starty) |
|---|---|---|
| morfologické šíření | 0,291 (0,37 / 0,19 / 0,38 / 0,15 / 0,37) | 0,320 (0,37 / 0,37 / 0,37 / 0,13 / 0,36) |
| šíření váženým průměrem | 0,305 | 0,259 |
| bez šíření | 0,378 | 0,364 |
| malý U-Net | 0,230 (nejlepší 0,202) | 0,120 |
| větší U-Net | 0,222 (nejlepší 0,213) | 0,096 |

Hypotéza nevyšla. Běhy se ale dělí na dvě skupiny: nenaučí se nic (stejné jako bez šíření), nebo jsou při málu datech lepší než
nejlepší U-Net. Potíž je v tréninku, stejně jako u elementů na první hračce.

## Pokus 7: proč se šíření nenaučí a jak to opravit (4:20)

Nejdřív zjistit, čím se povedené a nepovedené starty liší (seedy 100 a výš, jiné obrázky než testovací), pak opravit jednu věc.

**Příčina (změřeno, 4:18):** cena kroku šíření se v prvních 250 krocích naučila kladná (+0,02 až +0,03). Každý krok pak obě třídy
zvětší, po 80 krocích mají obě maximum, jejich rozdíl i gradient jsou nula a trénink se nikdy nerozběhne.
**Oprava `geo_limited`:** cena je nejvýš nula a zůstat na místě je zadarmo. S nulovou cenou se výsledek shoduje se
`skimage.morphology.reconstruction` (rozdíl 3e-8). Na ladicích startech 100 až 103 už žádný neumřel, ale kolísají: 0,21 / 0,30 / 0,36 / 0,34.

**Druhá úprava `geo_marker` (vlastní, podle definice rekonstrukce):** značka (odkud šířit) a maska (kudy šířit) jsou oddělené výstupy
sítě. Třída se bere jen z rozšířených značek, takže jí místní odhad neodporuje. Kontrola `conv_marker`: totéž s váženým průměrem.

**Ladění (4:20, starty 100 a 101, 16 obrázků):** `geo_marker` prohazuje 0,161 a 0,133, `conv_marker` 0,517 a 0,478. Do ostrých běhů
jdou `geo_limited`, `geo_marker`, `conv_marker` a navíc `unet_marker` (malý U-Net + šíření se značkami).
**Hypotéza:** `geo_marker` bude při 16 obrázcích lepší než oba U-Nety ve všech pěti startech, při 2 048 ne (křížení cév).
`unet_marker` bude lepší než samotný malý U-Net aspoň při 16 obrázcích.

**Pokus 7, výsledek (4:33, 5 startů, testovací obrázky): oprava ceny funguje a při málu datech předčí U-Nety.** Podíl prohozených:

| Varianta | 16 obrázků (starty) | 2 048 obrázků |
|---|---|---|
| `geo_limited` šíření s opravenou cenou | **0,150** (0,147 až 0,154) | 0,138 |
| `geo_marker` oddělené značky | 0,173 (0,136 až 0,227) | 0,132 |
| `unet_marker` malý U-Net + šíření | 0,180 (0,152 až 0,216) | 0,136 |
| větší U-Net (5× víc parametrů) | 0,222 (0,213 až 0,238) | **0,096** |
| malý U-Net | 0,230 (0,202 až 0,253) | 0,120 |
| šíření váženým průměrem | 0,305 | 0,259 |
| `conv_marker` | 0,511 | 0,499 |

- Podmínka z plánu splněná: `geo_limited` je při 16 obrázcích ve všech pěti startech lepší než nejlepší start kterékoli kontroly.
- Při 2 048 obrázcích vyhrávají U-Nety, jak čekala hypotéza. Šíření zůstává kolem 0,13 až 0,14, nejspíš kvůli křížení.
- **Oprava dřívějšího závěru:** oddělené značky proti opravené ceně nepomohly. Zdánlivý skok při ladění vznikl tím, že
  `diagnose.py` trénoval bez augmentace a `tune.py` s ní. Srovnání nebylo férové, moje chyba.

## Pokus 8: šíření třídy na RAVIR (4:35)

- **Nastavení:** šíření na konci SLOctolyzeru ve čtvrtinovém rozlišení, 100 kroků, dosah 400 pixelů. Foldy 1 a 2, starty 42 a 1.
- **Varianty:** `trace_morph` (jistota z výstupu sítě, jako `geo_limited`), `trace_conv` (vážený průměr), `marker_morph` (vlastní
  značky), `marker_conv`, `marker_local` (stejná hlava bez šíření).
- **Hypotéza:** méně prohozených úseků (teď 7,1 %) a Dice aspoň o 0,01 výš než všechny kontroly.
- **Můj odhad předem: spíš ne.** SLOctolyzer vidí celý snímek a je předtrénovaný na mnoha snímcích, takže odpovídá spíš řádku s
  2 048 obrázky. Na prohozených úsecích je si navíc jistý, takže tam cizí třída nemá kam vstoupit.

**RAVIR, výběr v pixelu u vstupu, výsledek (4:41, 3 starty 42, 1, 2, foldy 1 a 2, Dice po hlasování):** bez efektu.

| Varianta | samotná | společně s našimi |
|---|---|---|
| blok s morfologií `input_choice` | 0,7891 | 0,7914 (0,7904 až 0,7919) |
| blok jen s konvolucemi `input_gated` | 0,7902 | 0,7896 (0,7876 až 0,7913) |
| beze změny `none` | 0,7888 | 0,7908 (0,7880 až 0,7948) |

Rozdíly do 0,002, samotné `none` kolísá mezi starty o 0,007. Podmínka pro pět foldů nesplněná, nápad končí. Druhá série (šíření) běží od 4:39.

## Pokus 9: šíření zvlášť pro každý směr (4:45)

- **Slabina pokusu 7:** na křížení třída přeteče do druhé cévy, proto šíření s více daty skoro nezlepší (15,0 → 13,8 %).
- **Odkud:** Smets a kol. 2020, PDE-G-CNN (https://arxiv.org/abs/2001.09046), oddíl 2.2: algoritmy přímo na 2D obrázku „usually fail around
  points where two blood vessels cross“, po rozdělení podle směrů se cévy oddělí. Dilatace a eroze jsou u nich vrstvy sítě. Doslova
  přečtené oddíly 1 až 4.2. Tabulku výsledků na DRIVE máme jen ze strojového souhrnu, nepoužíváme ji.
- **Myšlenka:** 12 vrstev po 15°. Síť řekne, kterým směrem céva v pixelu vede (na křížení mohou platit dva směry). Dilatace ve vrstvě jde jen
  jejím směrem, do sousední vrstvy se přechází za cenu. Nakonec maximum přes směry.
- **Varianty:** `lift_morph`, kontrola `lift_conv` (totéž, vážený průměr), srovnání s `geo_limited` a U-Nety z pokusu 7.
- **Hypotéza:** při 2 048 obrázcích méně než 13,8 % prohozených ve všech pěti startech. **Úspěch by byl** dostat se pod větší U-Net (9,6 %).
  Riziko: směry se nikde neučí přímo, síť je možná nenajde.

**Pokus 9, před ostrými běhy (4:50):**
- Ruční kontrola: dvě cévy křížené pod 45° se správnými směry → 0 % prohozených, se všemi směry otevřenými 26 %. Princip funguje.
- Ladicí start 100 (2 048 obrázků, 1 000 kroků, jiné obrázky než testovací): `lift_morph` 11,3 %, `geo_limited` 12,7 %, větší U-Net 11,4 %.
  Síť má ale v pixelu cévy otevřených průměrně 7,7 z 12 směrů, takže je skoro nerozlišuje.
- **Strop bez tréninku (`lift_oracle.py`):** cévy, začátky i směry ze správné odpovědi. Bez směrů 13,5 %, se směry z Open úsečkami
  12,5 až 14,3 %. Naučené `geo_limited` (13,8 %) je tedy na stropu samotné rekonstrukce.
- **Proč:** chyby jsou tam, kde se cévy dotknou pod malým úhlem nebo běží přes sebe (`lift_look.png`). Tam je směr skoro stejný. 42 %
  obrázků nemá žádnou chybu, čtvrtina nejhorších má 68 % všech chyb.
- **Upravený odhad:** směry pomůžou nejvýš málo. Běží pět startů `lift_morph` a `lift_conv` na 2 048 obrázcích.
- První výsledek šíření na RAVIR: `trace_morph` start 42 dal 0,7896 společně, beze změny 0,7895.

**Pokus 8, proč šíření na RAVIR nic nedělá (4:50, `why_spreading.py`, jen diagnóza, nic se podle ní nevybírá):**
- Naučená váha šíření zůstala skoro nulová: 0,021 (`trace_morph`), 0,001 a −0,006 (`marker_morph`).
- Na trénovacích snímcích zbývá výchozí síti jen 1,8 % prohozených pixelů, na validačních 5,7 %. Při doučování není co opravovat.
- Prohozené pixely mají rozdíl tepna/žíla v mediánu 0,75, správné 0,99. Skoro polovina prohozených (46 %) má jistotu nad 0,8.
- Vynucená váha 0,05 / 0,1 / 0,2 / 0,5 dá Dice 0,790 / 0,788 / 0,781 / 0,760 místo 0,791 a prohozených přibude. Šíří se i chyby.

## Pokus 10: stejné podmínky jako na hračce, ale na RAVIR (4:52)

- **Myšlenka:** šíření vyhrálo s malou sítí bez předtrénování a s málo daty. SLOctolyzer nic z toho nesplňuje. Malé sítě se proto naučí
  RAVIR od nuly, 14 až 15 trénovacích snímků na fold.
- **Nastavení:** rozlišení 384×384, foldy 1 a 2, tři starty, vyhodnocení v 768×768. Varianty: malá CNN s krátkým dosahem, totéž + šíření, totéž +
  vážený průměr, malý U-Net, malý U-Net + šíření.
- **Hypotéza:** šíření sníží podíl prohozených u malé CNN víc než vážený průměr a dostane ji na úroveň U-Netu nebo pod něj.
- **Smysl:** jen ověřit, kdy šíření pomáhá. Výsledný Dice bude pod SLOctolyzerem, soutěžní výsledek to nezlepší.

**Pokus 10, ladicí start 100, fold 1, 150 epoch (4:58):** prohozeno: malá CNN 24,5 %, + šíření 27,7 %, U-Net 19,3 %. Na úspěch to nevypadá.
Ostré běhy: starty 0 až 2, foldy 1 a 2, 100 epoch místo 150, aby se to do rána stihlo. Doučování SLOctolyzeru (zbývá 7 běhů) mezitím
stojí, příčina jeho výsledku je už známá. Pokračuje samo potom. `trace_conv` start 42: 0,7884 společně (beze změny 0,7895).

**Moje chyba (5:00):** tři malé sítě vedle `lift` se nevešly na grafiku, osm běhů spadlo hned na začátku na paměť. Fronta zastavena, záznamy
jsou v `data/small/crashed_memory`, všech osm se pouští znovu po dvou. Běžících tréninků se to nedotklo.
`lift` start 0: `lift_morph` 12,0 % prohozených, `lift_conv` 14,1 % (`geo_limited` průměr 13,8 %).

**Znovu moje chyba (5:12):** při druhém spuštění ještě dobíhal jeden starý běh, takže byly na grafice čtyři programy a 11 běhů spadlo.
Záznamy v `data/small/crashed_memory_2`. Změřená špička jednoho běhu je 1,6 až 2,0 GB, dva vedle `lift` se vejdou. 11 běhů jede znovu.
Průběžně: `lift_morph` starty 0 a 1: 12,0 a 10,7 % prohozených. `marker_local` start 42 na RAVIR hotový.

**Pokus 9, průběžně (5:27, 4 starty, 2 048 obrázků):** `lift_morph` 11,9 % prohozených (10,7 až 12,6), `lift_conv` 13,6 %, `geo_limited` 13,8 %
(13,4 až 14,6), malý U-Net 12,0 %, větší U-Net 9,6 %. Hypotéza o směrech tedy vychází, můj upravený odhad byl moc pesimistický. Naučené směry jsou
lepší než ty ručně spočítané z Open úsečkami (13 %).

**Doplněk k pokusu 9 (zapsáno předem, 5:28):** `lift_morph` na 16 obrázcích, pět startů. **Hypotéza:** lepší než `geo_limited` (15,0 %) a než oba
U-Nety (22 a 23 %). Riziko: 12 výstupů pro směry se z 16 obrázků nenaučí. `lift_conv` se na 16 obrázcích kvůli času nespouští.

**Pokus 10, výsledek (5:38, 3 starty, foldy 1 a 2): na RAVIR šíření nepomáhá ani malé síti.**

| Varianta | prohozené | Dice po hlasování | cévy bez tříd |
|---|---|---|---|
| malá CNN | 23,5 % | 0,575 | 0,752 |
| malá CNN + šíření | 25,1 % (horší ve všech 3 startech) | 0,557 | 0,749 |
| malá CNN + vážený průměr | 24,5 % | 0,568 | 0,754 |
| malý U-Net | 19,9 % | 0,623 | 0,784 |
| malý U-Net + šíření | 18,4 % | 0,613 | 0,764 |

- **Hypotéza nevyšla.** U U-Netu se prohozených ubylo, ale síť našla méně cév a Dice klesl, takže to zlepšení není.
- **Proč (`why_small.py`):** na hračce je třída jen na začátku cévy a je správná. Na RAVIR má síť odhady všude a často chybné. Ve 35 % úseků
  malé CNN jsou jisté pixely obou tříd (změřeno). Dilatace rozšíří i ten špatný (pravděpodobné). Průměr úseku určí třídu správně v 76,4 %
  pixelů, nejjistější pixel v 75,3 %, samotné pixely v 71,8 %. Rozdíl průměr/maximum je malý, sám to nevysvětluje.
- Hračka tedy v této věci RAVIR nenapodobuje. To je poučení pro další návrhy úloh.

**Pokus 9, konečný výsledek (6:08, 5 startů):** šíření zvlášť ve 12 směrech pomáhá, hypotéza vyšla.

| Prohozené pixely | 16 obrázků | 2 048 obrázků |
|---|---|---|
| `lift_morph` | **13,2 %** (12,6 až 14,4) | 11,8 % (10,7 až 12,6) |
| `lift_conv` (vážený průměr) | nespuštěno kvůli času | 13,3 % (12,7 až 14,1) |
| `geo_limited` (bez směrů) | 15,0 % (14,7 až 15,4) | 13,8 % (13,4 až 14,6) |
| malý U-Net | 23,0 % | 12,0 % |
| větší U-Net | 22,2 % | **9,6 %** |

Rozsahy startů `lift_morph` a `geo_limited` se nepřekrývají. Cíl dostat se při 2 048 obrázcích pod větší U-Net se nesplnil. Na RAVIR se
`lift_morph` nezkoušel: po 6:00 se nic nezačíná a jednodušší šíření tam selhalo z důvodu, který směry neřeší (šíří se chybné odhady).

**Pokus 8, konečný výsledek (6:07, starty 42 a 1, Dice po hlasování samotná / společně):** `trace_morph` 0,7885 / 0,7899, `trace_conv` 0,7886 /
0,7892, `marker_morph` 0,7915 / 0,7920, `marker_conv` 0,7913 / 0,7919, `marker_local` bez šíření 0,7914 / 0,7920, `none` (3 starty) 0,7888 / 0,7908.
Podmínka 0,01 nesplněná, pět foldů se nespouští. Značky mají stejný výsledek se šířením i bez něj.

## Souhrn noci (6:08)

1. Síť si Open i Close najde sama (10 z 10 startů). Podle obrázku vybírá, až když výběr vidí maximum a minimum, nebo vybírá v pixelu.
2. Výhoda výběru morfologické operace se ve větší síti skoro ztratí a na hledání cév není žádná.
3. Šíření třídy podél cévy (morfologická rekonstrukce) na hračce s 16 obrázky jasně předčí U-Nety, zvlášť podle směrů. S 2 048 obrázky
   vyhrává větší U-Net.
4. Na RAVIR nepomohlo nic: výběr u vstupu, šíření za SLOctolyzerem ani šíření v malé síti. Rozdíly jsou v šumu, nebo je to horší.
5. Rozdíl mezi hračkou a RAVIR: na hračce je informace o třídě řídká a správná, na RAVIR je všude a často chybná.

**Kam dál (návrhy, nic neběží):** hračka s chybnými odhady třídy, aby napodobovala RAVIR; šíření s mírou důvěry ke zdroji; víc datasetů cév.
6:08 Reporty hotové a prohlédnuté, nic netrénuje, nic není v commitu.

## Pokus 11: jen eroze a dilatace, bez konvoluce (26. 12., 23:40, zadání uživatele)

Úloha `mixed` (jeden obrázek má bílý, nebo černý šum), dvě vrstvy, v každé eroze + dilatace + SE. Pět startů, stejné nastavení jako dřív.

| SE | bez konvoluce (starty) | s konvolucí | přepíná se? |
|---|---|---|---|
| původní | 0,044 (0,042 až 0,047) | 0,045 | 0 z 5 |
| softmax | 0,044 (0,044 až 0,045) | 0,041 | 0 z 5 |
| + maximum, minimum, odchylka | 0,028 (0,020 až 0,043) | 0,026 | 4 z 5 |
| + totéž a hladká morfologie | 0,021 (0,018 až 0,025) | 0,020 | 5 z 5 |

- Konvoluce tedy není důvod, proč se původní SE nepřepíná. Bez ní vždy použije erozi a pak dilataci pro oba šumy, s děravým elementem eroze.
  Samotný přesný Open pro všechno by měl chybu 0,094, naučený kompromis je lepší.
- Přepínající sítě vybírají Open i Close správně. Se správnými elementy a stejným výběrem by chyba klesla na 0,001 až 0,019, zbytek je
  tedy hlavně v nepřesných elementech.
- Obrázek `morph_inception/results/only.png`, varianty `only_*` v `ideas.py`, výpisy v `data/only`.

## Pokus 12: top-hat přes skip a morfologický reziduální blok (27. 12.)

`morph_inception/skip.py`, `residual.py`, obrázek `results/residual.png`, čísla `results/residual/*.json`.

- **Top-hat (3 starty):** `F(x) + x` ne (0,247 black / 0,154 white), `F(x) − x` black 0,001 až 0,006, `s·(F(x) − x)` se s od nuly oba 0,000.
  Volné `a·F(x) + b·x` od 1 a 1 uvázne. h v h-maxima se naučí (0,05 → 0,2500, jeden běh).
- **Blok `x + s·(F(x) − x)`, 5 startů:** Open 0,001 (s = +1,00), zesílení detailů 0,001 (s = −1,00). Konvoluční ResNet 0,043 a 0,044,
  `x + s·F(x)` 0,101.
- **Čištění bílého i černého šumu, cíl je čistý obrázek (1 / 2 / 4 bloky):** morfologický reziduální 0,049 / 0,040 / 0,036, bez skipu
  0,046 / 0,038 / 0,040, `x + s·F(x)` 0,104 / 0,104 / 0,064, konvoluční ResNet (o 9 % víc parametrů) 0,043 / 0,030 / **0,030**.
  Ruční Open + Close 0,053.

## Pokus 13: morfologie a konvoluce v jednom bloku (27. 12.)

Úloha čištění bílého i černého šumu, 5 startů, průměrná chyba. Varianty `beside` (vedle sebe), `after` (konvoluce za morfologií), kontrola
`conv_wide` (o 4 % víc parametrů než kombinace).

| Bloky, kroky | vedle sebe | za sebou | stejně velká konvoluce |
|---|---|---|---|
| 1, 2 000 | 0,032 | 0,039 | 0,028 |
| 2, 2 000 | 0,026 | 0,036 | 0,025 |
| 4, 2 000 | 0,026 | 0,034 | 0,028 |
| 4, 6 000 | 0,0187 (0,0157 až 0,0201) | – | 0,0197 (0,0174 až 0,0217) |

- **Závěr:** kombinace je stejně dobrá jako stejně velká konvoluce, rozsahy startů se překrývají. Podmínku pro RAVIR nesplnila.
- Delší trénink byl potřeba: chyba obou klesla asi o třetinu. Dřívější srovnání po 2 000 krocích tedy nejsou dotrénovaná.

## Pokus 14: totéž jen s 16 trénovacími obrázky (27. 12., zapsáno předem)

- **Hypotéza:** s 16 obrázky bude kombinace morfologie a konvoluce lepší než stejně velká konvoluce, protože má správné operace zabudované.
- **Nastavení:** čištění šumu, 4 bloky, 2 000 i 6 000 kroků, bez augmentace. Kombinace a konvoluce 10 startů, jen morfologie 5 startů.
  Start určuje i to, kterých 16 obrázků síť dostane, obě sítě mají stejné. **Úspěch:** kombinace lepší aspoň v 9 z 10 dvojic.

**Pokus 14, výsledek: hypotéza nevyšla.** Chyba s 16 obrázky, 4 bloky:

| Síť | 2 000 kroků | 6 000 kroků | trénovací obrázky, 6 000 |
|---|---|---|---|
| morfologie + konvoluce | 0,031 | 0,0237 | 0,0190 |
| stejně velká konvoluce | 0,029 | 0,0241 | 0,0163 |
| jen morfologie (5 startů) | 0,039 | 0,0384 | 0,0366 |

Kombinace lepší v 5 z 10 a v 6 z 10 dvojic, podmínka byla 9 z 10. Přeučuje se o něco méně (rozdíl 0,005 proti 0,008), ale výsledek je stejný.
Na RAVIR se nejde.

## Pokus 15: h-max a filtry na max-tree z Higry (27. 12.)

`morph_inception/hmax.py`, obrázek `results/hmax.png`. Vrstva se učí h gradientem. Shoda se scikit-image rozdíl 0, gradcheck v pořádku.
Úloha: slabé světlé tečky (kontrast 0,05 až 0,15) mají zmizet, stejně tvarované výrazné (0,3 až 0,4) zůstat. Beze změny 0,0152.

| Metoda | parametrů | 1 024 obrázků | 16 obrázků |
|---|---|---|---|
| h-max | 1 | 0,0133 | 0,0133 |
| filtr výšky | 1 | 0,0107 | 0,0103 |
| filtr výšky a plochy | 2 | 0,0080 | 0,0080 |
| morfologické bloky | 1 124 | 0,0107 | 0,0110 |
| malý konvoluční ResNet (rychlost učení 0,001, 3 starty) | 2 452 | 0,0112 | 0,0119 |
| velká CNN (0,001, 3 starty) | 13 649 | **0,0055** | 0,0083 |

- **Oprava srovnání:** s původní rychlostí učení 0,01 se malá konvoluce ve 4 z 5 startů nenaučila nic (0,015). Neférové, proto 0,003 a 0,001.
- Plocha byla přidaná až po pohledu na chyby filtru výšky (47 % chyby bylo zbytečné ztmavení velkých tvarů, s plochou 10 %).
- **Závěr:** dvě čísla nad stromem se vyrovnají velké CNN jen při 16 obrázcích, s 1 024 CNN vyhrává.
