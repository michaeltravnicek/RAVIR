# Morfologický pre-encoder: deník

Zapisuje se průběžně. Hypotézy a podmínka úspěchu jsou napsané **před** prvním srovnáním.

## 0. Plán (napsáno před prvním tréninkem, 27. 12. 2026)

**Myšlenka:** před předtrénovanou síť dáme malý blok `x' = x + suma_k s_k * op_k(x)`. Operace `op_k` jsou morfologické
a mají odečtení od původního obrázku v sobě (top-hat). Váhy `s_k` začínají na nule, takže síť na začátku dělá totéž co
bez bloku. Předtrénovaná síť čeká tři kanály, proto má každá operace tři váhy a může jít do každého kanálu jinak.

**Hypotéza:** předtrénovaná síť hned na začátku zmenšuje rozlišení (ResNet: konvoluce s krokem 2 a max pooling). Slabé
objekty o 2 až 4 pixelech se v ní mohou ztratit. Top-hat v plném rozlišení je zesílí dřív, než ke zmenšení dojde.
Nejvíc to má pomoct, když se předtrénovaná část neučí (nemůže se přizpůsobit) a když je málo obrázků.

**Ramena**
| jméno | co je před sítí |
|---|---|
| `none` | nic |
| `fixed` | pevné top-haty (obrázek - otevření, uzavření - obrázek, tři velikosti) a gradient, učí se jen `s_k` |
| `morph` | totéž, ale strukturní elementy se učí, začínají jako skutečné top-haty |
| `morph_conv` | `morph` + malá konvoluční větev. **Hlavní varianta, tohle je návrh** |
| `conv` | jen konvoluce, stejný dosah, stejně nebo o něco víc parametrů, také začíná na nule |

**Nastavení:** encoder ResNet18 s vahami z ImageNetu, buď zamrzlý, nebo doučovaný; 16, nebo 2 048 tréninkových obrázků.
Decoder se učí vždy. Vše ostatní je mezi rameny stejné (obrázky, začátek decoderu, počet kroků, pořadí dávek).

**Míra:** průměr Dice pro světlé a tmavé malé objekty na 256 nových obrázcích. Vedle toho podíl nalezených objektů.

**Podmínka úspěchu:** `morph_conv` je lepší než `none` **i** než `conv` ve všech 5 startech, nebo je průměrný rozdíl
větší než dvojnásobek směrodatné odchylky rozdílů po startech. Počítá se to jen ve dvou předem jmenovaných nastaveních:
1. zamrzlý encoder, 16 obrázků (hlavní),
2. zamrzlý encoder, 2 048 obrázků (vedlejší).

Nastavení s doučovaným encoderem uvedeme také, ale o úspěchu nerozhodují.

**Rychlost učení:** každé rameno a každé nastavení ji má vybranou zvlášť ze stejné mřížky, na jiných startech (100, 101)
a na jiných obrázcích (vlastní validační sada) než konečné srovnání. U každé kontroly ověříme, že se opravdu něco naučila.

**Obtížnost hračky** se nastaví jen podle ramene `none`, aby nebyla vybraná ve prospěch morfologie.

## 1. Příprava (27. 12.)
- Pevné top-haty se shodují s OpenCV na 0,0. Síť s blokem dá na začátku přesně totéž co síť bez bloku (rozdíl 0,0).
- Parametry bloku: `fixed` 21, `morph` 260, `morph_conv` 492, `conv` 660.
- Obtížnost podle `none` (start 100): Dice 0,737 (16 obrázků, zamrzlý), 0,888 (2 048, zamrzlý), 0,764 a 0,894 (doučovaný).
  Obtížnost zůstává, jak byla navržená, nic jsme neladili.
- Zrychlení: zkompilované maximum z `morph_network.py` je 7krát rychlejší než `unfold` a dává stejné výsledky i gradienty.
- Mřížka: bloky `lr` 0,001 / 0,003 × `block_lr` 0,003 / 0,01 / 0,03, `none` šest hodnot `lr` (0,0005 až 0,01), tedy
  šest možností pro každé rameno, dva starty (100, 101).
- První spuštění ladění jsme po pár minutách zastavili a začali znovu: tři běhy najednou nebyly rychlejší než jeden, kartu omezuje výpočet. U-Net teď běží v bfloat16 (1,6krát rychlejší), stejně ve všech ramenech. Výsledky z prvního spuštění se nepoužily.
- **Oprava mřížky (před tréninkem bloků):** `none` bylo nejlepší na kraji původní mřížky (`lr` 0,01). S původní mřížkou by
  kontroly byly nedoučené. `none` proto dostalo hodnoty 0,003 až 0,06 a bloky `lr` 0,02 / 0,05 × `block_lr` 0,003 / 0,01 / 0,03.
  Pořád je to šest možností pro každé rameno. `none`: zamrzlý 16 obr. 0,83 (`lr` 0,06), 2 048 obr. 0,93 (0,02),
  doučovaný 0,86 a 0,93 (0,03).
- Poznámka: s 2 048 obrázky dává zamrzlý encoder skoro totéž co doučovaný (0,931 a 0,934). Malé objekty se tedy v ResNet18
  neztratí úplně, decoder si je z příznaků umí vzít. Prostor pro zlepšení je tam malý.

## 2. Dvě úpravy bloku (hypotézy napsané před jejich tréninkem i před konečným srovnáním v bodě 3)
První start ladění ukazuje, že všechna ramena jsou skoro stejná (16 obrázků 0,83 až 0,84; 2 048 obrázků 0,92 až 0,93). Podmínka tedy
nejspíš splněná nebude. Než to uzavřeme, zkusíme dvě úpravy:
1. **`+skip` (cesta kolem sítě):** mapy operací jdou v plném rozlišení také kolem celého U-Netu a dvě malé konvoluce je
   přičtou k výstupu. *Hypotéza:* U-Net nemá skip v plném rozlišení (první je v polovičním). Top-hat přičtený ke vstupu se
   stejně zmenší, takže jeho přesnost na pixel se ztratí. Kolem sítě se neztratí. *Kontroly:* stejná cesta jen
   s původním obrázkem (`none+skip`) a s konvolučními mapami (`conv+skip`).
2. **`blur_conv` (vyhlazení před top-hatem):** před každým top-hatem je naučená konvoluce 3×3, začíná jako slabé
   rozostření. *Hypotéza:* maximum a minimum reagují na šum (z okolí vyberou nejvíc zašuměný pixel), takže top-hat svítí
   všude. Po vyhlazení bude čistší. *Kontrola:* `none`, `conv`, `morph_conv`.

Zkoušíme je jen se zamrzlým encoderem (obě předem jmenovaná nastavení), ladění a pět startů stejně jako u ostatních.
Podmínka je stejná: lepší než obě kontroly.

### Opakování se stejným startem (upozornění od koordinátora, 27. 12. 02:08 až 02:25)
`morph_conv`, zamrzlý, 16 obrázků, start 100, stejné rychlosti učení: v ladění vyšlo 0,842, při opakování 0,828. Čím to je?
- **Není to úpravou kódu v 01:43.** Dnešní kód dal v pěti opakováních 0,830, 0,821, 0,833, 0,832, 0,831. Kód před úpravou
  dal také pokaždé něco jiného (0,828, 0,837).
- **Je to nepřesností zpětného průchodu.** Výstup operací je při 20 opakováních stejný na bit, gradient ne (rozdíl až 0,0002 z 810).
  `scatter_add_` sčítá na kartě pokaždé v jiném pořadí. Trénink s vysokou rychlostí učení ten malý rozdíl zvětší.
- **Týká se to i kontroly `conv`:** 0,834, 0,823, 0,818, 0,826, 0,827. Tam není stejný na bit gradient konvoluce. `none` se opakuje přesně.
- Hodnota 0,842 byla navíc nejvyšší ze šesti možností mřížky, takže je vybraná i náhodou.
- **Důsledek:** jen opakováním se Dice bloků mění o 0,005 až 0,006 (směrodatná odchylka). Rozdíly do 0,01 nic neznamenají a párování podle startů
  tuhle náhodu neodstraní. Konečné srovnání ve dvou jmenovaných nastaveních proto poběží na **10 startech**. Podmínka
  zůstává na prvních pěti, jak byla napsaná; startů 5 až 9 se použije k ověření, jestli výsledek platí i na nich.

## 4. Druhý pokus: operace vybrané podle zbývající chyby a trénink dvakrát (napsáno před prvním tréninkem tohoto pokusu)
**Myšlenka (uživatele):** natrénovat síť, podívat se, kde má největší chybu, přidat operaci typu F(x) - x, která na tu chybu
sedí, a trénovat znovu.

**Hypotéza:** gradient chyby podle vstupu `x'` říká, jak by se měl vstup změnit, aby chyba klesla. Operace, jejíž mapa s gradientem
nejvíc souvisí, by měla pomoct víc než náhodná. Pochybnost předem: v prvním pokusu se ukazuje, že blok před sítí skoro
nepomáhá, takže ani dobře vybraná operace možná nemá co zlepšit.

**Postup:** 1. U-Net bez bloku, zamrzlý encoder, 1 500 kroků. 2. Výběr. 3. Druhý trénink téže sítě, dalších 1 500 kroků s novým
rozvrhem, `s_k` od nuly, strukturní elementy (a jádra rozostření) se učí.

**Rozhodnutí před výsledky: gradient se počítá na obrázcích, které síť v prvním tréninku neviděla.** Na tréninkových je se 16
obrázky chyba skoro nulová. 16 obrázků: čtyři pomocné sítě, každá trénovaná na 12 z nich, gradient na zbylých 4. Žádné obrázky navíc
se nepoužijí. 2 048 obrázků: jedna pomocná síť, 512 vynechaných. Pro srovnání zapíšeme i výběr podle tréninkových obrázků, ale nepoužije se.

**Skóre:** korelace mapy s gradientem přes všechny pixely, tři kanály dohromady, průměr odečtený (pouhá změna jasu se nepočítá).
Druhá operace se vybírá po odečtení první. Kontrola se známou odpovědí: gradient složený ze dvou map a šumu vrátil ve 4 ze 4
případů právě ty dvě.

**Kandidáti (15):** x - otevření, uzavření - x, dilatace - x, x - eroze, x - rozostření, každý ve velikostech 3, 5, 9.

| rameno | co přidá před druhým tréninkem |
|---|---|
| `error` | dvě operace vybrané podle chyby. **Návrh** |
| `random` | dvě náhodné ze stejného seznamu |
| `blur` | nejlepší dvě jen z x - rozostření (konvoluce) |
| `again` | nic, jen druhý trénink |
| `all` | všech 15 najednou |

**Rychlost učení:** pro každé rameno šest možností, starty 100 a 101, ladicí obrázky. Konečné obrázky se k výběru nepoužijí.

**Podmínka úspěchu:** `error` je lepší než `random`, `blur` i `again` ve všech 5 startech (0 až 4), nebo o víc než dvojnásobek
směrodatné odchylky párových rozdílů. Nastavení: 16 obrázků (hlavní), 2 048 (vedlejší). Kvůli rozptylu při opakování poběží
10 startů, starty 5 až 9 jsou ověření. Zapíše se, které operace se v každém startu vybraly.

## 3. Konečné srovnání
Mřížka je doladěná, zvolené rychlosti učení vypíše `python tuned.py`. Výsledky vypíše `python analyse.py`.
- Doučovaný encoder (o úspěchu nerozhoduje, zapsáno předem): `morph_conv` je po pěti startech lepší než `none` i `conv` v 5 z 5,
  se 16 obrázky o 0,010, s 2 048 o 0,004. Protože jsme to předem nečekali, ověříme to na dalších pěti startech (5 až 9) se stejnými
  rychlostmi učení. *Napsáno před tímto ověřením:* potvrzené to bude, když bude průměrný rozdíl na nových startech
  kladný proti oběma a `morph_conv` vyhraje aspoň ve 4 z 5.

**Výsledek ve jmenovaných nastaveních (starty 0 až 4, rozhodují):** `morph_conv` − `none` je +0,005 (4 z 5) se 16 obrázky a +0,004 (4 z 5) s 2 048;
proti `conv` +0,005 (5 z 5) a +0,003 (4 z 5). **Podmínka splněná není**, v obou nastaveních chybí jeden start proti `none`.
Na všech deseti startech: +0,008 a +0,007 (16 obrázků), +0,003 a +0,002 (2 048).
- `morph` bez konvoluční větve by podmínku se 16 obrázky splnil (o 0,009 lepší než obě kontroly, na deseti startech 10 z 10).
  Hlavní variantou jsme ale předem jmenovali `morph_conv`, takže to jako splnění nepočítáme. Je to nález k ověření.
- Zisk je malý, ale nejspíš skutečný: se 16 obrázky asi 0,01 Dice.
- RAVIR: podmínka není splněná, proto na něm netrénujeme (pokyn koordinátora). Platí dřívější `input_choice` (0,791 s blokem i bez něj).

**Kolik objektů síť najde (3 732 na testu, `results/objects.json`):** 16 obrázků, zamrzlý: bez bloku 80,2 %, `morph_conv` 80,8 %, `conv` 80,2 %.
2 048: 91,4 %, 91,8 %, 91,5 %. Doučovaný, 16: 81,9 %, 82,9 %, 82,0 %.

**Interpretace (`interpret.py`, `emphasis.py`):**
- Vypnutí bílého top-hatu 5 zhorší jen světlé objekty (`fixed`, 16 obrázků: −0,046, tmavé +0,002), vypnutí černého top-hatu 5 jen tmavé (−0,045 a −0,001).
- Zvýraznění |x' − x| je v objektech 3 až 5krát silnější než jinde, na tenkých čarách 2 až 3krát. `conv` 1,6 až 2krát.
- Průměrná přesnost zvýraznění jako detektoru objektů: `morph` 0,22, `morph_conv` 0,14 (16) a 0,25 (2 048), `conv` 0,02, náhoda 0,008.
- *Chyba, opraveno:* první verze `interpret.py` počítala i se stálou změnou jasu, kterou blok přidá všude. `emphasis.py` ji odečítá.
- *Chyba, opraveno:* první spuštění `interpret.py` bralo i sítě s doučovaným encoderem (záměna v názvu souboru), zastaveno a spuštěno znovu.

## 5. Třetí část: hlubší pre-encoder a co nejlepší výsledek (nové zadání uživatele, 04:20)
„Dvě vrstvy navíc moc nezmůžou, zkus delší pre-encoder, spoj ho s tím, co včera fungovalo, zkus výsledek co nejvíc zlepšit na
generovaných datech a pak aspoň jeden trénink na RAVIR bez CV.“ Pravidlo „RAVIR jen při splnění podmínky“ tím přestává platit.

### Rešerše (04:24, otevřené a přečtené zdroje)
| nápad | zdroj | proč by mohl pomoct | cena |
|---|---|---|---|
| malá síť s reziduálními bloky před předtrénovanou sítí, zkratka kolem ní | [Talebi a Milanfar 2021](https://arxiv.org/abs/2103.09950) (kap. 3.1 a 4.4) | přesně tenhle tvar, u nich pomohl klasifikaci. **Ale: víc bloků pomohlo jen dvěma sítím ze čtyř a jen mírně** | málo |
| přičítat k obrázku `W(x) − x` v několika pásmech s naučenou vahou | [MULLER, Tu 2023](https://arxiv.org/abs/2304.02859) (obr. 2, kap. 3) | stejný vzorec jako náš, místo morfologie rozostření, stačí 4 až 6 parametrů | skoro nic |
| otevření, uzavření a gradient ve více měřítkách uvnitř U-Netu | [Morph-UNet, Ghosh a Das 2024](https://digitalcommons.isical.ac.in/journal-articles/4916) (jen abstrakt) | víc měřítek pro různě velké oblasti | střední |
| větev v jemném rozlišení vedle předtrénované sítě | [ViT-Adapter 2022](https://arxiv.org/abs/2205.08534) (jen část o větvi, ve výpisu z hledání) | detaily jdou kolem sítě, ne skrz ni | střední |
| filtr na max-tree podle plochy | vlastní pokus 15 | tenká čára má velkou plochu, malý objekt malou. Top-hat s diskem je nerozliší, plocha ano | výpočet předem na CPU |

### Plán (napsáno 04:35, před tréninkem)
- **Nastavení:** doučovaný encoder a 16 obrázků. Tak se trénuje i RAVIR (14 obrázků, doučovaná síť).
- **Bloky:** `h = h + blok(h)` v plném rozlišení, 32 kanálů, `x' = x + s·h`, s od nuly. Bloky jsou hotové z `morph_network.py`: `morph` (dilatace, eroze,
  oba top-haty), `conv` (stejně velký, konvoluce s ReLU), `choice` (výběr operace v pixelu, noční pokusy 1 až 3), `gated` (totéž jen
  s konvolucemi). Hloubka 1, 2, 4, 8.
- **Přídavky:** `+skip` (příznaky jdou i kolem sítě), `+tree` (mapy plošných top-hatů z max-tree jako další vstup), `+paste` (augmentace: malé objekty
  z jednoho obrázku se vloží do druhého, samotný objekt oddělí top-hat).
- **Hypotézy:** (1) hlubší blok pomůže málo, protože v úloze je málo obrázků a Talebi vidí jen mírný zisk; (2) `morph` bude lepší než `conv` hlavně u malé hloubky;
  (3) `+tree` pomůže nejvíc ze vstupních operací, protože odliší čáry; (4) `+paste` pomůže víc než kterýkoli blok, protože je to náhrada za chybějící data.
- **Výběr:** jen ladicí obrázky, starty 100 a 101, tři rychlosti učení pro každou variantu. **Konečné srovnání:** nové testovací obrázky (seed 30 000, zatím je nikdo neviděl), 10 startů,
  jen nejlepší varianty, vždy se stejně velkou konvolucí a `none`.
- **Kdy řekneme, že pomohla morfologie:** nejlepší morfologická varianta je lepší než stejná varianta s konvolucí aspoň v 9 z 10 startů.
- **RAVIR:** varianta vybraná na hračce, fold 1, starty 42, 1, 2, vždy s konvolucí a `none`. Začátek nejpozději v 8:00.
- **Kontrola plošných top-hatů (04:31, na zvláštních obrázcích):** shoda se scikit-image (rozdíl 7e-9), 8 ms na obrázek. Samotná mapa jako detektor objektů má průměrnou přesnost
  0,66 (plocha do 24 pixelů), top-hat s diskem 5 jen 0,23. Velikosti ploch jsou zvolené podle toho, že známe velikost objektů (nejvýš 16 pixelů).
- Pořadí kvůli času: pokus „trénink dvakrát“ poběží nejdřív se 16 obrázky, s 2 048 až když zbude čas po RAVIR.

### Ověření doučovaného encoderu na nových startech 5 až 9 (05:05)
| | proti `none`, nové starty | proti `conv`, nové starty | všech 10 startů |
|---|---|---|---|
| 16 obrázků | +0,002 (4 z 5) | +0,005 (5 z 5) | +0,006 (9 z 10) a +0,007 (10 z 10) |
| 2 048 obrázků | +0,001 (4 z 5) | +0,001 (4 z 5) | +0,002 (9 z 10) a +0,003 (9 z 10) |

Předem napsaná podmínka ověření je splněná (kladný rozdíl, aspoň 4 z 5). Na nových startech je ale zisk proti `none` mnohem menší než na prvních pěti
(0,002 místo 0,010). `morph` a `fixed` se 16 obrázky na nových startech `none` nepřekonaly.

### Výsledek dvou úprav (05:15, zamrzlý encoder, starty 0 až 4, `results/final2`)
| | 16 obrázků | 2 048 obrázků |
|---|---|---|
| `none` / `conv` / `morph_conv` | 0,830 / 0,830 / 0,835 | 0,924 / 0,925 / 0,928 |
| `none+skip` / `conv+skip` | 0,817 / 0,824 | 0,926 / 0,927 |
| **`morph_conv+skip`** | 0,837 | **0,931** |
| **`blur_conv`** | **0,841** | 0,928 |

- **`morph_conv+skip` podmínku splnila v obou nastaveních:** proti `none+skip` +0,020 a +0,006, proti `conv+skip` +0,014 a +0,004, vždy 5 z 5. Proti `none` bez cesty +0,007 v obou, 5 z 5.
  Pozor: se 16 obrázky cesta sama škodí (`none+skip` je horší než `none`), takže velký náskok je zčásti chyba kontroly.
- **`blur_conv` podmínku splnila se 16 obrázky:** +0,011 proti `none` i `conv`, 5 z 5. S 2 048 ne (proti `conv` 3 z 5).
- Úpravy jsou druhý a třetí pokus na stejných testovacích obrázcích, takže je šance na náhodu větší než u prvního. Zisk zůstává kolem 0,01.
- **Proč je zisk malý (změřeno):** samotný obrázek v plném rozlišení vedený kolem sítě (`none+skip`) s 2 048 obrázky skoro nepomohl (+0,001). ResNet18 tedy zmenšením o malé objekty skoro nepřichází.

### Prohledávání hlubších variant (05:03 až 06:00, doučovaný encoder, 16 obrázků, ladicí obrázky, start 100)
| varianta | `block_lr` 0,002 | 0,01 |
|---|---|---|
| `none0` (`lr` 0,03 / 0,06) | 0,849 | 0,852 |
| **`none0+paste`** (`lr` 0,03 / 0,06) | **0,895** | 0,886 |
| `conv0+tree` (jen mapy ploch) | 0,854 | 0,860 |
| `morph1` / `conv1` | 0,868 / 0,856 | 0,860 / 0,857 |
| `morph2` / `conv2` | 0,874 / 0,856 | 0,871 / 0,858 |
| `morph4` / `conv4` | 0,878 / 0,859 | 0,876 / 0,875 |
| `morph2+tree` / `conv2+tree` | 0,864 / 0,857 | 0,864 / 0,866 |
| `choice2` | 0,880 | – |

- Hloubka pomáhá víc, než jsme čekali (hypotéza 1 zatím nesedí). Vkládání objektů pomáhá nejvíc (hypotéza 4 sedí). Mapy ploch k hlubšímu bloku nepřidaly nic (hypotéza 3 nesedí).
- *Změna plánu kvůli času (06:00, tři tréninky najednou se navzájem zpomalují):* prohledávání zastaveno před `gated2`, `+skip` a hloubkou 8 a před startem 101. Protože `+paste` pomohlo nejvíc,
  pokračuje se rovnou s ním: `morph4`, `conv4`, `choice2`, `gated2` se dvěma rychlostmi učení na startu 100, pak lepší z nich na startu 101. Hloubka 8 převezme rychlost učení
  z hloubky 4, stejně pro morfologii i konvoluci. `+skip` a `+tree` vypadly.

### Trénink dvakrát: mezistav (06:17)
- Ladění se 16 obrázky: všechna ramena 0,84, žádné nevyčnívá. **Chyba v mřížce:** `again` mělo `lr` až 0,05 a tam bylo nejlepší (0,845), ramena s operacemi jen do 0,02. `again` by tak mělo neférovou výhodu.
  Konečné běhy jsme po 14 z 50 zastavili (jsou v `results/final3_old_grid`, nepoužijí se). Všem ramenům přidáme tři možnosti s vyššími rychlostmi a konečné srovnání pustíme znovu. Kvůli času až po RAVIR.
- **Vybrané operace jsou v každém startu jiné.** Korelace nejlepší mapy s gradientem je jen 0,005 až 0,011, a kdyby šlo o čistou náhodu na 65 tisících pixelů, vyšlo by kolem 0,004.
  Se 16 obrázky se tedy vybírá skoro ze šumu.

### Výběr pro konečné srovnání (06:32)
S vkládáním objektů (`+paste`), starty 100 / 101: `none0` 0,895 / 0,897, `morph4` **0,901 / 0,908**, `conv4` 0,901 / 0,896, `choice2` 0,896, `gated2` 0,893. Dvakrát delší trénink nepomohl (0,897 / 0,894).
Vybráno na ladicích obrázcích: **`morph4+paste`**. Konečné srovnání: `none0`, `none0+paste`, `morph4+paste`, `conv4+paste`, 10 startů, nové testovací obrázky (seed 30 000). Každé rameno má jednu
rychlost učení vybranou ze dvou, `none0` z těch samých dvou. Hloubka 8 ještě běží, přidá se jen, když na ladicích obrázcích porazí hloubku 4. Zkoušeno zatím 17 variant.

- **Hloubka 8 (ladicí obrázky, starty 100 / 101):** `morph8+paste` 0,900 / 0,907, `conv8+paste` 0,899 / 0,896. Není lepší než hloubka 4 (0,901 / 0,908 a 0,901 / 0,896), proto do konečného srovnání nejde. Celkem 19 zkoušených variant.

### RAVIR, plán (07:00, před prvním tréninkem)
- `ravir_deep.py`: SLOctolyzer z foldu 1, 14 tréninkových a 4 vynechané snímky, 30 epoch, žádný výběr nejlepší epochy. Varianta vybraná na hračce: `morph4`. Kontroly `conv4` a `none0`. Starty 42, 1, 2.
  `+paste` se na cévy přenést nedá, tepna není malý objekt, který by šel vložit jinam.
- Rychlost učení bloku 0,001 pro oba bloky jako v `research/finetune.py`, na RAVIR ji neladíme.
- Zkouška paměti (2 epochy): 4,3 GB, takže trénuje vždy jen jeden.
- **Co čekáme:** nic poznatelného. Čtyři snímky a rozdíly mezi starty až 0,007. Za zlepšení budeme považovat jen lepší výsledek než obě kontroly ve všech třech startech a v průměru aspoň o 0,007.

### Konečné srovnání hlubších variant (07:15, nové testovací obrázky, 16 tréninkových obrázků, 10 startů, `results/final4`)
| | Dice | najde objektů | falešných skvrn na obrázek |
|---|---|---|---|
| `none0` | 0,842 | 81,5 % | 1,6 |
| `none0+paste` | 0,885 | 91,4 % | 3,3 |
| `conv4+paste` | 0,888 | 91,8 % | 3,3 |
| **`morph4+paste`** | **0,894** | 92,1 % | 2,9 |

- **Podmínka „pomohla morfologie“ je splněná:** `morph4+paste` lepší než `conv4+paste` v 9 z 10 startů (+0,006), než `none0+paste` v 9 z 10 (+0,009).
- **Většinu zlepšení (+0,043 z +0,052) ale udělalo vkládání objektů**, ne pre-encoder. Cena: víc falešných skvrn.

### RAVIR, výsledek (07:29, fold 1 vynechaný, 14 snímků na trénink, 4 na test, Dice po hlasování)
| | jen tahle síť: starty 42, 1, 2 | průměr | s naší sítí |
|---|---|---|---|
| `none0` | 0,8071 / 0,8060 / 0,8085 | 0,807 | 0,815 |
| `morph4` | 0,8049 / 0,8066 / 0,8080 | 0,807 | 0,817 |
| `conv4` | 0,8056 / 0,8045 / 0,8061 | 0,805 | 0,816 |
| před doučením (výchozí model) | | 0,811 | 0,818 |

**Na RAVIR nepomohlo nic**, rozdíly jsou do 0,002. Podle předem napsaného pravidla to zlepšení není. Výchozí model je dokonce o kousek lepší než všechny tři po dalším doučení. Jeho epocha ale byla vybraná podle téhož foldu, takže je zvýhodněný.
- Pre-encoder na RAVIR změní obrázek asi o desetinu kontrastu, ale v cévách skoro stejně jako jinde (`morph4` 1,07krát, `conv4` 1,19krát víc). Cévy tedy nezvýrazňuje (`ravir_effect.py`).
- Trénink dvakrát s 2 048 obrázky (rozhodnuto 07:33, před jeho prvním během): kvůli času bez ramene `all` a se šesti možnostmi rychlosti učení pro každé rameno místo devíti. Kontroly a deset startů zůstávají.

### Trénink dvakrát, 16 obrázků, výsledek (07:56, opravená mřížka, 10 startů)
Po prvním tréninku 0,829. Po druhém: `again` 0,839, `random` 0,841, `blur` 0,842, **`error` 0,839**, `all` **0,846**.
- **Podmínka splněná není:** `error` je proti `random` −0,002 (3 z 10), proti `blur` −0,003 (2 z 10), proti `again` −0,001 (5 z 10).
- Nejlepší je přidat všech 15 operací najednou: proti `again` +0,007, proti `error` lepší v 10 z 10.
- Vybrané operace jsou v každém startu jiné, skóre je na úrovni šumu (viz výše).
- *Chyba (08:04):* s 2 048 obrázky došla při výběru operace paměť karty, první trénink startů 0, 2, 4, 6 a 8 spadl. Výběr se teď počítá na procesoru (stejný výpočet) a chybějící starty se doplnily.
- Druhá polovina ladění s 2 048 obrázky spadla stejně (paměť). Zastaveno. Pořadí změněno: nejdřív hlubší bloky bez vkládání objektů, pak doplnit ladění a teprve z úplné mřížky vybrat konečné běhy.

### Hlubší bloky bez vkládání objektů (08:38, nové testovací obrázky, 16 obrázků, 10 startů)
`none0` 0,842, `conv4` 0,855, **`morph4` 0,867**. `morph4` proti `none0` +0,025 (10 z 10), proti `conv4` +0,012 (10 z 10), `conv4` proti `none0` +0,013 (10 z 10).
- *Chyba, nalezená při kontrole (08:42):* `none0` běželo v konečném srovnání s `lr` 0,03, i když na ladicích obrázcích (start 100) vyšlo o kousek lépe 0,06 (0,852 proti 0,849). Kontrola tak mohla být znevýhodněná.
  Doplníme `none0` s `lr` 0,06, deset startů, do `results/final4_lr006`. Předem: zisk `morph4` počítáme proti té rychlosti učení, která `none0` vyjde na testu **lépe**, tedy přísněji. Ramena s `+paste` se to netýká, tam bylo 0,03 lepší.
- **Výsledek `none0` s `lr` 0,06 (08:48, 10 startů): 0,839**, tedy horší než 0,842 s 0,03. Kontrola znevýhodněná nebyla, počítáme dál proti 0,842.
- **Závěr: zisk morfologie platí i bez vkládání objektů, a je tam větší** (+0,025 proti síti bez pre-encoderu, +0,012 proti konvoluci, obojí 10 z 10). Najde 84,2 % objektů místo 81,5 % (`conv4` 82,6 %) a falešných skvrn je 1,4 místo 1,6 na obrázek.
  S vkládáním zbude +0,009. Zisky se nesčítají, pravděpodobně zčásti řeší totéž. (Podmínku pro toto srovnání jsme předem zvlášť nenapsali, platila pro `+paste`.)

### Trénink dvakrát, 2 048 obrázků, výsledek (09:05, úplná mřížka 48 běhů, 10 startů, bez ramene `all`)
Po prvním tréninku 0,925. Po druhém: `again` 0,935, `random` 0,936 (0,9365), `blur` 0,936, **`error` 0,936 (0,9356)**.
- **Podmínka splněná není:** `error` je proti `random` −0,001 (1 z 10), proti `blur` −0,001 (2 z 10), proti `again` +0,001 (7 z 10).
- I tady jsou vybrané operace v každém startu jiné. S více obrázky se tedy výběr nezlepšil.

### Konec práce (09:15)
Všechny tréninky doběhly, žádný neběží. Report je úplný.

## 6. Rozbor sítí na RAVIR (27. 12., 16:00 až 17:00, zadání uživatele)
Tři sítě (start 42) natrénované znovu, tentokrát uložené celé. Výřez 256×256 s nejvíc tenkými cévami (do 6 pixelů) vybraný jen podle masky: snímek 5, `crop_ravir.py`.
Skripty `interpret_ravir.py`, `contrast_ravir.py`, `occlude_ravir.py`, `faster_ravir.py`, `figures_ravir.py`, obrázky a čísla v `results/ravir_interpret/`.
- **Odpovědi jsou skoro stejné.** `none0` a `morph4` se liší v 1,6 % pixelů cév, dva starty `none0` mezi sebou ve 2,4 až 2,8 %. Tenkých cév (střednic) najdou obě 73 %, ve výřezu obě 66 %.
- **Blok se naučil hlavně kontrast.** Změna `x' − x` je z 86 % jen `g·x` (kontrast o 10 % vyšší), zbytek je 4 % kontrastu obrázku a v cévách je 1,4krát silnější než jinde.
  Rozklad po operacích (přesný, vrstvy za nimi jsou lineární): kopie a eroze přispívají nejvíc, oba top-haty asi desetkrát méně než ony.
- **Na hračce stejný blok dělá něco jiného:** kontrast vysvětlí jen 2,5 % změny, zbytek je stejně velký jako kontrast obrázku a v objektech 4,2krát silnější.
- **Vypnutí celého bloku** v hotové síti: Dice 0,8067 → 0,8065, změní se 1,8 % pixelů cév.
- **Není to jen rychlostí učení:** s desetkrát vyšší (0,01, jeden start) je změna z 90 % kontrast, Dice 0,808.
- **Kam se síť dívá** (rozostřované políčko 24×24, dva body): „je to céva“ rozhoduje nejbližší okolí, u třídy tepny i kus cévy dál. S blokem i bez něj stejně.

## 7. Hluboká morfologická síť na RAVIR proti stejné síti s konvolucemi (27. 12., 16:30 až 17:20)
Obě od nuly, 1 538 163 parametrů, 512×512, fold 1 (14 snímků na trénink, 4 vynechané, podle nich se vybírá i nejlepší epocha), starty 42, 1, 2. `unet_cv.py`, `unet_table.py`, `unet_after.py`, `unet_pairs.py`.
Přerušení: tři tréninky najednou se nevešly na kartu, dva spadly hned na začátku a běžely znovu po jednom.
| Dice po hlasování | start 42 | 1 | 2 | průměr | prohozené | najde tenkých cév | cévy bez rozlišení |
|---|---|---|---|---|---|---|---|
| dilatace a eroze | 0,683 | 0,725 | 0,731 | 0,713 | 11,1 % | 53 % | 0,804 |
| konvoluce | 0,719 | 0,681 | 0,732 | 0,711 | 13,1 % | 59 % | 0,816 |
- **V Dice remíza.** Konvoluce najde víc tenkých cév (ve všech třech startech: 58 až 60 % proti 51 až 55 %). Morfologie v průměru méně prohazuje, ale rozsahy startů se překrývají.
- **Nedoplňují se víc než dvě stejné sítě:** průměr dvojic morfologie + konvoluce 0,742, morfologie + morfologie 0,746, konvoluce + konvoluce 0,728. Všech šest 0,769.
- SLOctolyzer na stejných snímcích 0,807: rozdíl dělá hlavně předtrénování, ne druh operace.
- Strukturní elementy zůstaly kulaté, žádný protáhlý podél cévy nevznikl. Rozbor vnitřku v `results/unet/`.

## 8. Směrové úsečky v první úrovni (27. 12., plán napsaný 19:36, před prvním tréninkem)
**Proč:** v části 7 zůstaly strukturní elementy kulaté a morfologická síť našla méně tenkých cév (53 % proti 59 %). Tenké cévě by víc odpovídala úsečka v jejím směru.
**Co se mění:** jen první úroveň (512 px, cestou dolů i nahoru). Místo kulatých elementů 5×5 úsečky o 15 bodech v 8 směrech po 22,5°, 2 kanály na směr. Délka zvolená předem, ladit se nebude.
**Kontrola:** stejná síť, úsečky jako jádra konvolucí. Obě 1 536 883 parametrů (kulaté 1 538 163). Fold 1, starty 42, 1, 2, stejné nastavení jako v části 7. Kód `lines.py`, `lines_cv.py`.
**Hypotéza:** morfologie s úsečkami najde víc tenkých cév než morfologie s kulatými elementy.
**Rozhodnutí předem:**
- *Tvar pomohl,* když podíl nalezených tenkých cév stoupne proti kulatým elementům ve všech třech startech a Dice po hlasování v průměru neklesne.
- *Pomohla právě morfologie,* když je navíc lepší než konvoluce s úsečkami ve všech třech startech (tenké cévy nebo Dice).
- Starty téže sítě se v Dice liší až o 0,05, takže rozdíl Dice pod zhruba 0,03 se třemi starty nepoznáme. Proto rozhodují hlavně tenké cévy, kde byl rozptyl menší.

## 9. Pre-encoder s pomocným výstupem na RAVIR (27. 12., plán napsaný 20:05, před prvním tréninkem, nápad uživatele)
**Proč:** v části 6 se pre-encoder na RAVIR skoro neučil: elementy se změnily o 11 až 16 %, váhy `last` mají velikost 0,013 a chyba celé sítě klesla jen z 0,412 na 0,408.
**Co se mění:** z příznaků pre-encoderu vede vrstva 1×1 na mapu „céva / není céva“ s vlastní chybou proti masce (křížová entropie + 1 − Dice, váha 0,5). Tatáž mapa se přičte k obrázku pro SLOctolyzer, násobená učeným číslem `s` (začíná na 0, učí se 10krát rychleji). Jinak trénink z části 5 beze změny. `ravir_aux.py`.
**Srovnání:** `morph4+aux` a `conv4+aux`, starty 42, 1, 2, fold 1, proti hotovým `none0`, `morph4`, `conv4`.
**Čekáme:** mapa se naučí cévy skoro jistě, Dice se skoro nezmění.
**Rozhodnutí předem:**
- *Pomocný výstup pomohl síti,* když `morph4+aux` má Dice po hlasování v průměru aspoň o 0,003 lepší než `morph4` i než `none0` a je lepší ve všech třech startech, nebo stejně (3 ze 3) najde víc tenkých cév, aniž by Dice v průměru klesl.
- *Pomohla morfologie,* když je navíc ve všech třech startech lepší než `conv4+aux`.
- Interpretace se hodnotí zvlášť: AUC mapy proti samotné tmavosti obrázku a kolik ze změny obrázku je jen kontrast (dřív 86 %).
**Kontrola předem** (`ravir_aux_check.py`, procesor, jen pre-encoder, malé výřezy z 11 tréninkových snímků, kontrola na 3 dalších tréninkových, vynechané snímky se nepoužily): rychlost učení bloků se vybere z 0,001 a 0,01 podle ní.
- **Kontrola (20:08):** obě rychlosti stejně dobré. AUC mapy s 0,001: `morph4` 0,908, `conv4` 0,917, s 0,01: 0,906 a 0,925 (samotná tmavost obrázku 0,662). Bereme **0,001**, stejnou jako v dřívějších bězích, takže se liší jen pomocný výstup.

## 8b. Úsečky, výsledek (20:55)
Všech šest tréninků doběhlo. `lines_after.py`, čísla `results/lines/numbers.json`, obrázky `results/lines/`.
| | Dice po hlasování (42 / 1 / 2) | průměr | tenké cévy (42 / 1 / 2) | průměr | prohozené | tři starty dohromady |
|---|---|---|---|---|---|---|
| kulaté, morfologie | 0,683 / 0,725 / 0,731 | 0,713 | 50,9 / 54,6 / 53,4 % | 53,0 % | 11,1 % | 0,736 |
| kulaté, konvoluce | 0,719 / 0,681 / 0,732 | 0,711 | 59,9 / 58,1 / 60,2 % | 59,4 % | 13,1 % | 0,732 |
| úsečky, morfologie | 0,728 / 0,717 / 0,712 | 0,719 | 59,3 / 57,4 / 49,2 % | 55,3 % | 10,5 % | 0,751 |
| úsečky, konvoluce | 0,719 / 0,729 / 0,709 | 0,719 | 53,5 / 58,0 / 58,2 % | 56,6 % | 11,8 % | 0,746 |
- **Podmínka splněná není.** Tenkých cév víc než s kulatými elementy jen ve 2 startech ze 3 (start 2: 49,2 % proti 53,4 %). Dice +0,006, hluboko pod tím, co tři starty poznají.
- **Ani proti konvoluci s úsečkami:** Dice stejný (0,719), tenké cévy lepší jen v 1 ze 3.
- Start 2 skončil brzy (nejlepší epocha 121), stejně jako `konvoluce úsečky 2` (116). Zastavení podle 4 snímků přidává náhodu.
- **Uvnitř:** síť si úsečky zkrátila, body, na kterých záleží, klesly z 8,3 na 3,3 z 15 (medián 128 úseček, start 42).
- Top-haty první úrovně reagují na tenkou cévu podle úhlu: napříč 2,0krát víc než pozadí, podél 0,7krát. To plyne hlavně ze stavby, ne z učení. Konvoluce (první ReLU) směr nerozlišují (0,9 až 1,0).

## 9b. Pomocný výstup na RAVIR, výsledek (21:05)
`ravir_aux_after.py`, čísla `results/ravir_aux/numbers.json`, obrázky `1_co_se_naucil.png`, `2_odpovedi.png`.
| | Dice po hlasování (42 / 1 / 2) | průměr | najde tenkých cév |
|---|---|---|---|
| `none0` | 0,8071 / 0,8060 / 0,8085 | 0,807 | 72,6 % |
| `morph4` | 0,8049 / 0,8066 / 0,8080 | 0,807 | 72,7 % |
| `morph4+aux` | 0,8071 / 0,8062 / 0,8081 | 0,807 | 72,5 % |
| `conv4` | 0,8056 / 0,8045 / 0,8061 | 0,805 | 72,8 % |
| `conv4+aux` | 0,8066 / 0,8024 / 0,8073 | 0,805 | 72,9 % |
- **Podmínka splněná není, výsledek sítě se nezměnil.**
- **Pre-encoder se ale cévy hledat naučil.** AUC mapy na vynechaných snímcích: `morph4+aux` 0,948 / 0,945 / 0,948, `conv4+aux` 0,936 / 0,941 / 0,935, samotná tmavost 0,747. Morfologie lepší 3 ze 3 (malý rozdíl). Elementy se změnily o 21 až 23 % místo 13 až 15 %.
- **SLOctolyzer mapu skoro nepoužil:** `s` = −0,013 až −0,022 (morfologie), −0,008 až −0,028 (konvoluce). Znaménko je správné (cévy ztmaví), velikost zanedbatelná, i když rychlost učení dovolovala řádově víc. Vypnutí mapy v hotové síti změní 0,6 % pixelů cév, Dice stejný.
- **Proč:** SLOctolyzer sám odděluje cévy s AUC 0,982 až 0,989, tedy lépe než mapa. Nic nového se z ní nedozví.
- Změna obrázku je dál hlavně kontrast (`morph4+aux` 88 až 92 %).
- *Chyba, opravená:* první výpočet „elements moved“ porovnával s jiným náhodným začátkem, čísla výše jsou po opravě.

## 10. Pomocný výstup na generovaných obrázcích (27. 12., plán napsaný 21:46, před prvním tréninkem)
**Zapojení** (`toy_aux.py`): vrstva 1×1 na příznacích pre-encoderu dává vlastní odpověď (pozadí, malý světlý, malý tmavý objekt) s vlastní chybou proti masce (stejná chyba jako u sítě, váha 0,5).
- `+auxloss`: jen chyba navíc, vstup U-Netu se tvoří jako dřív (původní nápad uživatele). `+aux`: obě mapy se navíc přičtou k obrázku.
**Trénink** jako v části 5: 16 obrázků, doučovaný ResNet18, 1 500 kroků, `lr` 0,03. Srovnání: hotové `none0` 0,842, `conv4` 0,855, `morph4` 0,867.
**Ladění:** jen `block_lr` (0,002 a 0,01) na ladicích obrázcích, starty 100 a 101. Pak 10 startů na testovacích obrázcích (seed 30 000, ty samé jako dřív, nic se podle nich nevybírá).
**Zjištěno předem:** bez pomocného výstupu je v prvním kroku gradient v blocích přesně 0 (`last` začíná na nule), s ním 0,6.
**Rozhodnutí předem:**
- *Pomocný výstup pomohl,* když `morph4+auxloss` nebo `morph4+aux` je lepší než `morph4` aspoň v 9 z 10 startů.
- *Pomohla morfologie,* když je `morph4+aux` lepší než `conv4+aux` aspoň v 9 z 10.
- Zvlášť zapíšeme vlastní odpověď pre-encoderu (16 tisíc parametrů bez U-Netu).
- Kontrola: `morph4` start 0 znovu přes nový skript, musí vyjít kolem dřívějších 0,866.

## 11. Maska jako nápověda a chyba na tenké cévy, malý U-Net na RAVIR (27. 12., plán napsaný 21:52, před prvním ostrým tréninkem, nápady uživatele)
**Síť za pre-encoderem:** podle uživatele ne SLOctolyzer, ale něco primitivnějšího. Malý konvoluční U-Net (šířky 16 až 128, 0,40 milionu parametrů) od nuly, 512×512, fold 1.
Pevných 200 epoch, žádný výběr nejlepší epochy (dřív přidával náhodu). `ravir_small.py`, varianta pro SLOctolyzer je připravená v `ravir_hint.py`, ale nespuštěná.
**Úpravy** (obě jen s pomocným výstupem „céva / není céva“):
- `+thin`: pixely cévy v pomocné chybě mají váhu 1 / šířka cévy. V tréninkových snímcích mají cévy do 6 pixelů 57 % délky, ale jen 34 % plochy.
- `+hint`: U-Net místo mapy dostává `a` · maska + (1 − `a`) · mapa, `a` klesá z 1 na 0 během prvních 70 % tréninku. V masce náhodně chybí 20 % čtverců 32×32. Pre-encoder masku na vstupu nikdy nevidí. Při vyhodnocení se maska nepoužívá (ověřeno).
**Varianty:** `none0`, `morph4`, `morph4+aux`, `+aux+thin`, `+aux+hint`, `+aux+thin+hint`, `conv4+aux`, `conv4+aux+thin+hint`. Starty 42, 1, 2, 3, 4, celkem 40 tréninků, v pořadí po startech.
**Rozhodnutí předem** (Dice po hlasování, 4 vynechané snímky):
- *Pre-encoder s pomocným výstupem pomohl primitivní síti,* když je některá varianta `morph4+aux…` lepší než `none0` ve všech 5 startech. Čtyři varianty jsou čtyři pokusy, takže jedno těsné 5 z 5 není důkaz.
- *Pomohla úprava,* když je lepší než `morph4+aux` ve všech 5 startech. U `+thin` rozhoduje podíl nalezených tenkých cév (síť) a zachycené tenké cévy v mapě při stejném podílu falešných pixelů (5 % pozadí).
- *Pomohla morfologie,* když je lepší než stejná varianta s `conv4` ve všech 5 startech.
**Čekáme:** `+aux` pomůže víc než u SLOctolyzeru, `+hint` zvětší `s`, zisk Dice nejistý.

**Úklid (27. 12., 22:15):** váhy (`*.pt`, 378 souborů, 18,9 GB) ze složek `final`, `final2`, `final3`, `final3_old_grid`, `final4_lr006` a `stage1` jsou přesunuté na disk D, `RAVIR_vahy/morph_preencoder/results/` (v Linuxu `/dev/sda2`, NTFS). Výsledky `.json` a váhy `final4` zůstaly tady. Skripty `interpret.py`, `emphasis.py`, `objects.py`, `pictures.py` a `twice.py` potřebují váhy zkopírovat zpátky.

## 10b. Pomocný výstup na generovaných obrázcích, výsledek (22:52)
Ladění (ladicí obrázky, starty 100 a 101) vybralo `block_lr` 0,01 pro všechny tři varianty. Konečné srovnání 10 startů, 256 testovacích obrázků, `toy_aux_after.py`, `results/aux_numbers.json`.
| | Dice | najde objektů | falešných skvrn na obrázek |
|---|---|---|---|
| `none0` | 0,842 | 81,5 % | 1,6 |
| `conv4` | 0,855 | 82,6 % | 1,4 |
| `morph4` | 0,867 | 84,2 % | 1,4 |
| `conv4+aux` | 0,870 | 83,9 % | 1,1 |
| `morph4+auxloss` | 0,876 | 84,7 % | 1,2 |
| **`morph4+aux`** | **0,879** | **85,1 %** | 1,2 |
| pre-encoder sám, konvoluce | 0,861 | 84,3 % | 2,9 |
| pre-encoder sám, morfologie | 0,875 | 85,7 % | 2,3 |
- **Podmínka „pomocný výstup pomohl“ je splněná:** `+auxloss` proti `morph4` +0,009 (9 z 10), `+aux` +0,012 (10 z 10). Přičtení mapy proti samotné chybě +0,003 (9 z 10).
- **Podmínka „pomohla morfologie“ je splněná:** `morph4+aux` proti `conv4+aux` +0,009 (9 z 10).
- Pomocný výstup pomohl i konvoluci, +0,015 (10 z 10).
- **Pre-encoder sám (16 tisíc parametrů) je lepší než celý předtrénovaný U-Net bez něj:** 0,875 proti 0,842 (10 z 10). U-Net k jeho odpovědi přidá jen 0,004 (8 z 10), hlavně ubere falešné skvrny (2,3 → 1,2).
- Kontrola: `morph4` start 0 znovu 0,8651, dříve 0,8656.
- Omezení: `morph4` má `block_lr` 0,002 (vybrané dřív jedním ladicím startem, 0,878 proti 0,876), varianty s pomocným výstupem 0,01. Testovací obrázky už byly použité v části 5. Úloha je na malé okolí stavěná.
- *Chyba, nalezená na obrázku (22:53):* ukázkové sítě `aux_final/*_whole.pt` (jen start 0) jsou uložené v poloviční přesnosti a dvě statistiky dekodéru se do ní nevešly. Tabulky jsou počítané před uložením, takže platí. `figures_toy_aux.py` je dopočítá, Dice po opravě 0,8816 jako před uložením. Obrázek `results/aux_final/co_se_naucil.png`.
- **Doplněno 28. 12. 01:21, po 24 tréninkách ze 40, tedy až po pohledu na průběžné výsledky:** v plánu chyběla kontrola `conv4` bez pomocného výstupu. Bez ní nejde říct, jestli zisk `morph4` dělá morfologie. Pět startů, stejné nastavení, poběží po hlavní frontě (`small_queue_conv.sh`). Pravidlo stejné: `morph4` lepší než `conv4` ve všech 5 startech.
- Trénink zastaven 28. 12. 01:23 na přání uživatele, přes noc neběžel, pokračuje od 20:17 (`night.sh`). Kontrola `conv4` jde teď první, na výsledky pořadí nemá vliv.

## 11a. Malý U-Net, morfologie proti konvoluci, pět startů (28. 12., 22:16, zbytek fronty ještě běží)
Dice po hlasování: `none0` 0,702, `conv4` 0,714, `morph4` 0,729. `small_compare.py`, obrázky `small_pictures.py` → `results/ravir_small/1_odpovedi.png`, `2_zameny.png`.
- **Podmínka `morph4` lepší než `conv4` ve všech 5 startech je splněná:** +0,016 (+0,025, +0,014, +0,020, +0,004, +0,015). Kontrola `conv4` byla ale přidaná až po 24 trénincích.
- Zisk je z menší záměny tepen a žil: 12,7 % → 10,6 % (méně v 5 z 5). Tenké cévy 59,5 % → 59,9 % (více jen ve 3 z 5), tedy beze změny.
- Po snímcích (průměr 5 startů): +0,016, −0,001, +0,030, +0,017. Na druhém snímku morfologie nepomohla.
- Omezení: jeden fold, čtyři snímky.

## 12. Výřezy 512×512 v plném rozlišení, malý U-Net (28. 12., plán napsaný 22:21, před prvním tréninkem, námitka uživatele)
Dosud se celé snímky zmenšovaly ze 768 na 512. I dokonalá maska má po zmenšení a zvětšení zpět Dice 0,90 až 0,91 a najde jen 75 až 79 % tenkých cév (bez hlasování, zhruba, síť může vracet i neostré pravděpodobnosti).
**Změna:** trénink na náhodných výřezech 512×512 z původních 768×768, odpověď z celého snímku 768×768 (`ravir_small.py --crop`). Jinak vše stejné, i počet kroků (200 epoch, jeden výřez z každého snímku), takže síť za epochu vidí jen 44 % plochy. Cévy jsou v pixelech 1,5× širší a síť vidí 1,5× menší okolí.
**Varianty:** `conv4`, `morph4`, `none0`, starty 42, 1, 2, 3, 4, tedy 15 tréninků, `crop_queue.sh` → `results/ravir_small_crop/`.
**Rozhodnutí předem:** *výřezy pomohly,* když mají větší Dice po hlasování než zmenšené snímky ve všech 5 startech, zvlášť pro každou variantu. *Pomohla morfologie,* když je `morph4` lepší než `conv4` ve všech 5 startech.
**Čekáme:** více tenkých cév, ale možná více záměn tepen a žil, protože síť vidí menší okolí.

**Změna plánu (28. 12., před prvním ostrým tréninkem, přání uživatele):** žádná křížová validace. Fronta z části 11 zastavena po 44 ze 45 tréninků (chybí jen jeden běh se startem 4), plán na foldu 1 z části 12 zrušen bez jediného běhu.
**Místo toho:** trénink na všech 18 snímcích `train_cv`, výřezy 512×512 v plném rozlišení, vyhodnocení na 4 odložených snímcích `own_test` (020, 026, 034, 055). Pevných 200 epoch, nic se podle testu nevybírá. `conv4`, `morph4`, `none0`, starty 42, 1, 2, tedy 9 tréninků, `crop_queue.sh` → `results/ravir_small_test/`, tabulka `small_compare.py ravir_small_test`.
**Rozhodnutí předem:** *pomohla morfologie,* když je `morph4` lepší než `conv4` ve všech 3 startech (Dice po hlasování). Tři starty jsou slabší důkaz než pět. Vliv samotných výřezů tohle neměří, protože se změnil i počet snímků a testovací sada.

## 12b. Výsledek na `own_test`, trénink na všech 18 snímcích, výřezy (28. 12., 23:30)
| průměr 3 startů | Dice po hlasování | Dice před hlasováním | zaměněno | tenké cévy |
|---|---|---|---|---|
| `none0` | 0,724 | 0,700 | 10,2 % | 57,4 % |
| `conv4` | 0,724 | 0,716 | 11,2 % | 60,3 % |
| `morph4` | **0,746** | **0,723** | **8,9 %** | 60,8 % |
- **Podmínka „pomohla morfologie“ je splněná:** `morph4` proti `conv4` +0,022 (+0,019, +0,024, +0,023). Před hlasováním jen +0,007, také 3 ze 3.
- Konvoluční blok po hlasování nepřidal proti `none0` nic (+0,000, lepší v 1 ze 3).
- Po snímcích: +0,018, +0,031, −0,004, +0,043. Záměny ubyly na snímcích 1, 2 a 4, na třetím ne.
- Tenké cévy +0,5 bodu proti konvoluci, prakticky stejné.
- Omezení: 4 snímky, 3 starty. `own_test` už byl použit u dřívějších sítí, tady se podle něj nic nevybíralo.

## 13. Nápověda jako pás kolem cév (nápad uživatele, 28. 12., plán napsaný před tréninkem)
Místo přesné masky dostává U-Net dilatovanou („tady hledej“): polovina šířky pásu se mění podél cévy od 3 do 8 pixelů, posun do 2 pixelů, 20 % čtverců chybí, v 10 % je navíc kus pásu ze zrcadlené masky. Pre-encoder se učí pás široký 5 pixelů na každou stranu. Pás odeznívá stejně jako dřív, 1 → 0 během 70 % tréninku.
Kontrola `ravir_band_check.py`: jednou erozí jde pevný pás vrátit na masku s Dice 0,95, tento jen s 0,61. Vyhodnocení masku nepoužívá. Kontrola našla chybu před tréninkem (síť volala starou nápovědu), opraveno. Obrázek `results/ravir_small_test/3_napoveda.png`.
**Tréninky:** `morph4+aux+hint+band` start 42 (uživatel chtěl jeden trénink) a pro srovnání přesná maska `morph4+aux+hint` start 42, stejné nastavení jako část 12b (18 snímků, výřezy, `own_test`). Samotná morfologie se startem 42 má 0,747.
**Co z toho půjde říct:** jeden start je jen náznak. Dice samotné morfologie mezi starty kolísá od 0,740 do 0,751, takže rozdíl pod 0,01 nic neznamená. Hlavní otázka: najde pás víc tenkých cév než přesná maska?

## 13b. Výsledek pásu, start 42 (28. 12., 23:55), `band_after.py`, `results/ravir_small_test/4_pas.png`
| | Dice po hlasování | zaměněno | tenké cévy | bez mapy |
|---|---|---|---|---|
| `morph4` bez nápovědy | **0,747** | **9,2 %** | **61,7 %** | – |
| `+aux+hint` přesná maska | 0,676 | 13,9 % | 53,4 % | 0,105 |
| `+aux+hint+band` pás | 0,727 | 11,2 % | 59,5 % | 0,556 |
- Pás je o 0,051 lepší než přesná maska, na všech čtyřech snímcích, a najde víc tenkých cév (+6,1 bodu). Samotnou morfologii neporazil (−0,020).
- Dice po snímcích, bez nápovědy / maska / pás: 0,787 / 0,746 / 0,778; 0,795 / 0,764 / 0,810; 0,771 / 0,736 / 0,792; 0,635 / 0,459 / 0,527. Ztráta proti morfologii je hlavně na nemocném snímku 4.
- Mapa pre-encoderu pokrývá 61 % tenkých cév s pásem a 34 % s přesnou maskou, plocha mapy 26 % a 9 %.
- Omezení: jeden start.

## 14. Zkratka v plném rozlišení a zvětšený vstup (29. 12., plán napsaný před tréninkem, schválil uživatel)
Cíl: najít víc tenkých cév. Schéma `results/ravir_small_test/5_architektura.png`.
- `morph4+skip`: všech 32 map pre-encoderu jde v plném rozlišení také do poslední vrstvy (16 + 32 map místo 16, 96 vah navíc, začínají na nule).
- `morph4+zoom`: snímky zvětšené 1,5× na 1152×1152, výřezy pořád 512×512 (jeden výřez = 20 % plochy místo 44 %), odpověď zpět na 768×768 proti původním maskám.
Jinak vše jako část 12b: 18 snímků, 200 epoch, start 42, `own_test`. Srovnání je hotová `morph4` start 42 (Dice po hlasování 0,747, tenké cévy 61,7 %).
**Hodnocení předem:** hlavní je podíl nalezených tenkých cév při stejném podílu falešných pixelů, práh každé sítě se nastaví tak, aby se podíl falešných rovnal `morph4` při její obvyklé odpovědi. Druhé je Dice po hlasování. Jeden start je jen náznak, rozdíl Dice pod 0,01 nic neznamená.
**Kontroly před tréninkem** (`ravir_skip_check.py`): na začátku stejná odpověď jako `morph4`, gradient do všech 96 vah, 417 916 parametrů, tvary výřezu a vyhodnocení, dřívější varianty odpovídají stejně jako před úpravou.

## 14b. Výsledek zkratky a zvětšeného vstupu, start 42 (29. 12., 01:40), `detail_after.py`, `detail_numbers.json` a `6_zkratka_a_zvetseni.png` v `results/ravir_small_test/`
| | Dice po hlasování | Dice před | zaměněno | tenké cévy, obvyklá odpověď | tenké cévy při 11,4 % falešných |
|---|---|---|---|---|---|
| `morph4` | 0,747 | 0,722 | 9,2 % | 61,7 % | 62,3 % |
| `morph4+skip` | 0,747 | 0,727 | 9,0 % | 61,4 % | 62,3 % |
| `morph4+zoom` | 0,695 | 0,663 | 14,6 % | 55,2 % | 60,3 % |
- Zkratka nezměnila nic, ani tenké cévy, ani Dice. Zvětšený vstup zhoršil obojí, hlavně záměny.
- `morph4` má při stejném podílu falešných ve třech startech 61,8 až 62,3 % tenkých cév, tedy skoro neměnné číslo.
- Zvětšení se nehodnotí čistě: výřez pokryje jen 20 % plochy místo 44 % při stejném počtu kroků a chyba na konci tréninku je vyšší (0,66 proti 0,60). Síť mohla být nedoučená a zároveň vidí menší okolí, nelze je tu oddělit.
- Podíl falešných `morph4` je 11,43 % při obvyklé odpovědi (největší ze tří pravděpodobností). Při prahu na „céva“ mu odpovídá práh 0,531, proto 62,3 místo 61,7 %.
- Omezení: jeden start.

## 15. Mapy pre-encoderu ve všech patrech encoderu, `+pyramid` (nápad uživatele, 29. 12., plán napsaný před tréninkem)
32 map pre-encoderu jde kromě upraveného snímku i do vstupu pater 1/2, 1/4, 1/8 a 1/16. Zmenšení na velikost patra: maximum (dilatace), minimum (eroze) a průměr, 96 map, konvoluce 1×1 od nuly na šířku patra, přičíst. +23 040 parametrů, celkem 440 860. Na začátku síť odpovídá přesně jako bez `+pyramid` (`ravir_pyramid_check.py`). Schéma `results/ravir_small_test/7_pyramida.png`.
**Proč to pořadí (změřeno na 18 tréninkových snímcích, kontrast tenkých cév proti pozadí):** na 1/8 má zmenšený snímek 0,18 (průměr) a 0,39 (minimum), ale top-hat spočítaný v plném rozlišení a pak zmenšený 1,16 (průměr) a 1,01 (maximum).
**Tréninky:** `morph4+pyramid` a `conv4+pyramid`, starty 42, 1, 2, nastavení jako v části 12b. `pyramid_queue.sh`.
**Rozhodnutí předem** (Dice po hlasování, `own_test`): *pomohla pyramida,* když je `morph4+pyramid` lepší než `morph4` (0,746) ve všech 3 startech. *Pomohla morfologie,* když je lepší než `conv4+pyramid` ve všech 3 startech. Tenké cévy při stejném podílu falešných jsou druhé měřítko. Potom vypnout jednotlivá patra a zjistit, která síť používá.
**Pozor:** `own_test` má 4 snímky a tohle je už čtvrtá úprava na nich zkoušená, takže malý zisk nic neznamená.

## 15b. Pyramida, výsledek (29. 12., 2:51), `small_compare.py ravir_small_test`, `pyramid_after.py`, `results/ravir_small_test/pyramid_numbers.json`
| průměr 3 startů | Dice po hlasování (42 / 1 / 2) | průměr | zaměněno | tenké cévy |
|---|---|---|---|---|
| `morph4` | 0,747 / 0,740 / 0,751 | **0,746** | **8,9 %** | **60,8 %** |
| `morph4+pyramid` | 0,737 / 0,727 / 0,734 | 0,733 | 10,0 % | 58,9 % |
| `conv4` | 0,728 / 0,716 / 0,728 | 0,724 | 11,2 % | 60,3 % |
| `conv4+pyramid` | 0,716 / 0,715 / 0,727 | 0,719 | 11,4 % | 60,8 % |
- **Podmínka „pomohla pyramida“ splněná není,** `morph4+pyramid` je horší než `morph4` ve všech 3 startech (−0,013), i v záměnách a tenkých cévách.
- **Morfologie proti konvoluci je zase lepší ve všech 3 startech** (+0,014), ale našla méně tenkých cév (−1,9 bodu, 0 ze 3).
- Síť cesty používá: bez všech pater spadne Dice na 0,33 až 0,41, bez jednoho patra obvykle o 0,01 až 0,06. Nejméně se projeví 1/8 a 1/16, někdy je výsledek bez nich stejný nebo lepší. Maximum, minimum i průměr mají skoro stejně velké váhy.
- Domněnka: informaci už síť dostává z upraveného snímku a horního patra, cesty navíc jen nahradí to, co uměla i bez nich.
- **Poučení o postupu:** stačil jeden start jen s morfologií. Příště nejdřív ten, konvoluci a další starty až při zlepšení.

## 16. Atrous konvoluce ve všech patrech, `+atrous` (nápad uživatele, 29. 12., plán napsaný před tréninkem)
Jako pyramida, ale mapy se zmenší jen průměrem a pak jdou v každém patře přes konvoluce 3×3 s rozestupy 1, 2, 4 a 8. Patra vidí okolí 34, 68, 136 a 272 pixelů snímku (změřeno). 454 172 parametrů, na začátku odpovídá přesně jako `morph4` (`ravir_atrous_check.py`).
**Proč:** zisk morfologie je z menší záměny tepen a žil a o té rozhoduje okolí. **Čekáme:** spíš nic, nižší patra U-Netu okolí už vidí a snímků je málo.
**Trénink:** jen `morph4+atrous`, start 42, `own_test`. Srovnání: `morph4` start 42 má 0,747, zaměněno 9,2 %, tenké cévy 61,7 %.
**Rozhodnutí předem:** další starty a konvoluce jen tehdy, když bude Dice po hlasování vyšší než 0,757 (o víc než 0,01). Jinak nápad končí.

## 16b. Atrous, výsledek (29. 12., 3:27), start 42
| | Dice po hlasování | před | zaměněno | tenké cévy | po snímcích | chyba na konci tréninku |
|---|---|---|---|---|---|---|
| `morph4` | **0,747** | 0,722 | **9,2 %** | **61,7 %** | 0,787 / 0,795 / 0,771 / 0,635 | 0,596 |
| `morph4+pyramid` | 0,737 | 0,722 | 9,6 % | 60,0 % | 0,759 / 0,828 / 0,784 / 0,576 | 0,583 |
| `morph4+atrous` | 0,726 | 0,719 | 11,5 % | 60,0 % | 0,781 / 0,758 / 0,793 / 0,569 | 0,587 |
- **Hranice 0,757 nedosažená, nápad končí** (rozhodnuto předem). Širší okolí záměny nesnížilo, naopak jich přibylo.
- Obě sítě s cestami navíc mají nižší chybu na tréninku a horší výsledek na testu. To odpovídá přeučení, rozdíl v chybě je ale malý a je to jeden start.
