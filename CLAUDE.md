# RAVIR: tepny a žíly na snímcích sítnice, výzkum morfologie v sítích

Tenhle soubor čte Claude na začátku každé práce. Je napsaný tak, aby stačil i bez paměti na předchozí konverzaci.

## Kde jsme (29. 12. 2026)

1. **Soutěžní úloha a report jsou hotové.** `report.ipynb` je odevzdaný na univerzitu, do jeho textu se nesahá bez výslovného přání.
2. **Teď běží výzkum:** pomůže matematická morfologie (dilatace, eroze, top-haty) uvnitř neuronové sítě? Uživatel zvažuje **diplomku** v tomto směru.
3. **Hlavní výsledek:** malý morfologický blok (pre-encoder, 16 tisíc parametrů) před malým U-Netem učeným od nuly je na RAVIR lepší než stejně velký konvoluční, **v 8 z 8 startů** na dvou různých sadách čtyř snímků (o 0,016 a 0,022 Dice), a s pyramidou znovu 3 ze 3. Zisk je z menší záměny tepen a žil, ne z tenkých cév.
4. **Před velkou předtrénovanou sítí (SLOctolyzer) blok nepomáhá.**
5. **Žádný přídavek k `morph4` ho nepřekonal:** maska jako nápověda, pás, zkratka k výstupu, zvětšený vstup, pyramida (mapy ve všech patrech encoderu) ani atrous konvoluce v nich. Nejlepší je nejjednodušší verze.

## Co číst

| Soubor | Kdy |
|---|---|
| `predani/3_morfologie_na_RAVIR.md` | **vždy jako první,** všechny pokusy s malým U-Netem a jejich čísla |
| `predani/5_co_dal.md` | když se vybírá další krok nebo téma diplomky; je tam i seznam slepých uliček |
| `predani/4_jak_pracovat.md` | před spuštěním čehokoli: prostředí, příkazy, MacBook, váhy na disku D, známé pasti |
| `predani/2_hracka_a_nocni_vyzkum.md` | pokusy na generovaných obrázcích |
| `predani/1_soutez_a_report.md` | report, křížová validace, SLOctolyzer, nejlepší soutěžní výsledek |
| `morph_preencoder/LOG.md` | podrobný deník, tam je pravda, když si něco odporuje |

Starší deníky: `research/LOG.md`, `research/night/LOG.md`. Podrobné HTML reporty: `morph_preencoder/report.html`, `research/night/report_podrobny.html`.

## Jak s uživatelem pracovat

- Píše česky, často bez diakritiky a stručně. Odpovídat **česky, vykat, stručně,** Claude o sobě mluví v mužském rodě. Závěr na začátek, pak tabulka nebo pár bodů.
- Chce věci **vidět:** obrázky odpovědí sítě, mapy, schémata architektury.
- Nápady jsou často jeho. Říct poctivě, co čekám, a když nevyjdou, vysvětlit proč.
- **Křížovou validaci nechce:** trénovat na všech 18 snímcích `train_cv` a vyhodnotit na 4 snímcích `own_test`.
- **Commit a push jen na požádání.** Nemazat a nepřepisovat jeho soubory (`training.py`, `cv.py`, `report.ipynb` a další v kořeni).
- `inference.py` zůstává. Augmentace otáčejí jen o ±15° (cévy vycházejí z terče zrakového nervu). Volbu PyTorch / Keras už neotevírat.
- Subagenty jen když o ně řekne. Osobní údaje neposílat ven.

## Pravidla výzkumu

- **Hypotézu a podmínku úspěchu zapsat do deníku před tréninkem.** Výsledek zapsat vždy, i když nevyjde.
- Morfologie se srovnává se **stejně velkou konvolucí** na stejném místě sítě, ne jen se sítí bez bloku.
- **Šetřit čas:** novou úpravu nejdřív natrénovat jednou a jen s morfologií. Konvoluci a další starty pouštět, až když vypadá lépe než dosavadní `morph4`.
- Pro závěr aspoň tři starty, porovnávat po dvojicích se stejným startem. Jeden start je náznak. Rozdíl Dice pod 0,01 nic neznamená.
- Pevný počet epoch, žádný výběr nejlepší epochy podle vyhodnocovaných snímků.
- `own_test` má jen 4 snímky a zkoušelo se na nich už několik úprav, takže malé zisky nebrat vážně.
- Před tréninkem zkontrolovat, že nová větev opravdu běží, má gradient a že starší varianty odpovídají stejně (vzory: `morph_preencoder/ravir_*_check.py`).
- Texty v deníku a reportech česky, komentáře v kódu anglicky.
