# Noční výzkum: výběr morfologických operací

Začátek 26. 12. 2026 ve 3:30, nejpozději konec v 7:00. Výsledky se zapisují do [LOG.md](LOG.md).

## Otázka

Dokáže se síť sama naučit, kdy použít erozi, dilataci a konvoluci, a pomůže to na cévách víc než stejně velké konvoluce?

## Postup každého kola

1. Vybrat jeden nápad a **před tréninkem** napsat do LOG.md, proč by měl fungovat a co by ho vyvrátilo.
2. Napsat kód a ověřit ho: eroze a dilatace proti OpenCV, gradient, stejný výsledek jako dřív při vypnuté změně.
3. Natrénovat, vedle toho stejně velkou kontrolu z konvolucí.
4. Zapsat výsledek, i když nevyšel, a co z něj plyne pro další kolo.

## Část 1: hračka (`morph_inception/`)

- Pět startů na každou variantu. Nastavení se volí na jiných obrázcích, než na kterých se hodnotí.
- **Povedlo se** = ve 4 z 5 startů chyba pod 0,015 na bílém i černém šumu, nebo jasně lepší než dosavadní výběr i stejně
  velká CNN ve všech pěti startech.

## Část 2: RAVIR (jen to, co se povedlo na hračce)

- Jeden morfologický blok u vstupu doučeného SLOctolyzeru, foldy 1 a 2, stejný trénink jako v `research/finetune.py`.
- Porovnání: beze změny (0,7895 společně s našimi sítěmi) a stejně velký blok z konvolucí.
- Všech pět foldů jen tehdy, když je blok aspoň o 0,01 lepší než obě porovnání. Menší rozdíl je šum.
- `own_test` ani soutěžní `test` se v noci nepoužijí. O nich rozhodne uživatel.
- Když se na hračce nepovede nic, na RAVIR se zkusí nejvýš jedna nejlepší varianta a v deníku bude napsané, že podmínku
  nesplnila.

## Dva reporty na ráno (česky)

Oba se **aktualizují po každém kole**, ne až na konci, protože tokeny mohou dojít kdykoli.

1. **`report_prehled.html`**: pěkný a krátký, na jedno přečtení. Nahoře závěr v několika větách a jedna tabulka všech
   pokusů. Pak u každého pokusu: myšlenka, odkud je (odkaz na článek), co se zkusilo, obrázek, výsledek a **proč to
   nevyšlo**. U důvodu vždy označit, jestli je změřený, nebo jen pravděpodobný.
2. **`report_podrobny.html`**: technický. Knihovny a verze, architektura a počty parametrů, jak je operace naprogramovaná
   (s ukázkami kódu a odkazem na soubor a řádek), data, nastavení tréninku, jak se volilo nastavení, výsledky všech startů,
   kontroly správnosti, chyby cestou, příkazy na zopakování a seznam literatury.

- Pokusy subagentů se popisují stejně podrobně jako moje, včetně těch, které selhaly nebo se nedokončily.
- Ke každému nápadu dohledat článek a přečíst příslušnou pasáž. Co v článku ověřené není, označit. Když nápad žádný zdroj
  nemá, napsat, že je vlastní.
- Čísla do reportů brát ze souborů s výsledky, ne z paměti. Obrázky uložit přímo do HTML, ať jde soubor otevřít samostatně.

## Pravidla

- Necommitovat, nepushovat, nemazat a nepřepisovat soubory uživatele. Tabulka `cv_runs/experiments.csv` se nemění.
- Nejvýš jeden subagent najednou. Grafika: na hračce nejvýš 5 tréninků, na RAVIR jeden.
- Pět neúspěšných nápadů po sobě = konec výzkumu, dopsat souhrn.
- Po 6:00 nezačínat nic nového, dokončit a zkontrolovat oba reporty. Poslední krok je vytvořit soubor `research/night/done`.

## Vypnutí počítače

Stará se o něj [shutdown.sh](shutdown.sh), aby fungovalo i bez tokenů. Vypne až po 5:00 a jen když platí všechno:

- výzkum skončil (soubor `done`), nebo se 45 minut nic nedělo,
- neběží žádný trénink z této složky,
- u počítače 30 minut nikdo nebyl.

Pět minut předem ukáže upozornění. **Zrušení:** `touch ~/RAVIR/research/night/cancel`, nebo pohnout myší.
