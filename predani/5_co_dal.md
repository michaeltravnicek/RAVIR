# 5. Co dál

## Nejbližší kroky
1. **Dokončit pyramidu:** výsledek zapsat do deníku (část 15b) a do reportu 3. Potom v hotové síti vypnout jednotlivá patra a zjistit, která opravdu používá.
2. **Zjistit, proč morfologie méně zaměňuje tepny a žíly.** V hotových sítích `morph4` vypínat jednotlivé operace (dilatace, eroze, oba top-haty) a sledovat, kdy záměn přibude. Netrénuje se. Vzor: třída `Without` v `morph_preencoder/interpret_ravir.py`.
3. **Ověřit výsledek na jiných datech s opravdu malými objekty.** Pro diplomku nejdůležitější: 4 testovací snímky nestačí.

## Datasety s malými objekty
- **NUDT-SIRST, IRSTD-1k, SIRST:** malé infračervené cíle, světlé tečky na rušivém pozadí. Nejbližší tomu, na co se top-hat tradičně používá. Dostupnost ke stažení zatím neověřená.
- **IDRiD** (mikroaneurysmata na sítnici, 81 snímků s maskami, soubor `A. Segmentation.zip`): zdarma, ale stahuje se po přihlášení na IEEE DataPort, musí to udělat uživatel. **DDR:** větší sada snímků sítnice s podobnými nálezy.

Srovnání na nich: bez bloku, konvoluce, morfologie, plné rozlišení, aspoň tři starty.

## Nápady, které ještě nikdo nezkusil
- **Čitelný pre-encoder:** pevně pojmenované operace (tmavé a světlé struktury do 3, 5, 9, 17 pixelů), učí se jen, kolik čeho kde vzít. Musí projít dvěma testy: vypnutí operace odebere právě cévy té šířky a různé starty se rozhodnou podobně.
- Vkládání malých objektů do snímků na skutečných datech (na hračce +0,043, u cév těžké, protože musejí navazovat).
- Častější výřezy s tenkými cévami pro malý U-Net.

## Slepé uličky, neopakovat bez nového důvodu
| Co | Výsledek |
|---|---|
| blok před SLOctolyzerem, i s pomocným výstupem | beze změny |
| ztrátové funkce z morfologie, Skeleton Recall | beze změny, nebo víc záměn |
| šíření třídy podél cévy na RAVIR | beze změny, nebo horší |
| směrové úsečky | tenkým cévám nepomohly |
| váha tenkých cév v pomocné chybě | asi o půl bodu víc tenkých cév, Dice stejný |
| přesná maska jako nápověda | horší než bez nápovědy |
| zkratka map k výstupu (`+skip`) | beze změny |
| vstup zvětšený 1,5× při stejném tréninku | horší, výřez vidí moc málo okolí |
| trénink dvakrát s operací vybranou podle chyby | beze změny |

## Diplomka
**Silné stránky:** morfologie porazila stejně velkou konvoluci na hračce (9 až 10 z 10 startů) i s malou sítí na RAVIR (8 z 8). Poctivé kontroly a zapsané neúspěchy jsou samy o sobě hodnota.
**Slabiny:** málo testovacích snímků, na RAVIR neznáme příčinu zisku, s předtrénovanou sítí zisk mizí.
**Možné zadání:** kdy a proč pomáhá učená morfologie v segmentačních sítích s málo daty, s důrazem na malé objekty a čitelnost naučených operací.
**Mezera v literatuře:** učený top-hat v moderní síti na malé infračervené cíle jsme při rychlém hledání nenašli, před zadáním prohledat pořádně.

## Literatura, ze které vycházíme
- [Na-IRSTD 2026](https://arxiv.org/html/2605.05804): malé cíle v plném rozlišení, na IRSTD-1k IoU 71,8 proti 64,8 po zmenšení na polovinu.
- [HMS-VesselNet 2026](https://arxiv.org/abs/2603.21891): tenké cévy, nejvíc pomohl častější výběr těžkých snímků (+2,7 bodu citlivosti).
- [Skeleton Recall Loss 2024](https://arxiv.org/abs/2404.03010) a [clDice](https://arxiv.org/abs/2003.07311): souvislost tenkých struktur.
- [Deep Morphological Neural Networks](https://arxiv.org/abs/1909.01532): učení strukturních elementů.
- [PDE-G-CNN, Smets 2020](https://arxiv.org/abs/2001.09046): dilatace a eroze ve směrech jako vrstvy.
- [Talebi a Milanfar 2021](https://arxiv.org/abs/2103.09950): malá síť před předtrénovanou, nejbližší našemu pre-encoderu.

## Zveřejněné stránky (soukromé, jen pro uživatele)
- „Morphology in deep networks“: https://claude.ai/artifact/43VuMPZER29xKGjuFtb7fg
- „Proč morfologie nepomohla“: https://claude.ai/artifact/MoHHcEjy6jmFcUihztp4jo
