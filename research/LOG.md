# Výzkum morfologických sítí na RAVIR

- **Začátek:** 26. 12. 2026 0:14, nejpozdější konec 8:14, nejvýš 15 pokusů, konec také po 5 neúspěšných za sebou.
- **Cíl:** Dice nad 0,782 v křížové validaci na 18 snímcích.
- **Pravidlo postupu:** nápad se zkusí na foldech 1 a 2 (8 snímků), do celé validace jde při zlepšení aspoň o 0,01.
- **Srovnání:** každá morfologická úprava má kontrolu se stejným počtem parametrů, jen místo dilatací a erozí má konvoluce.
- **`own_test`:** jen jednou, úplně na konci.

Laťka, Dice po hlasování úseků:

| Předpověď | všech 18 | foldy 1 a 2 | nutné pro postup |
|---|---|---|---|
| SLOctolyzer po doučení | 0,774 | 0,791 | 0,801 |
| + dvě sítě ResNet34 (nejlepší dosud) | 0,782 | 0,795 | 0,805 |

## Co bylo hotové před začátkem

| Síť | Foldy 1 a 2 | Poznámka |
|---|---|---|
| Morfologický U-Net od nuly (1,5 mil. parametrů) | 0,686 | bez předtrénování; ResNet34 z reportu tam má 0,743 |
| Stromová nástavba nad nejlepší předpovědí | 0,790 proti 0,795 | bez hlasování; mírně horší v obou foldech |

Na `own_test` (před začátkem, k výběru se nepoužívá): spojení sítí 0,786, s nástavbou po pixelech 0,783, se stromovou 0,781,
s morfologickou 0,784; morfologický U-Net od nuly 0,696.

## Pokusy
### 1. Morfologická nástavba nad nejlepší předpovědí – nepomohla

- **Nápad:** malý U-Net z učených dilatací a erozí dostane pravděpodobnosti obou našich předpovědí a obrázek a opraví je.
- **Proč by to mělo fungovat:** učené dilatace a eroze umí posouvat okraje a spojovat mezery, a právě v okrajích ztrácíme nejvíc.
- **Nastavení:** 107 tis. parametrů, 30 epoch, učení na předpovědích modelů, které daný snímek neviděly, 5 foldů.
- **Výsledek:** 0,782 → **0,773** (po hlasování), lepší jen na 3 z 18 snímků, p < 0,001. Prohozené cévy 6,5 → 7,4 %.
- **Závěr:** ztráta při tréninku klesá, Dice ne. Nástavba se učí jen z 14–15 snímků a hlavně přenastavuje jistotu předpovědi.
  Stejně dopadla stromová nástavba, další varianty nad hotovou předpovědí proto nezkoušet.

Kontrola kódu po tomto pokusu: výpočty jsou správně, ale strukturní elementy se v tréninku téměř nepohnuly (o 4,5 %, ostatní váhy
o 83 %). Morfologické vrstvy proto mají nově 20× vyšší rychlost učení (zatím nevyzkoušeno). Nástavba z pokusu 1 a morfologický U-Net 0,686 jsou ještě s původní.

### 2.–5. Ztrátové funkce z morfologie – nepomohla žádná

- **Společné nastavení:** SLOctolyzer z `6_sloctolyzer` se učil dál 30 epoch na celých snímcích 768 × 768, bez výběru nejlepší
  epochy (`research/finetune.py --arm none --loss ...`). Kontrola je stejné učení beze změny. Foldy 1 a 2, 8 snímků.

| Pokus | Změna | Proč by měla fungovat | Samotná síť | Se dvěma ResNet34 |
|---|---|---|---|---|
| – | laťka, bez dalšího učení | | 0,791 | **0,795** |
| – | kontrola: jen delší učení | | 0,789 | 0,790 |
| 2 | větší váha pixelů do 2 px od okraje (morfologický gradient masky) | v okrajích ztrácíme nejvíc, až 0,106 | 0,788 | 0,790 |
| 3 | pokuta za chybějící osu cévy (Skeleton Recall) | tenké cévy | 0,781 | 0,788 |
| 4 | měkké štítky na okraji | hranice je nejistá i v ručních maskách | 0,789 | 0,791 |
| 5 | síť se učí i vzdálenost od okraje a tloušťku cévy | v jiné úloze (cévy na 3D CT) +0,044 | 0,786 | 0,790 |

- **Závěr:** žádná varianta se od kontroly neliší o víc než 0,002 a všechny jsou pod laťkou. Skeleton Recall našel víc cév
  (Dice cév 0,858 proti 0,854), ale víc prohazuje tepny a žíly (7,7 % proti 7,2 %). Další učení už doučené sítě samo škodí.

## Konec: 26. 12. 2026 0:33, pět neúspěchů po sobě

- **Cíl nesplněn**, nejlepší zůstává 0,782 (SLOctolyzer + dvě sítě ResNet34).
- **`own_test` na závěr nepoužit**, žádný pokus nepostoupil, takže není co ověřovat.
- **Nevyzkoušeno, kód je připravený:** morfologické vrstvy uvnitř SLOctolyzeru na pěti místech (`head`, `skip`, `input`, `pool`,
  `geo`, vždy `_morph` a kontrola `_conv`), morfologický U-Net s rychlejším učením elementů, konvoluční U-Net jako jeho kontrola
  a samostatná stromová síť. **Nejde proto říct, že morfologické vrstvy nefungují**, jen že nepomohly nástavby a ztrátové funkce.
- **Slabina postupu:** 8 snímků odhalí spolehlivě jen větší rozdíly než asi 0,01.
