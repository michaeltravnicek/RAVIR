# 3. Morfologie na RAVIR

## Architektura, na které se teď pracuje (`morph_preencoder/ravir_small.py`)
```
snímek → pre-encoder → upravený snímek → malý U-Net → pozadí / tepna / žíla
         konvoluce 3×3, 4 bloky, 32 map v plném rozlišení; x' = x + 0,22 · (konvoluce 1×1 z map)
```
- **Morfologický blok** (`MorphologicalBlock` v `morph_network.py`): kopie, dilatace, eroze, uzavření − x, x − otevření, pak konvoluce 1×1. Elementy se učí.
- **Konvoluční blok** (`ConvolutionalBlock`): totéž s konvolucemi, **přesně stejně parametrů.** To je hlavní kontrola.
- Malý U-Net: šířky 16, 32, 64, 128, 128, od nuly, 401 595 parametrů. S pre-encoderem 417 820 (+4 %), epocha trvá o 65 % déle.
- Trénink: 200 epoch bez výběru nejlepší, OneCycle 0,001, dávka 2, chyba CE + Dice + clDice.
- Schéma: `morph_preencoder/results/ravir_small_test/5_architektura.png`, s pyramidou `7_pyramida.png`.

**Jména variant:** `none0` bez bloku, `morph4` a `conv4` pre-encoder se 4 bloky, přípony `+aux` pomocný výstup, `+thin` větší váha tenkých cév v pomocné chybě, `+hint` maska jako mizející nápověda, `+band` nápověda jako pás, `+skip` zkratka k výstupu, `+zoom` zvětšený vstup, `+pyramid` mapy ve všech patrech, `+atrous` totéž s atrous konvolucemi.

## A. Fold 1, celé snímky zmenšené na 512×512, 5 startů (`results/ravir_small/`)
| Varianta | Dice po hlasování | Zaměněno | Tenké cévy |
|---|---|---|---|
| `none0` | 0,702 | 12,9 % | 57,9 % |
| `conv4` | 0,714 | 12,7 % | 59,5 % |
| **`morph4`** | **0,729** | 10,6 % | 59,9 % |
| `conv4+aux` (4 starty) | 0,714 | 12,6 % | 60,2 % |
| `morph4+aux` | 0,727 | 11,1 % | 60,9 % |
| `morph4+aux+thin` | 0,727 | 11,1 % | 61,5 % |
| `morph4+aux+hint` | 0,721 | 9,4 % | 58,2 % |
| `morph4+aux+thin+hint` | 0,724 | 9,1 % | 58,5 % |
| `conv4+aux+thin+hint` | 0,689 | 12,6 % | 58,4 % |

`morph4` proti `conv4`: +0,025, +0,014, +0,020, +0,004, +0,015, tedy 5 z 5. Kontrola `conv4` byla přidaná až po prvních výsledcích.

## B. Trénink na všech 18 snímcích, výřezy 512×512 z původních 768×768, `own_test` (`results/ravir_small_test/`)
**Tohle je teď platné nastavení** (`--crop --all`). Zmenšení na 512 škodilo: i dokonalá maska po něm najde jen 75 až 79 % tenkých cév.

| Varianta | Starty | Dice po hlasování | Dice před | Zaměněno | Tenké cévy |
|---|---|---|---|---|---|
| `none0` | 42, 1, 2 | 0,724 | 0,700 | 10,2 % | 57,4 % |
| `conv4` | 42, 1, 2 | 0,724 | 0,716 | 11,2 % | 60,3 % |
| **`morph4`** | 42, 1, 2 | **0,746** | **0,723** | **8,9 %** | 60,8 % |
| `morph4+aux+hint` (přesná maska) | 42 | 0,676 | 0,662 | 13,9 % | 53,4 % |
| `morph4+aux+hint+band` (pás) | 42 | 0,727 | 0,718 | 11,2 % | 59,5 % |
| `morph4+skip` | 42 | 0,747 | 0,727 | 9,0 % | 61,4 % |
| `morph4+zoom` | 42 | 0,695 | 0,663 | 14,6 % | 55,2 % |

- `morph4` proti `conv4`: +0,019, +0,024, +0,023, tedy 3 ze 3. Před hlasováním jen +0,007. Konvoluční blok po hlasování nepřidal nic.
- `morph4` se startem 42 má 0,747, s tím se srovnávají varianty s jedním startem.
- Snímek 4 (055, nemocná sítnice) je nejtěžší, Dice kolem 0,6.
- Síť z reportu má na stejných snímcích po hlasování 0,773, ale 33,6 milionu parametrů a předtrénovaný encoder.

## C. Pyramida, `morph4+pyramid` a `conv4+pyramid` (část 15 deníku)
32 map se zmenší na 1/2, 1/4, 1/8 a 1/16 (maximum, minimum a průměr) a přičte ke vstupu každého nižšího patra encoderu. 440 860 parametrů, na začátku odpovídá přesně jako `morph4`.
Důvod: kontrast tenkých cév na 1/8 je 0,18 ve zmenšeném snímku, ale 1,16, když se top-hat spočítá v plném rozlišení a zmenší až potom.

<!-- PYRAMIDA -->
**Nepomohla** (starty 42, 1, 2):

| Varianta | Dice po hlasování | Zaměněno | Tenké cévy |
|---|---|---|---|
| **`morph4`** | **0,746** | 8,9 % | 60,8 % |
| `morph4+pyramid` | 0,733 | 10,0 % | 58,9 % |
| `conv4` | 0,724 | 11,2 % | 60,3 % |
| `conv4+pyramid` | 0,719 | 11,4 % | 60,8 % |

Horší než `morph4` ve všech 3 startech. Síť cesty používá (bez nich Dice 0,33 až 0,41), ale nic nového jí nedají. Morfologie zase porazila konvoluci, 3 ze 3.

**Atrous konvoluce** v těch samých cestách (`morph4+atrous`, rozestupy 1, 2, 4, 8, jeden start 42): Dice 0,726 proti 0,747, zaměněno 11,5 % proti 9,2 %. Širší okolí nepomohlo.
<!-- /PYRAMIDA -->

## D. Velké a jiné sítě
- **Pre-encoder před SLOctolyzerem** (fold 1, 3 starty): `none0`, `morph4` i `morph4+aux` 0,807, `conv4` a `conv4+aux` 0,805. Nic nepomohlo. Blok tam mění hlavně kontrast a síť jeho mapu skoro nepoužije, protože cévy sama odděluje lépe (AUC 0,98 proti 0,95).
- **Celý U-Net z morfologických bloků od nuly** (1,54 milionu parametrů, fold 1, 3 starty): 0,713, konvoluční 0,711. Remíza, konvoluce našla víc tenkých cév (59 % proti 53 %).
- **Směrové úsečky v první úrovni:** 0,719 u morfologie i konvoluce, tenkým cévám nepomohly. Síť si je sama zkrátila.

## Co z toho plyne
1. Morfologie pomáhá **malé síti bez předtrénování,** a to v rozlišení tepny a žíly. Proč, zatím nevíme.
2. Strop malé sítě je asi 62 % tenkých cév při stejném podílu falešných. Žádná úprava architektury ho neposunula, sítě vynechávají skoro tytéž cévy.
3. Nápověda „hledej tady“ (pás) je mnohem lepší než „tady to je“ (přesná maska), ale samotný `morph4` nepřekonala.
4. S mapou jako jedinou nápovědou se síť na pre-encoder opravdu spoléhá (bez mapy spadne Dice na 0,2 i níž). To je zajímavé pro interpretabilitu.
