# 2. Pokusy na generovaných obrázcích

Hračky slouží k rychlému ověření nápadu. **Co fungovalo na hračce, na RAVIR většinou nefungovalo,** hlavně před SLOctolyzerem.

## Učení operací (`morph_inception/`, deník `research/night/LOG.md`)
- Síť se naučí otevření i uzavření sama. Podle obrázku mezi nimi vybírá, až když výběr vidí maximum a minimum, nebo když vybírá v každém pixelu.
- Výběr v pixelu s morfologií: chyba 0,022, jen s konvolucemi 0,028. Ve větší síti se náskok skoro ztratil.
- Hledání umělých cév: morfologie, úsečky ve 12 směrech ani málo dat nepřinesly nic (Dice 0,90 a 0,93 u všech).
- **Šíření třídy podél cévy** (morfologická rekonstrukce) s 16 obrázky jasně porazilo U-Nety: 15,0 % zaměněných pixelů, zvlášť ve 12 směrech 13,2 %, U-Nety 22 až 23 %. S 2 048 obrázky vyhrál U-Net. Na RAVIR nepomohlo, protože tam jsou odhady třídy všude a často chybné, a šíří se i chyby.
- Morfologický reziduální blok `x + s·(F(x) − x)` umí přesně otevření i top-hat. V čištění šumu je kombinace s konvolucí stejně dobrá jako stejně velká konvoluce.
- Filtry na max-tree (knihovna Higra): dvě učená čísla se vyrovnala velké CNN jen při 16 obrázcích.

## Pre-encoder před předtrénovaným U-Netem (`morph_preencoder/`, části 1 až 10 deníku)
Úloha: malé světlé a tmavé objekty (2 až 4 pixely), 16 tréninkových obrázků, U-Net s ResNet18, 10 startů.

| Varianta | Dice |
|---|---|
| bez bloku (`none0`) | 0,842 |
| konvoluční pre-encoder (`conv4`) | 0,855 |
| morfologický (`morph4`) | 0,867 |
| `conv4` + pomocný výstup | 0,870 |
| **`morph4` + pomocný výstup** | **0,879** |
| `none0` + vkládání malých objektů do snímků | 0,885 |
| **`morph4` + vkládání** | **0,894** |

- Morfologie porazila konvoluci v 9 až 10 startech z 10, vždy asi o 0,01.
- **Nejvíc pomohlo vkládání objektů (+0,043),** ne architektura.
- Samotný morfologický pre-encoder (16 tisíc parametrů, bez U-Netu) má 0,875, tedy víc než celý předtrénovaný U-Net bez něj.
- Zkratka map kolem U-Netu přidala jen 0,002 až 0,003. Trénink dvakrát s operací vybranou podle chyby nepomohl. Hloubka 8 není lepší než 4.

**Pomocný výstup** (`+aux`): vrstva 1×1 na mapách pre-encoderu kreslí vlastní mapu objektů s vlastní chybou, mapa se přičte k obrázku.
