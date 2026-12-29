# 1. Soutěžní úloha, report a nejlepší výsledek

## Úloha a data
Infračervené snímky sítnice 768×768, každý pixel je pozadí, tepna, nebo žíla (v masce 0 / 128 / 255, v kódu třídy 0 / 1 / 2). Soutěž [RAVIR](https://ravir.grand-challenge.org/).

| Složka v `RAVIR Dataset/` | Snímků | K čemu |
|---|---|---|
| `train_cv/` | 18 | trénink |
| `own_test/` | 4 (020, 026, 034, 055) | odložené, mají masky |
| `test/` | 19 | soutěžní test, **bez masek**, Dice na něm spočítat nejde |
| `train/` | 23 | původní sada, jeden snímek je v ní dvakrát (011 a 022) |
| `train_ffd/` | 115 | předem deformované snímky, nepoužívají se |

## Metriky
- **Dice před hlasováním** (`plain`, `dice`) a **po hlasování** (`voted`, `dice_final`): každý úsek cévy mezi větveními dostane jednu třídu, `vote_segments()` v `evaluation.py`. Srovnávat vždy stejný druh.
- **Zaměněno** (`swapped`): podíl správně nalezených pixelů cév, které mají opačnou třídu.
- **Tenké cévy** (`thin_found`): podíl nalezených střednic cév širokých nejvýš 6 pixelů, `numbers()` v `morph_preencoder/interpret_ravir.py`.

## Čtyři pokusy z reportu (U-Net s ResNet34 z ImageNetu, 5 foldů, 512×512)
| Pokus | Dice | Dice po hlasování |
|---|---|---|
| `1_baseline` | 0,576 | 0,632 |
| `2_augment` | 0,709 | 0,728 |
| **`3_augment_loss`** (+ Dice a clDice) | **0,726** | **0,740** |
| `4_channels` (+ CLAHE a top-hat jako kanály) | 0,717 | 0,739 |

Nejlepší z nich má na `own_test` 0,753, po hlasování 0,773. Největší přínos měly augmentace.

## Po reportu: předtrénovaná síť
- **SLOctolyzer** (síť předtrénovaná na cévách v podobných snímcích, `slo_network.py`, váhy GPL-3.0) po doučení: 0,772 po hlasování přes 18 snímků (`6_sloctolyzer`).
- **Nejlepší soutěžní výsledek: 0,782** v křížové validaci, průměr SLOctolyzeru a dvou sítí ResNet34 (`3_augment_loss` a `4_channels`). Na `own_test` 0,786.
- Pro srovnání: nejlepší v žebříčku 0,8225, článek SegRAVIR 0,829.

## Co nepomohlo
- Výřezy 512 pro SLOctolyzer (0,774 proti 0,772, tedy beze změny), zvětšení s častějšími výřezy tenkých cév (`8_slo_zoom`, na foldu 1 beze změny).
- Difuze podél cév jako úprava před sítí i po ní (`algo/vessel_diffusion.py`).
- Nástavby nad hotovou předpovědí: morfologická 0,773 a stromová 0,790 proti 0,795 na dvou foldech.
- Ztrátové funkce z morfologie: váha okrajů, Skeleton Recall, měkké štítky, vzdálenost od okraje. Vše do 0,002 od kontroly. Skeleton Recall našel víc cév, ale víc je zaměňoval.

Podrobnosti: `research/LOG.md`, čísla všech běhů `cv_runs/experiments.csv` a `cv_runs/*/cv_results.json`.
