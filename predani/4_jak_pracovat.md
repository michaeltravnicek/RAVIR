# 4. Jak se s tím pracuje

## Prostředí
Python 3.10, `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`. Doma Linux a karta RTX 3060 Ti s 8 GB.
`cv.py` a `research/finetune.py` se spouštějí z kořene projektu, skripty pre-encoderu ze složky `morph_preencoder/`.

## Nejdůležitější příkazy (ve složce `morph_preencoder/`)
```bash
# trénink: každý řádek souboru je „varianta start“, hotové se přeskočí
../.venv/bin/python ravir_small.py --crop --all --folder ravir_small_test --jobs results/jobs_small_pyramid.txt
# celá fronta, dva tréninky naráz (asi 17 minut na dvojici)
./pyramid_queue.sh
# tabulka a párové rozdíly, stačí procesor
CUDA_VISIBLE_DEVICES= ../.venv/bin/python -W ignore small_compare.py ravir_small_test
# obrázky odpovědí morfologie proti konvoluci
CUDA_VISIBLE_DEVICES= ../.venv/bin/python -W ignore small_pictures.py ravir_small_test
```
Každý trénink uloží `.json` (čísla), `.npz` (pravděpodobnosti) a `.pt` (váhy). Fronty používají zámek `results/night.lock`, dvě naráz se nespustí.

**Nová varianta:** přidat příponu do `SmallNetwork`, nové vrstvy začít od nuly, aby síť startovala jako `morph4`, napsat kontrolu podle `ravir_pyramid_check.py`, plán do `LOG.md`, teprve pak trénovat.

## Které skripty jsou k čemu
| Skript | Co dělá |
|---|---|
| `ravir_small.py` | malý U-Net se všemi variantami, **tady se pokračuje** |
| `ravir_hint.py`, `ravir_aux.py`, `ravir_deep.py` | nápověda, pomocný výstup, pre-encoder před SLOctolyzerem; `ravir_small.py` z nich dědí |
| `small_compare.py`, `small_pictures.py`, `small_table.py` | vyhodnocení malého U-Netu |
| `band_after.py`, `detail_after.py`, `pyramid_after.py` | vyhodnocení pásu, zkratky a zvětšení, pyramidy |
| `deep.py`, `toy.py`, `toy_aux.py` | hračka s malými objekty a hlubší pre-encoder |
| `lines.py`, `unet_cv.py` | směrové úsečky a celý morfologický U-Net |
| `interpret_ravir.py` | rozbor pre-encoderu a metrika tenkých cév |

## Váhy a velké soubory
Velké soubory (`.pt`, `.npz`, `.h5`) **nejsou v gitu.** Uzavřené pokusy jsou na disku D domácího počítače, seznam s otisky je `predani/presunute_vahy.csv`.
```bash
udisksctl mount -b /dev/sda2                                             # po restartu není disk připojený
.venv/bin/python predani/vahy.py list                                    # co tam je
.venv/bin/python predani/vahy.py back morph_preencoder/results/final4    # zkopíruje složku zpátky
```
V projektu zůstalo: `pretrained/` (SLOctolyzer), `cv_runs/3_augment_loss`, `4_channels`, `6_sloctolyzer` (nejlepší soutěžní výsledek), malé sítě `cv_runs/9_*`, `research/cache/base.npz`, váhy malých U-Netů `results/ravir_small/*.pt`, celé `results/ravir_small_test/` a `results/aux_final/`.
Pravděpodobnosti foldu 1 (`results/ravir_small/*.npz`) jsou na D, takže `small_compare.py` bez parametru je potřebuje vrátit. Čísla jsou i v `.json`.

## MacBook (nevyzkoušeno)
- `training.py` a `cv.py` čip M poznají samy (`get_device()` vrátí `mps`).
- **`ravir_small.py` a skripty výzkumu mají napevno `.cuda()` a `torch.autocast("cuda")`.** Před tréninkem na Macu je nahradit zařízením z `training.get_device()` a autocast vypnout, pak ověřit, že stejná síť dá stejnou odpověď jako na procesoru.
- Vyhodnocení a obrázky běží na procesoru, potřebují jen `.npz` a `.pt` z `results/ravir_small_test/`. Na GitHubu nejsou, jsou v balíčku `RAVIR_na_mac.tar` (1 GB, vytvořený 29. 12. v domovské složce). Na Macu ho rozbalit v kořeni projektu: `tar -xf RAVIR_na_mac.tar`.
- Výsledky z jiného zařízení neporovnávat přímo se starými: znovu natrénovat i `morph4` a `conv4`.

## Pasti, do kterých jsme už spadli
- **Paměť karty:** dva malé U-Nety naráz berou 7 až 7,7 GB. Třetí program shodí ostatní.
- **Nová větev, která se nevolala:** `super().features` místo `self.features`. Kontrola musí ověřit, že nová část opravdu mění výstup.
- **Porovnání se starým startem:** strukturní elementy srovnávat se sítí ze stejného startu (`set_seed`), jinak „pohyb“ nic neznamená. Pozor i na BatchNorm po tréninkovém kroku.
- **Poloviční přesnost při ukládání vah** přetekla statistiky BatchNormu. Ukládat plnou.
- **Rychlost učení musí mít každé rameno laděnou stejně,** jinak je kontrola znevýhodněná.
- Dvě stejná spuštění nedají na kartě přesně totéž (až 0,006 Dice na hračce).
- Skript fronty neupravovat za běhu, bash ho čte průběžně. Při zastavení nejdřív frontu, pak tréninky.
