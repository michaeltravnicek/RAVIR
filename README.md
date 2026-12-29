# RAVIR

Segmentation of retinal **arteries and veins** in infrared images from the
[RAVIR challenge](https://ravir.grand-challenge.org/). The network is a U-Net with a ResNet34 encoder, trained and compared
with 5-fold cross-validation.

I used pytorch, you can install every requirement by creating new environment.

``
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
``

**Start with [report.ipynb](report.ipynb)**, it describes the experiments and their results.

## Where to find what

| Path | What it is |
|---|---|
| [report.ipynb](report.ipynb) | the report: baseline, improvements, comparison and final test |
| [training.py](training.py) | settings (`TrainingConfig`), augmentations (`AUGMENT`) and the training loop |
| [network.py](network.py) | the network |
| [slo_network.py](slo_network.py) | network from [SLOctolyzer](https://github.com/jaburke166/SLOctolyzer) (weights under GPL-3.0) for fine-tuning on RAVIR |
| [losses.py](losses.py) | cross-entropy + Dice + clDice loss |
| [dataset.py](dataset.py) | loading of images and masks, CLAHE and black top-hat channels |
| [cv.py](cv.py) | 5-fold cross-validation and the final training on all images, diagram in [cv_schema.png](cv_schema.png) |
| [evaluation.py](evaluation.py) | metrics and post-processing of the predictions |
| [inference.py](inference.py) | predictions of a trained model for a folder of images |
| [results.py](results.py) | saving of results, the table of experiments and pictures with errors |
| [report_figures.py](report_figures.py) | makes the pictures of the report in [report_figures/](report_figures/) |
| [run_experiments.sh](run_experiments.sh) | runs the four experiments of the report one after another |
| [requirements.txt](requirements.txt) | versions of the libraries and how to install them |
| [cv_runs/](cv_runs/) | results of the four experiments, `3_augment_loss` is the best one |
| [algo/](algo/) | free-form deformation and previews of the augmentations and preprocessing |

### Data (`RAVIR Dataset/`)

| Folder | Images | Used for |
|---|---|---|
| `train_cv/` | 18 | cross-validation and the final training |
| `own_test/` | 4 | put aside, only for the final test |
| `train/` | 23 | the original training set, one picture is there twice (`IR_Case_011` and `IR_Case_022`) |
| `test/` | 19 | the test set of the challenge, without masks |
| `train_ffd/` | 115 | images deformed in advance by [algo/ffd_augment.py](algo/ffd_augment.py), not used by the experiments |

In the masks, 0 is background, 128 is artery and 255 is vein.
