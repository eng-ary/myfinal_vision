# What Changed?

Visual scene change detection in before and after photographs.

CpE 433 Computer Vision, Fall 2026/2027, Kuwait University. Team: Aryam Al Fadhli and Farah Alshammari. Instructor: Dr. Ahmed Nasrallah.

The system takes two photos of the same place, aligns them, and marks every pixel as **Background**, **Added** (object only in the after photo) or **Removed** (object only in the before photo).

## Main results

Pooled over the pixels of 9 pairs per split. Change mIoU is the mean of the Added and Removed IoU.

| Method | Validation change mIoU | Test change mIoU (exploratory) |
|---|---:|---:|
| Otsu | 0.039 | 0.059 |
| Frozen DINOv2 linear probe | 0.146 | 0.066 |
| Siamese ResNet 34, seed 11 | 0.365 | 0.098 |
| **Siamese ResNet 34, seed 22 (chosen, lowest validation loss)** | **0.359** | **0.280** |
| Siamese ResNet 34, seed 33 | 0.162 | 0.197 |
| Siamese ResNet 34, mean ± SD of 3 seeds | 0.295 ± 0.116 | 0.192 ± 0.091 |

The test pairs were evaluated more than once during the project, so the test numbers are exploratory. All numbers are in `all_results.csv` and `confusion_matrices.csv`.

**Full dataset check.** The seed 42 checkpoint (`best_siamese_resnet34.pth`) on all 59 pairs has a change mIoU of 0.338 (Added 0.237, Removed 0.439). This includes the 41 training pairs, so it is not a test result. See `full_dataset_*.csv`. It used an earlier copy of some Added masks, so its pixel counts differ slightly from the other tables.

**Known limit of the original model.** The network compares the photos with `|before - after|`. Swapping the photos gives the same output, so it is good at finding a change (test IoU 0.534 if the class is ignored) but weak at naming it (61% of the changed pixels it finds get the right class).

**The fix.** With `after - before` and randomly swapped training pairs, 5 fold cross validation on all 59 pairs (each pair tested once by a model that never saw it, seed 22) gives:

| | Original (absolute) | Fixed (signed) |
|---|---:|---:|
| Change mIoU | 0.243 | **0.540** |
| 95% interval | 0.166 to 0.328 | 0.478 to 0.596 |
| IoU if the class is ignored | 0.553 | 0.542 |
| Right class, among changed pixels found | 55% | **99%** |

Two smaller fixes, measured on the same folds (`fixes.json`): a color check without training raises the original model to 0.410 (82% right class), and removing small regions raises the fixed model only to 0.545.

```bash
python cross_validate.py --data DATA_DIR --out cv_abs
python cross_validate.py --data DATA_DIR --out cv_signed --diff signed
```

## Setup

Python 3.12 or newer.

```bash
git clone https://github.com/eng-ary/myfinal_vision
cd myfinal_vision
pip install -r requirements.txt
```

In Google Colab, skip the last line. PyTorch is already there, and the notebooks install the two missing packages.

## Weights

| Model | File | Link |
|---|---|---|
| Fixed model (used in the live demo) | `cv_signed/fold3.pth` | [Google Drive, folder extra_results](https://drive.google.com/drive/folders/1i-jvmyIEL41GHX-64IAQ25utS5qOVVzs) |
| Original model (main test result) | `siamese_main_seed22.pth` | [Google Drive, folder model_results_v1](https://drive.google.com/drive/folders/1sJild_1mReod3WPpQZbv8M1RhAeCXrps) |

Create a folder `weights` and put the downloaded files in it.

## Run the demo

**In Colab, no photos needed:** put the `cv_signed` folder in `My Drive/What_Changed/extra_results/`, open `03_live_demo_colab.ipynb`, and press Run all. It prints a public `gradio.live` link.

**On a computer:**

```bash
python app.py --weights weights/fold3.pth --diff signed          # fixed model
python app.py --weights weights/siamese_main_seed22.pth          # original model
```

Then open the address it prints. Add `--share` for a public link.

Take both photos from about the same spot. If the photos cannot be aligned, the demo shows an error instead of a wrong result.

## Data

The photos are private, because we have not confirmed that every photo can be redistributed. Instructors can request them from the team. `data_splits.csv` has the pair ids, labels and splits. The expected layout is:

```text
DATA_DIR/
  A1/before.jpg
  A1/after_aligned.jpg
  A1/mask.png          white = changed, black = background
  A2/...
```

See `DATA_CARD.md`. Check the frozen test list with:

```bash
python verify_test_set.py
```

It must print SHA 256 `c90b89cf34ddb8801b04e5f54ecc5c35c59af038d3406ddb6b077c0ec1b8e430`.

## Reproduce the results table

With the saved checkpoints in `weights/`:

```bash
python baselines.py --data DATA_DIR --split validation
python evaluate.py  --data DATA_DIR --split validation --weights weights/siamese_main_seed*.pth
python baselines.py --data DATA_DIR --split test
python evaluate.py  --data DATA_DIR --split test --weights weights/siamese_main_seed*.pth
```

Read the rows with setting `raw`. The other rows apply the optional fixes in `postprocess.py`.

Train again from the start:

```bash
for s in 11 22 33; do python train.py --data DATA_DIR --seed $s --epochs 18; done     # three seeds
python train.py --data DATA_DIR --seed 22 --epochs 18 --freeze-encoder --name frozen    # ablation 1
python train.py --data DATA_DIR --seed 33 --epochs 18 --no-augment --name no_aug        # ablation 2
```

Notes:

* The `.py` files are a cleaned version of our Colab code. The training cell in notebook 01 is the seed 42 run. The cell that ran seeds 11, 22 and 33 was not kept, so `train.py` uses the settings of the seed 42 cell and the 18 epochs seen in the saved histories. Retraining will give close but not identical numbers.
* Even in our own notebook, two runs with seed 42 gave different results (0.360 and 0.319 on test).

## Test the direction problem without our photos

```bash
python make_toy_data.py --out toy_data
python train.py --data toy_data --no-pretrained --epochs 5 --name toy_abs
python train.py --data toy_data --no-pretrained --epochs 5 --name toy_signed --diff signed --swap
python evaluate.py --data toy_data --weights weights/toy_abs.pth
python evaluate.py --data toy_data --weights weights/toy_signed.pth --diff signed
```

## Files

| File | Content |
|---|---|
| `06_final_notebook_fixed_model.ipynb` | **our final notebook**, with outputs: fixed model, cross validation table and the live demo |
| `03_live_demo_colab.ipynb` | live demo in Colab with the fixed model, nothing else |
| `05_test_all_pairs_colab.ipynb` | 5 fold cross validation |
| `01_training_original.ipynb`, `02_inference_and_demo_original.ipynb` | our original notebooks with outputs |
| `04_extra_experiments_colab.ipynb` | optional, not run for the report |
| `app.py` | Gradio demo |
| `model.py`, `data.py`, `align.py` | network, dataset, alignment for the demo |
| `train.py`, `evaluate.py`, `baselines.py`, `cross_validate.py` | training, evaluation, baselines, cross validation |
| `metrics.py`, `postprocess.py` | IoU, instance F1, bootstrap interval, and two optional fixes |
| `make_toy_data.py` | toy data for the direction test |
| `verify_test_set.py`, `frozen_test_set.csv`, `frozen_test_set_SHA256.txt` | frozen test list, its hash, and the check |
| `data_splits.csv` | pair ids, labels and splits |
| `error_review.csv` | our visual review of 30 errors |
| other `*.csv`, `*.json` | saved results |
| `DATA_CARD.md`, `MODEL_CARD.md` | documentation |

Random seeds: split 42, training 11, 22 and 33.
