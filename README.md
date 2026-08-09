# Medical AI Toolkit

A personal project for learning medical image preprocessing, deep learning, and AI engineering for CT and MRI data — built from scratch, documented as a real learning journal, mistakes included.

## Project Structure

- `src/preprocessing/` — preprocessing, dataset, model, training, and evaluation code
- `notes/` — numbered study notes documenting the full journey, in order
- `assets/` — result images
- `data/` — datasets (not tracked by Git)
- `models/` — trained weights (not tracked)
- `experiments/` — outputs and logs

## Progress

- [x] Environment setup
- [x] CT intensity windowing, normalization
- [x] Real NIfTI loading (SimpleITK)
- [x] PyTorch `Dataset` / `DataLoader` pipeline
- [x] 3D U-Net built from scratch (conv, pooling, upsampling, skip connections)
- [x] Full training loop (checkpointing, validation, class-weighted DiceCE loss)
- [x] Dice score evaluation, per class
- [x] Final evaluation on the official held-out test set
- [x] Prediction visualization

## The Journey, in Two Images

**Where it started** — the first real CT slice successfully loaded and normalized:
![Real CT Slice](assets/figures/Figure_2.png)

**Where it ended** — the trained model's prediction vs. the real ground truth:
![Prediction example](assets/figures/prediction_example.png)

## The Honest Result

| Metric | This project | Published nnU-Net, same dataset |
|---|---|---|
| Mean Dice (test set) | 0.1668 | 0.85 – 0.97 |
| Model size | ~14,000 parameters | Millions |
| Training | 5 epochs, single random crop | Full-volume, 5-fold cross-validation |

Background segmentation is strong (~0.79); other organs show real but limited, noisy learning — constrained by model/dataset scale, not a conceptual failure. Full detail: [`notes/37_final_test_set_evaluation.md`](notes/37_final_test_set_evaluation.md).

## Dataset
[CT-ORG](https://www.cancerimagingarchive.net/collection/ct-org/) — 140 real CT scans with 3D organ segmentations (Rister et al., 2020).

## Start Here
- [`notes/00_project_overview.md`](notes/00_project_overview.md) — full overview
- [`notes/38_retrospective_and_starting_order.md`](notes/38_retrospective_and_starting_order.md) — real challenges faced, what to do first next time
- [`notes/39_path_to_better_results.md`](notes/39_path_to_better_results.md) — benchmarked against published research
- [`notes/40_how_to_reproduce.md`](notes/40_how_to_reproduce.md) — full setup and run instructions

All 40 numbered lessons in `notes/` document the complete journey, in order.