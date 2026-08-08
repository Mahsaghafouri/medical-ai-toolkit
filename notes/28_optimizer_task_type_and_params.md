# Lesson 28 — The Optimizer in Depth, Task Type, and Real Parameter Count

## Part 1 -- What Adam actually does, beyond "it's the optimizer"

### The simplest optimizer: plain Gradient Descent
```
new_weight = old_weight - (learning_rate x gradient)
```
Picture standing on a hilly landscape where position = current weights, height = loss. The gradient points "uphill"; gradient descent takes a small step downhill, repeatedly. The flaw: every weight gets the exact same fixed step size, regardless of how steep or noisy that particular weight's terrain actually is.

### What Adam adds -- two running memories per weight
1. **Momentum (first moment)** -- tracks which direction a weight's gradient has been consistently pointing recently. Like a ball rolling downhill: consistent direction builds confident, bigger steps; flip-flopping direction keeps steps small and cautious.
2. **Adaptive scaling (second moment)** -- tracks how large/noisy a weight's recent gradients have been. Weights with a history of small, gentle gradients get relatively bigger effective steps; weights with volatile, huge gradients get shrunk steps to avoid overshooting.
Together, this means every single weight effectively gets its own self-adjusting step size, not one global step size for the whole model.

### Hyperparameters actually in use
```python
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
```
Defined in `src/preprocessing/train_loop.py` -- the only place `1e-4` appears in the project. Only `lr` is set explicitly; Adam also has `betas=(0.9, 0.999)` (left at PyTorch's default) controlling how much history the two memories keep -- roughly the last ~10 steps for momentum, ~1000 steps for adaptive scaling.

### Why Adam was a reasonable choice
Adam is the standard "don't overthink it" default -- more forgiving of an imperfect learning rate than plain gradient descent (SGD), which matters since `1e-4` was a reasonable guess, not carefully tuned. Related names worth knowing: SGD (simpler, needs more careful tuning), RMSprop (has adaptive scaling but not momentum), AdamW (a common modern variant with a technical fix for weight decay).

---

## Part 2 -- Classification or regression?

**This project is classification -- specifically multi-class classification, applied independently to every voxel.**

- **Regression** predicts a continuous number (e.g. tumor volume in cm3) where "close" answers are meaningfully close.
- **Classification** picks one category from a fixed, discrete set -- no partial credit for "close."

Real evidence from the actual code:
- Every voxel's true answer is one of exactly 7 discrete categories (`class_map.py`), not a continuous value.
- The model outputs one score per category, then picks the highest via **argmax** (Lesson 24) -- the classic classification mechanism.
- `CrossEntropyLoss` is specifically a classification loss; regression would use something like `MSELoss` instead.

The precise name for this task: **semantic segmentation** -- classification performed independently at every voxel, producing a full label map rather than one answer for the whole volume.

---

## Part 3 -- Real parameter count, and does it risk overfitting?

### Actual counts, per layer
| Layer | Parameters |
|---|---|
| down1 (1->8 channels) | 224 |
| down2 (8->16 channels) | 3,472 |
| up1 (32->8 channels) | 6,920 |
| up2 (16->8 channels) | 3,464 |
| final_conv (8->7 channels) | 63 |
| **Total** | **~14,143** |

Formula per conv layer: `out_channels x in_channels x kernel_volume + out_channels` (the `+ out_channels` is the bias term). E.g. down2: `16 x 8 x 27 + 16 = 3,472`.

### How 8 and 16 were actually chosen
Honestly: not through any overfitting-prevention calculation. Small, round numbers were picked back in Lessons 7-8 specifically to keep shapes easy to track by hand while learning the concepts, and to run comfortably on CPU without memory issues -- not a deliberate parameter-budget decision.

### Does ~14,000 parameters risk overfitting?
**No -- if anything, the opposite.** Real research-grade medical segmentation U-Nets typically have millions of parameters -- this model is smaller by roughly 100-1000x. This lines up with Lesson 27's honest conclusion: the model more likely lacks *enough* capacity yet, which points toward underfitting, not overfitting.

### The general principle to remember
Overfitting risk isn't about parameter count in isolation -- it's parameter count *relative to* how much data exists and how long training runs. A huge model on tiny data overfits fast; a tiny model like this one, on 101 real files, for only 5 epochs, isn't near that danger zone yet. If capacity is later increased (more channels, more levels) to chase better accuracy, that's the point where overfitting becomes a real, active concern worth watching -- not currently.

## Why it matters
Being able to name the task type precisely (multi-class semantic segmentation, not regression), explain why Adam specifically was used over plain gradient descent, and give a real, calculated parameter count instead of a guess are all exactly the kind of grounded, specific answers that separate "I followed a tutorial" from "I understand what I built" in an interview setting.