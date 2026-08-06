Lesson 6 — DataLoader
Goal

Wrap the Dataset (Lesson 5) so PyTorch can automatically batch and shuffle data during training.

Why DataLoader on top of Dataset

Dataset only answers "give me one item." Training needs three more things on top:

Batching — group several examples together per training step, not one at a time
Shuffling — randomize order every pass through the data
Background loading — fetch the next batch while the GPU is still busy with the current one
Code
python
from torch.utils.data import DataLoader

loader = DataLoader(dataset, batch_size=2, shuffle=True)

for images, labels in loader:
    print(images.shape, labels.shape)
    break
Key points
DataLoader calls __getitem__ once per index in the batch, then stacks the results — a batch of 2 items shaped (1, D, H, W) becomes (2, 1, D, H, W).
batch_size kept small (2) — 3D CT volumes are memory-heavy, and the dataset only has 33 usable pairs after incomplete downloads.
shuffle=True reshuffles order every epoch (one full pass through the data).
Windows-specific gotcha

num_workers (for background loading) needs an if __name__ == "__main__": guard on Windows, or it can crash/hang:

python
if __name__ == "__main__":
    loader = DataLoader(dataset, batch_size=2, shuffle=True, num_workers=2)

Reason: Windows re-imports the whole script per worker process, unlike Linux/Mac — without the guard, that re-import re-triggers everything in the file. Keep num_workers=0 (default) for now while just learning.

Why it matters

Completes the data pipeline: raw file → Dataset → DataLoader → ready to feed into a model.