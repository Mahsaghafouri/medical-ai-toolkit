Lesson 5 — PyTorch Dataset Class
Goal

Build a Dataset class so PyTorch can load CT + label pairs automatically during training.

The contract

Every custom Dataset needs exactly two methods:

__len__(self) → how many examples total
__getitem__(self, idx) → load and return example number idx
Pipeline (per item)

volume-N.nii.gz + labels-N.nii.gz ↓ load + DICOMOrient both ↓ window_ct() + normalize() — image only, NOT the label ↓ torch.from_numpy() → tensors ↓ (image_tensor, label_tensor)

Key points
Labels are categories, not intensities — never windowed/normalized.
.unsqueeze(0) adds the channel dimension PyTorch expects.
.float() for the image, .long() for integer class labels.
sorted() on filenames sorts alphabetically, not numerically — "volume-10" comes before "volume-2"! Use a numeric key if true order matters.
File

src/preprocessing/organ_dataset.py

Why it matters

Once this is written, DataLoader can batch and shuffle training data automatically — the standard PyTorch training entry point.