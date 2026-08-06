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
.float() for the image, .long() for integer class labels.
sorted() on filenames sorts alphabetically, not numerically — "volume-10" comes before "volume-2"! Use a numeric key if true order matters.
torch.from_numpy() vs torch.tensor()
from_numpy(array) — wraps the same memory, no copy. Fast, but the tensor and the original array stay linked: changing one changes the other.
tensor(array) — makes an independent copy. Slightly slower, but completely safe from that link.
We use from_numpy here because each array is loaded once and never modified afterward, so the shared-memory risk never actually comes up — we just get the speed for free.
Why .unsqueeze(0) — the channel dimension

A channel is "how many numbers are stacked at each pixel." A color photo has 3 (red, green, blue). A CT scan has only 1 (density/HU) — but PyTorch's conv layers always expect that channel slot to exist explicitly, no matter the count, because that's how the layer knows how many filters to apply. Without it, PyTorch would misread the depth dimension as if it were the channel dimension.

.unsqueeze(0) inserts a 1 in that exact slot — it doesn't add new information, it just makes "this is single-channel" explicit instead of implicit.
Final image shape: (1, depth, height, width).
Labels don't get this — they're categories, not something a conv filter operates on the same way, so no channel dimension is added.