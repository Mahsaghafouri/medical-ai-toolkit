import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from ct_utils import window_ct, normalize

# Create output folder 

Path('data/sample_ct').mkdir(parents=True, exist_ok=True)

# Simulated CT volume 
  
volume = np.random.normal(loc=-600, scale=300, size=(64, 256, 256))
print('Original shape:', volume.shape, volume.min(), volume.max())

# Window and normalize 

volume = window_ct(volume, level=40, width=400)   # soft tissue window
volume = normalize(volume) 
print('Normalized range:', volume.min(), volume.max())

# Convert to tensor 

tensor = torch.tensor(volume, dtype=torch.float32)

print('Tensor shape:', tensor.shape) 

# Save preview

plt.imshow(tensor[32], cmap='gray')
plt.axis('off') 
plt.savefig('data/sample_ct/preview.png', bbox_inches='tight')

print('Preview saved')
