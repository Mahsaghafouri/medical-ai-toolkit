import numpy as np
import torch
import matplotlib.pyplot as plt

# Simulated CT volume (64 slices, 256x256)
  
volume = np.random.normal(loc=-600, scale=300, size=(64, 256, 256))
print('Original shape:', volume.shape) 

# Clip to CT window 

volume = np.clip(volume, -1000, 400)
  
#Normalize to 0-1 

volume = (volume + 1000) / 1400 
# Convert to tensor 

tensor = torch.tensor(volume, dtype=torch.float32)

print('Tensor shape:', tensor.shape) 
# Save middle slice preview 

middle = tensor[32].numpy() 

plt.imshow(middle, cmap='gray') 

plt.axis('off') 

plt.savefig('data/sample_ct/preview.png', bbox_inches='tight') 


print('Preview saved')