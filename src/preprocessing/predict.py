import json
from pathlib import Path

import torch
import matplotlib.pyplot as plt

from model import SimpleUNet
from organ_dataset import OrganDataset
from train_loop import crop_patch
from class_map import NUM_CLASSES, CLASS_MAP

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    data_dir = "data/sample_ct/OrganSegmentations"

    with open("data/split.json") as f:
        split = json.load(f)

    # use a real test file -- genuinely unseen by the model, same set as Lesson 37
    test_files = [Path(data_dir) / name for name in split["test"]]
    dataset = OrganDataset(data_dir, file_list=test_files)

    model = SimpleUNet().to(device)
    model.load_state_dict(torch.load("models/best_model.pth"))
    model.eval()
    print("Loaded best_model.pth")

    # dataset[0] gives one file's (image, label) -- no DataLoader here,
    # so the batch dimension needs to be added manually
    image, label = dataset[0]
    image, label = image.unsqueeze(0), label.unsqueeze(0)

    # foreground_prob=1.0: force an organ-centered crop deliberately, purely
    # for a meaningful, illustrative picture -- not used for scoring, so
    # biasing it here is fine, unlike evaluate()/evaluate_dice() which must stay unbiased
    image, label = crop_patch(image, label, size=(32, 128, 128), foreground_prob=1.0)
    image, label = image.to(device), label.to(device)

    with torch.no_grad():
        output = model(image)
        prediction = torch.argmax(output, dim=1)

    slice_idx = image.shape[2] // 2  # middle depth slice of this crop

    ct_slice = image[0, 0, slice_idx].cpu()
    true_slice = label[0, slice_idx].cpu()
    pred_slice = prediction[0, slice_idx].cpu()

    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    plt.imshow(ct_slice, cmap='gray')
    plt.title('CT (input)')
    plt.axis('off')

    plt.subplot(1, 3, 2)
    plt.imshow(true_slice, cmap='tab10', vmin=0, vmax=NUM_CLASSES - 1)
    plt.title('Real Label (ground truth)')
    plt.axis('off')

    plt.subplot(1, 3, 3)
    plt.imshow(pred_slice, cmap='tab10', vmin=0, vmax=NUM_CLASSES - 1)
    plt.title('Model Prediction')
    plt.axis('off')

    plt.tight_layout()
    plt.savefig('models/prediction_example.png', dpi=150, bbox_inches='tight')
    print('Saved: models/prediction_example.png')
    plt.show()