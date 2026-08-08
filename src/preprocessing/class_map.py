"""
Official class legend for the CT-ORG dataset.
Source: local README.txt included with the dataset download
(Rister et al., 2020, "CT-ORG: CT volumes with multiple organ segmentations")
Confirmed against real data via check_classes.py.
"""

CLASS_MAP = {
    0: "Background",
    1: "Liver",
    2: "Bladder",
    3: "Lungs",
    4: "Kidneys",
    5: "Bone",
    6: "Brain",  # official, but only present on scans that include the head --
                 # re-check with check_classes.py now that the full dataset is downloaded
}

NUM_CLASSES = len(CLASS_MAP)  # 7 -- includes Brain even though it's rare