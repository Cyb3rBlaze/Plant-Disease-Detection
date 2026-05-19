import json
import os

from dataset import PlantDiseaseImageDataset

data_dir = "/root/.cache/kagglehub/datasets/emmarex/plantdisease/versions/1/PlantVillage/"

dataset = PlantDiseaseImageDataset(data_dir)

# Try common dataset attributes first
if hasattr(dataset, "classes"):
    class_names = list(dataset.classes)

elif hasattr(dataset, "class_to_idx"):
    class_names = [None] * len(dataset.class_to_idx)
    for class_name, idx in dataset.class_to_idx.items():
        class_names[idx] = class_name

else:
    # Fallback: sorted folder names
    class_names = sorted(
        name for name in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, name))
    )

with open("class_names.json", "w") as f:
    json.dump(class_names, f, indent=2)

print(f"Saved {len(class_names)} classes to class_names.json")
for i, name in enumerate(class_names):
    print(i, name)