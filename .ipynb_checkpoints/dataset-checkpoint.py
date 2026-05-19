import os

import torch
from torch.utils.data import Dataset
from torchvision.io import read_image, ImageReadMode


class PlantDiseaseImageDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.transform = transform
        self.root_dir = root_dir

        valid_extensions = (".jpg", ".jpeg", ".png")

        self.image_dirs = sorted([
            d for d in os.listdir(root_dir)
            if os.path.isdir(os.path.join(root_dir, d))
        ])

        self.pairs = []

        for label, img_dir in enumerate(self.image_dirs):
            class_dir = os.path.join(root_dir, img_dir)

            image_files = [
                file for file in os.listdir(class_dir)
                if file.lower().endswith(valid_extensions)
            ]

            self.pairs += [
                (os.path.join(class_dir, file), label)
                for file in image_files
            ]

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        image_path, label = self.pairs[index]

        img_tensor = read_image(
            image_path,
            mode=ImageReadMode.RGB
        )
    
        if self.transform:
            img_tensor = self.transform(img_tensor)
    
        return img_tensor, label


def custom_collate(batch):
    data = [item[0] for item in batch]
    target = [item[1] for item in batch]    

    return torch.stack(data).to(torch.float32), torch.tensor(target, dtype=torch.long)