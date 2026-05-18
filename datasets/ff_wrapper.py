import torch
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset

class FF_DatasetWrapper(Dataset):
    def __init__(self, original_dataset, num_classes):
        self.original_dataset = original_dataset
        self.num_classes = num_classes
    
    def __len__(self):
        return len(self.original_dataset)

    def _overlay_label_on_image(self, image, label_idx):
        image = image.clone()
        one_hot_label = F.one_hot(torch.tensor(label_idx), num_classes=self.num_classes)

        side_len = int(np.ceil(np.sqrt(self.num_classes)))

        img_height, img_width = image.shape[1], image.shape[2]
        if side_len > img_height or side_len > img_width:
            raise ValueError(
                f"Image size ({img_height}x{img_width}) is too small to embed a label "
                f"patch for {self.num_classes} classes (requires at least {side_len}x{side_len})."
            )

        padded_label = torch.zeros(side_len * side_len)
        padded_label[:self.num_classes] = one_hot_label.float()
        label_patch = padded_label.reshape(side_len, side_len)

        label_patch = label_patch * 2.0 - 1.0

        image[0, :side_len, :side_len] = label_patch
        
        return image

    def __getitem__(self, index):
        neutral_sample, class_label = self.original_dataset[index]

        pos_sample = self._overlay_label_on_image(neutral_sample, class_label)

        possible_wrong_labels = list(range(self.num_classes))
        possible_wrong_labels.remove(class_label)
        wrong_label = np.random.choice(possible_wrong_labels)
        neg_sample = self._overlay_label_on_image(neutral_sample, wrong_label)
        
        return pos_sample, neg_sample, neutral_sample, class_label
