import os
import numpy as np
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from .tiny_imagenet import TinyImageNetDataset, download_and_unzip
from .ff_wrapper import FF_DatasetWrapper

def get_dataloaders(args):
    dataset_name, batch_size, method = args.dataset, args.batch_size, args.method

    data_root_dir = args.data_dir if args.data_dir else 'data'

    if dataset_name == 'mnist':
        transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
        train_dataset_orig = datasets.MNIST(data_root_dir, train=True, download=True, transform=transform)
        test_dataset = datasets.MNIST(data_root_dir, train=False, transform=transform)
        num_classes, in_channels, img_size = 10, 1, 28
    elif dataset_name == 'cifar10':
        transform_train = transforms.Compose([transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(), transforms.ToTensor(), transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))])
        transform_test = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))])
        train_dataset_orig = datasets.CIFAR10(data_root_dir, train=True, download=True, transform=transform_train)
        test_dataset = datasets.CIFAR10(data_root_dir, train=False, transform=transform_test)
        num_classes, in_channels, img_size = 10, 3, 32
    elif dataset_name == 'cifar100':
        transform_train = transforms.Compose([transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(), transforms.ToTensor(), transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))])
        transform_test = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))])
        train_dataset_orig = datasets.CIFAR100(data_root_dir, train=True, download=True, transform=transform_train)
        test_dataset = datasets.CIFAR100(data_root_dir, train=False, transform=transform_test)
        num_classes, in_channels, img_size = 100, 3, 32
    elif dataset_name == 'tiny-imagenet':
        download_and_unzip('http://cs231n.stanford.edu/tiny-imagenet-200.zip', data_root_dir)

        transform_train = transforms.Compose([
            transforms.RandomRotation(20),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        train_dataset_orig = TinyImageNetDataset(root=data_root_dir, train=True, transform=transform_train)
        test_dataset = TinyImageNetDataset(root=data_root_dir, train=False, transform=transform_test)
        
        num_classes, in_channels, img_size = 200, 3, 64
    
    elif dataset_name == 'imagenet':
        imagenet_root = os.path.join(data_root_dir, 'imagenet', 'images')
        
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225])

        transform_train = transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize
        ])

        transform_test = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            normalize,
        ])
        
        train_dir = os.path.join(imagenet_root, "train")
        val_dir = os.path.join(imagenet_root, "val")
        
        if not os.path.exists(train_dir):
             raise FileNotFoundError(f"ImageNet train directory not found at: {train_dir}")
        
        train_dataset_orig = datasets.ImageFolder(root=train_dir, transform=transform_train)
        test_dataset = datasets.ImageFolder(root=val_dir, transform=transform_test)
        
        num_classes, in_channels, img_size = 1000, 3, 224
        
    else: raise ValueError(f"Invalid dataset name: {dataset_name}")

    if args.label_noise_p > 0.0 and method != 'ff':
        print(f"INFO: Applying symmetric label noise with p={args.label_noise_p}")
        original_targets = np.array(train_dataset_orig.targets)
        new_targets = []
        for target in original_targets:
            if np.random.rand() < args.label_noise_p:
                possible_wrong = list(range(num_classes))
                possible_wrong.remove(target)
                new_targets.append(np.random.choice(possible_wrong))
            else:
                new_targets.append(target)
        train_dataset_orig.targets = new_targets

    if args.k_shot > 0 and method != 'ff':
        print(f"INFO: Creating K-shot dataset with K={args.k_shot}")
        targets = np.array(train_dataset_orig.targets)
        indices = []
        for c in range(num_classes):
            class_indices = np.where(targets == c)[0]
            if len(class_indices) >= args.k_shot:
                indices.extend(np.random.choice(class_indices, args.k_shot, replace=False))
            else:
                print(f"Warning: Class {c} has fewer than {args.k_shot} samples. Using all {len(class_indices)} samples.")
                indices.extend(class_indices)
        train_dataset_orig = torch.utils.data.Subset(train_dataset_orig, indices)

    if method == 'ff':
        train_dataset = FF_DatasetWrapper(train_dataset_orig, num_classes)
    else:
        train_dataset = train_dataset_orig

    num_workers = 8 if dataset_name == 'imagenet' else 4
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True, drop_last=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    
    return train_loader, test_loader, num_classes, in_channels, img_size
