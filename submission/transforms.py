"""
Data transformation and augmentation pipeline for CIFAR-10

This module provides comprehensive data augmentation using albumentations library
with specific transformations for training and evaluation.
"""

import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np


# CIFAR-10 dataset statistics
CIFAR10_MEAN = [0.4914, 0.4822, 0.4465]
CIFAR10_STD = [0.2470, 0.2435, 0.2616]
CIFAR10_CLASSES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]


def get_train_transforms():
    """
    Get training data transformations with augmentation
    
    Includes:
    - Horizontal flip for orientation invariance
    - ShiftScaleRotate for geometric variations
    - CoarseDropout for regularization
    - Normalization using CIFAR-10 statistics
    
    Returns:
        A.Compose: Composed transformation pipeline
    """
    return A.Compose([
        # Horizontal flip for data augmentation
        A.HorizontalFlip(p=0.5),
        
        # Geometric transformations
        A.ShiftScaleRotate(
            shift_limit=0.1,      # ±10% shift
            scale_limit=0.1,      # ±10% scale
            rotate_limit=15,      # ±15° rotation
            p=0.5
        ),
        
        # Coarse dropout for regularization
        A.CoarseDropout(
            height=16,
            width=16,
            fill_value=tuple([int(x*255) for x in CIFAR10_MEAN]),
            p=0.5
        ),
        
        # Normalization and tensor conversion
        A.Normalize(mean=CIFAR10_MEAN, std=CIFAR10_STD),
        ToTensorV2()
    ])


def get_test_transforms():
    """
    Get test/validation data transformations without augmentation
    
    Returns:
        A.Compose: Composed transformation pipeline for evaluation
    """
    return A.Compose([
        A.Normalize(mean=CIFAR10_MEAN, std=CIFAR10_STD),
        ToTensorV2()
    ])


def get_visualization_transforms():
    """
    Get transformations for visualization (no normalization)
    
    Returns:
        A.Compose: Transformation pipeline for visualization
    """
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.ShiftScaleRotate(
            shift_limit=0.1,
            scale_limit=0.1,
            rotate_limit=15,
            p=0.5
        ),
        A.CoarseDropout(
            height=16,
            width=16,
            fill_value=tuple([int(x*255) for x in CIFAR10_MEAN]),
            p=0.5
        )
    ])


class AlbumentationsDataset:
    """
    Custom dataset wrapper to work with Albumentations transformations
    
    This class wraps a PyTorch dataset to apply Albumentations transformations
    while maintaining compatibility with PyTorch DataLoader.
    """
    
    def __init__(self, dataset, transforms=None):
        """
        Initialize the dataset wrapper
        
        Args:
            dataset: PyTorch dataset (e.g., CIFAR10)
            transforms: Albumentations transformation pipeline
        """
        self.dataset = dataset
        self.transforms = transforms

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        """
        Get item with transformations applied
        
        Args:
            idx: Index of the item
            
        Returns:
            tuple: (transformed_image, label)
        """
        image, label = self.dataset[idx]

        # Convert to numpy array in HWC format for albumentations
        if hasattr(image, 'numpy'):
            # If it's a tensor from ToTensor() transform, it's in CHW format [3, 32, 32]
            # Convert to HWC format [32, 32, 3] for albumentations
            image = image.numpy().transpose(1, 2, 0)
        else:
            # If it's PIL image, convert to numpy array directly (already in HWC format)
            image = np.array(image)

        # Apply transformations if provided
        if self.transforms:
            transformed = self.transforms(image=image)
            image = transformed['image']

        return image, label


def denormalize_image(tensor, mean=CIFAR10_MEAN, std=CIFAR10_STD):
    """
    Denormalize a tensor image for visualization
    
    Args:
        tensor: Normalized image tensor
        mean: Normalization mean values
        std: Normalization std values
        
    Returns:
        numpy.ndarray: Denormalized image
    """
    if len(tensor.shape) == 4:
        tensor = tensor.squeeze(0)
    
    # Convert to numpy and transpose to HWC format
    image = tensor.cpu().numpy().transpose(1, 2, 0)
    
    # Denormalize
    image = image * std + mean
    image = np.clip(image, 0, 1)
    
    return image


def get_class_distribution(dataset):
    """
    Get class distribution in the dataset
    
    Args:
        dataset: PyTorch dataset
        
    Returns:
        dict: Class distribution
    """
    class_counts = {}
    for _, label in dataset:
        class_name = CIFAR10_CLASSES[label]
        class_counts[class_name] = class_counts.get(class_name, 0) + 1
    
    return class_counts


if __name__ == "__main__":
    # Test transformations
    import torchvision
    
    # Load sample dataset
    raw_dataset = torchvision.datasets.CIFAR10(
        root='./data', train=True, download=True
    )
    
    # Test train transforms
    train_transforms = get_train_transforms()
    train_dataset = AlbumentationsDataset(raw_dataset, transforms=train_transforms)
    
    # Test test transforms
    test_transforms = get_test_transforms()
    test_dataset = AlbumentationsDataset(raw_dataset, transforms=test_transforms)
    
    print("Transformations testing completed successfully!")
    print(f"Train dataset length: {len(train_dataset)}")
    print(f"Test dataset length: {len(test_dataset)}")
    
    # Test a sample
    sample_image, sample_label = train_dataset[0]
    print(f"Sample image shape: {sample_image.shape}")
    print(f"Sample label: {sample_label} ({CIFAR10_CLASSES[sample_label]})")
    
    # Test class distribution
    distribution = get_class_distribution(raw_dataset)
    print("\nClass distribution:")
    for class_name, count in distribution.items():
        print(f"  {class_name}: {count}")