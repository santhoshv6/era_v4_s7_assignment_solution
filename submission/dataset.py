"""
Dataset utilities and loading functions for CIFAR-10

This module provides utilities for loading and preparing CIFAR-10 dataset
with proper transformations and data loaders.
"""

import torch
from torch.utils.data import DataLoader
import torchvision
from transforms import AlbumentationsDataset, get_train_transforms, get_test_transforms


def get_cifar10_datasets(data_dir='./data', download=True):
    """
    Load CIFAR-10 datasets for training and testing
    
    Args:
        data_dir (str): Directory to store/load data
        download (bool): Whether to download if not present
        
    Returns:
        tuple: (train_dataset_raw, test_dataset_raw)
    """
    # Load raw datasets without transforms
    train_dataset_raw = torchvision.datasets.CIFAR10(
        root=data_dir, 
        train=True, 
        download=download
    )
    
    test_dataset_raw = torchvision.datasets.CIFAR10(
        root=data_dir, 
        train=False, 
        download=download
    )
    
    return train_dataset_raw, test_dataset_raw


def create_data_loaders(train_dataset_raw, test_dataset_raw, batch_size=128, num_workers=2):
    """
    Create data loaders with appropriate transformations
    
    Args:
        train_dataset_raw: Raw training dataset
        test_dataset_raw: Raw test dataset
        batch_size (int): Batch size for data loaders
        num_workers (int): Number of worker processes
        
    Returns:
        tuple: (train_loader, test_loader)
    """
    # Get transformations
    train_transforms = get_train_transforms()
    test_transforms = get_test_transforms()
    
    # Create datasets with transformations
    train_dataset = AlbumentationsDataset(train_dataset_raw, transforms=train_transforms)
    test_dataset = AlbumentationsDataset(test_dataset_raw, transforms=test_transforms)
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, test_loader


def get_sample_data(dataset, num_samples=5):
    """
    Get sample data for visualization or testing
    
    Args:
        dataset: PyTorch dataset
        num_samples (int): Number of samples to return
        
    Returns:
        list: List of (image, label) tuples
    """
    samples = []
    for i in range(min(num_samples, len(dataset))):
        samples.append(dataset[i])
    return samples


def calculate_dataset_stats(dataset):
    """
    Calculate mean and std statistics for a dataset
    
    Args:
        dataset: PyTorch dataset
        
    Returns:
        tuple: (mean, std) as lists
    """
    data_loader = DataLoader(dataset, batch_size=1000, shuffle=False)
    
    mean = torch.zeros(3)
    std = torch.zeros(3)
    total_samples = 0
    
    for data, _ in data_loader:
        batch_samples = data.size(0)
        data = data.view(batch_samples, data.size(1), -1)
        mean += data.mean(2).sum(0)
        std += data.std(2).sum(0)
        total_samples += batch_samples
    
    mean /= total_samples
    std /= total_samples
    
    return mean.tolist(), std.tolist()


class DatasetInfo:
    """Utility class to store and display dataset information"""
    
    def __init__(self, train_dataset, test_dataset):
        self.train_size = len(train_dataset)
        self.test_size = len(test_dataset)
        self.num_classes = len(set([label for _, label in train_dataset]))
        
    def __str__(self):
        return f"""Dataset Information:
        Training samples: {self.train_size:,}
        Test samples: {self.test_size:,}
        Number of classes: {self.num_classes}
        Total samples: {self.train_size + self.test_size:,}"""


def verify_data_loading(train_loader, test_loader):
    """
    Verify that data loading works correctly
    
    Args:
        train_loader: Training data loader
        test_loader: Test data loader
        
    Returns:
        bool: True if verification successful
    """
    try:
        # Test train loader
        train_batch = next(iter(train_loader))
        train_images, train_labels = train_batch
        
        # Test test loader
        test_batch = next(iter(test_loader))
        test_images, test_labels = test_batch
        
        print("Data loading verification:")
        print(f"Train batch - Images: {train_images.shape}, Labels: {train_labels.shape}")
        print(f"Test batch - Images: {test_images.shape}, Labels: {test_labels.shape}")
        print(f"Image dtype: {train_images.dtype}, Label dtype: {train_labels.dtype}")
        print(f"Image range: [{train_images.min():.3f}, {train_images.max():.3f}]")
        
        return True
        
    except Exception as e:
        print(f"Data loading verification failed: {e}")
        return False


if __name__ == "__main__":
    # Test dataset loading
    print("Testing dataset loading...")
    
    # Load datasets
    train_dataset_raw, test_dataset_raw = get_cifar10_datasets()
    
    # Create data loaders
    train_loader, test_loader = create_data_loaders(
        train_dataset_raw, test_dataset_raw, batch_size=32
    )
    
    # Display dataset info
    dataset_info = DatasetInfo(train_dataset_raw, test_dataset_raw)
    print(dataset_info)
    
    # Verify data loading
    verification_success = verify_data_loading(train_loader, test_loader)
    
    if verification_success:
        print("\n✅ Dataset loading test completed successfully!")
    else:
        print("\n❌ Dataset loading test failed!")
    
    # Get sample data
    samples = get_sample_data(train_dataset_raw, 3)
    print(f"\nSample data shapes:")
    for i, (image, label) in enumerate(samples):
        print(f"  Sample {i+1}: Image shape: {len(image.getbands()) if hasattr(image, 'getbands') else 'PIL'}, Label: {label}")