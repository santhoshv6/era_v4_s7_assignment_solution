import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

def get_cifar10_dataloaders(batch_size=128, num_workers=2):
    """
    Get CIFAR-10 dataloaders with standard transforms
    This is used for initial testing without albumentations
    """
    # Standard transforms for comparison
    transform_train = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])
    
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])
    
    trainset = torchvision.datasets.CIFAR10(
        root='./data', train=True, download=True, transform=transform_train
    )
    trainloader = DataLoader(
        trainset, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    
    testset = torchvision.datasets.CIFAR10(
        root='./data', train=False, download=True, transform=transform_test
    )
    testloader = DataLoader(
        testset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    
    return trainloader, testloader

def get_cifar10_datasets():
    """Get raw CIFAR-10 datasets for use with custom transforms"""
    # Raw datasets without transforms for use with albumentations
    trainset = torchvision.datasets.CIFAR10(
        root='./data', train=True, download=True, transform=None
    )
    
    testset = torchvision.datasets.CIFAR10(
        root='./data', train=False, download=True, transform=None
    )
    
    return trainset, testset

def get_augmented_dataloaders(batch_size=128, num_workers=2):
    """
    Get CIFAR-10 dataloaders with albumentations transforms
    """
    from transforms import AlbumentationsDataset, get_train_transforms, get_test_transforms
    
    # Get raw datasets
    trainset_raw, testset_raw = get_cifar10_datasets()
    
    # Apply albumentations transforms
    train_transforms = get_train_transforms()
    test_transforms = get_test_transforms()
    
    trainset = AlbumentationsDataset(trainset_raw, train_transforms)
    testset = AlbumentationsDataset(testset_raw, test_transforms)
    
    trainloader = DataLoader(
        trainset, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    testloader = DataLoader(
        testset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    
    return trainloader, testloader

# CIFAR-10 class names
CIFAR10_CLASSES = [
    'plane', 'car', 'bird', 'cat', 'deer', 
    'dog', 'frog', 'horse', 'ship', 'truck'
]

def show_sample_images(dataset, num_samples=8):
    """Display sample images from dataset"""
    import matplotlib.pyplot as plt
    import numpy as np
    
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    axes = axes.ravel()
    
    for i in range(num_samples):
        img, label = dataset[i]
        
        # Handle different image formats
        if torch.is_tensor(img):
            img = img.numpy()
            if img.shape[0] == 3:  # CHW format
                img = img.transpose(1, 2, 0)
        elif hasattr(img, 'numpy'):
            img = img.numpy()
        else:
            img = np.array(img)
            
        # Normalize if needed
        if img.max() <= 1.0:
            pass  # Already normalized
        else:
            img = img / 255.0
            
        axes[i].imshow(img)
        axes[i].set_title(f'{CIFAR10_CLASSES[label]}')
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # Test data loading
    print("Testing standard CIFAR-10 data loading...")
    trainloader, testloader = get_cifar10_dataloaders(batch_size=4)
    
    # Get a batch
    dataiter = iter(trainloader)
    images, labels = next(dataiter)
    print(f"Batch shape: {images.shape}")
    print(f"Labels: {labels}")
    
    print("\nTesting with augmented transforms...")
    try:
        aug_trainloader, aug_testloader = get_augmented_dataloaders(batch_size=4)
        dataiter = iter(aug_trainloader)
        images, labels = next(dataiter)
        print(f"Augmented batch shape: {images.shape}")
        print(f"Labels: {labels}")
    except ImportError:
        print("Albumentations not available, using standard transforms")