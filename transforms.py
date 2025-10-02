import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import numpy as np

def get_cifar10_mean_std():
    """CIFAR-10 dataset statistics"""
    mean = [0.4914, 0.4822, 0.4465]
    std = [0.2023, 0.1994, 0.2010]
    return mean, std

def get_train_transforms():
    """
    Training transformations with required augmentations:
    - horizontal flip
    - shiftScaleRotate
    - coarseDropout with specified parameters
    """
    mean, std = get_cifar10_mean_std()
    
    transforms = A.Compose([
        # Resize to ensure consistent size
        A.Resize(32, 32),
        
        # Horizontal flip augmentation
        A.HorizontalFlip(p=0.5),
        
        # ShiftScaleRotate augmentation
        A.ShiftScaleRotate(
            shift_limit=0.1,
            scale_limit=0.1, 
            rotate_limit=15,
            p=0.5
        ),
        
        # CoarseDropout with exact specifications from assignment
        A.CoarseDropout(
            max_holes=1,
            max_height=16,
            max_width=16,
            min_holes=1,
            min_height=16,
            min_width=16,
            fill_value=tuple([x * 255.0 for x in mean]),  # Using dataset mean
            mask_fill_value=None,
            p=0.5
        ),
        
        # Normalization
        A.Normalize(mean=mean, std=std),
        
        # Convert to tensor
        ToTensorV2()
    ])
    
    return transforms

def get_test_transforms():
    """Test/validation transformations - only normalization"""
    mean, std = get_cifar10_mean_std()
    
    transforms = A.Compose([
        A.Resize(32, 32),
        A.Normalize(mean=mean, std=std),
        ToTensorV2()
    ])
    
    return transforms

class AlbumentationsDataset:
    """Custom dataset class to work with Albumentations"""
    
    def __init__(self, dataset, transforms=None):
        self.dataset = dataset
        self.transforms = transforms
        
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        image, label = self.dataset[idx]
        
        # Convert PIL image to numpy array
        if hasattr(image, 'numpy'):
            image = image.numpy()
        else:
            image = np.array(image)
            
        # Ensure image is in HWC format for albumentations
        if len(image.shape) == 3 and image.shape[0] == 3:
            image = image.transpose(1, 2, 0)
        
        # Apply transformations
        if self.transforms:
            transformed = self.transforms(image=image)
            image = transformed['image']
            
        return image, label

def visualize_augmentations(dataset, num_samples=5):
    """Visualize augmented samples"""
    import matplotlib.pyplot as plt
    
    train_transforms = get_train_transforms()
    augmented_dataset = AlbumentationsDataset(dataset, train_transforms)
    
    fig, axes = plt.subplots(2, num_samples, figsize=(15, 6))
    
    for i in range(num_samples):
        # Original image
        orig_img, label = dataset[i]
        if hasattr(orig_img, 'numpy'):
            orig_img = orig_img.numpy().transpose(1, 2, 0)
        else:
            orig_img = np.array(orig_img)
            
        axes[0, i].imshow(orig_img)
        axes[0, i].set_title(f'Original - Class {label}')
        axes[0, i].axis('off')
        
        # Augmented image
        aug_img, _ = augmented_dataset[i]
        aug_img = aug_img.numpy().transpose(1, 2, 0)
        
        # Denormalize for visualization
        mean, std = get_cifar10_mean_std()
        aug_img = aug_img * np.array(std) + np.array(mean)
        aug_img = np.clip(aug_img, 0, 1)
        
        axes[1, i].imshow(aug_img)
        axes[1, i].set_title(f'Augmented - Class {label}')
        axes[1, i].axis('off')
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # Test transforms
    print("Train transforms:")
    train_t = get_train_transforms()
    print(train_t)
    
    print("\nTest transforms:")
    test_t = get_test_transforms()
    print(test_t)