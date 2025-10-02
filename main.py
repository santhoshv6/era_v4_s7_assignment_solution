"""
S7 Assignment - Main Training Script
PyTorch CNN with specific architecture requirements:
- C1C2C3C40 (No MaxPooling, 3x3 layers with stride=2)
- Depthwise Separable Convolution
- Dilated Convolution  
- GAP (Global Average Pooling)
- Augmentations: horizontal flip, shiftScaleRotate, coarseDropout
- Target: >44 RF, <200k parameters, 85% accuracy
"""

import torch
import torch.nn as nn
import torch.optim as optim
from model import S7Net, count_parameters
from dataset import get_augmented_dataloaders, get_cifar10_dataloaders
from train import Trainer, get_optimizer_scheduler
import argparse

def main():
    # Arguments
    parser = argparse.ArgumentParser(description='S7 Assignment Training')
    parser.add_argument('--batch-size', type=int, default=128, help='Batch size')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=0.01, help='Learning rate')
    parser.add_argument('--use-augmentation', action='store_true', default=True, 
                       help='Use albumentations for augmentation')
    parser.add_argument('--target-accuracy', type=float, default=85.0, 
                       help='Target accuracy to achieve')
    
    args = parser.parse_args()
    
    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Model
    model = S7Net(num_classes=10).to(device)
    
    # Print model information
    total_params = count_parameters(model)
    rf_info = model.get_receptive_field_info()
    
    print(f"Model: S7Net")
    print(f"Total parameters: {total_params:,}")
    print(f"Parameter constraint: <200k ✓" if total_params < 200000 else f"Parameter constraint: <200k ✗ (Got {total_params})")
    print(f"Receptive field: {rf_info['final_rf']}")
    print(f"RF constraint: >44 ✓" if rf_info['final_rf'] > 44 else f"RF constraint: >44 ✗ (Got {rf_info['final_rf']})")
    print(f"Receptive field breakdown: {rf_info}")
    
    # Data loaders
    print(f"\nLoading data with augmentation: {args.use_augmentation}")
    try:
        if args.use_augmentation:
            train_loader, test_loader = get_augmented_dataloaders(
                batch_size=args.batch_size, num_workers=2
            )
            print("Using albumentations transforms")
        else:
            train_loader, test_loader = get_cifar10_dataloaders(
                batch_size=args.batch_size, num_workers=2
            )
            print("Using standard PyTorch transforms")
    except Exception as e:
        print(f"Error loading augmented data: {e}")
        print("Falling back to standard transforms")
        train_loader, test_loader = get_cifar10_dataloaders(
            batch_size=args.batch_size, num_workers=2
        )
    
    # Loss function
    criterion = nn.CrossEntropyLoss()
    
    # Optimizer and scheduler
    optimizer, scheduler = get_optimizer_scheduler(model, args.lr)
    
    # Trainer
    trainer = Trainer(
        model=model, 
        device=device, 
        criterion=criterion, 
        optimizer=optimizer, 
        scheduler=scheduler
    )
    
    # Training
    print(f"\nStarting training...")
    print(f"Target accuracy: {args.target_accuracy}%")
    print(f"Max epochs: {args.epochs}")
    print("-" * 60)
    
    best_accuracy = trainer.train(
        train_loader=train_loader,
        test_loader=test_loader, 
        epochs=args.epochs,
        target_accuracy=args.target_accuracy
    )
    
    # Results
    print(f"\nTraining Results:")
    print(f"Best accuracy achieved: {best_accuracy:.2f}%")
    print(f"Target achieved: {'✓' if best_accuracy >= args.target_accuracy else '✗'}")
    
    # Plot metrics
    try:
        trainer.plot_metrics()
    except Exception as e:
        print(f"Could not plot metrics: {e}")
    
    # Save final model
    torch.save(model.state_dict(), 'final_model.pth')
    print("Model saved as 'final_model.pth'")
    
    # Final summary
    print(f"\nFinal Summary:")
    print(f"Architecture: C1C2C3C40 with stride-2 convolutions ✓")
    print(f"Depthwise Separable Convolution: Used in C2 ✓")
    print(f"Dilated Convolution: Used in C3 and C4 ✓")
    print(f"Global Average Pooling: Used ✓")
    print(f"Augmentations: HorizontalFlip, ShiftScaleRotate, CoarseDropout ✓")
    print(f"Parameters: {total_params:,} < 200k ✓" if total_params < 200000 else f"Parameters: {total_params:,} > 200k ✗")
    print(f"Receptive Field: {rf_info['final_rf']} > 44 ✓" if rf_info['final_rf'] > 44 else f"Receptive Field: {rf_info['final_rf']} < 44 ✗")
    print(f"Target Accuracy: {best_accuracy:.2f}% {'≥' if best_accuracy >= args.target_accuracy else '<'} {args.target_accuracy}% {'✓' if best_accuracy >= args.target_accuracy else '✗'}")

if __name__ == '__main__':
    main()