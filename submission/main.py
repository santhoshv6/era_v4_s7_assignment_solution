"""
Main training script for CIFAR-10 classification

This script demonstrates the complete training pipeline using the S7Net architecture
with the successful conservative learning rate strategy.
"""

import torch
import torch.nn as nn
import os
import argparse
from model import S7Net, get_model_info
from dataset import get_cifar10_datasets, create_data_loaders
from train import train_model, evaluate_model
from utils import plot_training_curves, save_results
from transforms import CIFAR10_CLASSES


def main():
    """Main training function"""
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='CIFAR-10 Classification Training')
    parser.add_argument('--epochs', type=int, default=100, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size for training')
    parser.add_argument('--learning_rate', type=float, default=0.01, help='Initial learning rate')
    parser.add_argument('--data_dir', type=str, default='./data', help='Data directory')
    parser.add_argument('--save_dir', type=str, default='./results', help='Results save directory')
    parser.add_argument('--device', type=str, default='auto', help='Device to use (cuda/cpu/auto)')
    
    args = parser.parse_args()
    
    # Device setup
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    
    print(f"Using device: {device}")
    
    # Create directories
    os.makedirs(args.data_dir, exist_ok=True)
    os.makedirs(args.save_dir, exist_ok=True)
    
    # Load datasets
    print("Loading CIFAR-10 datasets...")
    train_dataset_raw, test_dataset_raw = get_cifar10_datasets(args.data_dir)
    
    # Create data loaders
    print("Creating data loaders...")
    train_loader, test_loader = create_data_loaders(
        train_dataset_raw, test_dataset_raw, 
        batch_size=args.batch_size
    )
    
    # Initialize model
    print("Initializing model...")
    model = S7Net(num_classes=10).to(device)
    model_info = get_model_info(model)
    
    # Display model information
    print("\\nModel Information:")
    print(f"Total Parameters: {model_info['total_parameters']:,}")
    print(f"Receptive Field: {model_info['receptive_field']}")
    print(f"Architecture: {model_info['architecture']}")
    print("Features:")
    for feature in model_info['features']:
        print(f"  - {feature}")
    
    # Train model
    print(f"\\nStarting training for {args.epochs} epochs...")
    history = train_model(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        device=device,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        save_path=os.path.join(args.save_dir, 'best_model.pth')
    )
    
    # Load best model for evaluation
    print("\\nLoading best model for evaluation...")
    model.load_state_dict(torch.load(os.path.join(args.save_dir, 'best_model.pth')))
    
    # Evaluate model
    print("Evaluating model...")
    evaluation_results = evaluate_model(
        model=model,
        test_loader=test_loader,
        device=device,
        class_names=CIFAR10_CLASSES
    )
    
    # Plot training curves
    print("Generating training curves...")
    plot_training_curves(history)
    
    # Save all results
    print("Saving results...")
    save_results(
        model=model,
        history=history,
        evaluation_results=evaluation_results,
        model_info=model_info,
        class_names=CIFAR10_CLASSES,
        save_dir=args.save_dir
    )
    
    # Final summary
    print("\\n" + "="*60)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("="*60)
    print(f"Best Test Accuracy: {max(history['test_accuracies']):.2f}%")
    print(f"Final Test Accuracy: {evaluation_results['overall_accuracy']:.2f}%")
    print(f"Model Parameters: {model_info['total_parameters']:,}")
    print(f"Results saved to: {args.save_dir}")
    
    return model, history, evaluation_results


if __name__ == "__main__":
    # Run training
    model, history, results = main()
    
    print("\\nTraining script completed!")
    print("You can now use the trained model for inference or further analysis.")