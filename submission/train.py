"""
Training utilities and functions for model training

This module provides comprehensive training utilities including training loops,
evaluation functions, and training state management.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import time


def train_epoch(model, train_loader, optimizer, criterion, device, scheduler=None):
    """
    Train the model for one epoch
    
    Args:
        model: PyTorch model
        train_loader: Training data loader
        optimizer: Optimizer instance
        criterion: Loss function
        device: Device to run training on
        scheduler: Learning rate scheduler (optional)
        
    Returns:
        tuple: (epoch_loss, epoch_accuracy)
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(train_loader, desc='Training')
    for batch_idx, (data, target) in enumerate(pbar):
        data, target = data.to(device), target.to(device)

        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

        if scheduler:
            scheduler.step()

        # Calculate statistics
        running_loss += loss.item()
        _, predicted = output.max(1)
        total += target.size(0)
        correct += predicted.eq(target).sum().item()

        # Update progress bar
        pbar.set_postfix({
            'Loss': f'{running_loss/(batch_idx+1):.3f}',
            'Acc': f'{100.*correct/total:.2f}%'
        })

    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100. * correct / total

    return epoch_loss, epoch_acc


def test_epoch(model, test_loader, criterion, device):
    """
    Evaluate the model for one epoch
    
    Args:
        model: PyTorch model
        test_loader: Test data loader
        criterion: Loss function
        device: Device to run evaluation on
        
    Returns:
        tuple: (epoch_loss, epoch_accuracy)
    """
    model.eval()
    test_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        pbar = tqdm(test_loader, desc='Testing')
        for data, target in pbar:
            data, target = data.to(device), target.to(device)
            output = model(data)

            test_loss += criterion(output, target).item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()

            pbar.set_postfix({
                'Loss': f'{test_loss/len(test_loader):.3f}',
                'Acc': f'{100.*correct/total:.2f}%'
            })

    test_loss /= len(test_loader)
    test_acc = 100. * correct / total

    return test_loss, test_acc


def train_model(model, train_loader, test_loader, device, epochs=100, 
                learning_rate=0.01, save_path='best_model.pth'):
    """
    Complete training pipeline for the model
    
    Args:
        model: PyTorch model to train
        train_loader: Training data loader
        test_loader: Test data loader
        device: Device to run training on
        epochs (int): Number of training epochs
        learning_rate (float): Initial learning rate
        save_path (str): Path to save the best model
        
    Returns:
        dict: Training history with losses and accuracies
    """
    # Setup training components
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        model.parameters(), 
        lr=learning_rate, 
        momentum=0.9, 
        weight_decay=5e-4
    )
    
    # Conservative scheduler based on successful strategy
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=0.008,  # Conservative max learning rate
        epochs=epochs,
        steps_per_epoch=len(train_loader),
        pct_start=0.3,
        div_factor=10,
        final_div_factor=100,
        anneal_strategy='cos'
    )
    
    # Training history
    history = {
        'train_losses': [],
        'train_accuracies': [],
        'test_losses': [],
        'test_accuracies': [],
        'learning_rates': []
    }
    
    best_acc = 0
    best_epoch = 1
    target_reached = False
    target_epoch = None
    start_time = time.time()
    
    print(f"Starting training for {epochs} epochs...")
    print(f"Using conservative learning rate schedule (max_lr=0.008)")
    print("=" * 60)
    
    for epoch in range(1, epochs + 1):
        print(f'\nEpoch {epoch}/{epochs}')
        print('-' * 40)
        
        # Training phase
        train_loss, train_acc = train_epoch(
            model, train_loader, optimizer, criterion, device, scheduler
        )
        
        # Testing phase
        test_loss, test_acc = test_epoch(
            model, test_loader, criterion, device
        )
        
        # Store history
        history['train_losses'].append(train_loss)
        history['train_accuracies'].append(train_acc)
        history['test_losses'].append(test_loss)
        history['test_accuracies'].append(test_acc)
        history['learning_rates'].append(optimizer.param_groups[0]['lr'])
        
        # Print epoch summary
        current_lr = optimizer.param_groups[0]['lr']
        print(f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%')
        print(f'Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%')
        print(f'Learning Rate: {current_lr:.6f}')
        
        # Save best model
        if test_acc > best_acc:
            best_acc = test_acc
            best_epoch = epoch
            torch.save(model.state_dict(), save_path)
            print(f'New best accuracy: {best_acc:.2f}% - Model saved!')
        
        # Check if target accuracy reached
        if test_acc >= 85.0 and not target_reached:
            target_reached = True
            target_epoch = epoch
            print(f'🎯 Target accuracy 85% reached in epoch {epoch}!')
        
        # Progress milestone
        if epoch % 10 == 0:
            elapsed = time.time() - start_time
            print(f'Progress: {epoch}/{epochs} epochs ({epoch/epochs*100:.1f}%) - Time: {elapsed/60:.1f}min')
    
    total_time = time.time() - start_time
    print(f'\nTraining completed!')
    print(f'Best accuracy: {best_acc:.2f}%')
    print(f'Total training time: {total_time/60:.1f} minutes')
    
    # Return results in expected format
    results = {
        'train_losses': history['train_losses'],
        'train_accs': history['train_accuracies'],
        'test_losses': history['test_losses'],
        'test_accs': history['test_accuracies'],
        'learning_rates': history['learning_rates'],
        'best_acc': best_acc,
        'best_epoch': best_epoch,
        'target_reached': target_reached,
        'target_epoch': target_epoch,
        'total_epochs': epochs,
        'training_time': total_time
    }
    
    return results


class EarlyStopping:
    """Early stopping utility to prevent overfitting"""
    
    def __init__(self, patience=10, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float('inf')
        
    def __call__(self, val_loss):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            
        return self.counter >= self.patience


def evaluate_model(model, test_loader, device, class_names=None):
    """
    Comprehensive evaluation of the model
    
    Args:
        model: Trained PyTorch model
        test_loader: Test data loader
        device: Device to run evaluation on
        class_names: List of class names for detailed reporting
        
    Returns:
        dict: Detailed evaluation metrics
    """
    model.eval()
    correct = 0
    total = 0
    class_correct = [0] * 10
    class_total = [0] * 10
    all_predictions = []
    all_targets = []

    with torch.no_grad():
        for data, target in tqdm(test_loader, desc='Evaluating'):
            data, target = data.to(device), target.to(device)
            output = model(data)
            _, predicted = output.max(1)

            total += target.size(0)
            correct += predicted.eq(target).sum().item()

            # Per-class accuracy
            for i in range(target.size(0)):
                label = target[i].item()
                class_correct[label] += (predicted[i] == target[i]).item()
                class_total[label] += 1

            all_predictions.extend(predicted.cpu().numpy())
            all_targets.extend(target.cpu().numpy())

    # Overall accuracy
    overall_acc = 100. * correct / total

    # Per-class accuracy
    class_accuracies = []
    for i in range(10):
        if class_total[i] > 0:
            acc = 100. * class_correct[i] / class_total[i]
            class_accuracies.append(acc)
        else:
            class_accuracies.append(0)

    results = {
        'overall_accuracy': overall_acc,
        'class_accuracies': class_accuracies,
        'predictions': all_predictions,
        'targets': all_targets,
        'total_samples': total,
        'correct_predictions': correct
    }

    # Print results
    print(f"\nModel Evaluation Results:")
    print(f"Overall Accuracy: {overall_acc:.2f}%")
    print(f"Correct Predictions: {correct}/{total}")
    
    if class_names:
        print("\nPer-class Accuracy:")
        for i, class_name in enumerate(class_names):
            print(f"  {class_name}: {class_accuracies[i]:.2f}% ({class_correct[i]}/{class_total[i]})")

    return results


def save_training_state(model, optimizer, scheduler, epoch, loss, path):
    """
    Save complete training state for resuming
    
    Args:
        model: PyTorch model
        optimizer: Optimizer state
        scheduler: Scheduler state
        epoch: Current epoch
        loss: Current loss
        path: Save path
    """
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'loss': loss,
    }, path)


def load_training_state(model, optimizer, scheduler, path, device):
    """
    Load training state for resuming
    
    Args:
        model: PyTorch model
        optimizer: Optimizer instance
        scheduler: Scheduler instance
        path: Path to saved state
        device: Device to load on
        
    Returns:
        int: Last epoch number
    """
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    if scheduler and checkpoint['scheduler_state_dict']:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    return checkpoint['epoch']


if __name__ == "__main__":
    print("Training utilities module loaded successfully!")
    print("Available functions:")
    print("  - train_epoch: Train model for one epoch")
    print("  - test_epoch: Evaluate model for one epoch") 
    print("  - train_model: Complete training pipeline")
    print("  - evaluate_model: Comprehensive model evaluation")
    print("  - EarlyStopping: Early stopping utility class")