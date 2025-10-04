"""
Utility functions for analysis, visualization, and model inspection

This module provides various utility functions for model analysis,
training visualization, and result interpretation.
"""

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
from torchsummary import summary
import time
import datetime


def plot_training_curves(history, save_path=None):
    """
    Plot training and validation curves
    
    Args:
        history (dict): Training history with losses and accuracies
        save_path (str): Optional path to save the plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    epochs = range(1, len(history['train_losses']) + 1)
    
    # Plot losses
    axes[0, 0].plot(epochs, history['train_losses'], 'b-', label='Train Loss', linewidth=2)
    axes[0, 0].plot(epochs, history['test_losses'], 'r-', label='Test Loss', linewidth=2)
    axes[0, 0].set_title('Training and Test Loss', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Epochs')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot accuracies
    axes[0, 1].plot(epochs, history['train_accuracies'], 'b-', label='Train Accuracy', linewidth=2)
    axes[0, 1].plot(epochs, history['test_accuracies'], 'r-', label='Test Accuracy', linewidth=2)
    axes[0, 1].set_title('Training and Test Accuracy', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Epochs')
    axes[0, 1].set_ylabel('Accuracy (%)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot learning rate
    axes[1, 0].plot(epochs, history['learning_rates'], 'g-', linewidth=2)
    axes[1, 0].set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Epochs')
    axes[1, 0].set_ylabel('Learning Rate')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].set_yscale('log')
    
    # Plot train-test gap
    gap = [train - test for train, test in zip(history['train_accuracies'], history['test_accuracies'])]
    axes[1, 1].plot(epochs, gap, 'purple', linewidth=2)
    axes[1, 1].axhline(y=0, color='black', linestyle='--', alpha=0.5)
    axes[1, 1].set_title('Train-Test Accuracy Gap', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Epochs')
    axes[1, 1].set_ylabel('Accuracy Gap (%)')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_confusion_matrix(y_true, y_pred, class_names, save_path=None):
    """
    Plot confusion matrix
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: List of class names
        save_path (str): Optional path to save the plot
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names,
                yticklabels=class_names)
    plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def show_sample_predictions(model, test_dataset, device, class_names, num_samples=8, save_path=None):
    """
    Show sample predictions with images
    
    Args:
        model: Trained model
        test_dataset: Test dataset
        device: Device to run inference on
        class_names: List of class names
        num_samples (int): Number of samples to show
        save_path (str): Optional path to save the plot
    """
    model.eval()
    
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.ravel()
    
    correct_count = 0
    sample_indices = np.random.choice(len(test_dataset), num_samples, replace=False)
    
    with torch.no_grad():
        for i, idx in enumerate(sample_indices):
            # Get sample
            image, true_label = test_dataset[idx]
            
            # Predict
            image_tensor = image.unsqueeze(0).to(device)
            output = model(image_tensor)
            _, predicted = output.max(1)
            pred_label = predicted.item()
            
            # Convert image for display (denormalize)
            img_np = image.cpu().numpy().transpose(1, 2, 0)
            # Simple denormalization (assuming standard normalization)
            img_np = img_np * [0.2470, 0.2435, 0.2616] + [0.4914, 0.4822, 0.4465]
            img_np = np.clip(img_np, 0, 1)
            
            # Display
            axes[i].imshow(img_np)
            color = 'green' if pred_label == true_label else 'red'
            axes[i].set_title(
                f'True: {class_names[true_label]}\\nPred: {class_names[pred_label]}',
                color=color, fontweight='bold'
            )
            axes[i].axis('off')
            
            if pred_label == true_label:
                correct_count += 1
    
    plt.suptitle(f'Sample Predictions ({correct_count}/{num_samples} correct)',
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def analyze_model_performance(history, evaluation_results):
    """
    Analyze and summarize model performance
    
    Args:
        history (dict): Training history
        evaluation_results (dict): Evaluation results
        
    Returns:
        dict: Performance analysis
    """
    analysis = {}
    
    # Training convergence analysis
    best_epoch = np.argmax(history['test_accuracies']) + 1
    final_train_acc = history['train_accuracies'][-1]
    final_test_acc = history['test_accuracies'][-1]
    best_test_acc = max(history['test_accuracies'])
    
    # Overfitting analysis
    final_gap = final_train_acc - final_test_acc
    
    analysis.update({
        'best_epoch': best_epoch,
        'best_test_accuracy': best_test_acc,
        'final_train_accuracy': final_train_acc,
        'final_test_accuracy': final_test_acc,
        'overfitting_gap': final_gap,
        'convergence_quality': 'Good' if final_gap < 5 else 'Moderate' if final_gap < 10 else 'Poor'
    })
    
    # Class-wise performance
    class_accs = evaluation_results['class_accuracies']
    analysis.update({
        'best_class_accuracy': max(class_accs),
        'worst_class_accuracy': min(class_accs),
        'class_accuracy_std': np.std(class_accs),
        'balanced_performance': np.std(class_accs) < 10  # Less than 10% std is considered balanced
    })
    
    return analysis


def generate_model_summary(model, input_size=(3, 32, 32), device='cuda'):
    """
    Generate comprehensive model summary
    
    Args:
        model: PyTorch model
        input_size: Input tensor size
        device: Device to run summary on
        
    Returns:
        str: Formatted model summary
    """
    try:
        # Try to use torchsummary
        summary_str = summary(model.to(device), input_size, verbose=0)
        return str(summary_str)
    except:
        # Fallback to basic summary
        total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        return f"Model Summary:\\nTotal Parameters: {total_params:,}"


def calculate_model_complexity(model):
    """
    Calculate various model complexity metrics
    
    Args:
        model: PyTorch model
        
    Returns:
        dict: Model complexity metrics
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    # Calculate model size in MB
    param_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    buffer_size = 0
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    
    model_size_mb = (param_size + buffer_size) / 1024 / 1024
    
    return {
        'total_parameters': total_params,
        'trainable_parameters': trainable_params,
        'model_size_mb': model_size_mb,
        'parameter_efficiency': trainable_params / 1000000  # Parameters in millions
    }


def benchmark_inference_speed(model, input_size=(1, 3, 32, 32), device='cuda', num_runs=100):
    """
    Benchmark model inference speed
    
    Args:
        model: PyTorch model
        input_size: Input tensor size
        device: Device to run benchmark on
        num_runs (int): Number of inference runs
        
    Returns:
        dict: Inference speed metrics
    """
    model.eval()
    model = model.to(device)
    
    # Warmup
    dummy_input = torch.randn(*input_size).to(device)
    for _ in range(10):
        _ = model(dummy_input)
    
    # Benchmark
    torch.cuda.synchronize() if device == 'cuda' else None
    start_time = time.time()
    
    for _ in range(num_runs):
        _ = model(dummy_input)
    
    torch.cuda.synchronize() if device == 'cuda' else None
    end_time = time.time()
    
    avg_inference_time = (end_time - start_time) / num_runs * 1000  # ms
    fps = 1000 / avg_inference_time
    
    return {
        'average_inference_time_ms': avg_inference_time,
        'fps': fps,
        'total_time_s': end_time - start_time,
        'num_runs': num_runs
    }


def create_training_report(model, history, evaluation_results, model_info, class_names):
    """
    Create a comprehensive training report
    
    Args:
        model: Trained model
        history: Training history
        evaluation_results: Evaluation results
        model_info: Model information
        class_names: List of class names
        
    Returns:
        str: Formatted training report
    """
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    # Performance analysis
    analysis = analyze_model_performance(history, evaluation_results)
    complexity = calculate_model_complexity(model)
    
    report = f"""
# Model Training Report

**Generated:** {timestamp}

## Model Architecture
- **Type:** {model_info.get('architecture', 'CNN')}
- **Total Parameters:** {complexity['total_parameters']:,}
- **Trainable Parameters:** {complexity['trainable_parameters']:,}
- **Model Size:** {complexity['model_size_mb']:.2f} MB
- **Receptive Field:** {model_info.get('receptive_field', 'N/A')}

## Training Results
- **Best Test Accuracy:** {analysis['best_test_accuracy']:.2f}%
- **Final Train Accuracy:** {analysis['final_train_accuracy']:.2f}%
- **Final Test Accuracy:** {analysis['final_test_accuracy']:.2f}%
- **Best Epoch:** {analysis['best_epoch']}
- **Overfitting Gap:** {analysis['overfitting_gap']:.2f}%
- **Convergence Quality:** {analysis['convergence_quality']}

## Class-wise Performance
- **Best Class Accuracy:** {analysis['best_class_accuracy']:.2f}%
- **Worst Class Accuracy:** {analysis['worst_class_accuracy']:.2f}%
- **Standard Deviation:** {analysis['class_accuracy_std']:.2f}%
- **Balanced Performance:** {'Yes' if analysis['balanced_performance'] else 'No'}

## Detailed Class Accuracies
"""
    
    for i, (class_name, acc) in enumerate(zip(class_names, evaluation_results['class_accuracies'])):
        report += f"- **{class_name}:** {acc:.2f}%\\n"
    
    report += f"""
## Training Configuration
- **Epochs:** {len(history['train_losses'])}
- **Learning Rate Schedule:** OneCycleLR (max_lr=0.008)
- **Optimizer:** SGD with momentum
- **Data Augmentation:** HorizontalFlip, ShiftScaleRotate, CoarseDropout

## Model Features
"""
    
    for feature in model_info.get('features', []):
        report += f"- {feature}\\n"
    
    return report


def save_results(model, history, evaluation_results, model_info, class_names, save_dir='./results'):
    """
    Save all training results and artifacts
    
    Args:
        model: Trained model
        history: Training history
        evaluation_results: Evaluation results
        model_info: Model information
        class_names: List of class names
        save_dir (str): Directory to save results
    """
    import os
    os.makedirs(save_dir, exist_ok=True)
    
    # Save model
    torch.save(model.state_dict(), f"{save_dir}/best_model.pth")
    
    # Save training history
    torch.save(history, f"{save_dir}/training_history.pth")
    
    # Save evaluation results
    torch.save(evaluation_results, f"{save_dir}/evaluation_results.pth")
    
    # Generate and save report
    report = create_training_report(model, history, evaluation_results, model_info, class_names)
    with open(f"{save_dir}/training_report.md", 'w') as f:
        f.write(report)
    
    # Save plots
    plot_training_curves(history, f"{save_dir}/training_curves.png")
    plot_confusion_matrix(
        evaluation_results['targets'], 
        evaluation_results['predictions'], 
        class_names, 
        f"{save_dir}/confusion_matrix.png"
    )
    
    print(f"Results saved to {save_dir}/")


if __name__ == "__main__":
    print("Utils module loaded successfully!")
    print("Available functions:")
    print("  - plot_training_curves: Plot training metrics")
    print("  - plot_confusion_matrix: Plot confusion matrix")
    print("  - show_sample_predictions: Show model predictions")
    print("  - analyze_model_performance: Analyze training results")
    print("  - generate_model_summary: Generate model summary")
    print("  - benchmark_inference_speed: Benchmark inference speed")
    print("  - create_training_report: Create comprehensive report")
    print("  - save_results: Save all training artifacts")