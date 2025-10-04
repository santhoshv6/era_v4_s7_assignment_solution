"""
S7Net: Efficient CNN Architecture for CIFAR-10 Classification

This module implements an efficient CNN architecture following C1C2C3C40 pattern
with depthwise separable convolutions, dilated convolutions, and global average pooling.
Designed to achieve high accuracy with minimal parameters.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class S7Net(nn.Module):
    """
    Efficient CNN architecture for image classification
    
    Features:
    - C1C2C3C40 architecture pattern
    - Depthwise separable convolutions for parameter efficiency
    - Dilated convolutions for expanded receptive field
    - Global average pooling instead of fully connected layers
    - Dropout for regularization
    """
    
    def __init__(self, num_classes=10):
        super(S7Net, self).__init__()
        
        # C1 Block: Initial feature extraction
        self.c1_conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1, bias=False)
        self.c1_bn1 = nn.BatchNorm2d(16)
        self.c1_conv2 = nn.Conv2d(16, 24, kernel_size=3, stride=2, padding=1, bias=False)
        self.c1_bn2 = nn.BatchNorm2d(24)
        
        # C2 Block: Depthwise separable convolutions
        self.c2_depthwise = nn.Conv2d(24, 24, kernel_size=3, padding=1, groups=24, bias=False)
        self.c2_pointwise = nn.Conv2d(24, 32, kernel_size=1, bias=False)
        self.c2_bn1 = nn.BatchNorm2d(32)
        self.c2_conv = nn.Conv2d(32, 40, kernel_size=3, stride=2, padding=1, bias=False)
        self.c2_bn2 = nn.BatchNorm2d(40)
        
        # C3 Block: Dilated convolutions for receptive field expansion
        self.c3_dilated = nn.Conv2d(40, 48, kernel_size=3, padding=2, dilation=2, bias=False)
        self.c3_bn1 = nn.BatchNorm2d(48)
        self.c3_conv = nn.Conv2d(48, 56, kernel_size=3, stride=2, padding=1, bias=False)
        self.c3_bn2 = nn.BatchNorm2d(56)
        
        # C4 Block: Final feature processing with dilated convolutions
        self.c4_conv = nn.Conv2d(56, 64, kernel_size=3, padding=1, bias=False)
        self.c4_bn1 = nn.BatchNorm2d(64)
        self.c4_dilated = nn.Conv2d(64, 80, kernel_size=3, padding=2, dilation=2, bias=False)
        self.c4_bn2 = nn.BatchNorm2d(80)
        
        # Global Average Pooling and Classification
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(0.1)
        self.fc = nn.Linear(80, num_classes)
        
    def forward(self, x):
        # C1 Block
        x = F.relu(self.c1_bn1(self.c1_conv1(x)))
        x = F.relu(self.c1_bn2(self.c1_conv2(x)))
        
        # C2 Block with depthwise separable convolution
        x = self.c2_depthwise(x)
        x = F.relu(self.c2_bn1(self.c2_pointwise(x)))
        x = F.relu(self.c2_bn2(self.c2_conv(x)))
        
        # C3 Block with dilated convolution
        x = F.relu(self.c3_bn1(self.c3_dilated(x)))
        x = F.relu(self.c3_bn2(self.c3_conv(x)))
        
        # C4 Block with dilated convolution
        x = F.relu(self.c4_bn1(self.c4_conv(x)))
        x = F.relu(self.c4_bn2(self.c4_dilated(x)))
        
        # Global Average Pooling and Classification
        x = self.gap(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc(x)
        
        return x


def count_parameters(model):
    """Count the total number of trainable parameters in the model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def calculate_receptive_field():
    """
    Calculate the theoretical receptive field of the S7Net architecture
    
    Returns:
        int: Receptive field size in pixels
    """
    # Receptive field calculation for S7Net
    # Layer by layer computation based on kernel sizes, strides, and dilations
    
    layers = [
        # (kernel_size, stride, dilation)
        (3, 1, 1),  # c1_conv1
        (3, 2, 1),  # c1_conv2 (stride=2)
        (3, 1, 1),  # c2_depthwise
        (1, 1, 1),  # c2_pointwise
        (3, 2, 1),  # c2_conv (stride=2)
        (3, 1, 2),  # c3_dilated (dilation=2)
        (3, 2, 1),  # c3_conv (stride=2)
        (3, 1, 1),  # c4_conv
        (3, 1, 2),  # c4_dilated (dilation=2)
    ]
    
    rf = 1
    jump = 1
    
    for kernel_size, stride, dilation in layers:
        # Update receptive field
        rf = rf + (kernel_size - 1) * jump * dilation
        # Update jump
        jump = jump * stride
    
    return rf


def get_model_info(model):
    """
    Get comprehensive information about the model
    
    Args:
        model: PyTorch model instance
        
    Returns:
        dict: Model information including parameters, receptive field, etc.
    """
    total_params = count_parameters(model)
    receptive_field = calculate_receptive_field()
    
    return {
        'total_parameters': total_params,
        'receptive_field': receptive_field,
        'architecture': 'C1C2C3C40',
        'features': [
            'Depthwise Separable Convolution',
            'Dilated Convolution',
            'Global Average Pooling',
            'Batch Normalization',
            'Dropout Regularization'
        ]
    }


if __name__ == "__main__":
    # Test the model
    model = S7Net(num_classes=10)
    
    # Test with sample input
    sample_input = torch.randn(1, 3, 32, 32)
    output = model(sample_input)
    
    # Display model information
    info = get_model_info(model)
    print("Model Information:")
    print(f"Total Parameters: {info['total_parameters']:,}")
    print(f"Receptive Field: {info['receptive_field']}")
    print(f"Architecture: {info['architecture']}")
    print(f"Output Shape: {output.shape}")
    print("Features:")
    for feature in info['features']:
        print(f"  - {feature}")