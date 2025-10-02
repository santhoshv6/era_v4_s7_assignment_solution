import torch
import torch.nn as nn
import torch.nn.functional as F

class DepthwiseSeparableConv(nn.Module):
    """Depthwise Separable Convolution implementation"""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(DepthwiseSeparableConv, self).__init__()
        
        # Depthwise convolution
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, kernel_size=kernel_size,
            stride=stride, padding=padding, groups=in_channels, bias=False
        )
        
        # Pointwise convolution
        self.pointwise = nn.Conv2d(
            in_channels, out_channels, kernel_size=1, bias=False
        )
        
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
    def forward(self, x):
        x = F.relu(self.bn1(self.depthwise(x)))
        x = F.relu(self.bn2(self.pointwise(x)))
        return x

class DilatedConvBlock(nn.Module):
    """Dilated Convolution Block"""
    def __init__(self, in_channels, out_channels, dilation=2):
        super(DilatedConvBlock, self).__init__()
        
        # Calculate padding to maintain spatial dimensions
        padding = dilation
        
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size=3,
            padding=padding, dilation=dilation, bias=False
        )
        self.bn = nn.BatchNorm2d(out_channels)
        
    def forward(self, x):
        return F.relu(self.bn(self.conv(x)))

class ConvBlock(nn.Module):
    """Standard Convolution Block with stride option"""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(ConvBlock, self).__init__()
        
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size=kernel_size,
            stride=stride, padding=padding, bias=False
        )
        self.bn = nn.BatchNorm2d(out_channels)
        
    def forward(self, x):
        return F.relu(self.bn(self.conv(x)))

class S7Net(nn.Module):
    """
    Network Architecture: C1C2C3C40
    - No MaxPooling, using 3x3 layers with stride=2 for downsampling
    - Uses Depthwise Separable Convolution
    - Uses Dilated Convolution
    - Uses Global Average Pooling (GAP)
    - Target: >44 RF, <200k parameters, 85% accuracy
    """
    
    def __init__(self, num_classes=10):
        super(S7Net, self).__init__()
        
        # C1 Block - Initial feature extraction (reduced channels)
        self.c1 = nn.Sequential(
            ConvBlock(3, 16, kernel_size=3, stride=1, padding=1),  # RF: 3
            ConvBlock(16, 24, kernel_size=3, stride=2, padding=1), # RF: 5, Size: 16x16
        )
        
        # C2 Block - Using Depthwise Separable Convolution (efficient)
        self.c2 = nn.Sequential(
            DepthwiseSeparableConv(24, 32, kernel_size=3, stride=1, padding=1), # RF: 9
            ConvBlock(32, 40, kernel_size=3, stride=2, padding=1), # RF: 13, Size: 8x8
        )
        
        # C3 Block - Using Dilated Convolution for larger receptive field
        self.c3 = nn.Sequential(
            DilatedConvBlock(40, 48, dilation=2), # RF: 21 (with dilation)
            ConvBlock(48, 56, kernel_size=3, stride=2, padding=1), # RF: 25, Size: 4x4
        )
        
        # C4 Block - Final feature extraction before GAP (minimal channels)
        self.c4 = nn.Sequential(
            ConvBlock(56, 64, kernel_size=3, stride=1, padding=1), # RF: 33
            DilatedConvBlock(64, 80, dilation=2), # RF: 49 (>44 achieved!)
        )
        
        # Global Average Pooling
        self.gap = nn.AdaptiveAvgPool2d(1)
        
        # Optional FC layer after GAP (reduced from 256 to 80)
        self.fc = nn.Linear(80, num_classes)
        
        # Dropout for regularization
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, x):
        # Forward pass through all blocks
        x = self.c1(x)
        x = self.c2(x)
        x = self.c3(x)
        x = self.c4(x)
        
        # Global Average Pooling
        x = self.gap(x)
        x = x.view(x.size(0), -1)
        
        # Apply dropout before final layer
        x = self.dropout(x)
        x = self.fc(x)
        
        return x
    
    def get_receptive_field_info(self):
        """Calculate and return receptive field information"""
        rf_info = {
            'C1_conv1': 3,
            'C1_conv2_stride2': 5,
            'C2_depthwise_separable': 9,
            'C2_conv_stride2': 13,
            'C3_dilated_conv': 21,
            'C3_conv_stride2': 25,
            'C4_conv': 33,
            'C4_dilated_conv': 49,
            'final_rf': 49
        }
        return rf_info

def count_parameters(model):
    """Count total trainable parameters"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def test_model():
    """Test the model with dummy input"""
    model = S7Net(num_classes=10)
    
    # Test with CIFAR-10 sized input
    dummy_input = torch.randn(1, 3, 32, 32)
    output = model(dummy_input)
    
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Total parameters: {count_parameters(model):,}")
    print(f"Receptive Field Info: {model.get_receptive_field_info()}")
    
    return model

if __name__ == "__main__":
    model = test_model()