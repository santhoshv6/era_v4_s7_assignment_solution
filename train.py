import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt

class Trainer:
    """Training class with all training utilities"""
    
    def __init__(self, model, device, criterion=None, optimizer=None, scheduler=None):
        self.model = model
        self.device = device
        self.criterion = criterion or nn.CrossEntropyLoss()
        self.optimizer = optimizer
        self.scheduler = scheduler
        
        # Training history
        self.train_losses = []
        self.train_accuracies = []
        self.test_losses = []
        self.test_accuracies = []
        
    def train_epoch(self, train_loader):
        """Train for one epoch"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc='Training')
        for batch_idx, (data, target) in enumerate(pbar):
            data, target = data.to(self.device), target.to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            output = self.model(data)
            loss = self.criterion(output, target)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Statistics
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
    
    def test_epoch(self, test_loader):
        """Test for one epoch"""
        self.model.eval()
        test_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            pbar = tqdm(test_loader, desc='Testing')
            for data, target in pbar:
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                
                test_loss += self.criterion(output, target).item()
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
    
    def train(self, train_loader, test_loader, epochs, target_accuracy=85.0):
        """Complete training loop"""
        print(f"Starting training for {epochs} epochs...")
        print(f"Target accuracy: {target_accuracy}%")
        
        best_acc = 0
        
        for epoch in range(1, epochs + 1):
            print(f'\nEpoch {epoch}/{epochs}')
            print('-' * 50)
            
            # Train
            train_loss, train_acc = self.train_epoch(train_loader)
            
            # Test
            test_loss, test_acc = self.test_epoch(test_loader)
            
            # Update scheduler
            if self.scheduler:
                self.scheduler.step()
            
            # Store history
            self.train_losses.append(train_loss)
            self.train_accuracies.append(train_acc)
            self.test_losses.append(test_loss)
            self.test_accuracies.append(test_acc)
            
            # Print epoch summary
            print(f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%')
            print(f'Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%')
            
            # Save best model
            if test_acc > best_acc:
                best_acc = test_acc
                torch.save(self.model.state_dict(), 'best_model.pth')
                print(f'New best accuracy: {best_acc:.2f}%')
            
            # Check if target accuracy reached
            if test_acc >= target_accuracy:
                print(f'\nTarget accuracy {target_accuracy}% achieved!')
                break
        
        print(f'\nTraining completed. Best accuracy: {best_acc:.2f}%')
        return best_acc
    
    def plot_metrics(self):
        """Plot training metrics"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Plot losses
        epochs = range(1, len(self.train_losses) + 1)
        ax1.plot(epochs, self.train_losses, 'b-', label='Train Loss')
        ax1.plot(epochs, self.test_losses, 'r-', label='Test Loss')
        ax1.set_title('Training and Test Loss')
        ax1.set_xlabel('Epochs')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True)
        
        # Plot accuracies
        ax2.plot(epochs, self.train_accuracies, 'b-', label='Train Accuracy')
        ax2.plot(epochs, self.test_accuracies, 'r-', label='Test Accuracy')
        ax2.set_title('Training and Test Accuracy')
        ax2.set_xlabel('Epochs')
        ax2.set_ylabel('Accuracy (%)')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.show()

def get_optimizer_scheduler(model, learning_rate=0.01):
    """Get optimizer and scheduler"""
    optimizer = optim.SGD(
        model.parameters(), 
        lr=learning_rate, 
        momentum=0.9, 
        weight_decay=5e-4
    )
    
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=learning_rate,
        epochs=50,  # Adjust based on your training epochs
        steps_per_epoch=1,
        pct_start=0.2,
        anneal_strategy='cos'
    )
    
    return optimizer, scheduler

def print_model_summary(model, input_size=(1, 3, 32, 32)):
    """Print model summary"""
    from torchsummary import summary
    print("Model Summary:")
    print("=" * 50)
    summary(model, input_size[1:])
    print("=" * 50)