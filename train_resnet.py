import os
import torch
import torch.nn as nn
import torch.optim as optim
from models.resnet import get_resnet18_cifar10
from train import get_data_loaders, train_one_epoch, evaluate

if __name__ == '__main__':
    BATCH_SIZE = 128
    # CRITICAL: We use a much smaller learning rate!
    LEARNING_RATE = 0.0001 
    EPOCHS = 10 
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load the exact same data pipelines we wrote earlier
    train_loader, test_loader = get_data_loaders(BATCH_SIZE)

    # Instantiate our modified ResNet18
    model = get_resnet18_cifar10().to(DEVICE)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print("Starting ResNet18 Fine-Tuning...")
    for epoch in range(1, EPOCHS + 1):
        # We reuse the exact same training functions we wrote for the Baseline CNN!
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
        val_loss, val_acc = evaluate(model, test_loader, criterion, DEVICE)
        
        print(f"Epoch [{epoch}/{EPOCHS}] -> Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}%")

    os.makedirs('weights', exist_ok=True)
    torch.save(model.state_dict(), 'weights/resnet18_clean.pth')
    print("ResNet18 weights saved to weights/resnet18_clean.pth")