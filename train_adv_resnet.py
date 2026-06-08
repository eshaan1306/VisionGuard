import os
import torch
import torch.nn as nn
import torch.optim as optim
from models.resnet import get_resnet18_cifar10
from train import get_data_loaders, evaluate
from attacks.fgsm import fgsm_attack

def train_adversarial_epoch(model, dataloader, criterion, optimizer, device, epsilon=0.03):
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in dataloader:
        images, labels = images.to(device), labels.to(device)

        # ---------------------------------------------------
        # PHASE 1: THE SCOUTING PASS (Generate the Attack)
        # ---------------------------------------------------
        # We temporarily put the model in eval mode so layers like BatchNorm 
        # don't get messed up by our gradient scouting.
        model.eval() 
        images.requires_grad = True
        
        # Forward pass to get gradients for the image
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Zero gradients, then calculate gradients for the image
        model.zero_grad()
        loss.backward()
        data_grad = images.grad.data
        
        # Generate the corrupted batch
        adv_images = fgsm_attack(images, epsilon, data_grad)
        
        # ---------------------------------------------------
        # PHASE 2: THE COMBAT PASS (Train on the Attack)
        # ---------------------------------------------------
        # Put the model back into training mode
        model.train()
        
        # We detach the adversarial images so PyTorch doesn't try to track 
        # gradients all the way back through the attack generation process.
        adv_images = adv_images.detach()
        
        # Standard training steps, but strictly on the adversarial images
        optimizer.zero_grad()
        outputs_adv = model(adv_images)
        loss_adv = criterion(outputs_adv, labels)
        
        loss_adv.backward()
        optimizer.step()

        # Track analytics
        running_loss += loss_adv.item()
        _, predicted = outputs_adv.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    epoch_loss = running_loss / len(dataloader)
    epoch_acc = 100.0 * correct / total
    return epoch_loss, epoch_acc

if __name__ == '__main__':
    BATCH_SIZE = 128
    LEARNING_RATE = 0.0001
    EPOCHS = 10
    EPSILON = 0.03
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    train_loader, test_loader = get_data_loaders(BATCH_SIZE)

    model = get_resnet18_cifar10().to(DEVICE)
    model.load_state_dict(
        torch.load('weights/resnet18_clean.pth', map_location=DEVICE)
    )
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print(f"Starting Adversarial Training (FGSM eps={EPSILON})...")
    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train_adversarial_epoch(model, train_loader, criterion, optimizer, DEVICE, EPSILON)
        
        # We evaluate on CLEAN data to monitor the clean accuracy tradeoff
        val_loss, val_acc = evaluate(model, test_loader, criterion, DEVICE)
        
        print(f"Epoch [{epoch}/{EPOCHS}] -> Adv Train Acc: {train_acc:.2f}% | Clean Val Acc: {val_acc:.2f}%")

    os.makedirs('weights', exist_ok=True)
    torch.save(model.state_dict(), 'weights/resnet18_adv.pth')
    print("Robust weights saved to weights/resnet18_adv.pth")