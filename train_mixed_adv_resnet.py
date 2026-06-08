import os
import torch
import torch.nn as nn
import torch.optim as optim
from models.resnet import get_resnet18_cifar10
from train import get_data_loaders, evaluate
from attacks.fgsm import fgsm_attack

def train_mixed_adversarial_epoch(model, dataloader, criterion, optimizer, device, epsilon=0.03):
    running_loss = 0.0
    correct_clean = 0
    correct_adv = 0
    total = 0

    for images, labels in dataloader:
        images, labels = images.to(device), labels.to(device)

        # ---------------------------------------------------
        # PHASE 1: GENERATE THE ADVERSARIAL EXAMPLES
        # ---------------------------------------------------
        model.eval() 
        images.requires_grad = True
        
        outputs_scout = model(images)
        loss_scout = criterion(outputs_scout, labels)
        
        model.zero_grad()
        loss_scout.backward()
        data_grad = images.grad.data
        
        adv_images = fgsm_attack(images, epsilon, data_grad)
        adv_images = adv_images.detach() # Detach to prevent backprop through the attack
        
        # images.requires_grad = False # Reset clean images

        # ---------------------------------------------------
        # PHASE 2: MIXED TRAINING (Clean + Adversarial)
        # ---------------------------------------------------
        model.train()
        optimizer.zero_grad()
        
        # 1. Forward pass on clean images
        outputs_clean = model(images)
        loss_clean = criterion(outputs_clean, labels)
        
        # 2. Forward pass on adversarial images
        outputs_adv = model(adv_images)
        loss_adv = criterion(outputs_adv, labels)
        
        # 3. Compute mixed loss
        loss = 0.5 * loss_clean + 0.5 * loss_adv
        
        # 4. Backward pass and optimize
        loss.backward()
        optimizer.step()

        # Track analytics
        running_loss += loss.item()
        total += labels.size(0)
        correct_clean += outputs_clean.max(1)[1].eq(labels).sum().item()
        correct_adv += outputs_adv.max(1)[1].eq(labels).sum().item()

    epoch_loss = running_loss / len(dataloader)
    epoch_clean_acc = 100.0 * correct_clean / total
    epoch_adv_acc = 100.0 * correct_adv / total
    
    return epoch_loss, epoch_clean_acc, epoch_adv_acc

if __name__ == '__main__':
    BATCH_SIZE = 128
    LEARNING_RATE = 0.0001
    EPOCHS = 10
    EPSILON = 0.03
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    train_loader, test_loader = get_data_loaders(BATCH_SIZE)

    # Load previously trained clean ResNet18 weights
    model = get_resnet18_cifar10().to(DEVICE)
    model.load_state_dict(
        torch.load('weights/resnet18_clean.pth', map_location=DEVICE)
    )
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print(f"Starting Mixed Adversarial Training (FGSM eps={EPSILON})...")
    for epoch in range(1, EPOCHS + 1):
        train_loss, clean_acc, adv_acc = train_mixed_adversarial_epoch(model, train_loader, criterion, optimizer, DEVICE, EPSILON)
        
        # Evaluate on standard validation set
        val_loss, val_acc = evaluate(model, test_loader, criterion, DEVICE)
        
        print(f"Epoch [{epoch}/{EPOCHS}] -> Clean Train Acc: {clean_acc:.2f}% | Adv Train Acc: {adv_acc:.2f}% || Val Acc: {val_acc:.2f}%")

    os.makedirs('weights', exist_ok=True)
    torch.save(model.state_dict(), 'weights/resnet18_mixed_adv.pth')
    print("Mixed robust weights saved to weights/resnet18_mixed_adv.pth")