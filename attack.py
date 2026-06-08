import torch
import torch.nn as nn
from models.baseline_cnn import BaselineCNN
from train import get_data_loaders
from attacks.fgsm import fgsm_attack # Import our attack function

def run_fgsm_test(model, device, test_loader, epsilon):
    correct = 0
    adv_correct = 0
    total = 0
    
    # We need to compute gradients for the attack, so we don't use torch.no_grad() here!
    model.eval()

    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        
        # CRUCIAL: Tell PyTorch we want to track gradients on the input image pixels
        images.requires_grad = True
        
        # 1. Forward pass clean images through model
        outputs = model(images)
        init_pred = outputs.max(1)[1] # Get prediction strings
        
        # Calculate loss
        loss = nn.CrossEntropyLoss()(outputs, labels)
        
        # 2. Zero all existing gradients on the model
        model.zero_grad()
        
        # 3. Backward pass to calculate gradients with respect to the input image
        loss.backward()
        
        # 4. Extract the gradient of the loss with respect to the image
        data_grad = images.grad.data
        
        # 5. Call FGSM Attack
        perturbed_data = fgsm_attack(images, epsilon, data_grad)
        
        # Re-classify the newly corrupted adversarial image
        outputs_adv = model(perturbed_data)
        final_pred = outputs_adv.max(1)[1]
        
        # Track counts
        total += labels.size(0)
        correct += init_pred.eq(labels).sum().item()
        adv_correct += final_pred.eq(labels).sum().item()
        
    print(f"Epsilon: {epsilon} | Clean Accuracy: {100.*correct/total:.2f}% | Adversarial Accuracy: {100.*adv_correct/total:.2f}%")

if __name__ == "__main__":
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    _, test_loader = get_data_loaders(batch_size=128)
    
    # Load model and inject our trained weights
    model = BaselineCNN(num_classes=10).to(DEVICE)
    model.load_state_dict(torch.load('weights/baseline_cnn_clean.pth', map_location=DEVICE))
    
    for eps in [0.0, 0.01, 0.03, 0.05, 0.1]:
        run_fgsm_test(model, DEVICE, test_loader, eps)