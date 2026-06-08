import torch
import torch.nn as nn
from train import get_data_loaders
from models.baseline_cnn import BaselineCNN
from models.resnet import get_resnet18_cifar10
from attacks.fgsm import fgsm_attack
from attacks.pgd import pgd_attack

def evaluate_robustness(model, device, test_loader, epsilon=0.03, alpha=0.0075, num_steps=10):
    """
    Evaluates a model against Clean data, FGSM, and PGD attacks.
    """
    model.eval()
    
    correct_clean = 0
    correct_fgsm = 0
    correct_pgd = 0
    total = 0
    
    loss_fn = nn.CrossEntropyLoss()

    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        total += labels.size(0)

        # ---------------------------------------------
        # 1. CLEAN EVALUATION & FGSM PREPARATION
        # ---------------------------------------------
        images.requires_grad = True
        model.zero_grad()
        
        clean_outputs = model(images)
        clean_preds = clean_outputs.max(1)[1]
        correct_clean += clean_preds.eq(labels).sum().item()
        
        # Calculate gradients for FGSM
        loss = loss_fn(clean_outputs, labels)
        loss.backward()
        data_grad = images.grad.data
        
        # ---------------------------------------------
        # 2. FGSM ATTACK
        # ---------------------------------------------
        fgsm_images = fgsm_attack(images, epsilon, data_grad)
        fgsm_outputs = model(fgsm_images)
        fgsm_preds = fgsm_outputs.max(1)[1]
        correct_fgsm += fgsm_preds.eq(labels).sum().item()
        
        # ---------------------------------------------
        # 3. PGD ATTACK
        # ---------------------------------------------
        # PGD calculates its own internal gradients
        pgd_images = pgd_attack(model, images, labels, epsilon, alpha, num_steps)
        
        # Evaluate PGD images (turn off grad tracking for inference)
        with torch.no_grad():
            pgd_outputs = model(pgd_images)
            pgd_preds = pgd_outputs.max(1)[1]
            correct_pgd += pgd_preds.eq(labels).sum().item()

    # Calculate percentages
    acc_clean = 100. * correct_clean / total
    acc_fgsm = 100. * correct_fgsm / total
    acc_pgd = 100. * correct_pgd / total
    
    return acc_clean, acc_fgsm, acc_pgd

if __name__ == "__main__":
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    _, test_loader = get_data_loaders(batch_size=128)
    
    EPSILON = 0.03
    ALPHA = 0.0075
    STEPS = 10

    print("Loading Models...")
    
    # 1. Load Baseline CNN
    baseline = BaselineCNN(num_classes=10).to(DEVICE)
    baseline.load_state_dict(torch.load('weights/baseline_cnn_clean.pth', map_location=DEVICE))
    
    # 2. Load Standard ResNet18
    resnet = get_resnet18_cifar10().to(DEVICE)
    resnet.load_state_dict(torch.load('weights/resnet18_clean.pth', map_location=DEVICE))

    # 3. Load Pure Adversarial ResNet18
    robust_resnet = get_resnet18_cifar10().to(DEVICE)
    robust_resnet.load_state_dict(torch.load('weights/resnet18_adv.pth', map_location=DEVICE))

    # 4. Load Mixed Adversarial ResNet18
    mixed_resnet = get_resnet18_cifar10().to(DEVICE)
    mixed_resnet.load_state_dict(torch.load('weights/resnet18_mixed_adv.pth', map_location=DEVICE))

    print(f"\nRunning Attacks (Epsilon={EPSILON}, Alpha={ALPHA}, Steps={STEPS})...")
    
    print("Evaluating Baseline CNN...")
    base_clean, base_fgsm, base_pgd = evaluate_robustness(baseline, DEVICE, test_loader, EPSILON, ALPHA, STEPS)
    
    print("Evaluating Standard ResNet18...")
    res_clean, res_fgsm, res_pgd = evaluate_robustness(resnet, DEVICE, test_loader, EPSILON, ALPHA, STEPS)

    print("Evaluating Robust ResNet18...")
    rob_clean, rob_fgsm, rob_pgd = evaluate_robustness(robust_resnet, DEVICE, test_loader, EPSILON, ALPHA, STEPS)

    print("Evaluating Mixed Robust ResNet18...")
    mix_clean, mix_fgsm, mix_pgd = evaluate_robustness(mixed_resnet, DEVICE, test_loader, EPSILON, ALPHA, STEPS)

    # Print the Final Deliverable Table
    print("\n### Final Robustness Comparison")
    print("| Model | Clean | FGSM(0.03) | PGD(0.03) |")
    print("| :--- | :--- | :--- | :--- |")
    print(f"| BaselineCNN | {base_clean:.2f}% | {base_fgsm:.2f}% | {base_pgd:.2f}% |")
    print(f"| ResNet18 | {res_clean:.2f}% | {res_fgsm:.2f}% | {res_pgd:.2f}% |")
    print(f"| RobustResNet18 | {rob_clean:.2f}% | {rob_fgsm:.2f}% | {rob_pgd:.2f}% |")
    print(f"| MixedRobustResNet18 | {mix_clean:.2f}% | {mix_fgsm:.2f}% | {mix_pgd:.2f}% |")