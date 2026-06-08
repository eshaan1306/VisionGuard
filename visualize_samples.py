import os
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import torchvision
from train import get_data_loaders
from models.resnet import get_resnet18_cifar10
from attacks.fgsm import fgsm_attack
from attacks.pgd import pgd_attack

# CIFAR-10 classes for labeling
CLASSES = ('Plane', 'Car', 'Bird', 'Cat', 'Deer', 'Dog', 'Frog', 'Horse', 'Ship', 'Truck')

def unnormalize(tensor):
    # CIFAR10 ToTensor() just scales to [0,1]. If you added mean/std normalization 
    # in your transforms, you would reverse it here.
    return tensor.cpu().detach().permute(1, 2, 0).numpy()

def generate_visual_grid(model, device, test_loader, epsilon=0.03):
    model.eval()
    
    # Grab just one batch of images
    dataiter = iter(test_loader)
    images, labels = next(dataiter)
    images, labels = images[:5].to(device), labels[:5].to(device) # Select first 5 images
    
    loss_fn = nn.CrossEntropyLoss()

    # --- 1. Clean Images ---
    images.requires_grad = True
    clean_outputs = model(images)
    clean_preds = clean_outputs.max(1)[1]
    
    loss = loss_fn(clean_outputs, labels)
    loss.backward()
    data_grad = images.grad.data

    # --- 2. FGSM Attack ---
    fgsm_images = fgsm_attack(images, epsilon, data_grad)
    fgsm_outputs = model(fgsm_images)
    fgsm_preds = fgsm_outputs.max(1)[1]

    # --- 3. PGD Attack ---
    pgd_images = pgd_attack(model, images, labels, epsilon, alpha=0.0075, num_steps=10)
    pgd_outputs = model(pgd_images)
    pgd_preds = pgd_outputs.max(1)[1]

    # --- Plotting ---
    fig, axes = plt.subplots(3, 5, figsize=(15, 10))
    fig.suptitle('Visualizing Adversarial Exploits on Standard ResNet18', fontsize=16, fontweight='bold')

    for i in range(5):
        # Clean Row
        axes[0, i].imshow(unnormalize(images[i]))
        axes[0, i].set_title(f"True: {CLASSES[labels[i]]}\nPred: {CLASSES[clean_preds[i]]}", 
                             color="green" if clean_preds[i]==labels[i] else "red")
        axes[0, i].axis('off')

        # FGSM Row
        axes[1, i].imshow(unnormalize(fgsm_images[i]))
        axes[1, i].set_title(f"FGSM\nPred: {CLASSES[fgsm_preds[i]]}", 
                             color="green" if fgsm_preds[i]==labels[i] else "red")
        axes[1, i].axis('off')

        # PGD Row
        axes[2, i].imshow(unnormalize(pgd_images[i]))
        axes[2, i].set_title(f"PGD\nPred: {CLASSES[pgd_preds[i]]}", 
                             color="green" if pgd_preds[i]==labels[i] else "red")
        axes[2, i].axis('off')

    plt.tight_layout()
    os.makedirs('assets', exist_ok=True)
    plt.savefig('assets/attack_samples.png', dpi=300)
    print("Image grid saved to assets/attack_samples.png")

if __name__ == "__main__":
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    _, test_loader = get_data_loaders(batch_size=128)
    
    # Load the highly vulnerable Standard ResNet18 to show the attack working
    model = get_resnet18_cifar10().to(DEVICE)
    model.load_state_dict(torch.load('weights/resnet18_clean.pth', map_location=DEVICE))
    
    generate_visual_grid(model, DEVICE, test_loader, epsilon=0.03)