import torch
import torch.nn as nn

def pgd_attack(model, images, labels, epsilon, alpha, num_steps):
    """
    Projected Gradient Descent (PGD) Attack
    
    Parameters:
    - model: The PyTorch model to attack.
    - images: Batch of clean images.
    - labels: True labels for the images.
    - epsilon: Maximum perturbation allowed (L-infinity norm bound).
    - alpha: Step size for each iteration.
    - num_steps: Number of iterative steps.
    """
    # 1. Save the original clean images. We need these to ensure our 
    #    final adversarial image doesn't drift outside the epsilon-ball.
    original_images = images.clone().detach()
    
    # 2. Start with the clean images as our base for perturbation
    perturbed_images = images.clone().detach()

    # Standard loss function for classification
    loss_fn = nn.CrossEntropyLoss()

    for _ in range(num_steps):
        # Tell PyTorch to track gradients for the input image
        perturbed_images.requires_grad = True
        
        # Forward pass: see what the model currently thinks of the image
        outputs = model(perturbed_images)
        
        # Calculate loss
        model.zero_grad()
        loss = loss_fn(outputs, labels)
        
        # Backward pass: calculate the gradients
        loss.backward()
        
        # 3. FGSM Step: move the image slightly in the direction of the gradient
        with torch.no_grad(): # Disable tracking for the actual update
            # Calculate the perturbation step
            step = alpha * perturbed_images.grad.sign()
            
            # Apply the step
            adv_images = perturbed_images + step
            
            # 4. The "Projected" part of PGD:
            # Calculate total total deviation from original image
            eta = torch.clamp(adv_images - original_images, min=-epsilon, max=epsilon)
            
            # Apply bounded deviation to original image and ensure valid pixel range [0, 1]
            perturbed_images = torch.clamp(original_images + eta, min=0, max=1).detach()

    return perturbed_images