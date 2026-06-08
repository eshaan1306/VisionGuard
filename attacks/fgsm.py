import torch

def fgsm_attack(image, epsilon, data_grad):
    # 1. Collect the element-wise sign of the data gradient
    sign_data_grad = data_grad.sign()
    
    # 2. Create the perturbed image by adjusting each pixel of the input image
    perturbed_image = image + epsilon * sign_data_grad
    
    # 3. Clip the values to maintain the valid pixel range [0, 1]
    perturbed_image = torch.clamp(perturbed_image, 0, 1)
    
    # Return the perturbed image
    return perturbed_image