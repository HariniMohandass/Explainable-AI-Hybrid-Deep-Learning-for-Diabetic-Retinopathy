import torch
import torch.nn as nn
import cv2
import numpy as np
import matplotlib.pyplot as plt
from torchvision import transforms
import timm
import os

MODEL_PATH = r'D:\DR_Project\HYBRID\outputsreview\MultiClass_model.pth'
IMAGE_PATH = r'D:\DR_Project\HYBRID\test.jpg'

model = timm.create_model('efficientnet_b3', pretrained=False, num_classes=5)

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")

state_dict = torch.load(MODEL_PATH, map_location='cpu')
new_state_dict = {}
for k, v in state_dict.items():
    name = k.replace('backbone.', '') if k.startswith('backbone.') else k
    new_state_dict[name] = v

model.load_state_dict(new_state_dict, strict=False)
model.eval()
print("Model loaded successfully!")

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate_heatmap(self, input_tensor, class_idx):
        output = self.model(input_tensor)
        self.model.zero_grad()
        loss = output[0, class_idx]
        loss.backward()

        pooled_gradients = torch.mean(self.gradients, dim=[0, 2, 3])
        for i in range(self.activations.shape[1]):
            self.activations[:, i, :, :] *= pooled_gradients[i]

        heatmap = torch.mean(self.activations, dim=1).squeeze()
        heatmap = np.maximum(heatmap.detach().cpu().numpy(), 0)
        heatmap /= (np.max(heatmap) + 1e-8)
        return heatmap

def visualize_xai(img_path, heatmap, save_path='tumor_highlight.png'):
    img = cv2.imread(img_path)
    if img is None:
        print(f"Error: Could not read image at {img_path}")
        return

    display_size = (800, 800)
    img_resized = cv2.resize(img, display_size)
    heatmap_resized = cv2.resize(heatmap, display_size)

    heatmap_color = np.uint8(255 * heatmap_resized)
    heatmap_color = cv2.applyColorMap(heatmap_color, cv2.COLORMAP_JET)

    result = cv2.addWeighted(img_resized, 0.6, heatmap_color, 0.4, 0)

    plt.figure(figsize=(10, 10))
    plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
    plt.title("Exact Tumor Marking (Grad-CAM XAI)")
    plt.axis('off')
    plt.show()
    cv2.imwrite(save_path, result)

target_layer = model.conv_head
cam = GradCAM(model, target_layer)

preprocess = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((300, 300)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

if os.path.exists(IMAGE_PATH):
    img_bgr = cv2.imread(IMAGE_PATH)
    input_tensor = preprocess(img_bgr).unsqueeze(0)

    with torch.no_grad():
        output = model(input_tensor)
        idx = torch.argmax(output).item()

    heatmap = cam.generate_heatmap(input_tensor, class_idx=idx)
    visualize_xai(IMAGE_PATH, heatmap)
    print(f"XAI generated for detected class {idx}")
else:
    print(f"Image not found at {IMAGE_PATH}")