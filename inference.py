import torch
from torchvision import transforms
from torchvision.models import resnet18, ResNet18_Weights
from PIL import Image
import json
import os
import numpy as np
import cv2

class ECGPredictor:
    def __init__(self, model_path="models/ecg_model.pth", class_map_path="models/class_indices.json", threshold=0.7):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.threshold = threshold

        # Load class mapping
        if not os.path.exists(class_map_path):
            raise FileNotFoundError(f"Class map file not found: {class_map_path}")
        with open(class_map_path, "r") as f:
            class_indices = json.load(f)
        self.idx_to_class = {str(v): k for k, v in class_indices.items()}

        # Preprocessing
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])
        ])

        # Load model
        weights = ResNet18_Weights.DEFAULT
        self.model = resnet18(weights=weights)
        self.model.fc = torch.nn.Linear(self.model.fc.in_features, len(self.idx_to_class))

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        state_dict = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

    def predict_image(self, image_path):
        image = Image.open(image_path).convert("RGB")
        image = self.transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.model(image)
            probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]
            pred_idx = int(probs.argmax())
            pred_class = self.idx_to_class[str(pred_idx)]
            pred_conf = float(probs[pred_idx])

        if pred_conf < self.threshold:
            return "Not an ECG", pred_conf, {self.idx_to_class[str(i)]: float(p) for i, p in enumerate(probs)}

        return pred_class, pred_conf, {self.idx_to_class[str(i)]: float(p) for i, p in enumerate(probs)}

    def generate_gradcam(self, image_path, target_layer="layer4"):
        """Generate Grad-CAM heatmap overlay for a given image"""
        image = Image.open(image_path).convert("RGB")
        input_tensor = self.transform(image).unsqueeze(0).to(self.device)

        gradients = []
        activations = []

        def backward_hook(module, grad_input, grad_output):
            gradients.append(grad_output[0])

        def forward_hook(module, input, output):
            activations.append(output)

        # Hook into the chosen layer (default: layer4 of ResNet18)
        layer = dict([*self.model.named_modules()])[target_layer]
        fwd = layer.register_forward_hook(forward_hook)
        bwd = layer.register_backward_hook(backward_hook)

        # Forward + Backward
        outputs = self.model(input_tensor)
        pred_class = outputs.argmax(dim=1).item()
        score = outputs[:, pred_class]
        self.model.zero_grad()
        score.backward()

        # Compute Grad-CAM
        grads = gradients[0].cpu().numpy()          # shape (1, 512, 7, 7)
        acts = activations[0].cpu().detach().numpy() # shape (1, 512, 7, 7)
        weights = np.mean(grads, axis=(2, 3))[0]     # shape (512,)
        cam = np.sum(weights[:, np.newaxis, np.newaxis] * acts[0], axis=0)  # shape (7,7)

        # Normalize CAM
        cam = np.maximum(cam, 0)
        cam = cv2.resize(cam, (image.size[0], image.size[1]))
        cam = cam - cam.min()
        cam = cam / cam.max()

        # Overlay on image
        heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        img_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        overlay = cv2.addWeighted(img_cv, 0.6, heatmap, 0.4, 0)

        # Remove hooks
        fwd.remove()
        bwd.remove()

        return Image.fromarray(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
