import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms, datasets
import sys

# =====================
# Load classes automatically
# =====================
dataset = datasets.ImageFolder("data/train")
classes = dataset.classes
num_classes = len(classes)

# =====================
# Model (same as train.py)
# =====================
class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.fc = nn.Sequential(
            nn.Linear(32 * 8 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

# =====================
# Load model
# =====================
model = Net()
model.load_state_dict(torch.load("model.pth", map_location="cpu"))
model.eval()

# =====================
# Image preprocessing
# =====================
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor()
])

# =====================
# Input check
# =====================
if len(sys.argv) < 2:
    print("Usage: python predict.py <image_path>")
    sys.exit()

img_path = sys.argv[1]

# =====================
# Load image
# =====================
image = Image.open(img_path).convert("RGB")
image = transform(image).unsqueeze(0)

# =====================
# Prediction
# =====================
with torch.no_grad():
    output = model(image)
    probabilities = torch.softmax(output, dim=1)
    _, predicted = torch.max(output, 1)

# =====================
# Output
# =====================
print("Prediction:", classes[predicted.item()])
print("\nTop 3 Predictions:")

top3 = torch.topk(probabilities, 3)

for i in range(3):
    idx = top3.indices[0][i].item()
    prob = top3.values[0][i].item()
    print(f"{classes[idx]}: {prob*100:.2f}%")
