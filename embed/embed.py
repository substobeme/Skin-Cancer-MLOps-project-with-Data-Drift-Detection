import torch
import torchvision.models as models
import torchvision.transforms as T
from torchvision.models import MobileNet_V3_Small_Weights
from PIL import Image
import numpy as np
import os

IMG_DIRS = {
    "base": "/shared/images/base",
    "future": "/shared/images/future"
}

OUT_DIR = "/shared/embeddings"
MODEL_PATH = "/shared/models/current.pth"

os.makedirs(OUT_DIR, exist_ok=True)

# -----------------------------
# Build model EXACTLY like retrain
# -----------------------------
weights = MobileNet_V3_Small_Weights.DEFAULT
model = models.mobilenet_v3_small(weights=weights)

# 🔴 match retrain classifier
model.classifier[3] = torch.nn.Linear(
    model.classifier[3].in_features, 7
)

# load trained weights
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))

# remove classifier for embeddings
model.classifier[3] = torch.nn.Identity()
model.eval()

transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

def extract(dir_path):
    embeds = []
    for img_name in os.listdir(dir_path):
        if not img_name.lower().endswith((".jpg", ".png", ".jpeg")):
            continue
        img = Image.open(os.path.join(dir_path, img_name)).convert("RGB")
        x = transform(img).unsqueeze(0)
        with torch.no_grad():
            e = model(x)
        embeds.append(e.squeeze().numpy())
    return np.stack(embeds)

np.save(f"{OUT_DIR}/base_embeds.npy", extract(IMG_DIRS["base"]))
np.save(f"{OUT_DIR}/future_embeds.npy", extract(IMG_DIRS["future"]))

print("Embeddings generated")
