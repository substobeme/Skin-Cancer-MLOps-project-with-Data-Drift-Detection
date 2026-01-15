import json, torch, shutil, os, time
import torchvision.models as models
import torchvision.transforms as T
from torch import nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image

FLAG = "/shared/drift.json"
MODEL_DIR = "/shared/models"
FUTURE_IMG_DIR = "/shared/images/future"

# ---- wait for drift.json ----
while True:
    try:
        with open(FLAG) as f:
            decision = json.load(f)
        break
    except Exception:
        print("Waiting for valid drift.json...")
        time.sleep(2)

if not decision["retrain"]:
    print("No retraining required")
    exit()

print("Retraining on future data")

class HAMDataset(Dataset):
    def __init__(self, root, transform):
        self.files = [
            os.path.join(root, f)
            for f in os.listdir(root)
            if f.lower().endswith((".jpg",".png",".jpeg"))
        ]
        self.transform = transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img = Image.open(self.files[idx]).convert("RGB")
        return self.transform(img), 0

transform = T.Compose([
    T.Resize((224,224)),
    T.ToTensor()
])

loader = DataLoader(
    HAMDataset(FUTURE_IMG_DIR, transform),
    batch_size=32,
    shuffle=True
)

model = models.mobilenet_v3_small(pretrained=True)
model.classifier[3] = nn.Linear(model.classifier[3].in_features, 7)
model.train()

opt = torch.optim.Adam(model.parameters(), lr=1e-4)
loss_fn = nn.CrossEntropyLoss()

for _ in range(5):
    for x,y in loader:
        opt.zero_grad()
        loss_fn(model(x), y).backward()
        opt.step()

os.makedirs(MODEL_DIR, exist_ok=True)

cur = f"{MODEL_DIR}/current.pth"
prev = f"{MODEL_DIR}/previous.pth"
if os.path.exists(cur):
    shutil.move(cur, prev)

torch.save(model.state_dict(), cur)
print("Model retrained")

