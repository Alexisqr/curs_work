from pathlib import Path
import shutil

import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Device:", device)


data_dir = r"D:\5 курс\2 сим\Курсова\project\filtered_biqa\filtered_dogs_threshold=60"

clean_dir = r"D:\5 курс\2 сим\Курсова\project\filtered_outlier\clean_dogs"

rejected_dir = r"D:\5 курс\2 сим\Курсова\project\rejected_outlier\rejected_outlier_dog"

csv_path = r"D:\5 курс\2 сим\Курсова\project\outlier_scores.csv"


img_size = 128
batch_size = 16
epochs = 10

threshold = 0.03


transform = transforms.Compose([
    transforms.Resize((img_size, img_size)),
    transforms.ToTensor(),
])



dataset = datasets.ImageFolder(
    root=data_dir,
    transform=transform
)

loader = DataLoader(
    dataset,
    batch_size=batch_size,
    shuffle=True
)

print("Classes:", dataset.classes)
print("Images:", len(dataset))



class Autoencoder(nn.Module):

    def __init__(self):
        super().__init__()

        self.encoder = nn.Sequential(

            nn.Conv2d(3, 16, 3, stride=2, padding=1),
            nn.ReLU(),

            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.ReLU(),

            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU()
        )

        self.decoder = nn.Sequential(

            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.ReLU(),

            nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1),
            nn.ReLU(),

            nn.ConvTranspose2d(16, 3, 4, stride=2, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):

        x = self.encoder(x)
        x = self.decoder(x)

        return x


model = Autoencoder().to(device)

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=1e-3
)


print("\nTraining autoencoder...\n")

for epoch in range(epochs):

    total_loss = 0

    for imgs, _ in loader:

        imgs = imgs.to(device)

        outputs = model(imgs)

        loss = criterion(outputs, imgs)

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(loader)

    print(
        f"Epoch {epoch+1}/{epochs} | "
        f"Loss: {avg_loss:.6f}"
    )


print("\nFiltering outliers...\n")

Path(clean_dir).mkdir(
    parents=True,
    exist_ok=True
)

Path(rejected_dir).mkdir(
    parents=True,
    exist_ok=True
)

rows = []

kept = 0
rejected = 0

for img_path, class_id in dataset.samples:

    try:

        img = transform(
            datasets.folder.default_loader(img_path)
        ).unsqueeze(0).to(device)

        with torch.no_grad():

            reconstructed = model(img)

            error = criterion(
                reconstructed,
                img
            ).item()

        class_name = dataset.classes[class_id]

        rows.append({
            "filename": Path(img_path).name,
            "class": class_name,
            "reconstruction_error": error,
            "path": img_path
        })

        print(
            f"{Path(img_path).name} -> "
            f"{error:.5f}"
        )


        if error <= threshold:

            dst_class = Path(clean_dir) / class_name

            dst_class.mkdir(
                parents=True,
                exist_ok=True
            )

            shutil.copy(
                img_path,
                dst_class / Path(img_path).name
            )

            kept += 1


        else:

            reject_class = Path(rejected_dir) / class_name

            reject_class.mkdir(
                parents=True,
                exist_ok=True
            )

            shutil.copy(
                img_path,
                reject_class / Path(img_path).name
            )

            rejected += 1

    except Exception as e:

        print(f"\nERROR: {img_path}")
        print(e)



df = pd.DataFrame(rows)

df = df.sort_values(
    by="reconstruction_error",
    ascending=False
)

df.to_csv(
    csv_path,
    index=False
)


print("\nDone\n")

print(f"Kept images: {kept}")
print(f"Rejected images: {rejected}")

print(f"\nCSV saved to:\n{csv_path}")