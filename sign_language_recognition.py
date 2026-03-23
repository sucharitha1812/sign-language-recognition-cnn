import os
import zipfile
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as data
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from tqdm import tqdm
from PIL import Image
from collections import Counter
import random
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

# Define paths
zip_path = "/content/signlanguage_data.zip"  # Update if necessary
extract_path = "/content/sign_mnist"
# Extract ZIP file
with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall(extract_path)
print("\n✅ Dataset extracted successfully!")
print("Extracted files:", os.listdir(extract_path))  # Check extracted files

# Define CSV paths
train_csv_path = f"{extract_path}/sign_mnist_train.csv"
test_csv_path = f"{extract_path}/sign_mnist_test.csv"

# Load datasets
train_df = pd.read_csv(train_csv_path)
test_df = pd.read_csv(test_csv_path)

# Check data
print("\n📊 Train Data Sample:")
print(train_df.head())
print("Shape:", train_df.shape)

print("\n📊 Test Data Sample:")
print(test_df.head())
print("Shape:", test_df.shape)

# Extract labels and images
train_labels = train_df['label'].values
test_labels = test_df['label'].values

train_images = train_df.iloc[:, 1:].values.reshape(-1, 1, 28, 28).astype(np.float32) / 255.0
test_images = test_df.iloc[:, 1:].values.reshape(-1, 1, 28, 28).astype(np.float32) / 255.0

# Verify shape
print("\n🖼 Train Images Shape:", train_images.shape)
print("🖼 Test Images Shape:", test_images.shape)

#Display Hand Signs

# Custom remapping for display purposes
custom_label_mapping = {}

# Letters excluding 'J'
letters = list("ABCDEFGHIKLMNOPQRSTUVWXY")

# Map dataset labels to new sequential numbers and letters
for i, dataset_label in enumerate(sorted(train_df['label'].unique())):
    custom_label_mapping[dataset_label] = f"{i} ({letters[i]})"

# Now display one sample per label with remapped labels
fig, axes = plt.subplots(4, 6, figsize=(12, 8))
axes = axes.ravel()

for i, dataset_label in enumerate(sorted(train_df['label'].unique())):
    sample = train_df[train_df['label'] == dataset_label].iloc[0, 1:].values.reshape(28, 28)
    axes[i].imshow(sample, cmap='gray')
    axes[i].set_title(f"Label: {custom_label_mapping[dataset_label]}")
    axes[i].axis("off")

plt.tight_layout()
plt.show()

# Define Custom Dataset
class SignLanguageDataset(Dataset):
    def __init__(self, csv_file, transform=None):
        self.data = pd.read_csv(os.path.join(extract_path, csv_file))
        self.labels = self.data.iloc[:, 0].values
        self.labels[self.labels == 24] = 23  # Fix incorrect label (24 → 23)
        self.images = self.data.iloc[:, 1:].values.reshape(-1, 28, 28).astype(np.uint8)
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        image = Image.fromarray(self.images[idx])
        label = self.labels[idx]
        if self.transform:
            image = self.transform(image)
        return image, label

# Define Image Transformations
transform = transforms.Compose([
    transforms.RandomRotation(10),
    transforms.RandomAffine(0, translate=(0.1, 0.1)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# Load Dataset
train_dataset = SignLanguageDataset("sign_mnist_train.csv", transform=transform)
test_dataset = SignLanguageDataset("sign_mnist_test.csv", transform=transform)

# Check Unique Labels
print("✅ Unique Train Labels:", np.unique([label for _, label in train_dataset]))
print("✅ Unique Test Labels:", np.unique([label for _, label in test_dataset]))

# Create DataLoaders
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
print("✅ Dataset successfully loaded into DataLoader!")

# Define CNN Model
class CNN(nn.Module):
    def __init__(self, num_classes=24):
        super(CNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(32),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(64),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(128),
            nn.MaxPool2d(2, 2),
        )
        self.fc = nn.Sequential(
            nn.Linear(128 * 3 * 3, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CNN(num_classes=24).to(device)

print("✅ Model initialized successfully!")
print(model)

# Define Loss and Optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
print("✅ Loss function and optimizer set!")

# Training Loop
num_epochs = 10
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0

    for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}"):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    print(f"🔹 Epoch [{epoch+1}/{num_epochs}], Loss: {running_loss/len(train_loader):.4f}")

print("🔥 Training complete!")

from sklearn.metrics import confusion_matrix, classification_report
# Evaluate Model
model.eval()
y_true = []
y_pred = []
correct = 0
total = 0
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        y_true.extend(labels.cpu().numpy())
        y_pred.extend(predicted.cpu().numpy())
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
# Compute Accuracy
accuracy = 100 * correct / total
print(f"🎯 Test Accuracy: {accuracy:.2f}%")

# Compute confusion matrix
cm = confusion_matrix(y_true, y_pred)
# Define label mapping
labels = [
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "K",
    "L", "M", "N", "O", "P", "Q", "R", "S", "T", "U",
    "V", "W", "X", "Y"
]  # Ensuring all 24 classes are included
# Plot confusion matrix
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
# Set axis labels
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix")
plt.show()


# Classification Report
print("\n🔍 Classification Report:\n")
print(classification_report(y_true, y_pred))

import matplotlib.pyplot as plt
import random
import torch
import numpy as np

# ✅ Use the same label mapping from dataset visualization
custom_label_mapping = {}
letters = list("ABCDEFGHIKLMNOPQRSTUVWXY")  # Skipping 'J'
for i, dataset_label in enumerate(sorted(train_df['label'].unique())):
    custom_label_mapping[dataset_label] = f"{i} ({letters[i]})"
# ✅ Collect correctly classified images
correct_images = []
correct_labels = []
correct_preds = []
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        for img, true_label, pred_label in zip(images, labels, predicted):
            if true_label == pred_label:
                correct_images.append(img.cpu().numpy())  # Convert to NumPy
                correct_labels.append(true_label.item())  # Store number labels
                correct_preds.append(pred_label.item())  # Store number labels
# ✅ Display correctly classified images with maximum clarity
num_images = 10
fig, axes = plt.subplots(2, 5, figsize=(12, 6))  # Larger size for better quality
plt.subplots_adjust(hspace=0.4, wspace=0.4)  # Proper spacing
axes = axes.flatten()
for i in range(num_images):
    idx = random.randint(0, len(correct_images) - 1)
    image = correct_images[idx].squeeze()  # Remove extra dimensions
    # ✅ FINAL FIX: Proper Normalization & Scaling for Sharpness
    image = (image - image.min()) / (image.max() - image.min())  # Normalize 0-1
    image = (image * 255).astype(np.uint8)  # Convert to 8-bit grayscale
    # ✅ Remove Extra Padding (Ensures Uniform Borders)
    image = np.clip(image, 0, 255)  # Keep values within 0-255 range
    pred_label_num = correct_preds[idx]
    true_label_num = correct_labels[idx]
    pred_label = custom_label_mapping[pred_label_num]
    true_label = custom_label_mapping[true_label_num]
    # ✅ Apply nearest neighbor interpolation for SHARPNESS (removes blurriness)
    axes[i].imshow(image, cmap='gray', interpolation='nearest')  # 'nearest' for sharp edges
    axes[i].set_title(f"Pred: {pred_label}\nActual: {true_label}",
                      fontsize=12, color="green", fontweight='bold')
    axes[i].axis('off')

fig.suptitle("Correctly Classified Sign Language Images", fontsize=16, fontweight='bold')
plt.show()