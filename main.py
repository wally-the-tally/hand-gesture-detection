import os
import matplotlib.pyplot as plt
import cv2 as cv
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms, datasets
from torch.utils.data import DataLoader

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
transform = transforms.Compose([
    # transforms.Grayscale(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# loader = DataLoader(dataset, batch_size=32, shuffle=True)

dataset = datasets.ImageFolder('Gesture Image Pre-Processed Data', transform=transform)
loader = DataLoader(dataset, batch_size=32, shuffle=True)


class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1)
        self.fc1 = nn.Linear(32 * 56 * 56, 128)
        self.fc2 = nn.Linear(128, 37)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = x.view(-1, 32 * 56 * 56)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x
    
# def predict(self):
model = CNN()
print("Loading model...")
model.load_state_dict(torch.load('gesture_cnn.pth'))
model.eval()
img = cv.imread("L_test2.jpg")
grey = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
_, binary = cv.threshold(grey, 0, 255, cv.THRESH_BINARY_INV+cv.THRESH_OTSU)
binary = cv.resize(binary, (224, 224))
binary = cv.cvtColor(binary, cv.COLOR_GRAY2RGB)
binary = binary.astype(np.float32) / 255.0
tensor = torch.tensor(binary, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)
print("Input image shape:", img.shape)
with torch.no_grad():
    output = model(tensor)
prediction = torch.argmax(output, dim=1)
print("Predicted gesture:", dataset.classes[prediction.item()])  
# predict()
# model = CNN()
# model.eval()
# criterion = nn.CrossEntropyLoss()
# optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
# epochs = 3
# print("Starting training...")
# for epoch in range(epochs):
#     running_loss = 0.0
#     for images, labels in loader:
#         optimizer.zero_grad()
#         outputs = model(images)
#         loss = criterion(outputs, labels)
#         loss.backward()
#         optimizer.step()
#         # optimizer.zero_grad()
#         running_loss += loss.item()
#     print(f'Epoch {epoch+1}/{epochs}, Loss: {running_loss / len(loader):.4f}')

# torch.save(model.state_dict(), 'gesture_cnn.pth')
# print("trained model saved as 'gesture_cnn.pth'")