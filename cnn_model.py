import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from io import BytesIO

class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 8, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(8, 16, 3, padding=1)
        self.fc1 = nn.Linear(16 * 8 * 8, 10)  # 10 CIFAR-10 classes (not used now)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 16 * 8 * 8)
        x = self.fc1(x)
        return x

def tensor_to_image(tensor, idx=0):
    """Convert feature map tensor to image (use selected channel)."""
    tensor = tensor.detach().cpu().numpy()
    tensor = tensor[0, idx, :, :]  # first batch, chosen channel
    plt.imshow(tensor, cmap="viridis")
    plt.axis("off")
    plt.tight_layout()

    buf = BytesIO()
    plt.savefig(buf, format="png")
    buf.seek(0)
    plt.close()
    return Image.open(buf)

def get_layer_outputs(model, x):
    """Return intermediate outputs without prediction."""
    outputs = []
    with torch.no_grad():
        # Conv1 + ReLU
        conv1_out = F.relu(model.conv1(x))
        outputs.append(("Convolution Layer 1 + ReLU", conv1_out))

        # MaxPool1
        pool1_out = model.pool(conv1_out)
        outputs.append(("MaxPooling 1", pool1_out))

        # Conv2 + ReLU
        conv2_out = F.relu(model.conv2(pool1_out))
        outputs.append(("Convolution Layer 2 + ReLU", conv2_out))

        # MaxPool2
        pool2_out = model.pool(conv2_out)
        outputs.append(("MaxPooling 2", pool2_out))

    return outputs
