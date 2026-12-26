"""Small convolutional networks, training and export only. No pretrained dependencies."""

import numpy as np
import torch
from torch import nn


def block(a, b, stride=1):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU()
    )


class Faces(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            block(3, 20),
            block(20, 24, 2),
            block(24, 32),
            block(32, 48, 2),
            block(48, 48),
            block(48, 64, 2),
            block(64, 64),
            nn.AvgPool2d(2),
            nn.Flatten(),
            nn.Linear(256, 28),
        )

    def forward(self, x):
        return self.layers(x)


class Finder(nn.Module):
    def __init__(self):
        super().__init__()
        self.low = nn.Sequential(
            block(3, 16, 2), block(16, 20), block(20, 32, 2), block(32, 32)
        )
        self.high = nn.Sequential(
            block(32, 48, 2),
            block(48, 64),
            block(64, 64),
            block(64, 48),
            nn.Upsample(scale_factor=2, mode="nearest"),
        )
        self.decode = nn.Sequential(
            block(80, 64), block(64, 48), block(48, 48), nn.Conv2d(48, 11, 1)
        )
        with torch.no_grad():
            self.decode[-1].bias[0] = -3.0

    def forward(self, x):
        z = self.low(x)
        return self.decode(torch.cat([z, self.high(z)], 1))


def export(model, path, channels, size):
    import cv2

    net = model.eval().cpu()
    x = torch.randn(2, channels, size, size)
    axes = {0: "batch"}
    if size != 32:
        axes.update({2: "height", 3: "width"})
    # Only ordinary convolutional layers. Read back through the actual deployment runtime.
    torch.onnx.export(
        net,
        x,
        str(path),
        opset_version=17,
        dynamo=False,
        input_names=["pixels"],
        output_names=["scores"],
        dynamic_axes={"pixels": axes},
    )
    runtime = cv2.dnn.readNetFromONNX(str(path))
    runtime.setInput(x.numpy())
    actual = runtime.forward()
    expected = net(x).detach().numpy()
    print("ONNX max error", float(np.max(np.abs(actual - expected))), flush=True)
    np.testing.assert_allclose(actual, expected, atol=0.0005, rtol=0.0005)


def setup(seed):
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
