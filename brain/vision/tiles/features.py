"""Image-only operations shared by training and offline inference. Channels use OpenCV BGR."""

import cv2
import numpy as np

SIDE = 32
CORNERS = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]) * (SIDE - 1)
CODES = [s + str(n) for s in "WBT" for n in range(1, 10)]


def rectify(im, q):
    h = cv2.getPerspectiveTransform(np.float32(q), CORNERS)
    return cv2.warpPerspective(im, h, (SIDE, SIDE), borderMode=cv2.BORDER_REPLICATE)


def normalize(crops):
    # White balance from the patch, retain colour differences between red and blue ink.
    x = np.asarray(crops, dtype=np.float32)
    mean = x[:, 4:-4, 4:-4].mean(axis=(1, 2), keepdims=True)
    x -= mean
    x /= np.maximum(12, x[:, 4:-4, 4:-4].std(axis=(1, 2, 3), keepdims=True))
    return np.ascontiguousarray(x.clip(-3, 3).transpose(0, 3, 1, 2))
