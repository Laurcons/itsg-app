import math
import os
import urllib.request
import warnings

warnings.simplefilter("ignore", UserWarning)

import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from huggingface_hub import hf_hub_download
from torchvision import transforms


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_channels, out_channels, i_downsample=None, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False)
        self.batch_norm1 = nn.BatchNorm2d(out_channels, eps=1e-3, momentum=0.99)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding="same", bias=False)
        self.batch_norm2 = nn.BatchNorm2d(out_channels, eps=1e-3, momentum=0.99)
        self.conv3 = nn.Conv2d(out_channels, out_channels * self.expansion, 1, bias=False)
        self.batch_norm3 = nn.BatchNorm2d(
            out_channels * self.expansion, eps=1e-3, momentum=0.99
        )
        self.relu = nn.ReLU()
        self.i_downsample = i_downsample

    def forward(self, x):
        identity = x.clone()
        x = self.relu(self.batch_norm1(self.conv1(x)))
        x = self.relu(self.batch_norm2(self.conv2(x)))
        x = self.batch_norm3(self.conv3(x))
        if self.i_downsample is not None:
            identity = self.i_downsample(identity)
        return self.relu(x + identity)


class Conv2dSame(nn.Conv2d):
    def calc_same_pad(self, i, k, s, d):
        return max((math.ceil(i / s) - 1) * s + (k - 1) * d + 1 - i, 0)

    def forward(self, x):
        ih, iw = x.size()[-2:]
        pad_h = self.calc_same_pad(ih, self.kernel_size[0], self.stride[0], self.dilation[0])
        pad_w = self.calc_same_pad(iw, self.kernel_size[1], self.stride[1], self.dilation[1])
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, [pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2])
        return F.conv2d(
            x, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups
        )


class ResNet(nn.Module):
    def __init__(self, block, layers, num_classes, num_channels=3):
        super().__init__()
        self.in_channels = 64
        self.conv_layer_s2_same = Conv2dSame(num_channels, 64, 7, stride=2, groups=1, bias=False)
        self.batch_norm1 = nn.BatchNorm2d(64, eps=1e-3, momentum=0.99)
        self.relu = nn.ReLU()
        self.max_pool = nn.MaxPool2d(3, stride=2)
        self.layer1 = self._make_layer(block, layers[0], 64, stride=1)
        self.layer2 = self._make_layer(block, layers[1], 128, stride=2)
        self.layer3 = self._make_layer(block, layers[2], 256, stride=2)
        self.layer4 = self._make_layer(block, layers[3], 512, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc1 = nn.Linear(512 * block.expansion, 512)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.relu(self.batch_norm1(self.conv_layer_s2_same(x)))
        x = self.max_pool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.reshape(x.shape[0], -1)
        x = self.fc1(x)
        x = self.relu1(x)
        x = self.fc2(x)
        return x

    def _make_layer(self, block, blocks, planes, stride=1):
        downsample = None
        if stride != 1 or self.in_channels != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channels, planes * block.expansion, 1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion, eps=1e-3, momentum=0.99),
            )
        layers = [block(self.in_channels, planes, i_downsample=downsample, stride=stride)]
        self.in_channels = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.in_channels, planes))
        return nn.Sequential(*layers)


_backbone_path = hf_hub_download(repo_id="ElenaRyumina/face_emotion_recognition", filename="FER_static_ResNet50_AffectNet.pt")

_model = ResNet(Bottleneck, [3, 4, 6, 3], num_classes=7, num_channels=3)
_model.load_state_dict(torch.load(_backbone_path, map_location="cpu", weights_only=True))
_model.eval()

_LANDMARKER_PATH = os.path.join(os.path.dirname(__file__), "face_landmarker_v2.task")
if not os.path.exists(_LANDMARKER_PATH):
    print("Please download landmarker")
    exit()

DICT_EMO = {
    0: "neutral",
    1: "happiness",
    2: "sadness",
    3: "surprise",
    4: "fear",
    5: "disgust",
    6: "anger",
}

EMOJI_MAP = {
    "happiness": "\U0001f604",  # 😄
    "anger": "\U0001f620",      # 😠
    "fear": "\U0001f628",       # 😨
    "disgust": "\U0001f922",    # 🤢
    "neutral": "\U0001f610",    # 😐
    "surprise": "\U0001f62e",   # 😮
    "sadness": "\U0001f622",    # 😢
}


class _PreprocessInput(nn.Module):
    def forward(self, x):
        x = x.to(torch.float32)
        x = torch.flip(x, dims=(0,))  # RGB → BGR
        x[0] -= 91.4953
        x[1] -= 103.8827
        x[2] -= 131.0912
        return x


_face_transform = transforms.Compose([transforms.PILToTensor(), _PreprocessInput()])

MAX_FACES = 5


def _preprocess_face(img: Image.Image) -> torch.Tensor:
    img = img.resize((224, 224), Image.Resampling.NEAREST)
    return _face_transform(img).unsqueeze(0) # type: ignore


def _get_face_box(face_landmarks, w, h):
    coords = np.array(
        [
            (min(math.floor(lm.x * w), w - 1), min(math.floor(lm.y * h), h - 1))
            for lm in face_landmarks
        ]
    )
    x_min, y_min = coords.min(axis=0)
    x_max, y_max = coords.max(axis=0)
    return max(0, x_min), max(0, y_min), min(w - 1, x_max), min(h - 1, y_max)



def detect_emotions(image_bytes: bytes) -> list[str]:
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return []

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]

    BaseOptions = mp.tasks.BaseOptions
    FaceLandmarker = mp.tasks.vision.FaceLandmarker
    FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode

    options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=_LANDMARKER_PATH),
        running_mode=RunningMode.IMAGE,
        num_faces=MAX_FACES,
        min_face_detection_confidence=0.5,
    )

    with FaceLandmarker.create_from_options(options) as landmarker:
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        results = landmarker.detect(mp_image)

    if not results.face_landmarks:
        return []

    emotions = []
    for landmarks in results.face_landmarks[:MAX_FACES]:
        x1, y1, x2, y2 = _get_face_box(landmarks, w, h)
        face_crop = rgb[y1:y2, x1:x2]
        if face_crop.size == 0:
            continue

        inp = _preprocess_face(Image.fromarray(face_crop))
        with torch.no_grad():
            output = _model(inp)
        probs = torch.softmax(output, dim=-1)
        idx = probs.argmax(dim=-1).item()
        emotions.append(DICT_EMO[int(idx)])

    return emotions


def detect_emotions_all(image_bytes: bytes) -> list[dict[str, float]]:
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return []

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]

    BaseOptions = mp.tasks.BaseOptions
    FaceLandmarker = mp.tasks.vision.FaceLandmarker
    FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode

    options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=_LANDMARKER_PATH),
        running_mode=RunningMode.IMAGE,
        num_faces=MAX_FACES,
        min_face_detection_confidence=0.5,
    )

    with FaceLandmarker.create_from_options(options) as landmarker:
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        results = landmarker.detect(mp_image)

    if not results.face_landmarks:
        return []

    all_scores = []
    for landmarks in results.face_landmarks[:MAX_FACES]:
        x1, y1, x2, y2 = _get_face_box(landmarks, w, h)
        face_crop = rgb[y1:y2, x1:x2]
        if face_crop.size == 0:
            continue

        inp = _preprocess_face(Image.fromarray(face_crop))
        with torch.no_grad():
            output = _model(inp)
        probs = torch.softmax(output, dim=-1).squeeze(0)
        all_scores.append({DICT_EMO[i]: probs[i].item() for i in range(len(DICT_EMO))})

    return all_scores
