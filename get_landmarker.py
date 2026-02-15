#!/usr/bin/python3
import urllib.request
import os

urllib.request.urlretrieve(
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    os.path.join(os.path.dirname(__file__), "face_landmarker_v2.task"),
)