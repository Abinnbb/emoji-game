# -*- coding: utf-8 -*-
import cv2
import torch
import torch.nn as nn
import numpy as np
from statistics import mode
from torchvision import models
from torchvision.models import ResNet18_Weights
import time
from torch2trt import torch2trt

# ---------------------- 设备设置 ----------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"当前使用设备: {device}")

# ---------------------- 数据预处理 ----------------------
rgb_mean = [0.485, 0.456, 0.406]
rgb_std  = [0.229, 0.224, 0.225]
#rgb_mean = [0.5,0.5,0.5]
#rgb_std  = [0.5,0.5,0.5]
def preprocess_input(images):
    """
    将图像像素归一化到训练时的均值和标准差
    images: numpy array, shape (N,C,H,W) or (C,H,W)
    """
    images = images / 255.0
    # 如果是4D，batch维度在0
    if images.ndim == 4:
        for i in range(3):
            images[:, i, :, :] = (images[:, i, :, :] - rgb_mean[i]) / rgb_std[i]
    # 如果是3D，C,H,W
    elif images.ndim == 3:
        for i in range(3):
            images[i, :, :] = (images[i, :, :] - rgb_mean[i]) / rgb_std[i]
    return images

# ---------------------- 构建 ResNet18 ----------------------
def build_resnet18(num_classes=7, pretrained=False):
    """ 构建 ResNet18 模型 """
    if pretrained:
        model = models.resnet18(weights=ResNet18_Weights.DEFAULT)
    else:
        model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model

# ---------------------- 加载表情识别模型 ----------------------
classification_model_path = r'work_space/resnet18_1.0_CrossEntropyLoss_20230314084344/model/latest_model_099_94.8100.pth'

emotion_classifier = build_resnet18(num_classes=7)
# 只加载权重，避免 FutureWarning
# state_dict = torch.load(classification_model_path, map_location='cpu', weights_only=True)
state_dict = torch.load(classification_model_path, map_location=device, weights_only=True)
emotion_classifier.load_state_dict(state_dict)
emotion_classifier.eval()
emotion_classifier.to(device)  # ✅ 模型放入 GPU

# ---------------------- TensorRT 加速 ----------------------
print("正在将模型转换为 TensorRT 引擎（FP16 模式）...")
example_input = torch.randn(1, 3, 112, 112).to(device)
emotion_classifier_trt = torch2trt(
    emotion_classifier, [example_input],
    fp16_mode=False,   # 使用半精度加速
    max_workspace_size=1 << 25  # TensorRT 内存限制，可调大
)
print("✅ TensorRT 引擎转换完成。")

# 替换原模型
emotion_classifier = emotion_classifier_trt

# ---------------------- OpenCV DNN 人脸检测 ----------------------
prototxt_path = r"models/deploy.prototxt"
caffemodel_path = r"models/res10_300x300_ssd_iter_140000.caffemodel"
face_net = cv2.dnn.readNetFromCaffe(prototxt_path, caffemodel_path)

def detect_faces_dnn(frame, conf_threshold=0.5):
    """ 使用 OpenCV DNN 检测人脸 """
    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), [104, 117, 123], False, False)
    face_net.setInput(blob)
    detections = face_net.forward()
    faces = []
    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > conf_threshold:
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            x1, y1, x2, y2 = box.astype(int)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)
            faces.append((x1, y1, x2 - x1, y2 - y1))
    return faces

# ---------------------- 参数设置 ----------------------
frame_window = 5
emotion_labels = {0: 'angry', 1: 'disgust', 2: 'fear',
                  3: 'happy', 4: 'neutral', 5: 'sad', 6: 'surprise'}
emotion_window = []

# ---------------------- 摄像头循环 ----------------------
# video_capture = cv2.VideoCapture(0)

# Jetson 上的硬件加速视频流
gst_pipeline = (
    "nvarguscamerasrc ! "
    "video/x-raw(memory:NVMM), width=640, height=480, framerate=30/1 ! "
    "nvvidconv flip-method=0 ! "
    "video/x-raw, format=(string)BGRx ! "
    "videoconvert ! video/x-raw, format=(string)BGR ! appsink"
)
video_capture = cv2.VideoCapture(gst_pipeline, cv2.CAP_GSTREAMER)

font = cv2.FONT_HERSHEY_SIMPLEX
cv2.startWindowThread()
cv2.namedWindow('window_frame', cv2.WINDOW_NORMAL)
cv2.resizeWindow('window_frame', 960, 720)  # 设置窗口大小

# prev_time = time.time()
# fps = 0
prev_time = time.time()
fps_list = []              # 保存最近几帧的FPS
avg_interval = 3.0         # 平均FPS的时间窗口（秒）

while True:
    ret, frame = video_capture.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    faces = detect_faces_dnn(frame)

    for (x, y, w_box, h_box) in faces:
        cv2.rectangle(frame, (x, y), (x + w_box, y + h_box), (84, 255, 159), 2)

        face = rgb_frame[y:y + h_box, x:x + w_box]
        try:
            face = cv2.resize(face, (112, 112))
        except:
            continue

        face = np.transpose(face, (2, 0, 1))
        face = np.expand_dims(face, 0)
        face = preprocess_input(face)
        face_tensor = torch.from_numpy(face).float().to(device)  # ✅ 输入也放入 GPU

        with torch.no_grad():
            logits = emotion_classifier(face_tensor)
            emotion_arg = int(torch.argmax(logits, dim=1).item())

        emotion = emotion_labels[emotion_arg]
        emotion_window.append(emotion)
        if len(emotion_window) > frame_window:
            emotion_window.pop(0)

        try:
            emotion_mode = mode(emotion_window)
        except:
            emotion_mode = emotion

        cv2.putText(frame, emotion_mode, (x, y - 20),
                    font, 0.8, (0, 0, 255), 2, cv2.LINE_AA)

    # ---------------------- 计算并显示 FPS ----------------------
    # curr_time = time.time()
    # fps = 1.0 / (curr_time - prev_time)
    # prev_time = curr_time
    # cv2.putText(frame, f'FPS: {fps:.1f}', (10, 30),
    #             font, 1, (0, 255, 0), 2, cv2.LINE_AA)

    curr_time = time.time()
    fps = 1.0 / (curr_time - prev_time + 1e-6)
    prev_time = curr_time

    # --- 保存最近几秒的FPS ---
    fps_list.append((curr_time, fps))
    # 移除超过 avg_interval 秒的旧帧
    fps_list = [(t, f) for (t, f) in fps_list if curr_time - t <= avg_interval]

    # 计算平均FPS
    if fps_list:
        avg_fps = sum(f for _, f in fps_list) / len(fps_list)
    else:
        avg_fps = fps

    # --- 显示即时和平均FPS ---
    cv2.putText(frame, f'FPS: {fps:.1f} (avg {avg_fps:.1f})', (10, 30),
                font, 1, (0, 255, 0), 2, cv2.LINE_AA)


    cv2.imshow('window_frame', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video_capture.release()
cv2.destroyAllWindows()
