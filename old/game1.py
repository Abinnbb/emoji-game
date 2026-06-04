# emotion_game_camera.py
# -*- coding: utf-8 -*-
import os
import random
import time
import cv2
import torch
import torch.nn as nn
import numpy as np
from statistics import mode
from torchvision import models
from torchvision.models import ResNet18_Weights

# ---------------------- 模型预处理 ----------------------
rgb_mean = [0.485, 0.456, 0.406]
rgb_std = [0.229, 0.224, 0.225]


def preprocess_input(images):
    images = images / 255.0
    if images.ndim == 4:  # N,C,H,W
        for i in range(3):
            images[:, i] = (images[:, i] - rgb_mean[i]) / rgb_std[i]
    elif images.ndim == 3:  # C,H,W
        for i in range(3):
            images[i] = (images[i] - rgb_mean[i]) / rgb_std[i]
    return images


def build_resnet18(num_classes=7, pretrained=False):
    model = models.resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


# ---------------------- 加载表情识别模型 ----------------------
classification_model_path = r'work_space/resnet18_1.0_CrossEntropyLoss_20230314084344/model/latest_model_099_94.8100.pth'
emotion_classifier = build_resnet18(num_classes=7)
state_dict = torch.load(classification_model_path, map_location='cpu', weights_only=True)
emotion_classifier.load_state_dict(state_dict)
emotion_classifier.eval()

# ---------------------- OpenCV DNN 人脸检测 ----------------------
prototxt_path = r"models/deploy.prototxt"
caffemodel_path = r"models/res10_300x300_ssd_iter_140000.caffemodel"
face_net = cv2.dnn.readNetFromCaffe(prototxt_path, caffemodel_path)


def detect_faces_dnn(frame, conf_threshold=0.5):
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


# ---------------------- 参数与标签 ----------------------
emotion_labels = {0: 'angry', 1: 'disgust', 2: 'fear', 3: 'happy', 4: 'neutral', 5: 'sad', 6: 'surprise'}
font = cv2.FONT_HERSHEY_SIMPLEX
dataset_dir = r'dataset'  # 存放 angry.png、happy.png 等图片的文件夹

# ---------------------- 加载背景图片 ----------------------
background_img_path = r'img_game1.png'
background_img = cv2.imread(background_img_path)

# ---------------------- 摄像头初始化 ----------------------
video_capture = cv2.VideoCapture(0)  # 0或1按实际摄像头调整
cv2.namedWindow('Emotion Game', cv2.WINDOW_NORMAL)
cv2.resizeWindow('Emotion Game', 1920, 1080)

# 获取屏幕尺寸
ret, frame = video_capture.read()
if ret:
    screen_height, screen_width = frame.shape[:2]
else:
    # 默认尺寸
    screen_width, screen_height = 1920, 1080

# 调整背景图片尺寸以匹配窗口
if background_img is not None:
    background_img = cv2.resize(background_img, (screen_width, screen_height))
else:
    # 如果背景图片加载失败，创建白色背景
    background_img = np.ones((screen_height, screen_width, 3), dtype=np.uint8) * 255

# ---------------------- 初始界面 ----------------------
round_id = 1
max_rounds = 5


def create_circular_mask(shape, center=None, radius=None):
    """创建圆形遮罩"""
    h, w = shape[:2]
    if center is None:
        center = (w // 2, h // 2)
    if radius is None:
        radius = min(center[0], center[1], w - center[0], h - center[1])

    Y, X = np.ogrid[:h, :w]
    dist_from_center = np.sqrt((X - center[0]) ** 2 + (Y - center[1]) ** 2)

    mask = dist_from_center <= radius
    return mask


def process_emotion_image(image):
    """处理表情图片，创建透明背景"""
    # 将图片转换为RGBA格式
    if image.shape[2] == 3:
        image_rgba = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
    else:
        image_rgba = image.copy()

    # 创建圆形遮罩
    h, w = image_rgba.shape[:2]
    mask = create_circular_mask((h, w), radius=min(h, w) // 2 - 5)  # 稍微小一点避免边缘问题

    # 将圆形外的区域设为完全透明
    image_rgba[~mask] = [0, 0, 0, 0]

    return image_rgba


def overlay_transparent(background, overlay, x, y):
    """将透明图片叠加到背景上"""
    bg = background.copy()

    # 确保坐标在有效范围内
    h, w = overlay.shape[:2]
    bh, bw = bg.shape[:2]

    # 计算实际可叠加的区域
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(bw, x + w)
    y2 = min(bh, y + h)

    # 如果坐标超出背景范围，调整叠加图片的对应区域
    if x1 >= x2 or y1 >= y2:
        return bg

    # 计算叠加图片中对应的区域
    ox1 = max(0, -x)
    oy1 = max(0, -y)
    ox2 = ox1 + (x2 - x1)
    oy2 = oy1 + (y2 - y1)

    # 提取叠加图片的alpha通道
    if overlay.shape[2] == 4:
        overlay_img = overlay[oy1:oy2, ox1:ox2]
        alpha = overlay_img[:, :, 3:4] / 255.0
        overlay_rgb = overlay_img[:, :, :3]
    else:
        overlay_img = overlay[oy1:oy2, ox1:ox2]
        alpha = np.ones(overlay_img.shape[:2] + (1,), dtype=np.float32)
        overlay_rgb = overlay_img

    # 混合图片
    bg_roi = bg[y1:y2, x1:x2]
    bg[y1:y2, x1:x2] = (bg_roi * (1 - alpha) + overlay_rgb * alpha).astype(np.uint8)

    return bg


def rotate_image_transparent(image, angle):
    """旋转透明图片"""
    if image.shape[2] == 4:
        # 分离颜色和alpha通道
        bgr = image[:, :, :3]
        alpha = image[:, :, 3]

        # 分别旋转
        h, w = bgr.shape[:2]
        center = (w // 2, h // 2)
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

        # 计算新的边界尺寸
        cos_val = np.abs(rotation_matrix[0, 0])
        sin_val = np.abs(rotation_matrix[0, 1])
        new_w = int((h * sin_val) + (w * cos_val))
        new_h = int((h * cos_val) + (w * sin_val))

        # 调整旋转矩阵
        rotation_matrix[0, 2] += (new_w - w) / 2
        rotation_matrix[1, 2] += (new_h - h) / 2

        # 旋转BGR和alpha通道，使用透明边框
        rotated_bgr = cv2.warpAffine(bgr, rotation_matrix, (new_w, new_h),
                                     flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT,
                                     borderValue=(0, 0, 0))
        rotated_alpha = cv2.warpAffine(alpha, rotation_matrix, (new_w, new_h),
                                       flags=cv2.INTER_LINEAR,
                                       borderMode=cv2.BORDER_CONSTANT,
                                       borderValue=0)

        # 合并通道
        rotated_image = np.zeros((new_h, new_w, 4), dtype=np.uint8)
        rotated_image[:, :, :3] = rotated_bgr
        rotated_image[:, :, 3] = rotated_alpha

        # 调整回原始尺寸
        result = cv2.resize(rotated_image, (w, h))
        return result
    else:
        # 如果不是透明图片，使用原来的方法
        return rotate_image_with_white_bg(image, angle)


def rotate_image_with_white_bg(image, angle):
    """旋转图片并保持白色背景（用于非透明图片）"""
    # 获取图像尺寸
    height, width = image.shape[:2]

    # 计算旋转中心
    center = (width // 2, height // 2)

    # 计算旋转矩阵
    rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

    # 计算旋转后的图像尺寸
    cos_val = np.abs(rotation_matrix[0, 0])
    sin_val = np.abs(rotation_matrix[0, 1])
    new_width = int((height * sin_val) + (width * cos_val))
    new_height = int((height * cos_val) + (width * sin_val))

    # 调整旋转矩阵以考虑平移
    rotation_matrix[0, 2] += (new_width / 2) - center[0]
    rotation_matrix[1, 2] += (new_height / 2) - center[1]

    # 创建一个白色背景
    white_bg = np.ones((new_height, new_width, 3), dtype=np.uint8) * 255

    # 应用旋转，使用白色作为边框颜色
    rotated = cv2.warpAffine(image, rotation_matrix, (new_width, new_height),
                             borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))

    # 将旋转后的图像放到白色背景上
    white_bg = rotated

    # 调整回原始尺寸
    result = cv2.resize(white_bg, (width, height))

    return result


# 加载所有表情图片并处理为透明背景
emotion_images = {}
for emotion in emotion_labels.values():
    img_path = os.path.join(dataset_dir, f"{emotion}.png")
    emotion_img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)  # 保持原始通道数

    if emotion_img is not None:
        # 处理为透明背景
        emotion_img_processed = process_emotion_image(emotion_img)
        emotion_images[emotion] = cv2.resize(emotion_img_processed, (200, 200))

while round_id <= max_rounds:
    max_round_time = max_rounds - round_id + 5
    frame_window = 5
    emotion_window = []

    target_emotion = random.choice(list(emotion_labels.values()))
    target_img = emotion_images.get(target_emotion, None)
    if target_img is None:
        print(f"未找到目标表情图片: {target_emotion}")
        break

    # ---------------------- 倒计时界面 ----------------------
    countdown_secs = 4
    start_time = time.time()

    # 定义中间上方人脸框的位置和大小
    face_box_width = 150
    face_box_height = 200
    face_box_x = (screen_width - face_box_width) // 2  # 水平居中
    face_box_y = 10  # 距离顶部50像素
    emotion_y = (screen_height - 200) // 2   # 向下移动100像素

    while True:
        ret, frame = video_capture.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)

        # 使用背景图片
        display_frame = background_img.copy()

        # 在左侧显示目标表情（使用透明叠加）
        target_x = screen_width // 2 - 100
        emotion_y = (screen_height - 200) // 2 + 100
        if target_img is not None:
            display_frame = overlay_transparent(display_frame, target_img, target_x, emotion_y)

        # 在中间上方绘制固定的人脸框
        cv2.rectangle(display_frame,
                      (face_box_x, face_box_y),
                      (face_box_x + face_box_width, face_box_y + face_box_height),
                      (0, 0, 0), 2)  # 黑色边框

        # 检测人脸并显示在中间上方框内
        faces = detect_faces_dnn(frame)

        # 选择最大的人脸（面积最大）
        main_face = None
        max_area = 0
        for (x, y, w_box, h_box) in faces:
            area = w_box * h_box
            if area > max_area:
                max_area = area
                main_face = (x, y, w_box, h_box)

        # 处理主要人脸
        if main_face:
            x, y, w_box, h_box = main_face

            # 提取人脸区域并调整大小以适应中间上方固定框
            face_roi = frame[y:y + h_box, x:x + w_box]
            if face_roi.size > 0:
                # 计算缩放比例，保持宽高比
                h_ratio = face_box_height / h_box
                w_ratio = face_box_width / w_box
                ratio = min(h_ratio, w_ratio)

                new_h = int(h_box * h_ratio)
                new_w = int(w_box * w_ratio)

                # 调整人脸大小
                face_resized = cv2.resize(face_roi, (new_w, new_h))

                # 计算居中位置
                y_offset = (face_box_height - new_h) // 2
                x_offset = (face_box_width - new_w) // 2

                # 将调整后的人脸放入中间上方固定框
                display_frame[face_box_y + y_offset:face_box_y + y_offset + new_h,
                face_box_x + x_offset:face_box_x + x_offset + new_w] = face_resized

        # 计算倒计时
        elapsed = time.time() - start_time
        remain = countdown_secs - int(elapsed)

        if remain <= 0:
            break

        # 显示倒计时
        cv2.putText(display_frame, str(remain),
                    (screen_width // 2 - 30, screen_height // 3),
                    font, 2, (0, 0, 0), 6, cv2.LINE_AA)

        cv2.imshow("Emotion Game", display_frame)

        # 每 30 ms 刷新一次，可随时按 q 退出
        if cv2.waitKey(30) & 0xFF == ord("q"):
            round_id = None
            break

    if round_id is None:
        break

    # ---------------------- 游戏进行界面 ----------------------
    round_start_time = time.time()
    correct = False
    success_animation_complete = False

    # 定义表情位置
    target_x = 50  # 左侧目标表情位置
    predicted_x = screen_width - 250  # 右侧预测表情位置
    emotion_y = (screen_height - 200) // 2 + 100  # 向下移动100像素

    while not correct or not success_animation_complete:
        ret, frame = video_capture.read()
        if not ret:
            print("摄像头读取失败")
            break

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # 使用背景图片
        display_frame = background_img.copy()

        # 在左侧显示目标表情（使用透明叠加）
        if target_img is not None:
            display_frame = overlay_transparent(display_frame, target_img, target_x, emotion_y)

        # 在中间上方绘制固定的人脸框
        cv2.rectangle(display_frame,
                      (face_box_x, face_box_y),
                      (face_box_x + face_box_width, face_box_y + face_box_height),
                      (0, 0, 0), 2)  # 黑色边框

        # 检测人脸
        faces = detect_faces_dnn(frame)

        # 选择最大的人脸（面积最大）
        main_face = None
        max_area = 0
        for (x, y, w_box, h_box) in faces:
            area = w_box * h_box
            if area > max_area:
                max_area = area
                main_face = (x, y, w_box, h_box)

        # 处理主要人脸 - 在动画期间也继续处理人脸
        current_emotion = None
        if main_face and (not correct or success_animation_complete):
            x, y, w_box, h_box = main_face

            # 提取人脸区域并调整大小以适应中间上方固定框
            face_roi = frame[y:y + h_box, x:x + w_box]
            if face_roi.size > 0:
                # 计算缩放比例，保持宽高比
                h_ratio = face_box_height / h_box
                w_ratio = face_box_width / w_box
                ratio = min(h_ratio, w_ratio)

                new_h = int(h_box * h_ratio)
                new_w = int(w_box * w_ratio)

                # 调整人脸大小
                face_resized = cv2.resize(face_roi, (new_w, new_h))

                # 计算居中位置
                y_offset = (face_box_height - new_h) // 2
                x_offset = (face_box_width - new_w) // 2

                # 将调整后的人脸放入中间上方固定框
                display_frame[face_box_y + y_offset:face_box_y + y_offset + new_h,
                face_box_x + x_offset:face_box_x + x_offset + new_w] = face_resized

            # 只有在未完成时才进行表情识别
            if not correct:
                # 进行表情识别
                face = rgb_frame[y:y + h_box, x:x + w_box]
                if face.size > 0:
                    face = cv2.resize(face, (112, 112))
                    face = np.transpose(face, (2, 0, 1))[None]
                    face = preprocess_input(face)
                    face_tensor = torch.from_numpy(face).float()

                    with torch.no_grad():
                        logits = emotion_classifier(face_tensor)
                        pred_idx = int(torch.argmax(logits, dim=1).item())

                    emotion = emotion_labels[pred_idx]
                    emotion_window.append(emotion)
                    if len(emotion_window) > frame_window:
                        emotion_window.pop(0)

                    try:
                        emotion_mode = mode(emotion_window)
                    except:
                        emotion_mode = emotion

                    current_emotion = emotion_mode

                    # 显示当前检测到的表情（使用透明叠加）
                    predicted_img = emotion_images.get(emotion_mode, None)
                    if predicted_img is not None:
                        display_frame = overlay_transparent(display_frame, predicted_img, predicted_x, emotion_y)

                    if emotion_mode == target_emotion and not correct:
                        correct = True
                        success_start_time = time.time()

        # 如果没有检测到人脸，在中间上方固定框内显示提示
        elif not correct:
            no_face_msg = "No Face"
            text_size = cv2.getTextSize(no_face_msg, font, 0.6, 1)[0]
            text_x = face_box_x + (face_box_width - text_size[0]) // 2
            text_y = face_box_y + face_box_height // 2
            cv2.putText(display_frame, no_face_msg,
                        (text_x, text_y), font, 0.6, (0, 0, 255), 1, cv2.LINE_AA)

        # 如果正确完成本轮，执行动画
        if correct:
            # 执行动画
            elapsed_animation_time = time.time() - success_start_time
            animation_duration = 2.0  # 动画持续2秒

            if elapsed_animation_time < animation_duration:
                # 计算动画进度 (0到1)
                progress = min(elapsed_animation_time / animation_duration, 1.0)

                # 计算旋转角度 (0到360度)
                rotation_angle = progress * 360

                # 计算移动距离
                start_x = predicted_x
                end_x = target_x
                current_x = int(start_x + (end_x - start_x) * progress)

                # 获取预测表情图片
                predicted_img = emotion_images.get(target_emotion, None)
                if predicted_img is not None:
                    # 使用新的旋转函数，保持透明背景
                    rotated_img = rotate_image_transparent(predicted_img, rotation_angle)

                    # 将旋转后的图片放置在当前位置（使用透明叠加）
                    display_frame = overlay_transparent(display_frame, rotated_img, current_x, emotion_y)
            else:
                success_animation_complete = True
                # 动画完成后，显示重合的表情
                display_frame = overlay_transparent(display_frame, target_img, target_x, emotion_y)

        # 检查时间是否用完
        if not correct and time.time() - round_start_time > max_round_time:
            # 创建超时显示界面（使用背景图片）
            timeout_frame = background_img.copy()
            cv2.putText(
                timeout_frame,
                "TIME UP! GAME OVER",
                (screen_width // 2 - 300, screen_height // 2),
                font,
                1.8,
                (0, 0, 255),
                6,
                cv2.LINE_AA
            )
            cv2.imshow("Emotion Game", timeout_frame)
            cv2.waitKey(2000)  # 停留 2 秒
            round_id = None  # 触发外层退出
            break

        cv2.imshow('Emotion Game', display_frame)

        # 如果正确完成本轮且动画完成，等待一下然后进入下一轮
        if correct and success_animation_complete:
            cv2.waitKey(500)  # 额外停留0.5秒
            break

        # 检查退出键
        if cv2.waitKey(1) & 0xFF == ord('q'):
            correct = True
            success_animation_complete = True
            round_id = None
            break

    if round_id is None:
        break
    round_id += 1

# ---------------------- 游戏结束界面 ----------------------
if round_id is not None and round_id > max_rounds:
    # 创建祝贺界面（使用背景图片）
    congrats_frame = background_img.copy()
    cv2.putText(
        congrats_frame,
        "Congratulations!",
        (screen_width // 2 - 250, screen_height // 2 - 50),
        font,
        2.0,
        (0, 150, 0),
        6,
        cv2.LINE_AA
    )
    cv2.imshow("Emotion Game", congrats_frame)
    cv2.waitKey(2000)  # 停留 2 秒

video_capture.release()
cv2.destroyAllWindows()