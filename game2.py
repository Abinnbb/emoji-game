# emotion_game_camera_dual_layout_faces.py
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


# from torch2trt import torch2trt

def run_multi_player_game(preloaded_model=None):
    """
    运行双人模式游戏的主函数
    preloaded_model: 预加载的模型字典，包含 'classifier', 'face_net', 'device'
    """
    # 添加这个函数定义，确保在任何情况下都能访问
    def preprocess_input(images):
        rgb_mean = [0.485, 0.456, 0.406]
        rgb_std = [0.229, 0.224, 0.225]
        images = images / 255.0
        if images.ndim == 4:  # N,C,H,W
            for i in range(3):
                images[:, i] = (images[:, i] - rgb_mean[i]) / rgb_std[i]
        elif images.ndim == 3:  # C,H,W
            for i in range(3):
                images[i] = (images[i] - rgb_mean[i]) / rgb_std[i]
        return images

    if preloaded_model is not None:
        # 使用预加载的模型
        device = preloaded_model['device']
        emotion_classifier = preloaded_model['classifier']
        face_net = preloaded_model['face_net']
        print("✅ 使用预加载模型")
    else:
        # 原有模型加载逻辑
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"当前使用设备: {device}")

        # ---------------------- 模型预处理 ----------------------
        rgb_mean, rgb_std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

        def preprocess_input(images):
            images = images / 255.0
            if images.ndim == 4:
                for i in range(3):
                    images[:, i] = (images[:, i] - rgb_mean[i]) / rgb_std[i]
            else:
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
        state_dict = torch.load(classification_model_path, map_location=device, weights_only=True)
        emotion_classifier.load_state_dict(state_dict)
        emotion_classifier.eval()
        emotion_classifier.to(device)

        # ---------------------- OpenCV DNN 人脸检测 ----------------------
        prototxt_path = r"models/deploy.prototxt"
        caffemodel_path = r"models/res10_300x300_ssd_iter_140000.caffemodel"
        face_net = cv2.dnn.readNetFromCaffe(prototxt_path, caffemodel_path)

    # ---------------------- 参数与资源 ----------------------
    emotion_labels = {0: 'angry', 1: 'disgust', 2: 'fear', 3: 'happy', 4: 'neutral', 5: 'sad', 6: 'surprise'}
    font = cv2.FONT_HERSHEY_SIMPLEX
    dataset_dir = r'dataset'  # 存放 angry.png、happy.png 等图片的文件夹

    # ---------------------- 摄像头初始化 ----------------------
    # video_capture = cv2.VideoCapture(0)
    def initialize_camera(max_retries=5, camera_index=0):
        """初始化摄像头，带重试机制"""
        for i in range(max_retries):
            try:
                video_capture = cv2.VideoCapture(camera_index)
                # 设置摄像头参数以提高稳定性
                video_capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                video_capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                video_capture.set(cv2.CAP_PROP_FPS, 30)
                video_capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

                # 测试读取一帧
                ret, test_frame = video_capture.read()
                if ret and test_frame is not None:
                    print(f"✅ 摄像头初始化成功 (尝试 {i + 1}/{max_retries})")
                    return video_capture
                else:
                    print(f"⚠️ 摄像头读取测试失败 (尝试 {i + 1}/{max_retries})")
                    video_capture.release()

            except Exception as e:
                print(f"❌ 摄像头初始化错误 (尝试 {i + 1}/{max_retries}): {e}")

            time.sleep(0.5)  # 等待后重试

        # 如果所有尝试都失败，尝试不同的摄像头索引
        print("🔄 尝试备用摄像头索引...")
        for camera_idx in [1, 2, 3]:
            try:
                video_capture = cv2.VideoCapture(camera_idx)
                ret, test_frame = video_capture.read()
                if ret:
                    print(f"✅ 使用备用摄像头索引 {camera_idx}")
                    return video_capture
                video_capture.release()
            except:
                pass

        print("❌ 无法初始化任何摄像头")
        return None

    video_capture = initialize_camera()
    if video_capture is None:
        print("❌ 摄像头初始化失败，无法启动游戏")
        return False
    cv2.namedWindow('Emotion Game', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Emotion Game', 1920, 1080)
    ret, frame = video_capture.read()
    if ret:
        screen_height, screen_width = frame.shape[:2]
    else:
        screen_width, screen_height = 1920, 1080

    # 如果使用预加载模型，需要定义preprocess_input函数
    if preloaded_model is None:
        def preprocess_input(images):
            rgb_mean, rgb_std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
            images = images / 255.0
            if images.ndim == 4:
                for i in range(3):
                    images[:, i] = (images[:, i] - rgb_mean[i]) / rgb_std[i]
            else:
                for i in range(3):
                    images[i] = (images[i] - rgb_mean[i]) / rgb_std[i]
            return images

    def detect_faces_dnn(frame, conf_threshold=0.5):
        """
        返回列表，元素为 (x, y, w, h)，按面积从大到小排序，最多返回两个。
        """
        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), [104, 117, 123], False, False)
        face_net.setInput(blob)
        detections = face_net.forward()
        faces = []
        for i in range(detections.shape[2]):
            confidence = float(detections[0, 0, i, 2])
            if confidence > conf_threshold:
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                x1, y1, x2, y2 = box.astype(int)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w - 1, x2), min(h - 1, y2)
                faces.append((x1, y1, x2 - x1, y2 - y1))
        faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
        return faces[:2]

    def rotate_image_with_white_bg(image, angle):
        height, width = image.shape[:2]
        center = (width // 2, height // 2)
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        cos_val = np.abs(rotation_matrix[0, 0])
        sin_val = np.abs(rotation_matrix[0, 1])
        new_width = int((height * sin_val) + (width * cos_val))
        new_height = int((height * cos_val) + (width * sin_val))
        rotation_matrix[0, 2] += (new_width / 2) - center[0]
        rotation_matrix[1, 2] += (new_height / 2) - center[1]
        rotated = cv2.warpAffine(image, rotation_matrix, (new_width, new_height),
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
        result = cv2.resize(rotated, (width, height))
        return result

    # 创建圆形遮罩函数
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

    # 加载表情图片并处理为透明背景
    emotion_images = {}
    for emotion in emotion_labels.values():
        img_path = os.path.join(dataset_dir, f"{emotion}.png")
        emotion_img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)  # 保持原始通道数

        if emotion_img is not None:
            # 处理为透明背景
            emotion_img_processed = process_emotion_image(emotion_img)
            emotion_images[emotion] = cv2.resize(emotion_img_processed, (200, 200))

    # ---------------------- 布局参数（常量） ----------------------
    face_box_width, face_box_height = 120, 160
    left_face_pos = (20, 20)  # 玩家1 人脸实时画面左上角
    right_face_pos = (screen_width - face_box_width - 20, 20)  # 玩家2 人脸实时画面左上角
    left_pred_pos = (20, (screen_height - 90) // 2)  # 玩家1 侧边预测表情位置
    right_pred_pos = (screen_width - 220, (screen_height - 90) // 2)  # 玩家2 侧边预测表情位置
    center_pred_pos = (screen_width // 2 - 100, (screen_height - 90) // 2)  # 中间目标表情位置

    # ---------------------- 计分系统初始化 ----------------------
    score_p1 = 0
    score_p2 = 0

    # ---------------------- 主循环 ----------------------
    round_id = 1
    max_rounds = 5

    prev_time = time.time()
    fps_list = []  # 保存最近几帧的FPS
    avg_interval = 3.0  # 平均FPS的时间窗口（秒）

    # 进入回合循环
    while round_id <= max_rounds:
        frame_window = 5
        emotion_window_1, emotion_window_2 = [], []

        target_emotion = random.choice(list(emotion_labels.values()))
        target_img = emotion_images.get(target_emotion)
        if target_img is None:
            print(f"未找到目标表情图片: {target_emotion}")
            break

        # ---------------------- 倒计时界面（仍显示两人实时画面） ----------------------
        countdown_secs = 4
        start_time = time.time()
        while True:
            ret, frame = video_capture.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            # 读取背景图
            bg_img = cv2.imread("img_2.png")  # 你的图片路径

            # 调整大小以适配屏幕窗口
            bg_img_resized = cv2.resize(bg_img, (screen_width, screen_height))

            # 现在就可以在这个背景上绘制文字
            white_bg = bg_img_resized.copy()

            # 检测并填入两人脸画面（始终显示）
            # 检测人脸
            faces = detect_faces_dnn(frame)

            # 取最大两张脸（按面积排序）
            faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)[:2]

            # 按 x 坐标排序，左边为 P1，右边为 P2
            faces = sorted(faces, key=lambda f: f[0])

            # 分配给 player_faces
            player_faces = [faces[0] if len(faces) > 0 else None,
                            faces[1] if len(faces) > 1 else None]

            # 左上人脸小窗口（实时）
            lx, ly = left_face_pos
            cv2.rectangle(white_bg, (lx, ly), (lx + face_box_width, ly + face_box_height), (0, 0, 0), 2)
            if player_faces[0] is not None:
                x, y, w, h = player_faces[0]
                face_roi = frame[y:y + h, x:x + w]
                if face_roi.size > 0:
                    face_resized = cv2.resize(face_roi, (face_box_width, face_box_height))
                    white_bg[ly:ly + face_box_height, lx:lx + face_box_width] = face_resized
            cv2.putText(white_bg, "P1", (lx + 48, ly + face_box_height + 25), font, 0.7, (0, 0, 0), 2)

            # 右上人脸小窗口（实时）
            rx, ry = right_face_pos
            cv2.rectangle(white_bg, (rx, ry), (rx + face_box_width, ry + face_box_height), (0, 0, 0), 2)
            if player_faces[1] is not None:
                x, y, w, h = player_faces[1]
                face_roi = frame[y:y + h, x:x + w]
                if face_roi.size > 0:
                    face_resized = cv2.resize(face_roi, (face_box_width, face_box_height))
                    white_bg[ry:ry + face_box_height, rx:rx + face_box_width] = face_resized
            cv2.putText(white_bg, "P2", (rx + 48, ry + face_box_height + 25), font, 0.7, (0, 0, 0), 2)

            # 中间目标表情
            cx, cy = center_pred_pos
            if target_img is not None:
                white_bg = overlay_transparent(white_bg, target_img, cx, cy)

            # 显示当前分数
            cv2.putText(white_bg, f"P1 Score: {score_p1}", (20, screen_height - 50), font, 0.8, (255, 0, 0), 2)
            cv2.putText(white_bg, f"P2 Score: {score_p2}", (screen_width - 200, screen_height - 50), font, 0.8,
                        (255, 0, 0),
                        2)

            # 倒计时数字
            elapsed = time.time() - start_time
            remain = countdown_secs - int(elapsed)
            cv2.putText(white_bg, str(remain), (screen_width // 2 - 30, screen_height // 3), font, 2, (0, 0, 0), 6)

            cv2.imshow("Emotion Game", white_bg)
            if remain <= 0:
                break
            if cv2.waitKey(30) & 0xFF == ord("q"):
                round_id = None
                break

        if round_id is None:
            break

        # ---------------------- 游戏进行界面 ----------------------
        round_start_time = time.time()
        winner = None
        success_animation_complete = False
        success_start_time = None

        while (winner is None) or (not success_animation_complete):
            ret, frame = video_capture.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            # 读取背景图
            bg_img = cv2.imread("img_2.png")  # 你的图片路径

            # 调整大小以适配屏幕窗口
            bg_img_resized = cv2.resize(bg_img, (screen_width, screen_height))

            # 现在就可以在这个背景上绘制文字
            white_bg = bg_img_resized.copy()

            # 检测并取前两个人脸 -> 分配为 player_faces[0] (P1) 和 player_faces[1] (P2)
            faces = detect_faces_dnn(frame)
            # 检测人脸

            # 取最大两张脸（按面积排序）
            faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)[:2]

            # 按 x 坐标排序，左边为 P1，右边为 P2
            faces = sorted(faces, key=lambda f: f[0])

            # 分配给 player_faces
            player_faces = [faces[0] if len(faces) > 0 else None,
                            faces[1] if len(faces) > 1 else None]

            # 总是显示两个人脸窗口（左上/右上）
            lx, ly = left_face_pos
            rx, ry = right_face_pos
            cv2.rectangle(white_bg, (lx, ly), (lx + face_box_width, ly + face_box_height), (0, 0, 0), 2)
            cv2.rectangle(white_bg, (rx, ry), (rx + face_box_width, ry + face_box_height), (0, 0, 0), 2)

            # 显示 P1 人脸（如果检测到则显示真实人脸）
            if player_faces[0] is not None:
                x, y, w, h = player_faces[0]
                face_roi = frame[y:y + h, x:x + w]
                if face_roi.size > 0:
                    face_resized = cv2.resize(face_roi, (face_box_width, face_box_height))
                    white_bg[ly:ly + face_box_height, lx:lx + face_box_width] = face_resized
            cv2.putText(white_bg, "P1", (lx + 48, ly + face_box_height + 25), font, 0.7, (0, 0, 0), 2)

            # 显示 P2 人脸（如果检测到则显示真实人脸）
            if player_faces[1] is not None:
                x, y, w, h = player_faces[1]
                face_roi = frame[y:y + h, x:x + w]
                if face_roi.size > 0:
                    face_resized = cv2.resize(face_roi, (face_box_width, face_box_height))
                    white_bg[ry:ry + face_box_height, rx:rx + face_box_width] = face_resized
            cv2.putText(white_bg, "P2", (rx + 48, ry + face_box_height + 25), font, 0.7, (0, 0, 0), 2)

            # 中间目标表情（始终显示）
            cx, cy = center_pred_pos
            if target_img is not None:
                white_bg = overlay_transparent(white_bg, target_img, cx, cy)

            # 显示当前分数
            cv2.putText(white_bg, f"P1 Score: {score_p1}", (20, screen_height - 50), font, 0.8, (255, 0, 0), 2)
            cv2.putText(white_bg, f"P2 Score: {score_p2}", (screen_width - 200, screen_height - 50), font, 0.8,
                        (255, 0, 0),
                        2)

            # 对两位玩家进行表情识别（滑动窗口投票）
            current_emotions = [None, None]
            # P1
            if player_faces[0] is not None:
                x, y, w, h = player_faces[0]
                face = frame[y:y + h, x:x + w]
                if face.size > 0:
                    face_proc = cv2.resize(face, (112, 112))
                    face_proc = np.transpose(face_proc, (2, 0, 1))[None]
                    face_proc = preprocess_input(face_proc)
                    face_tensor = torch.from_numpy(face_proc).float().to(device)  # ✅ 移动到 GPU
                    with torch.no_grad():
                        logits = emotion_classifier(face_tensor)
                        pred_idx = int(torch.argmax(logits, dim=1).item())
                    emotion = emotion_labels[pred_idx]
                    emotion_window_1.append(emotion)
                    if len(emotion_window_1) > frame_window:
                        emotion_window_1.pop(0)
                    try:
                        current_emotions[0] = mode(emotion_window_1)
                    except:
                        current_emotions[0] = emotion

            # P2
            if player_faces[1] is not None:
                x, y, w, h = player_faces[1]
                face = frame[y:y + h, x:x + w]
                if face.size > 0:
                    face_proc = cv2.resize(face, (112, 112))
                    face_proc = np.transpose(face_proc, (2, 0, 1))[None]
                    face_proc = preprocess_input(face_proc)
                    face_tensor = torch.from_numpy(face_proc).float().to(device)  # ✅ 移动到 GPU
                    with torch.no_grad():
                        logits = emotion_classifier(face_tensor)
                        pred_idx = int(torch.argmax(logits, dim=1).item())
                    emotion = emotion_labels[pred_idx]
                    emotion_window_2.append(emotion)
                    if len(emotion_window_2) > frame_window:
                        emotion_window_2.pop(0)
                    try:
                        current_emotions[1] = mode(emotion_window_2)
                    except:
                        current_emotions[1] = emotion

            # 胜利判定：谁先做出目标表情
            for idx in range(2):
                if current_emotions[idx] == target_emotion and winner is None:
                    winner = idx
                    # 计分
                    if idx == 0:
                        score_p1 += 1
                    else:
                        score_p2 += 1
                    success_start_time = time.time()
                    break

            # 修改的动画部分：胜利者侧边表情消失，只显示移动的表情
            if winner is not None:
                elapsed_animation_time = time.time() - success_start_time
                animation_duration = 2.0
                if elapsed_animation_time < animation_duration:
                    # 计算动画进度 (0到1)
                    progress = min(elapsed_animation_time / animation_duration, 1.0)

                    # 计算旋转角度 (0到360度)
                    rotation_angle = progress * 360

                    # 计算移动距离 - 从侧边位置移动到中间
                    start_x = left_pred_pos[0] if winner == 0 else right_pred_pos[0]
                    start_y = left_pred_pos[1] if winner == 0 else right_pred_pos[1]
                    end_x = center_pred_pos[0]
                    end_y = center_pred_pos[1]

                    # 当前位置（线性插值）
                    current_x = int(start_x + (end_x - start_x) * progress)
                    current_y = int(start_y + (end_y - start_y) * progress)

                    # 获取预测表情图片
                    predicted_img = emotion_images.get(target_emotion)
                    if predicted_img is not None:
                        # 使用透明旋转函数
                        rotated_img = rotate_image_transparent(predicted_img, rotation_angle)

                        # 将旋转后的图片放置在当前位置（使用透明叠加）
                        white_bg = overlay_transparent(white_bg, rotated_img, current_x, current_y)

                else:
                    success_animation_complete = True
                    # 动画完成后，显示最终表情在中间
                    if target_img is not None:
                        white_bg = overlay_transparent(white_bg, target_img, center_pred_pos[0], center_pred_pos[1])

            # 绘制两侧实时预测表情（动画期间不显示胜利者的表情）
            if winner is None:
                # 正常显示两侧表情
                if current_emotions[0]:
                    emo_img = emotion_images.get(current_emotions[0])
                    if emo_img is not None:
                        white_bg = overlay_transparent(white_bg, emo_img, left_pred_pos[0], left_pred_pos[1])

                if current_emotions[1]:
                    emo_img = emotion_images.get(current_emotions[1])
                    if emo_img is not None:
                        white_bg = overlay_transparent(white_bg, emo_img, right_pred_pos[0], right_pred_pos[1])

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
            cv2.putText(white_bg, f'FPS: {fps:.1f} (avg {avg_fps:.1f})', (10, 30),
                        font, 1, (0, 255, 0), 2, cv2.LINE_AA)

            cv2.imshow("Emotion Game", white_bg)

            # 退出按键
            if cv2.waitKey(1) & 0xFF == ord('q'):
                round_id = None
                break

            # 动画结束后短暂停顿进入下一轮
            if winner is not None and success_animation_complete:
                cv2.waitKey(500)
                break

        if round_id is None:
            break
        round_id += 1

    # ---------------------- 游戏结束界面 ----------------------
    if round_id is not None and round_id > max_rounds:
        # 判断最终胜利者
        if score_p1 > score_p2:
            winner_text = "Player 1 Wins!"
            winner_color = (0, 150, 0)
        elif score_p2 > score_p1:
            winner_text = "Player 2 Wins!"
            winner_color = (0, 150, 0)
        else:
            winner_text = "It's a Tie!"
            winner_color = (0, 0, 255)

        # 读取背景图
        bg_img = cv2.imread("img_3.png")  # 你的图片路径

        # 调整大小以适配屏幕窗口
        bg_img_resized = cv2.resize(bg_img, (screen_width, screen_height))

        # 现在就可以在这个背景上绘制文字
        congrats_bg = bg_img_resized.copy()

        cv2.putText(congrats_bg, "Game Over!", (screen_width // 2 - 180, screen_height // 2 - 100), font, 2.0,
                    (255, 0, 0), 6, cv2.LINE_AA)
        cv2.putText(congrats_bg, f" P1: {score_p1}      P2: {score_p2}",
                    (screen_width // 2 - 200, screen_height // 2), font, 1.5, (255, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(congrats_bg, winner_text, (screen_width // 2 - 180, screen_height // 2 + 100), font, 2.0,
                    winner_color, 6, cv2.LINE_AA)
        cv2.imshow("Emotion Game", congrats_bg)
        cv2.waitKey(5000)

    video_capture.release()
    cv2.destroyAllWindows()

    return True  # 返回成功标志


# 保持原有直接运行的兼容性
if __name__ == "__main__":
    run_multi_player_game()