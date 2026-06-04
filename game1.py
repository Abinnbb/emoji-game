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


def run_single_player_game(preloaded_model=None):
    """
    Run single player game main function - Level Challenge Mode
    preloaded_model: Preloaded model dictionary containing 'classifier', 'face_net', 'device'
    """

    # Add this function definition to ensure accessibility in all cases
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
        # Use preloaded model
        device = preloaded_model['device']
        emotion_classifier = preloaded_model['classifier']
        face_net = preloaded_model['face_net']
        print("✅ Using preloaded model")
    else:
        # Original model loading logic
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Current device: {device}")

        def build_resnet18(num_classes=7, pretrained=False):
            model = models.resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
            model.fc = nn.Linear(model.fc.in_features, num_classes)
            return model

        # ---------------------- Load emotion recognition model ----------------------
        classification_model_path = r'work_space/resnet18_1.0_CrossEntropyLoss_20230314084344/model/latest_model_099_94.8100.pth'
        emotion_classifier = build_resnet18(num_classes=7)
        state_dict = torch.load(classification_model_path, map_location=device, weights_only=True)
        emotion_classifier.load_state_dict(state_dict)
        emotion_classifier.eval()
        emotion_classifier.to(device)

        # ---------------------- OpenCV DNN Face Detection ----------------------
        prototxt_path = r"models/deploy.prototxt"
        caffemodel_path = r"models/res10_300x300_ssd_iter_140000.caffemodel"
        face_net = cv2.dnn.readNetFromCaffe(prototxt_path, caffemodel_path)

    # ---------------------- Parameters & Labels ----------------------
    emotion_labels = {0: 'angry', 1: 'disgust', 2: 'fear', 3: 'happy', 4: 'neutral', 5: 'sad', 6: 'surprise'}
    font = cv2.FONT_HERSHEY_SIMPLEX
    dataset_dir = r'dataset'  # Folder containing angry.png, happy.png, etc.

    # ---------------------- Load Background Image ----------------------
    background_img_path = r'img_game1.png'
    background_img = cv2.imread(background_img_path)

    # ---------------------- Camera Initialization ----------------------
    def initialize_camera(max_retries=5, camera_index=0):
        """Initialize camera with retry mechanism"""
        for i in range(max_retries):
            try:
                video_capture = cv2.VideoCapture(camera_index)
                # Set camera parameters for stability
                video_capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                video_capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                video_capture.set(cv2.CAP_PROP_FPS, 30)
                video_capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

                # Test reading one frame
                ret, test_frame = video_capture.read()
                if ret and test_frame is not None:
                    print(f"✅ Camera initialized successfully (attempt {i + 1}/{max_retries})")
                    return video_capture
                else:
                    print(f"⚠️ Camera read test failed (attempt {i + 1}/{max_retries})")
                    video_capture.release()

            except Exception as e:
                print(f"❌ Camera initialization error (attempt {i + 1}/{max_retries}): {e}")

            time.sleep(0.5)  # Wait before retry

        # If all attempts fail, try different camera indices
        print("🔄 Trying alternate camera indices...")
        for camera_idx in [1, 2, 3]:
            try:
                video_capture = cv2.VideoCapture(camera_idx)
                ret, test_frame = video_capture.read()
                if ret:
                    print(f"✅ Using alternate camera index {camera_idx}")
                    return video_capture
                video_capture.release()
            except:
                pass

        print("❌ Unable to initialize any camera")
        return None

    video_capture = initialize_camera()
    if video_capture is None:
        print("❌ Camera initialization failed, cannot start game")
        return False
    cv2.namedWindow('Emotion Game', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Emotion Game', 1920, 1080)

    # Get screen dimensions
    ret, frame = video_capture.read()
    if ret:
        screen_height, screen_width = frame.shape[:2]
    else:
        # Default dimensions
        screen_width, screen_height = 1920, 1080

    # Adjust background image size to match window
    if background_img is not None:
        background_img = cv2.resize(background_img, (screen_width, screen_height))
    else:
        # Create white background if image loading fails
        background_img = np.ones((screen_height, screen_width, 3), dtype=np.uint8) * 255

    # ---------------------- Game Parameters ----------------------
    # Level configuration
    levels = {
        1: {"name": "first", "time_limit": 10, "unlocked": True, "score": 0, "completed": False},
        2: {"name": "second", "time_limit": 6, "unlocked": False, "score": 0, "completed": False},
        3: {"name": "last", "time_limit": 3, "unlocked": False, "score": 0, "completed": False}
    }

    current_level = None
    total_expressions = 4  # Number of expressions to complete per level
    points_per_expression = 25  # Points per expression

    # ---------------------- Utility Functions ----------------------
    def create_circular_mask(shape, center=None, radius=None):
        """Create circular mask"""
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
        """Process emotion image to create transparent background"""
        # Convert image to RGBA format
        if image.shape[2] == 3:
            image_rgba = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
        else:
            image_rgba = image.copy()

        # Create circular mask
        h, w = image_rgba.shape[:2]
        mask = create_circular_mask((h, w), radius=min(h, w) // 2 - 5)  # Slightly smaller to avoid edge issues

        # Make areas outside circle fully transparent
        image_rgba[~mask] = [0, 0, 0, 0]

        return image_rgba

    def overlay_transparent(background, overlay, x, y):
        """Overlay transparent image onto background"""
        bg = background.copy()

        # Ensure coordinates are within valid range
        h, w = overlay.shape[:2]
        bh, bw = bg.shape[:2]

        # Calculate actual overlay area
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(bw, x + w)
        y2 = min(bh, y + h)

        # Adjust overlay image region if coordinates exceed background
        if x1 >= x2 or y1 >= y2:
            return bg

        # Calculate corresponding region in overlay image
        ox1 = max(0, -x)
        oy1 = max(0, -y)
        ox2 = ox1 + (x2 - x1)
        oy2 = oy1 + (y2 - y1)

        # Extract alpha channel from overlay
        if overlay.shape[2] == 4:
            overlay_img = overlay[oy1:oy2, ox1:ox2]
            alpha = overlay_img[:, :, 3:4] / 255.0
            overlay_rgb = overlay_img[:, :, :3]
        else:
            overlay_img = overlay[oy1:oy2, ox1:ox2]
            alpha = np.ones(overlay_img.shape[:2] + (1,), dtype=np.float32)
            overlay_rgb = overlay_img

        # Blend images
        bg_roi = bg[y1:y2, x1:x2]
        bg[y1:y2, x1:x2] = (bg_roi * (1 - alpha) + overlay_rgb * alpha).astype(np.uint8)

        return bg

    def rotate_image_transparent(image, angle):
        """Rotate transparent image"""
        if image.shape[2] == 4:
            # Separate color and alpha channels
            bgr = image[:, :, :3]
            alpha = image[:, :, 3]

            # Rotate separately
            h, w = bgr.shape[:2]
            center = (w // 2, h // 2)
            rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

            # Calculate new boundary dimensions
            cos_val = np.abs(rotation_matrix[0, 0])
            sin_val = np.abs(rotation_matrix[0, 1])
            new_w = int((h * sin_val) + (w * cos_val))
            new_h = int((h * cos_val) + (w * sin_val))

            # Adjust rotation matrix
            rotation_matrix[0, 2] += (new_w - w) / 2
            rotation_matrix[1, 2] += (new_h - h) / 2

            # Rotate BGR and alpha channels with transparent border
            rotated_bgr = cv2.warpAffine(bgr, rotation_matrix, (new_w, new_h),
                                         flags=cv2.INTER_LINEAR,
                                         borderMode=cv2.BORDER_CONSTANT,
                                         borderValue=(0, 0, 0))
            rotated_alpha = cv2.warpAffine(alpha, rotation_matrix, (new_w, new_h),
                                           flags=cv2.INTER_LINEAR,
                                           borderMode=cv2.BORDER_CONSTANT,
                                           borderValue=0)

            # Merge channels
            rotated_image = np.zeros((new_h, new_w, 4), dtype=np.uint8)
            rotated_image[:, :, :3] = rotated_bgr
            rotated_image[:, :, 3] = rotated_alpha

            # Resize back to original dimensions
            result = cv2.resize(rotated_image, (w, h))
            return result
        else:
            # Use original method for non-transparent images
            return rotate_image_with_white_bg(image, angle)

    def rotate_image_with_white_bg(image, angle):
        """Rotate image with white background (for non-transparent images)"""
        # Get image dimensions
        height, width = image.shape[:2]

        # Calculate rotation center
        center = (width // 2, height // 2)

        # Calculate rotation matrix
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

        # Calculate rotated image dimensions
        cos_val = np.abs(rotation_matrix[0, 0])
        sin_val = np.abs(rotation_matrix[0, 1])
        new_width = int((height * sin_val) + (width * cos_val))
        new_height = int((height * cos_val) + (width * sin_val))

        # Adjust rotation matrix for translation
        rotation_matrix[0, 2] += (new_width / 2) - center[0]
        rotation_matrix[1, 2] += (new_height / 2) - center[1]

        # Create white background
        white_bg = np.ones((new_height, new_width, 3), dtype=np.uint8) * 255

        # Apply rotation with white border
        rotated = cv2.warpAffine(image, rotation_matrix, (new_width, new_height),
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))

        # Place rotated image on white background
        white_bg = rotated

        # Resize back to original dimensions
        result = cv2.resize(white_bg, (width, height))

        return result

    # Load all emotion images and process for transparent background
    emotion_images = {}
    for emotion in emotion_labels.values():
        img_path = os.path.join(dataset_dir, f"{emotion}.png")
        emotion_img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)  # Preserve original channels

        if emotion_img is not None:
            # Process for transparent background
            emotion_img_processed = process_emotion_image(emotion_img)
            emotion_images[emotion] = cv2.resize(emotion_img_processed, (200, 200))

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

    # ---------------------- Level Selection Interface ----------------------
    def level_selection_interface():
        nonlocal current_level, levels

        # Create mouse callback function
        mouse_x, mouse_y = 0, 0
        mouse_clicked = False

        def mouse_callback(event, x, y, flags, param):
            nonlocal mouse_x, mouse_y, mouse_clicked
            mouse_x, mouse_y = x, y
            if event == cv2.EVENT_LBUTTONDOWN:
                mouse_clicked = True

        # Set mouse callback
        cv2.setMouseCallback('Emotion Game', mouse_callback)

        while True:
            ret, frame = video_capture.read()
            if not ret:
                break

            display_frame = background_img.copy()

            # Draw title
            cv2.putText(display_frame, "Please Select Game Level", (screen_width // 2 - 200, 100),
                        font, 2, (0, 0, 0), 3, cv2.LINE_AA)

            # Draw level buttons
            button_width = 300
            button_height = 100
            button_x = screen_width // 2 - button_width // 2
            button_spacing = 120

            selected_level = None

            for i, level_info in levels.items():
                button_y = 200 + (i - 1) * button_spacing

                # Button colors: white background with blue text
                if level_info["unlocked"]:
                    border_color = (255, 0, 0)  # Blue border for unlocked
                    status_text = f"Score: {level_info['score']}" if level_info['completed'] else "Start"
                else:
                    border_color = (100, 100, 100)  # Gray border for locked
                    status_text = "Locked"

                # Check if mouse is over button
                is_hover = (button_x <= mouse_x <= button_x + button_width and
                            button_y <= mouse_y <= button_y + button_height)

                # Draw button with white background
                # Fill with white
                cv2.rectangle(display_frame,
                              (button_x, button_y),
                              (button_x + button_width, button_y + button_height),
                              (255, 255, 255), -1)  # -1 means filled rectangle

                # Draw border - green when hovered and unlocked
                button_border_color = (0, 255, 0) if (is_hover and level_info["unlocked"]) else border_color
                cv2.rectangle(display_frame,
                              (button_x, button_y),
                              (button_x + button_width, button_y + button_height),
                              button_border_color, 2)

                # Draw level information with blue text
                level_text = f"Level {i}: {level_info['name']}"
                cv2.putText(display_frame, level_text,
                            (button_x + 10, button_y + 35),
                            font, 0.7, (255, 0, 0), 2, cv2.LINE_AA)  # Blue text

                time_text = f"Time: {level_info['time_limit']}s/expression"
                cv2.putText(display_frame, time_text,
                            (button_x + 10, button_y + 65),
                            font, 0.6, (255, 0, 0), 1, cv2.LINE_AA)  # Blue text

                cv2.putText(display_frame, status_text,
                            (button_x + 10, button_y + 90),
                            font, 0.6, (255, 0, 0), 1, cv2.LINE_AA)  # Blue text

                # Check mouse click
                if mouse_clicked and is_hover and level_info["unlocked"]:
                    selected_level = i
                    mouse_clicked = False  # Reset click state

            # Exit button
            exit_button_y = 200 + 3 * button_spacing
            is_exit_hover = (button_x <= mouse_x <= button_x + button_width and
                             exit_button_y <= mouse_y <= exit_button_y + button_height)

            # Draw exit button with white background
            cv2.rectangle(display_frame,
                          (button_x, exit_button_y),
                          (button_x + button_width, exit_button_y + button_height),
                          (255, 255, 255), -1)  # White filled background

            exit_border_color = (0, 0, 200) if is_exit_hover else (0, 0, 255)
            cv2.rectangle(display_frame,
                          (button_x, exit_button_y),
                          (button_x + button_width, exit_button_y + button_height),
                          exit_border_color, 2)

            cv2.putText(display_frame, "Back to Menu",
                        (button_x + 30, exit_button_y + 60),
                        font, 0.8, (255, 0, 0), 2, cv2.LINE_AA)  # Blue text

            # Check exit button click
            if mouse_clicked and is_exit_hover:
                mouse_clicked = False
                cv2.setMouseCallback('Emotion Game', lambda *args: None)  # Remove mouse callback
                return False

            # Handle selected level
            if selected_level is not None:
                current_level = selected_level
                mouse_clicked = False
                cv2.setMouseCallback('Emotion Game', lambda *args: None)  # Remove mouse callback
                return True

            cv2.imshow("Emotion Game", display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                cv2.setMouseCallback('Emotion Game', lambda *args: None)  # Remove mouse callback
                return False

    # ---------------------- Level Game Logic ----------------------
    def play_level(level_num):
        nonlocal levels

        level_info = levels[level_num]
        time_limit = level_info["time_limit"]
        expressions_completed = 0
        score = 0
        game_start_time = time.time()

        # Define position and size for center-top face box
        face_box_width = 150
        face_box_height = 200
        face_box_x = (screen_width - face_box_width) // 2  # Horizontally centered
        face_box_y = 10  # 50 pixels from top

        # Expression positions
        target_x = 50  # Left side target expression position
        predicted_x = screen_width - 250  # Right side predicted expression position
        emotion_y = (screen_height - 200) // 2 + 100  # Moved down 100 pixels

        frame_window = 5
        emotion_window = []

        # Generate target expression sequence
        target_expressions = [random.choice(list(emotion_labels.values())) for _ in range(total_expressions)]
        current_expression_index = 0

        # Countdown interface
        countdown_secs = 3
        start_time = time.time()
        while True:
            ret, frame = video_capture.read()
            if not ret:
                break

            display_frame = background_img.copy()

            # Display level information
            cv2.putText(display_frame, f"Level {level_num}: {level_info['name']}",
                        (50, 50), font, 1, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(display_frame, f"Time limit: {time_limit}s per expression",
                        (50, 90), font, 0.8, (0, 0, 0), 1, cv2.LINE_AA)

            # Display countdown
            elapsed = time.time() - start_time
            remain = countdown_secs - int(elapsed)
            if remain > 0:
                cv2.putText(display_frame, str(remain),
                            (screen_width // 2 - 30, screen_height // 3),
                            font, 3, (0, 0, 0), 6, cv2.LINE_AA)
            else:
                break

            cv2.imshow("Emotion Game", display_frame)
            if cv2.waitKey(30) & 0xFF == ord("q"):
                return False

        # Game main loop
        expression_start_time = time.time()
        success_animation_complete = False
        success_start_time = None

        while expressions_completed < total_expressions:
            # Check time limit
            expression_elapsed = time.time() - expression_start_time
            if expression_elapsed > time_limit:
                # Time's up, move to next expression
                current_expression_index += 1
                if current_expression_index >= total_expressions:
                    break
                expression_start_time = time.time()
                emotion_window = []  # Reset emotion window
                success_animation_complete = False
                continue

            ret, frame = video_capture.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            display_frame = background_img.copy()

            # Display level information and progress
            cv2.putText(display_frame, f"Level {level_num}: {level_info['name']}",
                        (50, 50), font, 1, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(display_frame, f"Progress: {expressions_completed}/{total_expressions}",
                        (50, 90), font, 0.8, (0, 0, 0), 1, cv2.LINE_AA)
            cv2.putText(display_frame, f"Score: {score}",
                        (screen_width - 200, 50), font, 0.8, (0, 0, 0), 1, cv2.LINE_AA)

            # Display remaining time
            time_left = time_limit - expression_elapsed
            cv2.putText(display_frame, f"Time left: {time_left:.1f}s",
                        (screen_width - 300, 90), font, 0.8,
                        (0, 0, 255) if time_left < 3 else (0, 0, 0), 1, cv2.LINE_AA)

            # Display current target expression
            target_emotion = target_expressions[current_expression_index]
            target_img = emotion_images.get(target_emotion)
            if target_img is not None:
                display_frame = overlay_transparent(display_frame, target_img, target_x, emotion_y)
                cv2.putText(display_frame, "Target Expression",
                            (target_x, emotion_y - 10), font, 0.7, (0, 0, 0), 1, cv2.LINE_AA)

            # Draw fixed face box at center-top
            cv2.rectangle(display_frame,
                          (face_box_x, face_box_y),
                          (face_box_x + face_box_width, face_box_y + face_box_height),
                          (0, 0, 0), 2)  # Black border

            # Detect faces
            faces = detect_faces_dnn(frame)

            # Select largest face (by area)
            main_face = None
            max_area = 0
            for (x, y, w_box, h_box) in faces:
                area = w_box * h_box
                if area > max_area:
                    max_area = area
                    main_face = (x, y, w_box, h_box)

            # Process main face
            current_emotion = None
            if main_face and not success_animation_complete:
                x, y, w_box, h_box = main_face

                # Extract face region and resize to fit center-top fixed box
                face_roi = frame[y:y + h_box, x:x + w_box]
                if face_roi.size > 0:
                    # Calculate scaling ratio, maintain aspect ratio
                    h_ratio = face_box_height / h_box
                    w_ratio = face_box_width / w_box
                    ratio = min(h_ratio, w_ratio)

                    new_h = int(h_box * h_ratio)
                    new_w = int(w_box * w_ratio)

                    # Resize face
                    face_resized = cv2.resize(face_roi, (new_w, new_h))

                    # Calculate centering position
                    y_offset = (face_box_height - new_h) // 2
                    x_offset = (face_box_width - new_w) // 2

                    # Place resized face in center-top fixed box
                    display_frame[face_box_y + y_offset:face_box_y + y_offset + new_h,
                    face_box_x + x_offset:face_box_x + x_offset + new_w] = face_resized

                # Perform emotion recognition
                face = rgb_frame[y:y + h_box, x:x + w_box]
                if face.size > 0:
                    face = cv2.resize(face, (112, 112))
                    face = np.transpose(face, (2, 0, 1))[None]
                    face = preprocess_input(face)
                    face_tensor = torch.from_numpy(face).float().to(device)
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

                    # Display currently detected expression
                    predicted_img = emotion_images.get(emotion_mode, None)
                    if predicted_img is not None:
                        display_frame = overlay_transparent(display_frame, predicted_img, predicted_x, emotion_y)
                        cv2.putText(display_frame, "Your Expression",
                                    (predicted_x, emotion_y - 10), font, 0.7, (0, 0, 0), 1, cv2.LINE_AA)

                    # Check if target expression is matched
                    if emotion_mode == target_emotion and not success_animation_complete:
                        score += points_per_expression
                        expressions_completed += 1
                        success_start_time = time.time()
                        success_animation_complete = True

            # If no face detected, show prompt in center-top fixed box
            elif not success_animation_complete:
                no_face_msg = "No Face Detected"
                text_size = cv2.getTextSize(no_face_msg, font, 0.6, 1)[0]
                text_x = face_box_x + (face_box_width - text_size[0]) // 2
                text_y = face_box_y + face_box_height // 2
                cv2.putText(display_frame, no_face_msg,
                            (text_x, text_y), font, 0.6, (0, 0, 255), 1, cv2.LINE_AA)

            # Success animation
            if success_animation_complete:
                elapsed_animation_time = time.time() - success_start_time
                animation_duration = 1.0  # Animation lasts 1 second

                if elapsed_animation_time < animation_duration:
                    # Calculate animation progress (0 to 1)
                    progress = min(elapsed_animation_time / animation_duration, 1.0)

                    # Calculate rotation angle (0 to 360 degrees)
                    rotation_angle = progress * 360

                    # Calculate movement distance
                    start_x = predicted_x
                    end_x = target_x
                    current_x = int(start_x + (end_x - start_x) * progress)

                    # Get predicted expression image
                    predicted_img = emotion_images.get(target_emotion, None)
                    if predicted_img is not None:
                        # Use new rotation function, maintain transparent background
                        rotated_img = rotate_image_transparent(predicted_img, rotation_angle)

                        # Place rotated image at current position (with transparent overlay)
                        display_frame = overlay_transparent(display_frame, rotated_img, current_x, emotion_y)
                else:
                    success_animation_complete = False
                    # After animation completes, move to next expression
                    current_expression_index += 1
                    if current_expression_index < total_expressions:
                        expression_start_time = time.time()
                        emotion_window = []  # Reset emotion window
                    else:
                        break  # All expressions completed

            cv2.imshow('Emotion Game', display_frame)

            # Check exit key
            if cv2.waitKey(1) & 0xFF == ord('q'):
                return False

        # Update level score and status
        levels[level_num]["score"] = score
        if score >= 50:  # Score >=50 considered completed
            levels[level_num]["completed"] = True
            # Unlock next level (if exists)
            if level_num < len(levels):
                levels[level_num + 1]["unlocked"] = True

        # Display level results
        result_frame = background_img.copy()
        if expressions_completed >= total_expressions:
            result_text = "Level Complete!"
            color = (0, 150, 0)
        else:
            result_text = "Time's Up!"
            color = (0, 0, 255)

        cv2.putText(result_frame, result_text,
                    (screen_width // 2 - 150, screen_height // 2 - 50),
                    font, 2, color, 3, cv2.LINE_AA)
        cv2.putText(result_frame, f"Score: {score}/100",
                    (screen_width // 2 - 100, screen_height // 2 + 20),
                    font, 1.5, (0, 0, 0), 2, cv2.LINE_AA)

        if score >= 50 and level_num < len(levels):
            cv2.putText(result_frame, f"Level {level_num + 1} Unlocked!",
                        (screen_width // 2 - 150, screen_height // 2 + 80),
                        font, 1, (0, 150, 0), 2, cv2.LINE_AA)

        cv2.imshow("Emotion Game", result_frame)
        cv2.waitKey(3000)  # Show results for 3 seconds

        return True

    # ---------------------- Main Game Loop ----------------------
    try:
        while True:
            # Display level selection interface
            if not level_selection_interface():
                break

            # Play selected level
            if current_level is not None:
                if not play_level(current_level):
                    break
    except Exception as e:
        print(f"Game running error: {e}")

    video_capture.release()
    cv2.destroyAllWindows()

    return True


# Maintain original direct run compatibility
if __name__ == "__main__":
    run_single_player_game()