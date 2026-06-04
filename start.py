import pygame
import sys
import os
import random
import math
import subprocess
import time
import threading

# Initialize Pygame
pygame.init()

# Screen settings
SCREEN_WIDTH = 1920
SCREEN_HEIGHT = 1080
screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
pygame.display.set_caption("Emotion Imitation Challenge")

# Color definitions
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GRAY = (150, 150, 150)
LIGHT_BLUE = (173, 216, 230)
BUTTON_COLOR = (70, 130, 180)
BUTTON_HOVER_COLOR = (100, 149, 237)
RED = (255, 0, 0)
GREEN = (0, 255, 0)
BLUE = (0, 0, 255)

# Fonts
title_font = pygame.font.SysFont('simhei', 70, bold=True)
menu_font = pygame.font.SysFont('simhei', 40)
info_font = pygame.font.SysFont('simhei', 24)
loading_font = pygame.font.SysFont('simhei', 36)

# Emotion labels
emotion_labels = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

# Global variables for storing preloaded models
preloaded_models = {
    'single': None,
    'multi': None
}
models_loaded = False
loading_progress = 0
loading_text = "Loading models..."


# Load background image
def load_background_image():
    try:
        background = pygame.image.load("img_start.png").convert()
        background = pygame.transform.scale(background, (SCREEN_WIDTH, SCREEN_HEIGHT))
        return background
    except:
        print("Unable to load background image, using default background")
        # Create a default gradient background
        background = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT))
        for y in range(SCREEN_HEIGHT):
            # Gradient from light blue to white
            color = (200 - y // 4, 220 - y // 4, 255 - y // 4)
            pygame.draw.line(background, color, (0, y), (SCREEN_WIDTH, y))
        return background


# Load emotion images and handle transparency
def load_emotion_images(dataset_dir, size=(80, 80)):
    emotion_images = {}
    for emotion in emotion_labels:
        img_path = os.path.join(dataset_dir, f"{emotion}.png")
        try:
            # Load image and convert format to support transparency
            image = pygame.image.load(img_path).convert_alpha()
            # Scale image
            image = pygame.transform.scale(image, size)
            emotion_images[emotion] = image
        except:
            print(f"Unable to load emotion image: {img_path}")
            # Create an alternative circular surface if image fails to load
            surf = pygame.Surface(size, pygame.SRCALPHA)
            pygame.draw.circle(surf, (random.randint(50, 200), random.randint(50, 200), random.randint(50, 200)),
                               (size[0] // 2, size[1] // 2), size[0] // 2)
            emotion_images[emotion] = surf
    return emotion_images


# Emotion ball class
class EmotionBall:
    def __init__(self, x, y, emotion_image, emotion_type):
        self.x = x
        self.y = y
        self.image = emotion_image
        self.type = emotion_type
        self.size = self.image.get_width()

        # Physical properties
        self.vx = random.uniform(-1, 1)  # Horizontal velocity
        self.vy = random.uniform(2, 5)  # Vertical velocity
        self.gravity = 0.2
        self.bounce = 0.7  # Elasticity coefficient
        self.friction = 0.98  # Friction

        # State
        self.on_ground = False
        self.bounce_count = 0
        self.max_bounces = random.randint(2, 4)  # Maximum bounce count

        # Rotation effect
        self.angle = 0
        self.rotation_speed = random.uniform(-2, 2)

    def update(self):
        # Apply gravity
        self.vy += self.gravity

        # Update position
        self.x += self.vx
        self.y += self.vy

        # Ground collision detection
        if self.y + self.size / 2 >= SCREEN_HEIGHT - 50:
            self.y = SCREEN_HEIGHT - 50 - self.size / 2
            self.vy = -self.vy * self.bounce  # Bounce
            self.vx *= self.friction  # Horizontal friction

            self.bounce_count += 1
            if self.bounce_count >= self.max_bounces:
                self.on_ground = True

        # Boundary collision detection
        if self.x - self.size / 2 <= 0 or self.x + self.size / 2 >= SCREEN_WIDTH:
            self.vx = -self.vx * 0.8  # Bounce off boundaries

        # Update rotation
        self.angle += self.rotation_speed

    def draw(self, surface):
        # Rotate image
        rotated_image = pygame.transform.rotate(self.image, self.angle)
        # Get rotated rectangle and center it
        rect = rotated_image.get_rect(center=(self.x, self.y))
        # Draw to screen
        surface.blit(rotated_image, rect)


# Emotion ball manager
class BallManager:
    def __init__(self, emotion_images):
        self.emotion_images = emotion_images
        self.balls = []
        self.spawn_timer = 0
        self.spawn_interval = 30  # Spawn new ball every 30 frames

    def update(self):
        # Spawn new balls
        self.spawn_timer += 1
        if self.spawn_timer >= self.spawn_interval and len(self.balls) < 15:
            self.spawn_ball()
            self.spawn_timer = 0

        # Update all balls
        for ball in self.balls[:]:
            ball.update()

            # Remove stationary balls that are off-screen
            if ball.on_ground and (ball.x < -50 or ball.x > SCREEN_WIDTH + 50):
                self.balls.remove(ball)

    def spawn_ball(self):
        x = random.randint(50, SCREEN_WIDTH - 50)
        emotion_type = random.choice(emotion_labels)
        emotion_image = self.emotion_images[emotion_type]
        new_ball = EmotionBall(x, -50, emotion_image, emotion_type)
        self.balls.append(new_ball)

    def draw(self, surface):
        for ball in self.balls:
            ball.draw(surface)


# Button class
class Button:
    def __init__(self, x, y, width, height, text, action, enabled=True):
        self.rect = pygame.Rect(x, y, width, height)
        self.text = text
        self.action = action
        self.is_hovered = False
        self.enabled = enabled

    def draw(self, surface):
        # Select color based on hover and enabled states
        if not self.enabled:
            color = GRAY
        else:
            color = BUTTON_HOVER_COLOR if self.is_hovered else BUTTON_COLOR

        # Draw button
        pygame.draw.rect(surface, color, self.rect, border_radius=15)
        pygame.draw.rect(surface, BLACK, self.rect, 2, border_radius=15)  # Border

        # Draw text
        text_color = WHITE if self.enabled else (200, 200, 200)
        text_surf = menu_font.render(self.text, True, text_color)
        text_rect = text_surf.get_rect(center=self.rect.center)
        surface.blit(text_surf, text_rect)

    def check_hover(self, pos):
        self.is_hovered = self.rect.collidepoint(pos) and self.enabled
        return self.is_hovered

    def check_click(self, pos):
        return self.rect.collidepoint(pos) and self.enabled


# Loading animation class
class LoadingAnimation:
    def __init__(self):
        self.dots = 0
        self.last_update = time.time()
        self.dot_interval = 0.5  # Dot change interval (seconds)

    def update(self):
        current_time = time.time()
        if current_time - self.last_update > self.dot_interval:
            self.dots = (self.dots + 1) % 4
            self.last_update = current_time

    def get_text(self, base_text):
        return base_text + "." * self.dots


# Main menu class
class MainMenu:
    def __init__(self):
        # Create buttons
        button_width = 250
        button_height = 70
        button_x = SCREEN_WIDTH // 2 - button_width // 2

        self.single_button = Button(button_x, 500, button_width, button_height, "Single Player", "single", enabled=False)
        self.multi_button = Button(button_x, 600, button_width, button_height, "Multiplayer", "multi", enabled=False)
        self.quit_button = Button(button_x, 700, button_width, button_height, "Quit Game", "quit", enabled=True)

        self.buttons = [self.single_button, self.multi_button, self.quit_button]
        self.loading_animation = LoadingAnimation()

        # Add loading state
        self.game_loading = False
        self.loading_text = "Preparing resources..."
        self.selected_game = None

    def handle_input(self, event):
        if self.game_loading:  # Don't handle clicks during loading
            return None

        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:  # Left click
            for button in self.buttons:
                if button.check_click(event.pos):
                    self.game_loading = True
                    self.selected_game = button.action
                    return button.action
        return None

    def update(self, mouse_pos, models_loaded):
        # Update button enabled states
        self.single_button.enabled = models_loaded and not self.game_loading
        self.multi_button.enabled = models_loaded and not self.game_loading

        for button in self.buttons:
            button.check_hover(mouse_pos)

        # Update loading animation
        self.loading_animation.update()

    def draw(self, surface, models_loaded, loading_progress, loading_text):
        # Draw title
        title_text = title_font.render("Emotion Imitation Challenge", True, BLACK)
        title_rect = title_text.get_rect(center=(SCREEN_WIDTH // 2, 300))
        surface.blit(title_text, title_rect)

        # Draw loading state
        if not models_loaded:
            loading_display_text = self.loading_animation.get_text(loading_text)
            loading_surf = loading_font.render(loading_display_text, True, BLUE)
            loading_rect = loading_surf.get_rect(center=(SCREEN_WIDTH // 2, 400))
            surface.blit(loading_surf, loading_rect)

            # Draw progress bar
            progress_width = 400
            progress_height = 20
            progress_x = SCREEN_WIDTH // 2 - progress_width // 2
            progress_y = 440

            # Progress bar background
            pygame.draw.rect(surface, GRAY, (progress_x, progress_y, progress_width, progress_height), border_radius=10)
            # Progress bar foreground
            if loading_progress > 0:
                filled_width = int(progress_width * loading_progress / 100)
                pygame.draw.rect(surface, GREEN, (progress_x, progress_y, filled_width, progress_height),
                                 border_radius=10)

            # Progress percentage
            percent_text = f"{int(loading_progress)}%"
            percent_surf = info_font.render(percent_text, True, BLACK)
            percent_rect = percent_surf.get_rect(center=(SCREEN_WIDTH // 2, progress_y + progress_height + 20))
            surface.blit(percent_surf, percent_rect)

        # Draw game loading state
        elif self.game_loading:
            loading_display_text = self.loading_animation.get_text(self.loading_text)
            loading_surf = loading_font.render(loading_display_text, True, BLUE)
            loading_rect = loading_surf.get_rect(center=(SCREEN_WIDTH // 2, 400))
            surface.blit(loading_surf, loading_rect)

            # Display which game mode is starting
            game_mode_text = "Single Player" if self.selected_game == "single" else "Multiplayer"
            mode_surf = info_font.render(f"Starting: {game_mode_text}", True, BLACK)
            mode_rect = mode_surf.get_rect(center=(SCREEN_WIDTH // 2, 440))
            surface.blit(mode_surf, mode_rect)

        # Draw buttons
        for button in self.buttons:
            button.draw(surface)

        # Draw bottom hint
        if not self.game_loading:
            hint_text = info_font.render("Click button to select game mode", True, GRAY)
            hint_rect = hint_text.get_rect(center=(SCREEN_WIDTH // 2, SCREEN_HEIGHT - 50))
            surface.blit(hint_text, hint_rect)


# Function to preload models
def preload_models(update_progress_callback, update_text_callback):
    """Preload models in a background thread"""
    try:
        # Simulate loading process
        update_text_callback("Importing necessary libraries...")
        import torch
        import torch.nn as nn
        from torchvision import models
        from torchvision.models import ResNet18_Weights
        import cv2
        import numpy as np

        update_progress_callback(20)
        time.sleep(0.5)  # Simulate loading time

        update_text_callback("Building model architecture...")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        def build_resnet18(num_classes=7, pretrained=False):
            model = models.resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
            model.fc = nn.Linear(model.fc.in_features, num_classes)
            return model

        update_progress_callback(40)
        time.sleep(0.5)

        update_text_callback("Loading model weights...")
        classification_model_path = r'work_space/resnet18_1.0_CrossEntropyLoss_20230314084344/model/latest_model_099_94.8100.pth'
        emotion_classifier = build_resnet18(num_classes=7)

        update_progress_callback(60)
        time.sleep(0.5)

        update_text_callback("Configuring device...")
        state_dict = torch.load(classification_model_path, map_location=device, weights_only=True)
        emotion_classifier.load_state_dict(state_dict)
        emotion_classifier.eval()
        emotion_classifier.to(device)

        update_progress_callback(80)
        time.sleep(0.5)

        update_text_callback("Initializing face detector...")
        prototxt_path = r"models/deploy.prototxt"
        caffemodel_path = r"models/res10_300x300_ssd_iter_140000.caffemodel"
        face_net = cv2.dnn.readNetFromCaffe(prototxt_path, caffemodel_path)

        update_progress_callback(100)
        time.sleep(0.5)

        # Store preloaded models
        preloaded_models['single'] = {
            'classifier': emotion_classifier,
            'face_net': face_net,
            'device': device
        }
        preloaded_models['multi'] = {
            'classifier': emotion_classifier,
            'face_net': face_net,
            'device': device
        }

        return True

    except Exception as e:
        print(f"Model loading failed: {e}")
        return False


# Modify game launch functions to use threads and avoid blocking main interface
def run_single_player():
    """Run single player game"""
    try:
        # Use preloaded models
        if preloaded_models['single'] is not None:
            print("Starting single player game...")
            # Call function directly instead of using subprocess
            import game1
            result = game1.run_single_player_game(preloaded_models['single'])
            return result
        else:
            # Fallback: use subprocess
            result = subprocess.run([sys.executable, "game1.py"])
            return result.returncode == 0

    except Exception as e:
        print(f"Error starting game: {e}")
        return False


def run_multi_player():
    """Run multiplayer game"""
    try:
        # Use preloaded models
        if preloaded_models['multi'] is not None:
            print("Starting multiplayer game...")
            # Call function directly instead of using subprocess
            import game2
            result = game2.run_multi_player_game(preloaded_models['multi'])
            return result
        else:
            # Fallback: use subprocess
            result = subprocess.run([sys.executable, "game2.py"])
            return result.returncode == 0

    except Exception as e:
        print(f"Error starting game: {e}")
        return False


# Modify main loop game launch logic
def main():
    global models_loaded, loading_progress, loading_text, preloaded_models

    # Game main loop
    clock = pygame.time.Clock()
    running = True

    # Load resources
    background = load_background_image()
    dataset_dir = "dataset"
    emotion_images = load_emotion_images(dataset_dir)
    ball_manager = BallManager(emotion_images)
    menu = MainMenu()

    # Start model preloading thread
    def update_progress(progress):
        global loading_progress
        loading_progress = progress

    def update_text(text):
        global loading_text
        loading_text = text

    def load_models_thread():
        global models_loaded
        success = preload_models(update_progress, update_text)
        models_loaded = success

    loading_thread = threading.Thread(target=load_models_thread)
    loading_thread.daemon = True
    loading_thread.start()

    # Game launch thread
    game_thread = None
    game_result = None

    # Main loop
    while running:
        # Get mouse position
        mouse_pos = pygame.mouse.get_pos()

        # Process events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            # Handle menu input
            result = menu.handle_input(event)
            if result and result != "quit":
                # Start game thread
                if result == "single":
                    game_thread = threading.Thread(
                        target=lambda: setattr(sys.modules[__name__], 'game_result', run_single_player()))
                elif result == "multi":
                    game_thread = threading.Thread(
                        target=lambda: setattr(sys.modules[__name__], 'game_result', run_multi_player()))

                if game_thread:
                    game_thread.daemon = True
                    game_thread.start()
            elif result == "quit":
                running = False

        # Check if game thread is complete
        if menu.game_loading and game_thread and not game_thread.is_alive():
            menu.game_loading = False
            menu.selected_game = None
            if game_result is False:
                # Game failed to start
                print("Game failed to start")
                # Can add failure prompt here
            game_thread = None
            game_result = None

        # Update button hover states
        menu.update(mouse_pos, models_loaded)

        # Update balls - continue updating even during game loading
        ball_manager.update()

        # Draw
        screen.blit(background, (0, 0))  # Draw background

        # Draw balls - continue showing even during game loading
        ball_manager.draw(screen)

        # Draw menu
        menu.draw(screen, models_loaded, loading_progress, loading_text)

        # Update display
        pygame.display.flip()

        # Control frame rate
        clock.tick(60)

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()