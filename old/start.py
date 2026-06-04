import pygame
import sys
import os
import random
import math
import subprocess

# 初始化 Pygame
pygame.init()

# 屏幕设置
SCREEN_WIDTH = 1920
SCREEN_HEIGHT = 1080
screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
pygame.display.set_caption("表情模仿小挑战")

# 颜色定义
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GRAY = (150, 150, 150)
LIGHT_BLUE = (173, 216, 230)
BUTTON_COLOR = (70, 130, 180)
BUTTON_HOVER_COLOR = (100, 149, 237)

# 字体
title_font = pygame.font.SysFont('simhei', 70, bold=True)
menu_font = pygame.font.SysFont('simhei', 40)
info_font = pygame.font.SysFont('simhei', 24)

# 表情标签
emotion_labels = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']


# 加载背景图片
def load_background_image():
    try:
        background = pygame.image.load("img_start.png").convert()
        background = pygame.transform.scale(background, (SCREEN_WIDTH, SCREEN_HEIGHT))
        return background
    except:
        print("无法加载背景图片，使用默认背景")
        # 创建一个默认的渐变背景
        background = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT))
        for y in range(SCREEN_HEIGHT):
            # 从浅蓝色渐变到白色
            color = (200 - y // 4, 220 - y // 4, 255 - y // 4)
            pygame.draw.line(background, color, (0, y), (SCREEN_WIDTH, y))
        return background


# 加载表情图片并处理透明背景
def load_emotion_images(dataset_dir, size=(80, 80)):
    emotion_images = {}
    for emotion in emotion_labels:
        img_path = os.path.join(dataset_dir, f"{emotion}.png")
        try:
            # 加载图片并转换格式以支持透明
            image = pygame.image.load(img_path).convert_alpha()
            # 缩放图片
            image = pygame.transform.scale(image, size)
            emotion_images[emotion] = image
        except:
            print(f"无法加载表情图片: {img_path}")
            # 如果图片加载失败，创建一个替代的圆形表面
            surf = pygame.Surface(size, pygame.SRCALPHA)
            pygame.draw.circle(surf, (random.randint(50, 200), random.randint(50, 200), random.randint(50, 200)),
                               (size[0] // 2, size[1] // 2), size[0] // 2)
            emotion_images[emotion] = surf
    return emotion_images


# 表情小球类
class EmotionBall:
    def __init__(self, x, y, emotion_image, emotion_type):
        self.x = x
        self.y = y
        self.image = emotion_image
        self.type = emotion_type
        self.size = self.image.get_width()

        # 物理属性
        self.vx = random.uniform(-1, 1)  # 水平速度
        self.vy = random.uniform(2, 5)  # 垂直速度
        self.gravity = 0.2
        self.bounce = 0.7  # 弹性系数
        self.friction = 0.98  # 摩擦力

        # 状态
        self.on_ground = False
        self.bounce_count = 0
        self.max_bounces = random.randint(2, 4)  # 最大弹跳次数

        # 旋转效果
        self.angle = 0
        self.rotation_speed = random.uniform(-2, 2)

    def update(self):
        # 应用重力
        self.vy += self.gravity

        # 更新位置
        self.x += self.vx
        self.y += self.vy

        # 地面碰撞检测
        if self.y + self.size / 2 >= SCREEN_HEIGHT - 50:
            self.y = SCREEN_HEIGHT - 50 - self.size / 2
            self.vy = -self.vy * self.bounce  # 反弹
            self.vx *= self.friction  # 水平方向摩擦力

            self.bounce_count += 1
            if self.bounce_count >= self.max_bounces:
                self.on_ground = True

        # 边界碰撞检测
        if self.x - self.size / 2 <= 0 or self.x + self.size / 2 >= SCREEN_WIDTH:
            self.vx = -self.vx * 0.8  # 碰到边界反弹

        # 更新旋转
        self.angle += self.rotation_speed

    def draw(self, surface):
        # 旋转图片
        rotated_image = pygame.transform.rotate(self.image, self.angle)
        # 获取旋转后的矩形并居中
        rect = rotated_image.get_rect(center=(self.x, self.y))
        # 绘制到屏幕
        surface.blit(rotated_image, rect)


# 创建表情小球管理器
class BallManager:
    def __init__(self, emotion_images):
        self.emotion_images = emotion_images
        self.balls = []
        self.spawn_timer = 0
        self.spawn_interval = 30  # 每30帧生成一个新球

    def update(self):
        # 生成新球
        self.spawn_timer += 1
        if self.spawn_timer >= self.spawn_interval and len(self.balls) < 15:
            self.spawn_ball()
            self.spawn_timer = 0

        # 更新所有球
        for ball in self.balls[:]:
            ball.update()

            # 移除已经静止且超出屏幕的球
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


# 按钮类
class Button:
    def __init__(self, x, y, width, height, text, action):
        self.rect = pygame.Rect(x, y, width, height)
        self.text = text
        self.action = action
        self.is_hovered = False

    def draw(self, surface):
        # 根据悬停状态选择颜色
        color = BUTTON_HOVER_COLOR if self.is_hovered else BUTTON_COLOR

        # 绘制按钮
        pygame.draw.rect(surface, color, self.rect, border_radius=15)
        pygame.draw.rect(surface, BLACK, self.rect, 2, border_radius=15)  # 边框

        # 绘制文字
        text_surf = menu_font.render(self.text, True, WHITE)
        text_rect = text_surf.get_rect(center=self.rect.center)
        surface.blit(text_surf, text_rect)

    def check_hover(self, pos):
        self.is_hovered = self.rect.collidepoint(pos)
        return self.is_hovered

    def check_click(self, pos):
        return self.rect.collidepoint(pos)


# 主菜单类
class MainMenu:
    def __init__(self):
        # 创建按钮
        button_width = 250
        button_height = 70
        button_x = SCREEN_WIDTH // 2 - button_width // 2

        self.single_button = Button(button_x, 500, button_width, button_height, "单人模式", "single")
        self.multi_button = Button(button_x, 600, button_width, button_height, "双人模式", "multi")
        self.quit_button = Button(button_x, 700, button_width, button_height, "退出游戏", "quit")

        self.buttons = [self.single_button, self.multi_button, self.quit_button]

    def handle_input(self, event):
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:  # 左键点击
            for button in self.buttons:
                if button.check_click(event.pos):
                    return button.action
        return None

    def update(self, mouse_pos):
        for button in self.buttons:
            button.check_hover(mouse_pos)

    def draw(self, surface):
        # 绘制标题
        title_text = title_font.render("表情模仿小挑战", True, BLACK)
        title_rect = title_text.get_rect(center=(SCREEN_WIDTH // 2, 300))
        surface.blit(title_text, title_rect)

        # 绘制按钮
        for button in self.buttons:
            button.draw(surface)

        # 绘制底部提示
        hint_text = info_font.render("点击按钮选择游戏模式", True, GRAY)
        hint_rect = hint_text.get_rect(center=(SCREEN_WIDTH // 2, SCREEN_HEIGHT - 50))
        surface.blit(hint_text, hint_rect)


# 运行单人模式游戏
def run_single_player():
    """运行单人模式游戏"""
    try:
        # 检查game1.py是否存在
        if not os.path.exists("game1.py"):
            print("错误：找不到game1.py文件")
            input("按回车键返回开始界面...")
            return False

        # 使用subprocess运行game1.py
        print("正在启动单人模式游戏...")
        result = subprocess.run([sys.executable, "game1.py"])

        if result.returncode != 0:
            print(f"游戏运行出错，返回码: {result.returncode}")

        return True
    except Exception as e:
        print(f"启动游戏时出错: {e}")
        input("按回车键继续...")
        return False


# 运行双人模式游戏
def run_multi_player():
    """运行双人模式游戏"""
    try:
        # 检查game2.py是否存在
        if not os.path.exists("game2.py"):
            print("错误：找不到game2.py文件")
            input("按回车键返回开始界面...")
            return False

        # 使用subprocess运行game2.py
        print("正在启动双人模式游戏...")
        result = subprocess.run([sys.executable, "game2.py"])

        if result.returncode != 0:
            print(f"游戏运行出错，返回码: {result.returncode}")

        return True
    except Exception as e:
        print(f"启动游戏时出错: {e}")
        input("按回车键继续...")
        return False


# 重新初始化Pygame
def reinitialize_pygame():
    """重新初始化Pygame并返回screen对象"""
    pygame.quit()  # 先完全退出
    pygame.init()
    screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
    pygame.display.set_caption("表情模仿小挑战")
    return screen


# 主函数
def main():
    global screen  # 声明screen为全局变量

    # 游戏主循环
    clock = pygame.time.Clock()
    running = True

    while running:
        # 重新加载所有资源（每次循环都重新加载，确保从子游戏返回后资源是新鲜的）
        background = load_background_image()
        dataset_dir = "dataset"
        emotion_images = load_emotion_images(dataset_dir)
        ball_manager = BallManager(emotion_images)
        menu = MainMenu()

        # 内部循环，处理菜单界面
        menu_running = True
        while menu_running and running:
            # 获取鼠标位置
            mouse_pos = pygame.mouse.get_pos()

            # 处理事件
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    menu_running = False
                    running = False

                # 处理菜单输入
                result = menu.handle_input(event)
                if result:
                    if result == "quit":
                        menu_running = False
                        running = False
                    elif result == "single":
                        # 运行单人模式游戏
                        #pygame.quit()  # 关闭Pygame
                        success = run_single_player()
                        # 游戏结束后重新初始化Pygame
                        if success:
                            screen = reinitialize_pygame()
                        else:
                            menu_running = False
                            running = False
                        break  # 跳出内部循环，重新加载资源
                    elif result == "multi":
                        # 运行双人模式游戏
                        #pygame.quit()  # 关闭Pygame
                        success = run_multi_player()
                        # 游戏结束后重新初始化Pygame
                        if success:
                            screen = reinitialize_pygame()
                        else:
                            menu_running = False
                            running = False
                        break  # 跳出内部循环，重新加载资源

            # 如果还在菜单界面，继续更新和绘制
            if menu_running:
                # 更新按钮悬停状态
                menu.update(mouse_pos)

                # 更新小球
                ball_manager.update()

                # 绘制
                screen.blit(background, (0, 0))  # 绘制背景

                # 绘制小球
                ball_manager.draw(screen)

                # 绘制菜单
                menu.draw(screen)

                # 更新显示
                pygame.display.flip()

                # 控制帧率
                clock.tick(60)

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()