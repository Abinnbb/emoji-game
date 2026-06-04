## Introduction
本项目聚焦边缘计算与计算机视觉技术的融合，打造一款基于 NVIDIA Jetson 系列硬件的表情包模仿小游戏

## Installation
### win/linux
conda create -n emotion python=3.11
conda activate emotion
pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cu118
pip install numpy==1.24.0 opencv-python==4.6.0.66 pillow==11.3.0 pygame==2.6.1 statistics==1.0.3.5

### jetson
conda create -n emotion python=3.11
conda activate emotion
参考网址：https://forums.developer.nvidia.com/t/pytorch-for-jetson/72048
安装对应jetson版本的torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 
pip install numpy==1.24.0 opencv-python==4.6.0.66 pillow==11.3.0 pygame==2.6.1 statistics==1.0.3.5


## Model Weights
### 人脸检测模型
保存在models目录
### 表情分类模型
使用resnet18，经过微调后，保存在work_space

## start
cd emotion 
python start.py
