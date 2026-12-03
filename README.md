<h1 align="center">SED-CPU</h1>

<p align="center">支持 CPU 训练的 SED 噪声标签学习复现仓库，补充 Stanford Dogs 数据集与 venv 环境说明。</p>

<p align="center">
  <a href="requirements.txt"><img src="https://img.shields.io/badge/Python-3.8%20%7C%203.9-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.8 或 3.9"></a>
  <a href="requirements.txt"><img src="https://img.shields.io/badge/PyTorch-1.12.0-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 1.12.0"></a>
  <img src="https://img.shields.io/badge/CPU-Ready-2563EB?style=flat-square" alt="支持 CPU 训练">
  <a href="https://github.com/NUST-Machine-Intelligence-Laboratory/SED"><img src="https://img.shields.io/badge/Fork-SED-6F42C1?style=flat-square&logo=github&logoColor=white" alt="Fork from SED"></a>
</p>

<p align="center">
  <a href="#快速开始">快速开始</a> ·
  <a href="#数据集">数据集</a> ·
  <a href="#训练命令">训练命令</a> ·
  <a href="#实验结果">实验结果</a> ·
  <a href="#复现记录">复现记录</a>
</p>

---

## 简介

SED-CPU 是 [SED](https://github.com/NUST-Machine-Intelligence-Laboratory/SED) 的个人 fork，保留原项目的噪声标签学习流程，并补充 Stanford Dogs 数据集支持、CPU 训练示例和更清晰的虚拟环境安装说明。

原项目通过样本选择、均值教师标签校正、类别平衡重加权和一致性正则化，在合成噪声与真实噪声数据集上学习更稳健的特征表示。

> 本仓库未声明独立许可证。上游项目与第三方数据集的权利请分别查阅其原始页面。

## 主要改动

| 改动 | 内容 |
|---|---|
| **Stanford Dogs** | 新增数据加载、下载脚本和 ResNet 模型分支 |
| **CPU 训练** | 提供 `--gpu -1` 命令示例，保留 GPU 训练方式 |
| **依赖管理** | 使用 `requirements.txt` 与 venv，移除 conda 依赖 |
| **复现记录** | 整理环境配置、数据准备和训练过程 |

## 快速开始

### 1. 创建虚拟环境

```bash
python -m venv svenv
```

Windows：

```powershell
svenv\Scripts\activate
```

Linux / macOS：

```bash
source svenv/bin/activate
```

### 2. 安装依赖

```bash
python -m pip install -r requirements.txt
```

如果下载速度较慢，可以临时使用镜像源：

```bash
python -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 3. 准备数据

将数据放到脚本预期的目录，或使用仓库提供的下载脚本。不同数据集的目录结构见下一节。

### 4. 运行训练

先确认脚本参数：

```bash
python main.py --help
python main_web.py --help
```

CPU 训练示例见[训练命令](#训练命令)。

## 数据集

| 数据集 | 入口脚本 | 说明 |
|---|---|---|
| CIFAR100N / CIFAR80N | `main.py` | 基于 CIFAR-100 构造闭集 / 开集噪声数据 |
| Web-Aircraft / Web-Car / Web-Bird | `main_web.py` | 真实世界噪声数据集 |
| Stanford Dogs | `main_web.py` | 120 个狗品种，约 20,000 张图像 |

### Stanford Dogs

运行下载与整理脚本：

```bash
python download_stanford_dogs.py
```

脚本会生成：

```text
Datasets/
└── stanford-dogs/
    ├── train/
    │   └── n02085620-Chihuahua/
    └── val/
        └── n02085620-Chihuahua/
```

如果自动下载失败，可从 [Stanford Dogs 原始页面](http://vision.stanford.edu/aditya86/ImageNetDogs/) 获取数据，并手动整理为上述结构。

## 训练命令

### CIFAR-100N · CPU

```bash
python main.py --warmup-epochs 5 --epochs 20 --batch-size 16 --lr 0.01 --warmup-lr 0.01 --noise-type symmetric --closeset-ratio 0.2 --lr-decay cosine:5,5e-4,20 --opt sgd --dataset cifar100nc --gpu -1
```

### Stanford Dogs · CPU

```bash
python main_web.py --warmup-epochs 5 --epochs 20 --batch-size 16 --lr 0.005 --warmup-lr 0.005 --lr-decay cosine:5,5e-4,20 --weight-decay 5e-4 --opt sgd --dataset stanford-dogs --gpu -1
```

<details>
<summary>展开 GPU 训练示例</summary>

CIFAR-100N：

```bash
CUDA_VISIBLE_DEVICES=0 python main.py --warmup-epochs 20 --epochs 100 --batch-size 128 --lr 0.05 --warmup-lr 0.05 --noise-type symmetric --closeset-ratio 0.2 --lr-decay cosine:20,5e-4,100 --opt sgd --dataset cifar100nc --gpu 0
```

Stanford Dogs：

```bash
CUDA_VISIBLE_DEVICES=0 python main_web.py --warmup-epochs 10 --epochs 100 --batch-size 32 --lr 0.005 --warmup-lr 0.005 --lr-decay cosine:10,5e-4,100 --weight-decay 5e-4 --opt sgd --dataset stanford-dogs --gpu 0
```

</details>

> CPU 训练速度明显慢于 GPU。建议先使用较小 epoch 和 batch size 验证流程，再决定是否投入完整训练。

## 实验结果

<h3 align="center">CIFAR100N 与 CIFAR80N</h3>

<p align="center">
  <img src="Table1.png" width="760" alt="CIFAR100N 与 CIFAR80N 实验结果">
</p>

<h3 align="center">Web-Aircraft、Web-Bird 与 Web-Car</h3>

<p align="center">
  <img src="Table2.png" width="760" alt="Web-Aircraft、Web-Bird 与 Web-Car 实验结果">
</p>

<details>
<summary>展开组件消融实验</summary>

<p align="center">
  <img src="Table3.png" width="760" alt="CIFAR100N 组件消融实验结果">
</p>

</details>

## 方法流程

<p align="center">
  <img src="Figure.png" width="760" alt="SED 方法流程">
</p>

## 复现记录

完整的环境配置、数据准备和训练过程见 [SED项目复现学习实录.md](SED项目复现学习实录.md)。

## 注意事项

- Windows 下安装 `pyvips` 可能还需要安装 libvips C 库，并将 `bin` 目录加入 `PATH`。
- `requirements.txt` 固定了较旧的 PyTorch 与依赖版本，建议使用 Python 3.8 或 3.9。
- CPU 模式通过 `--gpu -1` 设置可见 GPU；训练脚本会在无可用 CUDA 设备时回退到 CPU。
- 数据集、模型权重和训练输出不应提交到仓库。

## 致谢

- [SED 原项目](https://github.com/NUST-Machine-Intelligence-Laboratory/SED)：方法与原始实现。
- [Stanford Dogs](http://vision.stanford.edu/aditya86/ImageNetDogs/)：新增数据集支持。
- 所有参与复现、测试和反馈的用户。
