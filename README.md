# GPU 推理基准测试项目（Flowers102）

本项目用于在统一数据集、统一输入配置和统一运行流程下，对多种图像分类模型进行 **GPU 推理性能测试**。  
项目重点不是分类精度，而是比较不同模型在推理阶段的资源消耗与运行表现。

主要关注的指标包括：

- 推理时延（latency）
- 吞吐量（throughput）
- GPU 功耗（power draw）
- GPU 显存占用（memory usage）
- PyTorch 峰值显存
- 固定 CPU 核数条件下的稳定性与可重复性

---

## 1. 项目目标

本项目主要用于回答下面这类问题：

- 不同模型在同一张 GPU 上推理时，谁更快？
- 不同模型的显存占用差异有多大？
- 不同模型在相同 batch size 下的功耗差异如何？
- 固定 CPU 资源后，推理结果是否更稳定、是否更便于对比？

因此，本项目更接近 **benchmark / profiling 工具**，而不是训练框架。

---

## 2. 项目特点

- 默认使用 **Flowers102** 作为输入数据集
- 支持多种常见图像分类 backbone
- 支持 **单模型测试** 与 **批量模型测试**
- 支持 **固定 CPU 核数**
- 支持控制 `DataLoader` 的 `num_workers`
- 自动输出每个 batch 的详细指标
- 自动输出每个模型的 summary CSV

---

## 3. 支持的模型

当前脚本支持以下模型：

- ShuffleNet
- MobileNetV2
- EfficientNetB0
- GoogLeNet
- ResNet18
- EfficientNetB4
- ResNet34
- ResNet50
- ResNet101
- ResNet152
- EfficientNetB7
- ViTB16
- VGG16BN

说明：

- 轻量模型：`ShuffleNet`、`MobileNetV2`
- 中等模型：`ResNet18`、`ResNet34`、`EfficientNetB0`
- 较重模型：`ResNet50`、`EfficientNetB4`、`ViTB16`
- 很重模型：`ResNet101`、`ResNet152`、`EfficientNetB7`、`VGG16BN`

对于较重模型，可能需要更小的 `batch_size` 才能稳定运行。

---

## 4. 项目目录建议

建议仓库结构如下：

```text
gpu-flower-benchmark/
├── benchmark_flowers102.py
├── run_benchmark_models.sh
├── utils_flowers102.py
├── README.md
├── requirements.txt
├── pyproject.toml
├── .gitignore
├── benchmark_results/        # 本地输出，建议忽略
└── dataset/                  # 本地数据，建议忽略
```

如果你已经整理成了新的项目目录，只要保持主脚本、工具文件和依赖文件在根目录附近即可。

---

## 5. 环境要求

建议环境：

- Python 3.10
- PyTorch
- torchvision
- numpy
- Pillow
- scipy
- NVIDIA 驱动正常可用
- `nvidia-smi` 可正常执行

### 安装基础依赖

```bash
pip install -r requirements.txt
```

### 安装 PyTorch / torchvision

由于不同机器的 CUDA 环境不同，建议根据实际 GPU 和驱动选择对应的 wheel。  
例如：

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

如果你使用 Conda 环境，可以先激活环境再安装。

---

## 6. 数据集说明

### 默认数据集：Flowers102

项目默认使用 `torchvision.datasets.Flowers102`。

优点：

- 数据集接入简单
- 类别数为 102，正式程度高于 CIFAR10 / STL10
- 适合做多模型统一推理测试

默认推荐的数据目录：

```text
dataset/flowers102
```

### 关于自动下载

如果本地不存在对应数据，`torchvision` 可能会尝试自动下载。  
如果你的服务器网络不稳定，可能会出现 SSL 或 URL 下载错误。

因此更稳妥的做法是：

- 提前准备好 `dataset/flowers102`
- 或者将旧项目中已下载好的数据目录直接复制过来

---

## 7. 主要脚本说明

### 7.1 `benchmark_flowers102.py`

这是 **单模型 benchmark 脚本**，主要功能：

- 加载指定模型
- 加载数据集
- 执行 warmup
- 进行正式测量
- 记录每个 batch 的：
  - 时延
  - 吞吐
  - GPU 功耗
  - GPU 利用率
  - GPU 显存占用
- 生成 summary CSV

适合调试、单模型验证和小规模实验。

---

### 7.2 `run_benchmark_models.sh`

这是 **批量测试脚本**，会依次运行一组模型。

适合：

- 一次性跑完整模型列表
- 固定统一配置批量生成结果
- 后续做横向比较

---

### 7.3 `utils_flowers102.py`

这是项目的工具模块，主要负责：

- 数据集加载
- DataLoader 构建
- 模型构建
- 归一化处理等公共逻辑

如果你只是在做 benchmark 参数调整，通常不需要改它。

---

## 8. 快速开始

### 8.1 单模型测试

```bash
CUDA_VISIBLE_DEVICES=0 conda run -n imagenet-bench \
python benchmark_flowers102.py \
  --dataset flowers102 \
  --network ResNet50 \
  --batch_size 32 \
  --max_samples 512 \
  --warmup_steps 10 \
  --measure_steps 20 \
  --min_measure_seconds 60
```

---

### 8.2 固定 CPU 核数的单模型测试

```bash
CUDA_VISIBLE_DEVICES=0 conda run -n imagenet-bench \
python benchmark_flowers102.py \
  --dataset flowers102 \
  --network ViTB16 \
  --batch_size 32 \
  --max_samples 512 \
  --warmup_steps 10 \
  --measure_steps 20 \
  --min_measure_seconds 60 \
  --cpu_cores 8 \
  --cpu_core_offset 0 \
  --num_workers 4
```

这个配置表示：

- 使用 GPU 0
- 使用 8 个 CPU 核
- 从 CPU 0 号核开始取，即绑定到 `0-7`
- DataLoader 使用 4 个 worker

---

### 8.3 批量测试全部模型

```bash
GPU_ID=0 CPU_CORES=8 CPU_CORE_OFFSET=0 NUM_WORKERS=4 bash run_benchmark_models.sh
```

---

## 9. 参数说明

## 9.1 数据与模型相关

### `--dataset`

数据集名称。当前推荐：

- `flowers102`

如果代码中保留了 ImageNet 支持，也可以扩展，但当前项目主要面向 Flowers102。

### `--network`

模型名称，例如：

- `ShuffleNet`
- `ResNet50`
- `ViTB16`

---

## 9.2 规模相关

### `--batch_size`

每个 batch 的图片数。

含义：

- 越大，吞吐量一般越高
- 越大，显存占用也越高
- 对重模型来说，过大的 batch size 可能导致 OOM

建议：

- 轻量模型：从 `32` 或 `64` 开始
- 重模型：从 `16` 或 `32` 开始

---

### `--max_samples`

DataLoader 单次可使用的数据池大小。

由于 benchmark 脚本一般会在数据耗尽后重新迭代，所以这个值主要影响“每轮循环的样本池”，不要求特别大。

建议：

- `512`
- `1024`

---

## 9.3 预热与测量相关

### `--warmup_steps`

预热 batch 数。

目的：

- 避开 CUDA 初始化
- 避开第一次显存分配
- 避开 kernel 首次加载
- 让正式测量更稳定

建议：

- `10`

---

### `--measure_steps`

最少测量 batch 数。

只有达到这个 batch 数之后，脚本才会进一步判断是否满足最少测量时间。

建议：

- `20`

---

### `--min_measure_seconds`

最少测量时长，单位为秒。

建议：

- 快速测试：`60`
- 更正式实验：`90` 或 `120`

---

## 9.4 设备相关

### `--gpu`

选择 GPU 编号，例如：

```bash
--gpu 0
```

通常建议和下面一起使用：

```bash
CUDA_VISIBLE_DEVICES=0
```

---

## 9.5 CPU 控制相关

### `--cpu_cores`

限制脚本最多使用多少个 CPU 核。

例如：

```bash
--cpu_cores 8
```

表示只使用 8 个 CPU 核。

---

### `--cpu_core_offset`

指定从哪个 CPU 核开始取。

例如：

```bash
--cpu_cores 8 --cpu_core_offset 0
```

表示使用：

```text
0,1,2,3,4,5,6,7
```

而：

```bash
--cpu_cores 8 --cpu_core_offset 8
```

表示使用：

```text
8,9,10,11,12,13,14,15
```

---

### `--num_workers`

DataLoader 的 worker 数。

建议：

- `cpu_cores=8` 时，可先尝试 `num_workers=4`
- 如果服务器压力大，可降低到 `2`
- 如果想减少 CPU 干扰，可设为 `0`

---

## 10. 为什么 GPU benchmark 还要固定 CPU 核数

虽然模型前向计算主要发生在 GPU 上，但 CPU 仍然参与：

- 数据加载
- 图像预处理
- Python 调度
- CUDA 调用发起
- 监控采样线程

如果 CPU 核数不固定，不同实验之间可能因为 CPU 调度差异而导致：

- 时延波动变大
- 吞吐变化
- 功耗统计不稳定

因此，固定 CPU 核数的目的不是“研究 CPU”，而是：

> 减少 CPU 侧噪声，让 GPU benchmark 更公平、更可复现。

---

## 11. 输出结果说明

默认输出目录：

```text
benchmark_results/
```

每个模型通常会生成两类文件。

### 11.1 batch 级 CSV

例如：

```text
flowers102_ResNet50_bs32_batches.csv
```

记录每个 batch 的详细指标，例如：

- `latency_ms`
- `throughput_img_s`
- `gpu_power_w_avg`
- `gpu_power_w_peak`
- `gpu_util_avg`
- `gpu_mem_used_mb_avg`
- `gpu_mem_used_mb_peak`

---

### 11.2 summary 级 CSV

例如：

```text
flowers102_ResNet50_bs32_summary.csv
```

记录整体汇总指标，例如：

- `latency_ms_avg`
- `latency_ms_p50`
- `latency_ms_p90`
- `latency_ms_p95`
- `throughput_img_s_avg`
- `gpu_power_w_avg`
- `gpu_power_w_peak`
- `gpu_mem_used_mb_avg`
- `gpu_mem_used_mb_peak`
- `peak_torch_mem_mb`
- `cpu_affinity`
- `cpu_cores`
- `num_workers`

---

## 12. 指标解释

### 时延相关

- `latency_ms_avg`：平均 batch 推理时延
- `latency_ms_p50`：中位数时延
- `latency_ms_p90` / `latency_ms_p95`：尾时延，用于反映慢 batch

### 吞吐相关

- `throughput_img_s_avg`：平均每秒处理图像数

### 功耗相关

- `gpu_power_w_avg`：平均 GPU 功耗
- `gpu_power_w_peak`：峰值 GPU 功耗

### 显存相关

- `gpu_mem_used_mb_avg`：平均 GPU 显存占用
- `gpu_mem_used_mb_peak`：峰值 GPU 显存占用
- `peak_torch_mem_mb`：PyTorch 记录的峰值显存分配

---

## 13. 推荐实验配置

### 13.1 快速验证配置

适合先跑通：

- `batch_size=32`
- `warmup_steps=10`
- `measure_steps=20`
- `min_measure_seconds=60`
- `cpu_cores=8`
- `num_workers=4`

---

### 13.2 更稳定的正式实验配置

适合正式对比：

- `batch_size=32`
- `warmup_steps=10`
- `measure_steps=20`
- `min_measure_seconds=90` 或 `120`
- `cpu_cores=8` 或 `12`
- `num_workers=4`

---

### 13.3 大模型建议

对于以下模型：

- `EfficientNetB7`
- `ResNet152`
- `VGG16BN`

如果显存不足，建议将：

- `batch_size` 降到 `16`

---

## 14. 常见问题

### 14.1 为什么准确率很低？

如果你只是把 ImageNet 预训练模型的最后分类头替换成 `102` 类，而没有在 Flowers102 上做微调，那么准确率通常会比较低。  
这不影响推理 benchmark 本身。

---

### 14.2 为什么 `cpu_cores` 显示为 `None`？

说明本次运行没有启用 CPU 限核。  
也就是没有传：

- `--cpu_cores`
- 或批量脚本中的 `CPU_CORES`

---

### 14.3 为什么 `nvidia-smi` 里 GPU 利用率有时是 0%？

这通常不是“没用 GPU”，而是：

- 显存已经占用
- 模型已经在 GPU 上
- 但 `nvidia-smi` 是瞬时采样
- 轻量模型单次推理很快，容易刚好采到空闲瞬间

如果想更清楚观察，可以用：

```bash
watch -n 0.2 'nvidia-smi -i 0'
```

---

### 14.4 为什么第一次 warmup 很慢？

因为第一次运行通常包含：

- CUDA context 初始化
- 显存分配
- kernel 首次加载
- cudnn 算法选择

这是正常现象，所以正式 benchmark 会先 warmup。

---

### 14.5 为什么 Flowers102 下载失败？

如果服务器网络不稳定，可能会出现 SSL 错误或下载中断。  
解决方法：

- 提前手动准备 `dataset/flowers102`
- 或从旧项目中复制数据目录
- 避免每次运行时临时联网下载

---

## 15. 复现实验建议

建议在仓库中同时保留：

- `requirements.txt`
- `pyproject.toml`
- `requirements-lock.txt`（可选）

如果你已经有一个能跑通的环境，可以导出精确依赖版本：

```bash
conda activate imagenet-bench
pip freeze > requirements-lock.txt
```

这两句的含义是：

- 进入当前可用的 Conda 环境
- 将当前环境中安装的全部 Python 包及其精确版本导出到文件中

这样便于之后复现环境。

---

## 16. 示例命令

### 单模型

```bash
CUDA_VISIBLE_DEVICES=0 conda run -n imagenet-bench \
python benchmark_flowers102.py \
  --dataset flowers102 \
  --network ResNet50 \
  --batch_size 32 \
  --max_samples 512 \
  --warmup_steps 10 \
  --measure_steps 20 \
  --min_measure_seconds 60 \
  --cpu_cores 8 \
  --cpu_core_offset 0 \
  --num_workers 4
```

### 批量

```bash
GPU_ID=0 CPU_CORES=8 CPU_CORE_OFFSET=0 NUM_WORKERS=4 \
BATCH_SIZE=32 MIN_MEASURE_SECONDS=60 \
bash run_benchmark_models.sh
```

---

## 17. 后续可扩展方向

后续可以继续扩展：

1. 汇总全部 summary CSV，自动生成总表
2. 计算单位图像近似能耗（J/img）
3. 自动绘制时延、功耗、显存、吞吐对比图
4. 支持不同模型使用不同 batch size
5. 支持多 GPU / 多实验并行测试

