# NEU-DET 钢材缺陷检测复现实验

在 Windows 电脑上使用 Python 3.11、RTX 5070 和独立虚拟环境。原始数据位于同级 NEU-DET-with-yolov8 目录，训练使用本目录下的新版 Ultralytics 环境。

## 验证集结果

四组实验均使用 SGD、50 轮、输入尺寸 640、batch 8 和随机种子 42。下表统一取第 50 轮，链接指向每轮指标。YOLO11n 的 0.01 组在三种初始学习率中召回率和 mAP 最高，0.1 组精确率最高。这些结果来自单次训练，尚未在独立测试集上评估。

| 模型 | 初始学习率 | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|
| [YOLO11n](results/yolo11n_sgd_0.01_50ep/results.csv) | 0.01 | 65.97% | 75.82% | 75.67% | 44.75% |
| [YOLO11n](results/yolo11n_sgd_0.1_50ep/results.csv) | 0.1 | 71.59% | 62.97% | 68.71% | 38.46% |
| [YOLO11n](results/yolo11n_sgd_0.001_50ep/results.csv) | 0.001 | 67.10% | 69.89% | 72.11% | 42.12% |
| [YOLOv8n](results/yolov8n_sgd_0.01_50ep/results.csv) | 0.01 | 75.28% | 66.84% | 75.63% | 44.03% |

![YOLO11n 初始学习率 0.01 的训练曲线](results/yolo11n_sgd_0.01_50ep/results.png)

## 首次运行

仓库不包含数据集、虚拟环境和权重。将 [NEU-DET-with-yolov8](https://github.com/canon-ma/NEU-DET-with-yolov8) 中的 NEU-DET 数据放到本仓库的同级目录，确保下列路径存在。使用已经转换好的 YOLO 文本标签。

```text
../NEU-DET-with-yolov8/data/NEU-DET/train/images/
../NEU-DET-with-yolov8/data/NEU-DET/train/labels/
../NEU-DET-with-yolov8/data/NEU-DET/test/images/
../NEU-DET-with-yolov8/data/NEU-DET/test/labels/
```

首次启动时 prepare.py 生成 dataset、data.yaml 和 preview.png。已归档的实验结果位于 results，新实验保存到 runs。原实验的依赖版本见 [environment.txt](environment.txt)。

双击 start.cmd。脚本使用清华 PyPI 镜像 https://pypi.tuna.tsinghua.edu.cn/simple 安装依赖，记录 installed.txt，运行 YOLO11n 一轮训练。脚本只配置当前虚拟环境，不会修改系统 pip。

清华 PyPI 列表未提供所需的 Windows CUDA 12.8 版本。首次运行按 Y，或在 PowerShell 中执行 ` .\start.cmd --official-gpu`，仅从 PyTorch 官方 CUDA 12.8 索引下载 torch 和 torchvision 两个安装包。其余 pip 依赖仍走清华源。若只允许使用清华源，请按 N 并将两个可信的本地安装包放入 wheels 目录后重新运行，文件名见 wheels/README.txt。安装后脚本会执行一次 GPU 张量运算再开始训练。

模型权重独立于 pip。首次运行会下载官方权重，也可以提前将官方 yolo11n.pt 和对比用 yolov8n.pt 放在 run.py 旁。以终端打印的实际输出路径为准。

## 正式实验

在本目录的 PowerShell 中运行以下命令。第一条仅训练基线，第二条包含基线，时间有限时可以直接执行第二条。

```powershell
.\.venv\Scripts\python.exe run.py train
.\.venv\Scripts\python.exe run.py compare
```

默认使用 SGD、640 输入、batch 8、50 轮、种子 42，前 3 轮预热。显存不足可在命令末尾加 --batch 4，所有对照组保持一致。compare 依次训练 YOLO11n 的三个初始学习率 0.01、0.1、0.001 以及 YOLOv8n 的 0.01。每次都重新载入预训练权重。查看各 runs 子目录的 args.yaml、results.csv、results.png 与 weights/best.pt，核对实际学习率曲线和验证集表现。单种子结果只代表本次实验。

若数据与预训练权重未变，运行 ` .\.venv\Scripts\python.exe run.py compare --skip-completed` 即可跳过参数匹配、轮数完整且有 best.pt 的实验。未完成组会重新训练。更换数据后请省略该选项。

只根据验证集选择模型。最终测试一次，以下路径仅举例，请替换为选中的权重。

```powershell
.\.venv\Scripts\python.exe run.py test --weights .\runs\yolo11n_sgd_0.01_50ep\weights\best.pt
```

测试结果写入 runs 下的 final_test 目录内 test.json。训练日志中的验证集指标不能当作独立测试集指标。

## 数据审计

原 test 保留为独立测试集。按文件名类别在原 train 每类抽取 30 张验证图，其余每类 240 张训练图。split.csv 记录原路径、分组、去重后框数及解码 RGB 像素哈希。训练、验证、测试分别有 3356、384、446 个框。仅检查了完全相同的像素，未排除近似样本。

audit.csv 记录三条重复框和一组同图异标。删除副本中的重复框，保留 patches_101 和 patches_105 在训练集，见 preview.png 末两张。未做全量人工漏标复核，无法推断漏标率。Ultralytics 本身也会去重，不能据此宣称精度提高。

移动项目后需重新生成绝对路径。运行以下命令会从原始数据重新生成副本并覆盖同名标签，人工补标前请另存一份。

```powershell
.\.venv\Scripts\python.exe prepare.py
```
