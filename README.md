# 数据闭环驱动的选择题答题卡识别与复核系统

面向教师的拍照批改原型。系统支持英语 60 题卡和 Wild-OMR 40 题卡，提供拍摄质量提示、逐题笔迹复核、异常反馈和版本回滚。仅处理选择题，印刷题号 OCR 用于离线校验。

## 查阅入口

- **版本 v1.0 的权重与复现实验材料**　下载附件 `choice-sheet-models-v1.0.zip`。在仓库首页也可直接打开 Releases。
- [批改、反馈和版本切换接口](答题卡批改系统/backend/app/main.py)
- [选项采样](答题卡批改系统/backend/app/services/sheet.py) · [逐题复核](答题卡批改系统/backend/app/services/review.py) · [标注平台接口](答题卡批改系统/backend/app/services/labelstudio.py)
- [训练与等量选样](答题卡批改系统/backend/tools/course_train.py) · [锁定集评估](答题卡批改系统/backend/tools/course_eval.py) · [题号识别](答题卡批改系统/backend/tools/course_ocr.py)
- [检测及 OCR 指标](进化账本.csv) · [跨模板回放](双模板回放对照.csv)

## 一次反馈如何进入下一轮

服务保留图像、原始预测快照和当时模型版本，按图像摘要合并重复反馈。英语卡通过 Label Studio 公开 API 创建预标注任务。校正结果导出为检测标签及题号裁片，数据清单与训练配置、代码摘要一起存档。新版本通过校验后可切换与回滚。Wild-OMR 卡没有教师答案时只输出作答，反馈单独保存。

## 重放检测评估

1. 下载仓库源码并解压。将版本附件解压到与本 README 相同的目录，合并同名文件夹。确认 `答题卡批改系统/backend` 里同时有 `tools`、`dataset_choice_v1`、`course` 和 `models`。
2. 在 Windows 和 Python 3.13 环境下进入 `答题卡批改系统/backend`，运行以下命令。

```powershell
python -m pip install -r requirements-test.txt
python -B -m tools.course_eval --versions K0 F R K2
```

3. 对照 `course/metrics.json` 和 `course/replay.json`。检测置信度阈值为 0.35，IoU 阈值为 0.5。5 张锁定历史图共 1,195 个参照框。K0 漏框 9、误框 11，F 为 6、0，R 为 3、5，K2 为 4、0。时延因硬件而异。

## 权重位置与证据范围

相对 `backend` 的路径如下。

| 作用 | 文件位置 |
|---|---|
| 最新一轮对照检测器 K2 | `course/runs/K2/weights/best.onnx` 和同目录 `best.pt` |
| 冷启动与两组控制实验 | `course/runs/{K0,F,R}/weights/` |
| 002 回流演练 | `course/runs/L1/weights/` |
| 新拍卡首轮使用的 v5 | `models/yolov8n-sheet-v5.onnx` |
| 印刷题号识别头 | `course/ocr/*.npz`，完整训练另需 PP-OCRv6_medium_rec 底座 |

`course/protocol.json` 固定划分及训练代码摘要。每版 `manifest.json`、训练目录的 `args.yaml` 和 `results.csv` 用于审计。发布副本对模型元数据里的本机用户名进行了等长替换，原始训练记录保留在本地，发布摘要见附件清单。

F 与 R 各增加 6 张图，F 误框更少，R 漏框更少。L1 用程序校正的样例验证流程，20 张真人标注用于计时对照。历史留出图的检测指标不能当作整卷判分准确率。权重和实验裁片限课程查验。发布副本不含登录配置、学生姓名栏、个人报告或完整公开数据集。

## 本机启动

在独立环境安装 `requirements-course.txt`，从 backend 目录执行 `python -B -m tools.course_start`。查看本机 18501 端口的批改页和 18086 端口的 Label Studio。初次运行会生成本机配置，勿提交生成的凭据、数据库或日志。完整历史演练摘要见 `course/evidence`。
