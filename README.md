# 从翁家翌的启发式学习到笔记本手势识别

杨林 ｜ 2026-12-31 ｜ 暂停研究，保留当前结果 ｜ [MIT](LICENSE)

本项目用笔记本摄像头识别石头、剪刀、布，并在空框、自然放手、拿杯时尝试拒识。核心问题是通过失败回放修改程序能带来多少改进。当前快照标签为 `research-pause-2026-12-31`。

## 最近一次独立盲测

| 方法 | 正例首次认对 | 负例误触发 | 综合通过 |
|---|---:|---:|---:|
| MediaPipe 稳定版 | 17/24 | 0/24 | 41/48 |
| 纯几何 B | 18/24 | 5/24 | 37/48 |
| 启发式改进融合 | 12/24 | 0/24 | 36/48 |
| 初始融合 | 11/24 | 0/24 | 35/48 |
| 自训轻量 CNN | 8/24 | 2/24 | 30/48 |

改进融合比初始融合多通过一个片段，仍落后 MediaPipe 五个片段。结果仅覆盖同一人的日常、逆光、旋转和远距离录像。[协议](融合决策启发式学习与挑战盲测任务书.md) · [原报告](snapshot/eval_outputs/challenge/batch_20261231_181017/挑战盲测报告.md) · [独立复查](挑战盲测独立复查.md) · [外部静态图复核](外部素材复核.md)

## 本地运行

从仓库根目录执行。以下为 Windows PowerShell 命令，使用 Python 3.14 和项目独立虚拟环境。准备脚本从本仓库复制自训权重，从 Google 下载官方模型并检查冻结哈希，已有文件不匹配时停止。

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-snapshot.txt
.\.venv\Scripts\python.exe -X utf8 prepare_snapshot.py
.\.venv\Scripts\python.exe -X utf8 challenge_blind.py --check-lock
.\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests
```

需要交互时，运行 `python -m rps_hl.practice --version B`（使用上面的虚拟环境解释器）打开摄像头练习。用 `python challenge_blind.py --gui` 采集自己的四场挑战录像，按空格才开始录制，按 R 补拍，按 Q 退出。清单沿用历史顺序，若要开展下一轮独立研究，请在独立分支另行随机化和冻结。

## 快照边界

- [研究方案](研究方案.md) · [初版到 B](第三阶段开发记录.md) · [独立揭晓](第四阶段揭晓结果.md) · [三方案对比](三方案同场对比.md) · [融合开发](融合决策启发式开发记录.md)
- [快照](snapshot/)保留自训 CNN 权重、训练日志、各阶段逐段评分、盲测报告与外部图片预测记录。工作目录中的 models 和 eval_outputs 仍用于本地运行。历史开发记录中的“本地”描述指当时的状态。
- 原始摄像头画面、逐帧日志、特征缓存、虚拟环境和第三方素材未发布。可核算已公布的分数、运行测试和采集自己的录像。重训及历史原始录像回放依赖本机数据，部分研究脚本绑定历史场次目录。下方导读保留原始本地资料路径，在线访问请用[来源清单](资料库/来源清单.csv)。
- 本项目原创代码和随附原创文档按 MIT 发布，保留杨林署名及许可声明。第三方软件、模型、论文和数据各自适用原许可。

## 早期资料导读

**建议先读作者的中文实验策略，再看图像分类代码。** 这项研究可以问得很具体：在同一批摄像头画面上，用失败样本反复修改识别程序，能否比冻结的初版更稳定地分清石头、剪刀、布，并在没有目标手势时少误报？

[翁家翌（Jiayi Weng）个人主页](https://trinkle23897.github.io/cv/)列出的职务是 OpenAI 研究工程师。原文是个人技术博客，文末明确区分了个人观点与雇主立场。在查到的原文、附录和作者仓库中，未找到他本人完成笔记本摄像头手势识别的实验。可复刻的是他修改程序、对照和选优的流程。这里提出的手势任务属于迁移研究。

## 先看原作

| 材料 | 本地入口 | 重点 |
|---|---|---|
| 2026-05-07 [Learning Beyond Gradients](https://trinkle23897.github.io/learning-beyond-gradients/) | [中文全文](资料库/01_原作/learning-beyond-gradients/learning-beyond-gradient.md) · [实验指定的历史版](资料库/01_原作/LBG_实验引用版.md) | 理解 Heuristic Learning（HL）如何利用回放、日志和失败样本修改程序。历史版按后文附录指定提交保存。 |
| 2026-12-24 [Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/) | [中文全文](资料库/01_原作/beating-neural-nets/beating-neural-nets.md) · [中文复现实验附录](资料库/01_原作/beating-neural-nets/REPRODUCE.zh.md) | 重点读 ImageNet、跨任务视觉实验和附录。开发时用编程模型，部署时运行产出的程序。 |
| 12 月 28 日灵巧手补记 | [仿真说明](资料库/01_原作/beating-neural-nets/unitree/README.md) · [控制程序](资料库/01_原作/beating-neural-nets/unitree/365b.py) · [初始提示](资料库/01_原作/beating-neural-nets/prompts/unitree/prompt.txt) | 程序根据落笔初态选择循环动作的起点，解决仿真控制问题。摄像头识别要从像素判断人的手形，最相关的是上面的视觉实验。 |
| 12 月 30 日 [南京大学后续预印本](https://arxiv.org/abs/2612.48653) | [论文](资料库/02_论文/HL视觉扩展_2612.48653.pdf) · [实验策略](资料库/03_数据与工具/HL扩展_实验策略.md) · [评估细节](资料库/03_数据与工具/HL扩展_评估.md) | Zeng 和 Long 的独立扩展，讨论怎么区分前后模块的贡献。适合定位手部提取与分类谁出了错。 |

### 作者到底给了程序什么

从[从零开始的提示](资料库/01_原作/beating-neural-nets/prompts/imagenet/6.3/seed.md)读到[原版探索策略](资料库/01_原作/beating-neural-nets/prompts/imagenet/6.3/original/explore-policy/SKILL.md)，再对照[第二轮任务书](资料库/01_原作/beating-neural-nets/prompts/imagenet/6.3/round-2/task.md)、[改版提示](资料库/01_原作/beating-neural-nets/prompts/imagenet/6.3/revised.md)和[改版探索策略](资料库/01_原作/beating-neural-nets/prompts/imagenet/6.3/revised/explore-policy/SKILL.md)。这些是原始研究材料，无需安装。作者在共同起点上比较不同候选，用开发集选出 Z，再以 Z 为起点选出 U。对手势任务最有用的做法是找出各候选判断不同的画面，检查一次修改修好了哪些错误，又破坏了哪些原本正确的结果。

**无神经网络仍允许用数据拟合参数。** 作者的 ImageNet 任务禁止神经网络、预训练特征和梯度下降，允许从训练图像和标签学习统计量。入选程序用 Fisher 向量表达局部图像特征，再用岭回归求分类权重。可读[推理程序](资料库/01_原作/beating-neural-nets/imagenet/6.3/model/model.py)、[跨任务方案](资料库/01_原作/beating-neural-nets/four-cv-tasks/plan.md)、[HOG 对照](资料库/01_原作/beating-neural-nets/four-cv-tasks/hog.py)和[结果表](资料库/01_原作/beating-neural-nets/four-cv-tasks/scores.csv)。仓库也含神经网络对照代码，不能把整个仓库统称为无神经网络实现。

### 哪些结果已核过

| 6.3 版本逐图记录 | Top-1 | Top-5 |
|---|---:|---:|
| [ImageNet 官方验证集](资料库/01_原作/beating-neural-nets/imagenet/6.3/evaluation/valid.csv.gz) | 32,997 / 50,000 = 65.994% | 41,948 / 50,000 = 83.896% |
| [ImageNetV2 Matched Frequency](资料库/01_原作/beating-neural-nets/imagenet/6.3/evaluation/v2.csv.gz) | 5,212 / 10,000 = 52.120% | 7,143 / 10,000 = 71.430% |

按每行真实标签和预测列重算，首行与正文的 66.0% 和 83.9% 一致。不同测试集分开报告。这里只核对了已发布记录的算术，未重新训练或推理，也不能据此预测手势准确率。作者在中文附录注明首版划分、首轮部分辅助脚本及中间缓存缺失，原始搜索过程无法逐步还原。

## 转入手势研究

- **[手势资料与研究设计](资料库/手势资料与研究设计.md)** 按分割、特征、分类、拒识和评测整理阅读顺序，附数据集与官方文档。
- **[石头剪刀布样例包](资料库/03_数据与工具/MediaPipe_RPS样例.zip)** 可先离线检查输入与标签。共 500 张，四个文件夹各 125 张。没有启动摄像头。
- **[来源清单](资料库/来源清单.csv)** 记录仓库提交、下载地址和单文件 SHA-256。[核验结果](资料库/复核记录.txt)可用[脚本](资料库/复核资料.py)复查。在项目根目录执行 `py -3 -X utf8 资料库/复核资料.py`，需 Git、Pillow、PyMuPDF，脚本只读本地文件。

资料采用定向检索，覆盖作者博客和 GitHub 附录、arXiv、IEEE Xplore、出版商与工具官方文档。主要检索词包括 `Jiayi Weng Heuristic Learning`、`Beating Neural Nets with Code`、`hand gesture recognition convexity defects background subtraction`、`HOG hand gesture recognition`、`HaGRIDv2`、`IPN Hand`、`rps_data_sample.zip`。优先保留能识别任务、输入、评测条件或下载来源的材料。未把新闻转述当作实验结果，也未做穷尽式系统综述。

作者仓库取浅克隆，跳过 Git LFS，大文件可能是指针。未下载全量训练库和模型权重。第三方原件保留原作者及许可，引用时请使用各自原始出处。散存的上游说明含仓库相对链接，完整导航请从来源清单或对应项目主页进入。
