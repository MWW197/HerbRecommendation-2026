# 中药处方推荐 · Herb Recommendation 2026

给定每位用户的症状集合，从 805 味药材中推荐 5 味。这里保留的是历史提交 0.19364698 对应的固定配置（pair_count_static）。运行一次 train.py 即可从课程文件开始训练，并写出 submission.csv。

## 1. 准备课程文件

将原始课程包解压到仓库旁边。也可以放到其他位置，运行时用 --data-root 指向同时包含 data 和 features 的目录。无需复制课程包中的 Python 文件或下载额外模型。

~~~text
工作目录/
├── HerbRecommendation/
│   ├── train.py
│   ├── config.json
│   ├── requirements.txt
│   └── src/
└── Herb_Recommendation_2026/
    ├── data/
    │   ├── items.csv
    │   ├── symptoms.csv
    │   ├── user_features.csv
    │   ├── train_interactions.csv
    │   └── test.csv
    └── features/
        ├── herb_bge.npz
        └── symptom_bge.npz
~~~

监督标签来自 train_interactions.csv。课程提供的两份 BGE 文件包含 512 维名称向量。程序会核对向量与词表的 ID 和名称。训练中使用 test.csv 里的无标签症状，先由在课程数据上训练的教师模型生成软目标，再做蒸馏和一致性训练。请保留原始 ID 和测试集划分，部分专家按用户 ID 分段进行样本加权。

## 2. 安装环境

实测平台为 Windows、Python 3.12.10、NVIDIA GeForce RTX 5060 Laptop GPU、PyTorch 2.10.0+cu128 和 CatBoost 1.2.8。需要 NVIDIA 显卡及支持相应 CUDA 运行时的驱动。训练使用第一张可见 GPU，部分特征构造和线性代数计算在 CPU 上执行。

在仓库根目录打开终端。以下命令使用独立的 Conda 环境，已有 Python 3.12 环境时可跳过前两行。

~~~powershell
conda create -n herb-repro python=3.12 -y
conda activate herb-repro
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -c "import torch, catboost, numpy; print(torch.__version__, catboost.__version__, numpy.__version__); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
~~~

若自检显示 CUDA 不可用，请先确认当前解释器和 PyTorch 的 CUDA 版本。若报缺少 catboost，请在执行 train.py 的同一个环境内安装 requirements.txt。

## 3. 从头训练与导出

按上面的目录摆放后，在仓库根目录执行以下命令。

~~~powershell
python -u train.py --data-root ../Herb_Recommendation_2026 --output submission.csv
~~~

相对路径以启动命令时的工作目录为准。省略 --output 时默认写入该目录下的 submission.csv，同名文件会被覆盖。每次启动都会从头训练，所有候选、特征、软目标和模型参数都在本次运行中生成，无需已有权重或中间文件。

程序检查课程原始划分，包含 27,012 个训练用户和 6,753 个测试用户，症状词表大小为 390。完成后终端显示 Wrote 6753 rows。CSV 使用带 BOM 的 UTF-8 编码，表头为 user_id,item_ids。每行对应一个测试用户，第二列是按推荐顺序排列的 JSON 数组。写入前程序会检查用户覆盖情况和每行 5 个互异药材 ID 的取值范围。

## 4. 固定模型流程

1. **候选生成和残差学习**。对症状集合与药材集合联合去重，保留 23,257 条训练处方。用四折交叉构造训练特征，每折只用其余三折建立检索库和图。树模型使用 75 个候选，图分支使用 100 个候选。CatBoost 在 GPU 上训练 512 轮，深度为 6。异构图网络隐藏维度为 64，训练 20 轮。
2. **Mixup 与专科模型**。对存在共同症状的样本按候选药材 ID 对齐后混合，训练 16 轮。图分支按 75% Mixup 和 25% 基础图模型组合，再与核检索和树模型融合。按症状表示聚为六组，训练局部专家，并在路由置信度较低时保留基础结果。
3. **单症状和知识蒸馏**。将训练支持数达到 50 的单症状组合单独处理。结合 PLE、MMoE、处方长度联合模型、局部核岭回归、多教师预测和指数移动平均教师。对多症状组合加入症状对残差。
4. **多症状重排**。限定在 DCNv2 基线的前 20 个候选内。分支 A 先在所有样本上预训练 DCN-Mix，再分组微调。分支 B 以 41、233、587、809 为种子训练不同深度和 dropout 的 DCNv2，训练 40 轮，随后根据相似症状处方的药材共现关系调整第 3 至 20 名。

最终采用固定分层权重。单症状直接保留前级结果。多症状组按下表混合两分支的候选分数，稳定降序排序后取前 5 味药材。

| 症状数 | 分支 A | 分支 B |
| --- | ---: | ---: |
| 2 | 0.12 | 0.88 |
| 3 | 0.92 | 0.08 |
| 4 及以上 | 0.65 | 0.35 |

## 5. 代码与复现范围

- train.py 处理命令行、输入校验、全量训练和导出。
- config.json 保存主要模型配置。balanced 和 teacher_mix 对应单症状与长度模型，dcn_co_multi_off 对应前级交叉网络，adapt_groups、heterogeneous 和 weights 控制最终两分支与分层权重。
- src/base_training.py、src/graph_fusion.py 和 src/mixup.py 负责基础训练。src/ensemble.py 串联后续专家，src/dcn_mix.py 实现分层训练和条件共现重排。

固定随机种子能减少波动。GPU 上的浮点归约和训练过程仍可能产生数值差异，尤其是第 5、6 名接近时，重新训练可能改变少数用户的推荐集合。0.19364698 标识原始实验版本，每次运行只生成预测文件。
