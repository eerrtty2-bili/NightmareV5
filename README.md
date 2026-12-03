# Nightmare V5

Nightmare V5 是一个面向 B 站弹幕直播 AI 场景的中文 MoE 语言模型实验版本。

> **来源与致谢**：本项目基于 [jingyaogong/minimind](https://github.com/jingyaogong/minimind) 开发。感谢 MiniMind 项目提供模型架构、训练框架和开源社区基础。

## 模型演进

| 阶段 | 总参数 | 词表 | 主要形态 |
|---|---:|---:|---|
| V1 | 64M | 6,400 | Dense Transformer |
| V2 | 97M | 6,400 | 扩展 Dense Transformer |
| V3 | 482M | 6,400 | 1536 hidden / 16 layers Dense |
| V4 | 1,492M | 6,400 | 8 routed + 1 shared expert 的 MoE |
| **V5** | **1,571M** | **64,000** | 同 V4 结构 + 新分词器 + 2048 上下文，完成 2 epoch 预训练 |

## V5 的关键变化

1. **分词器扩容 10 倍：6,400 → 64,000**
   在合并去重后的自有语料上重新训练 BPE。同语料下平均 **1.72 字符/token**，相比旧词表提升约 **+49.5%**
   （弹幕 1.316→1.714、长文 1.273→1.853、wiki 1.044→1.864）。
   旧词表 6,400 个 token 中有 **5,209 个（81.4%）** 能以字符串匹配映射到新词表；10000 条样本的
   encode→decode 往返 **0 处不一致**。

2. **Embedding 手术式扩展**
   576 个非词表张量原样保留；5,209 行精确复制旧词表向量；58,791 行按"组成 token 的均值"初始化，
   无回退分支、无 NaN。同结构下总参数从 1,492M 增至 1,571M，增量几乎正好等于词表扩容带来的 embedding 增量。

3. **上下文 2048（全程按 2048 训练）**
   V4 的默认 `seq_schedule` 实际只训练到 256 token；V5 显式固定 `2048:1.0`，
   并把超长文档切成 ≤2048 token 的块（2,732,810 块，token 保留率 **100%**，无截断损失）。

4. **训练吞吐工程**
   预分词为 uint16 扁平流（1,369.8M token / 2.74 GB）+ 长度分桶批处理，把"每步只喂 501 token"
   的固定开销问题消掉；改用 SDPA 加性 padding mask，替换掉原先永远走手写 softmax 的慢路径。

5. **完整跑完 2 epoch 退火**
   1 个 epoch 1,088,717 步 × 2 = **2,177,434 微批**，约 **2.74B token**。
   学习率 3e-5 余弦退火到 3e-6，最终训练 loss 收敛在 **3.19**（末段 1000 点均值）。

## 训练记录

| 项 | 配置 |
|---|---|
| 硬件 | 单卡 NVIDIA GeForce RTX 5080 16GB |
| 精度 | BF16 |
| 优化器 | Muon（596 张量中 496 个）+ AdamW（79 个） |
| 梯度累积 | 32 微批 |
| 批内 token | 2048（长度分桶，按序列长度分档限批） |
| 上下文 | 2048 |
| 学习率 | 3e-5，warmup 2000，余弦退火至 3e-6 |
| 数据 | 自有合并语料，去重后 1,369.8M token；2 epoch |
| 训练时长 | 约 210 小时（8.7 天，多次续训累计） |

loss 轨迹（每 50 步记录一次的统计）：

| 阶段 | 记录点 | 起始 1000 点均值 | 末尾 1000 点均值 |
|---|---:|---:|---:|
| Epoch 1 | 17,774 | 3.903 | 3.346 |
| Epoch 2 | 21,775 | 3.291 | **3.191** |

## 本次发布内容

- **本仓库**：模型定义、加载/对话脚本、配置、Model Card、发布说明、SHA256 校验
- **权重**：`v5_pre2_1536_moe.pth`，3,338,236,981 字节（3.11 GB），BF16 存储
  - SHA256 `7c2dce7eec96c45fda5ada67c3352b37fa92a8a080495028b3810521d48fd446`
  - 权重下载：**[Hugging Face · eerrtty2/NightmareV5](https://huggingface.co/eerrtty2/NightmareV5)**（3.11 GB，已校验 SHA256）
- **不含**：SFT/DPO 权重、推理服务代码、训练数据原文

## 快速开始

```bash
# 权重：https://huggingface.co/eerrtty2/NightmareV5
pip install -r requirements.txt
# 把 v5_pre2_1536_moe.pth 放到 weights/ 下
python chat_cli.py
```

网页版流式对话：

```bash
python chat_web.py --host 0.0.0.0 --port 8899
# 浏览器打开 http://127.0.0.1:8899
```

命令行单次推理：

```bash
python -c "print('见 example_load.py')"
python example_load.py "今天直播好无聊啊"
```

## 已知限制（重要）

1. **这是预训练权重，没有做 SFT/DPO**。它不会按指令作答，会把提问当续写素材，
   可能复读、自问自答、或输出与产品人设无关的内容。这不是权重损坏，是缺少后训练。
2. 没有可用的验证集指标。本轮训练全程未切 held-out，因此**无法给出过拟合比率**，
   也无法用验证 loss 判定记忆与泛化的边界。见 `MEASURE_PLAN.md`。
3. 词表与 V4 不兼容：对比 loss 必须换算成 **bits/字符**，不能直接比 nats/token。
4. 安全对齐未做。请勿直接接入面向公众的生产环境。

## 许可证

从 MiniMind 衍生的代码沿用 Apache License 2.0，详见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。
模型权重的使用还应遵守其训练数据及相关第三方资源的适用条款。
