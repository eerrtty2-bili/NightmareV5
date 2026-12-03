# 四项泛化测量（明天执行）

目的：把"loss 3.2 好不好"从感觉变成数字。**不改任何现有产物，只读权重算 loss。**

## 先做数据侧：切 1% held-out

从 `I:\Nightmare\v5_build\flat\pretrain.u16` + `pretrain_idx.npy` 切验证集：

- 对每个 chunk 的序号做 `hash(seq) % 100 == 0` 判定（稳定、可复现，且与训练时的 shuffle 无关）
- 得到约 2.7 万个 chunk / 约 13.7M token
- **训练时必须把这 1% 排除**，否则验证集被污染；本轮训练已经用过全量，
  所以这组数字只能当"近似 held-out"（严格来说属于 in-sample 的尾部）。
  要得到干净结论，下一轮训练前先把 held-out 固化下来。

## 测量一：V5 的 valid loss 与过拟合比率

```
valid_loss  = 上述 1% 上的平均 cross-entropy（nats/token）
train_loss  = 训练日志最后 1000 个记录点的均值（当前 3.191）
ratio       = valid_loss / train_loss
```

判据：`<1.2` 健康；`1.2–1.5` 轻度过拟合；`>1.5` 记忆嫌疑。

## 测量二：与 C6 的跨词表对齐比较

C6 = `E:\Nightmare\train\weights\c6_v410_dialogue100.pth`（6400 词表）。
两边都必须换算成 **bits/字符**，因为分词不同：

```
bits_per_char = (nats_per_token / chars_per_token) / ln(2)
```

同一段文本分别用各自 tokenizer 切分后各自算 loss，再比较。
C6 的 chars/token 约 2.95（英文）/1.66（弹幕），V5 是 1.86（综合），必须逐段算、不能取平均系数。

## 测量三：分域拆解

按来源域分别算 valid loss，看短板：

| 域 | 语料 | 预期 |
|---|---|---|
| wiki / 百科 | `s01_wiki` | 应最好 |
| 代码 | 代码类 shard | 中等 |
| 长文 / 书籍 | books | 中等 |
| **直播 / 弹幕** | live，仅约 8.2M unique token | **预计最差** |

若直播域显著差于其他域，说明后面 SFT 的直播数据必须加量。

## 测量四：扰动间隙（判断记忆 vs 语义）

对 `eval/danmaku_real_v1.jsonl` 的 280 条弹幕：

1. 原文算平均 token 困惑度 `ppl_orig`
2. 用同义改写（同义句替换、语序调整、口语化）得到 `ppl_para`
3. **扰动间隙 = ppl_para / ppl_orig**

健康信号：间隙较低或随训练下降；若间隙拉大，说明在记表面形式而非语义。
基线用 C6 跑一遍，作为对照。

## 输出

跑完写成 `MEASURE_RESULTS.md`，包含上面四张表 + 一句结论：
"模型学得不错只是数据不够" / "确实欠拟合" / "存在记忆迹象"。
