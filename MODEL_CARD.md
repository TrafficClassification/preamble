# 双阶段流量基模 10M

本包提供包级与流级两个检查点、3,000 词 BPE 分词器、原生 PyTorch 解码器及加载示例，供论文第一部分复现。配置和源检查点指纹见 config.json。

## 模型和预训练

骨干为四层因果 Transformer，含 9,949,888 个参数。每层有 14 个查询头、7 个键值头，隐藏维度 448，前馈中间维度 1,152。使用 RoPE、RMSNorm 和门控前馈层。预训练用共享的词嵌入与输出权重预测下一 token，标签微调另外学习分类头。

包级阶段从 xjtu_prototype_set_hex.txt 派生的包序列学习，流级阶段从 xjtu_prototype_set_flow_hex.txt 派生的流序列学习，两阶段分别使用最长 64 和 1,024 token 的训练窗口。用于参数更新的记录分别为 8,519,540 和 2,241,633，另留 1,024 包和 512 条流做预训练验证。包级学习率为 0.0004，流级为 0.00005。每 2,000 步验证，连续 10,000 步无改善时早停。包级训练在 266,240 步达到上限，所选权重来自 264,000 步。该权重初始化流级阶段，最终选择 620,000 步，630,000 步早停。

## 旧划分下的分类实验

下游四个任务为 VPN6、USTC Benign、USTC Malware、CTU-13 六类。每条记录按旧数据顺序拼接最多前四个包的字节，再取前 512 字节，可能含载荷与网络标识。使用同一可见前缀评估双阶段预训练基模，并与同架构从头训练、ET-BERT 比较。自然短流按原始整条流的观测包数评估，包数不进入分类器。旧划分可能共享采集环境，所得指标的适用范围为上述协议。

全量标注 LoRA 冻结骨干，在各层 qkv、out、up、down 加秩 8、缩放系数 2 的适配器，另外训练无偏置分类头。取最后一个有效 token 的隐藏状态作输入。分类头用对应类别 token 的原始嵌入初始化。六类任务可训练 213,632 个参数，十类任务为 215,424 个参数。每个训练目录中的 best.pt 与 result.json 一起使用。RESULTS.md 按同一批预测汇总总体及自然 1–2、1–4 包结果。

## Preamble-10M 推理性能

论文中的 VPN6 六分类器在部署前将 LoRA 权重合并到骨干，推理时使用 CUDA Graph 回放。测速使用 VPN6 验证集的 256 条自然短流，每条含 1–4 个包，最多取 512 字节。硬件为 RTX 3090，使用 PyTorch 2.4.1 和 BF16 自动混合精度。

| 批量 | 指标 | 实测结果 |
|---:|---|---:|
| 1 | 单流延迟 p50 | **0.73 ms** |
| 1 | 单流延迟 p95 | 0.83 ms |
| 32 | 原顺序吞吐量 | **2,534 条流/秒** |
| 32 | 按有效 token 数排序后的吞吐量 | **3,970 条流/秒** |

输入已驻留 GPU，计时包含分类头和类别选择，排除收包、分词、主机传输、排队、排序、合并权重和图捕获。预热后统计 768 次单流调用的延迟，吞吐量取 5 次遍历的中位数。

直接运行 `python inference.py` 会提取预训练骨干的特征。若要运行优化后的分类器，请使用自己训练的末个有效 token 读出适配器和分类头。目录中需包含 `best.pt` 和 `result.json`。公开仓库不包含 VPN6 适配器、分类头和测速样本。

```python
from inference import ClassifierRunner, load_classifier

model, classes = load_classifier("my_adapter", device="cuda", merge_lora=True)
runner = ClassifierRunner(model, classes, use_cuda_graphs=True)
prefixes = [bytes(range(i, i + 64)) for i in range(32)]  # 替换为真实流前缀
labels = runner.classify(prefixes, batch_size=32, sort_by_length=True)
```

合并只影响内存中的模型。CUDA Graph 按批量和补齐后的长度缓存，长度向上取整到 32 个 token 的倍数。批量 1 和 32 使用图回放，其他批量按即时模式执行。按长度排序后，输出标签会还原到输入顺序。每个工作线程和 CUDA 流使用独立的 runner，运行期间保持模型不变。

运行 `python test_inference.py -v` 可用临时合成适配器自测。自有数据测速时，将 256 条流前缀逐行写成十六进制字符串，运行 `python benchmark_inference.py my_adapter prefixes.hex --mode graph`。参数 `--mode merged` 测合并后的即时执行，`--mode lora` 测原始适配器。

## 使用

依赖 PyTorch 2.4 或以上、safetensors、tokenizers 和 NumPy。运行以下命令核验文件并测试两阶段模型中的流级检查点。

```sh
sha256sum -c SHA256SUMS
python inference.py
```

```python
from inference import load_backbone, encode, load_classifier, classify

net = load_backbone("stage2", device="cuda")
h = encode(net, bytes(range(64)))  # 1 × 448，示例输入
# 指向一个已完成的双阶段 LoRA 实验的目录
model, classes = load_classifier("runs/vpn6/lora/seed0", device="cuda")
label = classify(model, classes, bytes(range(64)))
```

对真实流传入符合上文观测规则的包前缀。预测标签和类别顺序取自该任务的 result.json。发布候选包仅含项目骨干和分词器，实验输出中的适配器按任务与种子区分。

## 预训练复现

reproduce 目录包含原训练循环、选定的验证行号以及准备两阶段 BPE 缓存的入口。程序核对 stage1_train.bin 与 stage2_train.bin 的 SHA-256、右填充和训练样本数，按固定种子 42 训练。这两份分词缓存和原始预训练语料都不随本仓库发布。ET-BERT 权重由原作者提供。

```sh
CUDA_VISIBLE_DEVICES=0 python reproduce/pretrain.py --corpus /path/to/bpe_corpus --output /path/to/run
```
