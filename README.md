# 分层预填充与 KV 缓存卸载 · Layer-wise Prefill with Host KV Offload

**论文作者 / Paper author**　M.M.O.Fantaschan（范立鹏）

[论文 PDF](output/pdf/Layerwise-Prefill-Host-KV.pdf) · [论文 Markdown](output/pdf/Layerwise-Prefill-Host-KV.md) · [早期方案与取舍](docs/prefill-alternatives.md) · [English summary](#english-summary) · [实验 Notebook](pd-pro2000/chat.ipynb) · [公开记录](pd-pro2000/results.zip)

> **硬件限制与后续验证**  
> 受硬件资源限制，本次使用两张显存均为 16 GB 的 RTX PRO 2000 Blackwell，仅通过 PyTorch 分配器限额模拟 P 端显存受限。我们尚未使用两张物理显存容量不同的显卡进行实测。后续将继续在真实异构双卡上验证，重点考察 16 GB 预填充卡与 48 GB 解码卡组合的显存占用、交接时延和生成一致性。

在一台机器上，预填充卡能装下模型，却放不下整段输入的 KV 缓存，还能由它完成全部预填充吗？本项目用两张 RTX PRO 2000 Blackwell 测试了这个问题。**在 1,130 MiB 的 PyTorch 分配器限额下，常规整段预填充因显存不足而中止，分层方案完成了 16,384 token 的输入，并由第二张卡继续生成。**

## 为什么按层处理

将长提示词拆成 A、B 两段后，B 的每层查询仍需读取 A 的同层键值。若先独立计算两段，再拼接 KV，B 的隐藏状态就缺少前缀信息。若先移走 A，再逐层读回，又会增加传输量。

本实验将模型层放在外循环，把输入块放在内循环。预填充卡 P 在每层开始时根据剩余显存选择块长，按全局位置和因果掩码处理全部块。最后一个查询用完本层 KV 后，P 把它完整写入主机锁页内存，释放本层缓存，再用整段隐藏状态计算下一层。所有层完成后，解码卡 D 接收 KV。首个 token 由 P 的末位置分数决定，D 生成后续 token。

```mermaid
flowchart LR
    A["输入 Prompt"] --> P["GPU 0 · Prefill<br/>逐层计算，层内动态分块"]
    P -->|"每层完成后迁移 KV"| H["主机锁页内存<br/>保留完整 FP16 KV"]
    H -->|"所有层完成后交接"| D["GPU 1 · Decode"]
    P -->|"首个 token"| D
    D --> E["后续生成"]
```

## 实测结果

模型为 Qwen2.5-0.5B-Instruct，采用 FP16、完整因果注意力和贪心解码。下表只列出实测数据，论文第 8 节另列 16 GB 与 48 GB 异构组合的容量推算。

| 输入 token | P 限额 MiB | 每层块数 × 块长 | P 峰值分配 MiB | 主机 KV MiB | 不限额单卡参考 MiB |
|---:|---:|---:|---:|---:|---:|
| 4,096 | 1,536 | 8 × 512 | 992.70 | 48 | 1,149.35 |
| 4,096 | 1,280 | 16 × 256 | 987.07 | 48 | 1,149.35 |
| 8,192 | 1,536 | 16 × 512 | 1,021.85 | 96 | 1,340.42 |
| 16,384 | 1,130 | 512 × 32 | 1,056.14 | 192 | 1,722.54 |

16K 输入下，模型基线加全部 KV 至少要 1,142.17 MiB，已经超过 P 的限额。分层计算只需在 P 保留当前层的 8 MiB KV。P 的峰值分配比不限额单卡整段参考低 **38.69%**。该降幅包含动态分块与缓存迁移的共同影响。两卡各加载一份模型，整机总显存和吞吐量需要另行评估。

四组长输入均从开头找回校验码 `7392`。这四组输入和一组普通对话的输出 token 序列均与单卡一致。首步 logits 仍存在浮点差异。测试环境的 CUDA 对等访问查询返回不可用，实测数据全部来自主机内存中转路径。

## English summary

> **Hardware limitation and next steps**  
> Due to limited hardware availability, we used two identical 16 GB RTX PRO 2000 Blackwell GPUs and capped the PyTorch allocator on the prefill GPU. We have yet to test two GPUs with different physical memory capacities. We will continue validation on such a pair, focusing on memory use, handoff latency, and output consistency with a 16 GB prefill GPU and a 48 GB decode GPU.

**Research question.** Can a GPU run the entire prefill pass when it can hold the model weights but cannot retain the full key-value cache for a long prompt?

**Method.** The prefill GPU processes all prompt chunks in one Transformer layer before moving to the next. It chooses a chunk size from the available memory budget. Each query can still attend to all earlier positions in the same layer. Once the last query has used that layer's keys and values, the GPU copies them to pinned host memory and releases the device buffers. After all 24 layers finish, the decode GPU receives the complete FP16 cache. The prefill GPU supplies the logits for the first token, and the decode GPU generates the rest.

**Result.** We ran Qwen2.5-0.5B-Instruct on two 16 GB RTX PRO 2000 Blackwell GPUs. With a 1,130 MiB PyTorch allocator cap on the prefill GPU, conventional full-prompt prefill ran out of memory on a 16,384-token input. The layer-wise run completed with 1,056.14 MiB of peak allocated memory on that GPU. This was **38.69% lower** than the 1,722.54 MiB peak of a successful, uncapped single-GPU reference. All five test cases produced the same greedy token sequences as the reference.

**Scope.** The experiment tested memory feasibility for one request at a time. The reduction reflects both chunking and offload. It does not establish a reduction in total system memory, a throughput gain, or bitwise numerical equivalence. The paper's figures for the proposed 16 GB / 48 GB pair are capacity estimates.

## 复现与资料导航

先阅读 [双卡测试说明](pd-pro2000/README.md) 和[论文](output/pdf/Layerwise-Prefill-Host-KV.md)的附录 A。工作区保存了实验程序与输出。复现需另行准备兼容的 CUDA 环境和 [Qwen2.5-0.5B-Instruct 模型文件](https://www.modelscope.cn/models/Qwen/Qwen2.5-0.5B-Instruct)，在 `pd-pro2000/model/` 下放置权重、分词器和配置。


无需下载模型即可检查公开记录。使用 Python 3.10 或更高版本，在仓库根目录运行 `python pd-pro2000/verify_results.py`。脚本只依赖标准库，检查归档指纹、每层分块、两跳字节数、显存对照、生成结果与同限额对照。

| 入口 | 内容 |
|---|---|
| [双卡实验](pd-pro2000/) | 运行环境、交互单元格、分层推理与同限额对照 |
| [论文与附录](output/pdf/) | Markdown 和 PDF 版本，含实验结果与复现方法 |
| [预填充方案比较](docs/prefill-alternatives.md) | 输入切分、前缀依赖与缓存迁移成本 |
| [跨节点流程图](PD-Diagrams/) | 计算分工、KV 交接时序和计时方法，供扩展研究参考 |

公开记录保留了实验数值、显卡型号、合成提示和参考输出。归档已重新打包，校验值见论文附录。交互单元格首次打开时没有历史输出。请勿将自己的输入、日志、模型文件或本地环境一并提交。

**Public dataset.** The archive contains five runs and one memory-limit control. The public files preserve measurements and token IDs. Run `python pd-pro2000/verify_results.py` to check the data without a GPU or model weights.
