# 双 RTX PRO 2000 的分层 Prefill 实测

在 `pd-pro2000` 目录运行。实测环境为 Python 3.11.9、PyTorch 2.8.0+cu128、Transformers 4.51.3 和两张 16 GB 显卡。请先安装适用于本机的 PyTorch 和 Transformers，按[项目首页](../README.md)说明将模型放入 `model/`。两张卡分别使用 CUDA 索引 0（P）和 1（D）。

可在已激活的环境中运行 `python pd_demo.py --interactive`，或在此目录打开 `chat.ipynb`。Windows 用户也可以双击 `chat.cmd`。启动脚本与单元格优先使用 `runtime/python.exe`，如未提供则使用环境中的 Python。模型、运行时与用户生成的对话均不随仓库分发。

使用 `python verify_results.py` 可直接核对 `results.zip` 中的五次测试与同限额对照，无需安装推理依赖。记录来自原实验，公开版移除了设备厂商字段。公开脚本用角色编号标识两张卡，避免在结果中记录设备全名及模型路径。结果仍会包含用户输入和生成内容，分享前请自行检查。

## 结果

| 输入 token | P 分配器上限 MiB | 每层块数 × 块长 | P 峰值分配 / 预留 MiB | 主机 KV MiB | 单卡常规 Prefill 峰值分配 MiB |
|---:|---:|---:|---:|---:|---:|
| 4,096 | 1,536 | 8 × 512 | 992.7 / 1,042 | 48 | 1,149.4 |
| 4,096 | 1,280 | 16 × 256 | 987.1 / 1,038 | 48 | 1,149.4 |
| 8,192 | 1,536 | 16 × 512 | 1,021.9 / 1,088 | 96 | 1,340.4 |
| 16,384 | 1,130 | 512 × 32 | 1,056.1 / 1,126 | 192 | 1,722.5 |

四次输入均将校验码 7392 放在最前面的资料里，在末尾提问，回答都准确。普通对话与四组长输入的贪心输出 token 均与不设限的 D 单卡参考相同。长输入的首步 logits 并非逐位相同，最大绝对偏差约 0.100。16,384 token 同限额对照在 P 上完成权重加载后，常规整段 Prefill 申请 56 MiB 时显存不足。此对照同时改变了分块和 KV 驻留方式，不能单独度量卸载的贡献。

## 复现方法

在本目录打开 PowerShell，依次运行以下命令。第一个命令执行分层推理并与 D 卡的常规整段推理核对。第二个命令只在 P 卡上按相同限额执行常规整段 Prefill，预期会捕获显存不足并写入记录。

```powershell
python -X utf8 -u pd_demo.py --context 16384 --cap-mib 1130 --mode host --out run-16k.json
python -X utf8 check_cap.py --context 16384 --cap-mib 1130 --out control-16k.json
```

## 范围与测量口径

- Windows 11 专业版，WDDM，两张 RTX PRO 2000 Blackwell 16 GB。Python 3.11.9，PyTorch 2.8.0+cu128，Transformers 4.51.3，[Qwen2.5-0.5B-Instruct](https://www.modelscope.cn/models/Qwen/Qwen2.5-0.5B-Instruct) 使用 FP16、SDPA 和完整因果注意力。权重文件 SHA-256 为 `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`。
- 每卡各驻留一份模型。P 端逐层遍历整个输入，每层内按预算切分查询，保留本层历史 KV。每层完成后将 KV 拷入主机锁页内存，回收 P 上该层 KV。全部层结束才把 KV 交给 D。首个 token 由 P 的最后一步 logits 决定，后续生成由 D 完成。
- 进度条显示 PyTorch 当前已分配量。P 的分母为进程分配器限额，D 的分母为 CUDA 可见显存。Host KV 只统计有效 KV 张量，未计入锁页缓存池保留空间。分配器上限不限制驱动、CUDA 上下文或其他进程的显存。
- CUDA 报告两个方向的对等访问均不可用。本次只测主机暂存路径，未测原生 P2P。计时包含初始化开销和同步拷贝，未做吞吐量或稳定时延评测。长输入为合成重复资料，检索结果只验证此测试用例。
