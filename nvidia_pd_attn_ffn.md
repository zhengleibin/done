# NVIDIA PD 分离架构中的 ATTN 与 FFN 解析

## 背景：PD 分离架构是什么

PD 分离（Prefill-Decode Disaggregation）是 NVIDIA 在大语言模型（LLM）推理系统中提出的一种架构优化策略。

在标准的 LLM 推理流程中，一次请求包含两个阶段：

| 阶段 | 英文 | 含义 |
|------|------|------|
| 预填充 | Prefill | 一次性处理用户输入的所有 token，生成初始 KV Cache |
| 解码 | Decode | 自回归地逐 token 生成输出，每次只生成一个 token |

**PD 分离**就是把这两个阶段拆分到不同的 GPU 实例上执行，而不是混在一起：

- **P 节点（Prefill 节点）**：专门负责 Prefill 阶段，计算密集型，适合高吞吐
- **D 节点（Decode 节点）**：专门负责 Decode 阶段，内存带宽密集型，适合低延迟

---

## Decode 阶段内部的进一步拆分：ATTN 与 FFN

在 Decode 阶段内部，Transformer 的每一层由两个核心模块组成：

```
输入 token embedding
    ↓
[ATTN] 自注意力模块（Multi-Head Self-Attention）
    ↓
[FFN]  前馈神经网络（Feed-Forward Network / MLP）
    ↓
下一层的输入 / 输出 token logits
```

NVIDIA 在其更激进的分离方案（如 Dynamo 等系统研究）中，进一步将 Decode 阶段的 ATTN 和 FFN 区分对待，甚至拆分到不同硬件资源上。

---

## ATTN（注意力模块）在 Decode 阶段的特点

### 含义
- Multi-Head Self-Attention（多头自注意力）
- 每个 decode step，当前 token 需要和所有历史 token（通过 KV Cache）计算注意力权重

### 计算特征
- **访存密集（Memory-Bandwidth Bound）**
- 每次 decode 只处理一个 token（batch=1 或 small batch）
- 但需要访问整个 KV Cache，KV Cache 大小 = `层数 × 头数 × 序列长度 × head_dim`
- KV Cache 体积随序列增长而线性增大
- 实际计算量（FLOP）很小，但内存读取量非常大

### 瓶颈
- KV Cache 的内存占用与传输
- 长序列场景下，KV Cache 可能非常大，导致内存带宽成为主要瓶颈
- 在 PD 分离中，Prefill 节点做完 KV Cache 后需要**将 KV Cache 传输给 Decode 节点**

### 在更激进的分离方案中
- 有研究尝试把 ATTN 的计算单独调度到特定 GPU 上
- 原因是 ATTN 需要的权重参数相对较少，但需要大量 KV Cache 内存

---

## FFN（前馈网络模块）在 Decode 阶段的特点

### 含义
- Feed-Forward Network，也叫 MLP（多层感知机）层
- 通常结构为：`Linear → Activation → Linear`
- 现代模型（如 LLaMA）使用 SwiGLU：`Gate Linear × SiLU(Up Linear) → Down Linear`
- 在 MoE（混合专家）模型中，FFN 被替换为多个专家网络，每次只激活部分专家

### 计算特征
- **计算密集或访存密集（取决于 batch size 和模型规模）**
- 权重矩阵非常大（对于大模型，FFN 权重占整个模型参数的 ~2/3）
- Decode 阶段单 token 时，FFN 也是访存密集型（权重需要从显存加载）
- batch size 较大时，FFN 可以变为计算密集型

### 瓶颈
- 权重矩阵的加载（模型权重需要反复读取）
- 对于 MoE 模型，还涉及专家路由（Expert Routing）开销和负载均衡问题

### 在更激进的分离方案中
- 因为 FFN 权重很大、计算相对规律，有研究把 FFN 部分下放到 CPU 或单独 GPU 节点
- MoE 模型中，不同专家可以部署在不同设备上（Expert Parallelism）

---

## ATTN vs FFN 对比总结

| 维度 | ATTN（注意力模块） | FFN（前馈网络） |
|------|------------------|----------------|
| **主要操作** | QKV 投影 + 注意力计算 + 输出投影 | 两个（或三个）大型线性层 |
| **核心瓶颈** | KV Cache 内存访问（随序列长度增长） | 权重矩阵加载（随模型规模增大） |
| **计算类型** | Decode 时访存密集 | 小 batch 时访存密集，大 batch 时计算密集 |
| **内存特征** | 需要存储和访问 KV Cache | 需要存储和访问大型权重矩阵 |
| **序列长度依赖** | 强（KV Cache 线性增长） | 弱（权重固定不变） |
| **Batch size 敏感性** | 较低（KV Cache 独立） | 较高（权重可复用） |
| **MoE 相关性** | 无直接关联 | 直接对应（FFN = 专家网络） |
| **并行策略** | Tensor Parallel（头并行）| Tensor Parallel / Expert Parallel |
| **PD 分离中的角色** | KV Cache 需在 P→D 之间传输 | 权重在 D 节点本地，不需传输 |

---

## 为什么 PD 分离要区分 ATTN 和 FFN

在 Decode 阶段，ATTN 和 FFN 的访存模式非常不同：

- **ATTN** 的瓶颈是 **动态增长的 KV Cache**（随对话轮次/序列长度增长）
- **FFN** 的瓶颈是 **静态的权重矩阵**（模型确定后固定不变）

这两种不同的访存模式意味着：
- 可以为 ATTN 配置大 HBM 带宽的 GPU
- 可以为 FFN 配置高算力或更多显存的 GPU
- 甚至可以让 FFN 在 CPU 上卸载（offloading），节省 GPU 资源

这也是 NVIDIA 在系统论文和 GTC 演讲中探索"更细粒度分离"的核心动机之一。

---

## 相关参考方向

- **NVIDIA Dynamo**：探索更细粒度的 LLM 推理调度
- **Disaggregated Inference**（如 Splitwise、DistServe）：学术界对 PD 分离的系统研究
- **MoE 模型的专家并行**：FFN 部分的进一步分布式拆分
- **KV Cache 管理**：PagedAttention（vLLM）、RadixAttention（SGLang）等对 ATTN 端的优化
