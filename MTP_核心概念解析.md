# MTP 核心概念解析：Target Hidden States、Draft Model 和 Target Model

## 1. 概述

在 SGLang 的 MTP (Multi-Token Prediction) 实现中，有三个核心概念需要理解：
- **Target Model（目标模型）**：完整的大模型，负责最终验证
- **Draft Model（草稿模型）**：轻量级的 MTP 模型，负责快速生成候选 tokens
- **Target Hidden States（目标隐藏状态）**：来自 target model 的中间表示，用于指导 draft model

## 2. Target Model（目标模型）

### 2.1 定义

**Target Model** 是完整的、经过训练的大语言模型（如 DeepSeek V3），它是推理的"权威"模型，负责：
1. **生成最终输出**：在验证阶段验证 draft model 生成的候选 tokens
2. **提供 Hidden States**：为 draft model 提供上下文信息

### 2.2 特点

- **完整结构**：包含所有 decoder layers（例如 DeepSeek V3 有 64 层）
- **高精度**：经过完整训练，预测质量高
- **计算成本高**：每次 forward 需要经过所有层

### 2.3 代码位置

```python
# 在 EAGLEWorker 中，target_worker 就是 target model
class EAGLEWorker(TpModelWorker):
    def __init__(
        self,
        ...
        target_worker: TpModelWorker,  # Target model worker
    ):
        self.target_worker = target_worker
```

## 3. Draft Model（草稿模型）

### 3.1 定义

**Draft Model** 是轻量级的模型，专门用于快速生成候选 tokens。在 MTP 场景下，它使用 **NextN 层**（Multi-Token Prediction 层）。

### 3.2 特点

- **轻量级结构**：只包含一个 decoder layer（相比 target model 的 64 层）
- **快速推理**：计算成本低，可以快速生成多个候选 tokens
- **依赖 Target Hidden States**：需要 target model 的 hidden states 作为输入

### 3.3 结构组成

```python
# DeepseekModelNextN 的结构
class DeepseekModelNextN(nn.Module):
    def __init__(self, ...):
        self.embed_tokens = VocabParallelEmbedding(...)  # Token embedding
        self.enorm = RMSNorm(...)  # Token embedding 归一化
        self.hnorm = RMSNorm(...)  # Target hidden states 归一化
        self.eh_proj = nn.Linear(2 * hidden_size, hidden_size)  # 拼接投影层
        self.decoder = DeepseekV2DecoderLayer(...)  # 单个 decoder layer
        self.shared_head.norm = RMSNorm(...)  # 最终归一化
```

### 3.4 代码位置

```python
# 在 EAGLEWorker 中，draft_model_runner 就是 draft model
class EAGLEWorker(TpModelWorker):
    def __init__(self, ...):
        # Draft model 是通过继承 TpModelWorker 创建的
        super().__init__(..., is_draft_worker=True)
        self.draft_model_runner = self.model_runner  # Draft model runner
```

## 4. Target Hidden States（目标隐藏状态）

### 4.1 定义

**Target Hidden States** 是 target model 在推理过程中产生的中间表示（hidden representations），包含了序列的语义信息。

### 4.2 作用

Target hidden states 在 MTP 中起到**桥梁**作用：
1. **提供上下文信息**：将 target model 对当前序列的理解传递给 draft model
2. **指导候选生成**：帮助 draft model 生成更准确的候选 tokens
3. **保持一致性**：确保 draft model 的预测与 target model 的上下文一致

### 4.3 生成和传递流程

#### 阶段 1：初始生成（Prefill 或第一次 Decode）

```python
# Target model 生成 hidden states
def forward_target_extend(self, batch: ScheduleBatch):
    """Run the target extend.
    
    Returns:
        logits_output: The output of logits. It will contain the full hidden states.
    """
    # Forward with the target model and get hidden states.
    # We need the full hidden states to prefill the KV cache of the draft model.
    model_worker_batch = batch.get_model_worker_batch()
    model_worker_batch.capture_hidden_mode = CaptureHiddenMode.FULL
    logits_output, next_token_ids, _ = self.target_worker.forward_batch_generation(
        model_worker_batch
    )
    # logits_output.hidden_states 就是 target hidden states
    return logits_output, next_token_ids, ...
```

**关键点**：
- `capture_hidden_mode = CaptureHiddenMode.FULL`：确保捕获完整的 hidden states
- 这些 hidden states 代表 target model 对当前序列位置的理解

#### 阶段 2：传递给 Draft Model

```python
# 创建 EagleDraftInput，包含 target hidden states
batch.spec_info = EagleDraftInput(
    hidden_states=hidden_states,  # 来自 target model
    verified_id=next_token_ids,
    ...
)
```

#### 阶段 3：Draft Model 使用 Target Hidden States

```python
# 在 DeepseekModelNextN.forward 中
def forward(self, input_ids, positions, forward_batch, ...):
    # 1. Token embedding
    hidden_states = self.embed_tokens(input_ids)
    
    # 2. MTP 核心：拼接 target hidden states
    hidden_states = self.eh_proj(
        torch.cat(
            (
                self.enorm(hidden_states),  # Draft model 的 token embeddings
                self.hnorm(forward_batch.spec_info.hidden_states),  # Target hidden states
            ),
            dim=-1,
        )
    )
    
    # 3. 通过 decoder layer
    hidden_states, residual = self.decoder(...)
    
    return hidden_states
```

**关键点**：
- `forward_batch.spec_info.hidden_states` 就是 target hidden states
- 通过 `eh_proj` 将 token embeddings 和 target hidden states 拼接
- 这样 draft model 就能"看到"target model 的上下文理解

#### 阶段 4：验证后更新（Verify 阶段）

```python
# 在 verify 方法中
def verify(self, batch: ScheduleBatch, spec_info: EagleVerifyInput):
    # Target model 验证所有候选 tokens
    logits_output, _, _ = self.target_worker.forward_batch_generation(
        model_worker_batch, skip_sample=True
    )
    
    # 提取新的 hidden states（用于下一轮 draft）
    spec_info.hidden_states = logits_output.hidden_states
    
    # 验证并生成下一轮的 draft input
    res = spec_info.verify(...)
    
    # res.draft_input.hidden_states 包含新的 target hidden states
    batch.spec_info = res.draft_input
```

**关键点**：
- Verify 后，target model 会产生新的 hidden states
- 这些新的 hidden states 会传递给下一轮的 draft forward
- 形成循环：Target → Hidden States → Draft → Verify → Target → ...

## 5. 完整流程示例

### 5.1 第一轮（初始状态）

```
1. Target Model Forward（Prefill/Decode）
   ├─> 输入：当前序列 tokens
   ├─> 处理：经过所有 decoder layers
   └─> 输出：
       ├─> next_token_logits（用于采样）
       └─> hidden_states [batch_size, hidden_size] ← Target Hidden States

2. 传递给 Draft Model
   ├─> EagleDraftInput.hidden_states = target hidden states
   └─> 准备 draft forward

3. Draft Model Forward（生成候选）
   ├─> 输入：
   │   ├─> input_ids（当前 token）
   │   └─> spec_info.hidden_states（target hidden states）
   ├─> MTP 处理：
   │   ├─> Token embedding
   │   ├─> 拼接：cat([token_emb, target_hidden]) ← 关键！
   │   ├─> 投影：eh_proj(拼接结果)
   │   └─> Decoder layer（单个）
   └─> 输出：
       ├─> next_token_logits（候选 tokens）
       └─> hidden_states（draft model 的 hidden states）

4. 循环生成多个候选
   └─> 每次迭代更新 hidden_states（来自上一步 draft model 的输出）
```

### 5.2 验证阶段

```
1. Target Model Verify
   ├─> 输入：所有 draft model 生成的候选 tokens
   ├─> 处理：Target model 验证每个候选
   └─> 输出：
       ├─> 接受的 tokens
       └─> hidden_states [batch_size, hidden_size] ← 新的 Target Hidden States

2. 更新 Draft Input
   └─> res.draft_input.hidden_states = 新的 target hidden states
```

### 5.3 下一轮循环

```
1. Draft Forward（使用新的 target hidden states）
   ├─> spec_info.hidden_states = 上一轮 verify 的 target hidden states
   └─> 重复生成候选...
```

## 6. 关键代码位置

### 6.1 Target Hidden States 的生成

```418:443:python/sglang/srt/speculative/eagle_worker.py
    def forward_target_extend(
        self, batch: ScheduleBatch
    ) -> Tuple[LogitsProcessorOutput, torch.Tensor, int, Optional[torch.Tensor]]:
        """Run the target extend.

        Args:
            batch: The batch to run. States could be modified.

        Returns:
            logits_output: The output of logits. It will contain the full hidden states.
            next_token_ids: Next token ids generated.
            bid: The model batch ID. Used for overlap schedule.
        """
        # Forward with the target model and get hidden states.
        # We need the full hidden states to prefill the KV cache of the draft model.
        model_worker_batch = batch.get_model_worker_batch()
        model_worker_batch.capture_hidden_mode = CaptureHiddenMode.FULL
        logits_output, next_token_ids, _ = self.target_worker.forward_batch_generation(
            model_worker_batch
        )
        return (
            logits_output,
            next_token_ids,
            model_worker_batch.bid,
            model_worker_batch.seq_lens_cpu,
        )
```

### 6.2 Target Hidden States 的传递

```854:870:python/sglang/srt/speculative/eagle_worker.py
        batch.spec_info = EagleDraftInput(
            hidden_states=hidden_states,
            verified_id=next_token_ids,
            num_tokens_per_batch=1,
            num_tokens_for_logprob_per_batch=1,
        )
        batch.return_hidden_states = False
        batch.spec_info.prepare_for_extend(batch)
        batch.spec_info.capture_hidden_mode = CaptureHiddenMode.LAST
        model_worker_batch = batch.get_model_worker_batch(
            seq_lens_cpu_cache=seq_lens_cpu
        )
        forward_batch = ForwardBatch.init_new(
            model_worker_batch, self.draft_model_runner
        )
        forward_batch.return_logprob = False
        logits_output, _ = self.draft_model_runner.forward(forward_batch)
```

### 6.3 Draft Model 使用 Target Hidden States

```100:109:python/sglang/srt/models/deepseek_nextn.py
        if hidden_states.shape[0] > 0:
            hidden_states = self.eh_proj(
                torch.cat(
                    (
                        self.enorm(hidden_states),
                        self.hnorm(forward_batch.spec_info.hidden_states),
                    ),
                    dim=-1,
                )
            )
```

### 6.4 Verify 后更新 Target Hidden States

```744:768:python/sglang/srt/speculative/eagle_worker.py
        self._detect_nan_if_needed(logits_output)
        spec_info.hidden_states = logits_output.hidden_states
        res: EagleVerifyOutput = spec_info.verify(
            batch,
            logits_output,
            self.token_to_kv_pool_allocator,
            self.page_size,
            vocab_mask,
        )

        # Post process based on verified outputs.
        # Pick indices that we care (accepted)
        logits_output.next_token_logits = logits_output.next_token_logits[
            res.accepted_indices
        ]
        logits_output.hidden_states = logits_output.hidden_states[res.accepted_indices]

        if batch.return_logprob:
            self.add_logprob_values(batch, res, logits_output)

        # Prepare the batch for the next draft forwards.
        batch.forward_mode = (
            ForwardMode.DECODE if not batch.forward_mode.is_idle() else ForwardMode.IDLE
        )
        batch.spec_info = res.draft_input

        return logits_output, res, model_worker_batch, can_run_cuda_graph
```

## 7. 关键理解点

### 7.1 为什么需要 Target Hidden States？

1. **上下文传递**：Target model 对序列的理解（经过所有层）比 draft model（只有一层）更丰富
2. **一致性保证**：确保 draft model 的预测与 target model 的上下文理解一致
3. **效率提升**：不需要 draft model 重新计算上下文，直接复用 target model 的结果

### 7.2 Target Hidden States 的生命周期

```
Target Model Forward
    ↓
生成 hidden_states [batch_size, hidden_size]
    ↓
传递给 Draft Model（通过 EagleDraftInput）
    ↓
Draft Model 使用（拼接 + 投影）
    ↓
生成候选 tokens
    ↓
Target Model Verify
    ↓
生成新的 hidden_states
    ↓
传递给下一轮 Draft Model
    ↓
循环...
```

### 7.3 Draft Model vs Target Model 的区别

| 特性 | Target Model | Draft Model |
|------|-------------|-------------|
| **结构** | 完整模型（64层） | 轻量级（1层） |
| **作用** | 验证和生成最终输出 | 快速生成候选 |
| **输入** | 序列 tokens | Token + Target Hidden States |
| **计算成本** | 高 | 低 |
| **精度** | 高 | 依赖 Target Hidden States |

## 8. 总结

1. **Target Model**：完整的大模型，负责验证和生成最终输出
2. **Draft Model**：轻量级的 MTP 模型，快速生成候选 tokens
3. **Target Hidden States**：Target model 的中间表示，用于指导 draft model

**核心机制**：
- Target model 生成 hidden states
- Draft model 使用这些 hidden states（通过拼接和投影）
- Draft model 生成候选 tokens
- Target model 验证候选并生成新的 hidden states
- 循环往复

这种设计使得 draft model 能够"借用"target model 的上下文理解，在保持轻量级的同时生成高质量的候选 tokens。

