# SGLang 中 MTP (Multi-Token Prediction) 流程解析

## 1. 概述

MTP (Multi-Token Prediction) 是 SGLang 中基于 EAGLE 推测解码实现的优化技术，主要用于 DeepSeek V3 等模型。通过使用轻量级的 draft model 快速生成候选 tokens，然后由 target model 验证，可以显著提升解码速度（batch size 1 时约 1.8x，batch size 32 时约 1.5x）。

## 2. 核心概念

### 2.1 MTP 的工作原理

MTP 的核心思想是：
- **Draft Model（草稿模型）**：轻量级模型，使用 MTP 层快速生成候选 tokens
- **Target Model（目标模型）**：完整的大模型，用于验证 draft model 生成的 tokens
- **双输入设计**：MTP 模型同时接收：
  1. Token embeddings（当前要预测的 tokens）
  2. Target model 的 hidden states（来自上一轮验证）

### 2.2 关键数据结构

- **EagleDraftInput**：Draft 阶段的输入，包含 topk_p、topk_index、hidden_states 等
- **EagleVerifyInput**：验证阶段的输入，包含 draft tokens、验证树结构等
- **EagleVerifyOutput**：验证阶段的输出，包含接受的 tokens、下一个 draft 输入等

## 3. 关键代码文件

### 3.1 MTP 模型实现

#### DeepSeek V3 MTP 模型
- **文件**：`python/sglang/srt/models/deepseek_nextn.py`
- **核心类**：
  - `DeepseekModelNextN`：MTP 模型的核心层
  - `DeepseekV3ForCausalLMNextN`：完整的 MTP 模型包装类

**关键代码**：
```80:123:python/sglang/srt/models/deepseek_nextn.py
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor = None,
    ) -> torch.Tensor:
        zero_allocator = BumpAllocator(
            buffer_size=2,
            dtype=torch.float32,
            device=(
                input_embeds.device if input_embeds is not None else input_ids.device
            ),
        )

        if input_embeds is None:
            hidden_states = self.embed_tokens(input_ids)
        else:
            hidden_states = input_embeds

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

        residual = None
        with get_global_expert_distribution_recorder().disable_this_region():
            hidden_states, residual = self.decoder(
                positions, hidden_states, forward_batch, residual, zero_allocator
            )

        if not forward_batch.forward_mode.is_idle():
            if residual is not None:
                hidden_states, _ = self.shared_head.norm(hidden_states, residual)
            else:
                hidden_states = self.shared_head.norm(hidden_states)

        return hidden_states
```

**关键组件**：
- `eh_proj`：将 token embeddings 和 target hidden states 拼接并投影（`Linear(2 * hidden_size, hidden_size)`）
- `enorm`、`hnorm`：分别对 token embeddings 和 hidden states 进行 RMSNorm 归一化
- `decoder`：单个 DeepseekV2DecoderLayer，包含 Attention 和 MoE/MLP

#### MiMo MTP 模型
- **文件**：`python/sglang/srt/models/mimo_mtp.py`
- **核心类**：
  - `MiMoMultiTokenPredictorLayer`：MiMo 的 MTP 层
  - `MiMoMTP`：完整的 MiMo MTP 模型

### 3.2 EAGLE 推测解码实现

#### EAGLE Worker
- **文件**：`python/sglang/srt/speculative/eagle_worker.py`
- **核心类**：`EAGLEWorker`
- **关键方法**：
  - `draft_forward()`：Draft 模型前向传播，生成候选 tokens
  - `verify()`：Target 模型验证 draft tokens

**Draft Forward 流程**：
```636:693:python/sglang/srt/speculative/eagle_worker.py
    def draft_forward(self, forward_batch: ForwardBatch):
        # Parse args
        spec_info = forward_batch.spec_info
        assert isinstance(spec_info, EagleDraftInput)
        out_cache_loc = forward_batch.out_cache_loc
        topk_p, topk_index, hidden_states = (
            spec_info.topk_p,
            spec_info.topk_index,
            spec_info.hidden_states,
        )
        if self.hot_token_id is not None:
            topk_index = self.hot_token_id[topk_index]

        out_cache_loc = out_cache_loc.reshape(
            forward_batch.batch_size, self.topk, self.speculative_num_steps
        )
        out_cache_loc = out_cache_loc.permute((2, 0, 1)).reshape(
            self.speculative_num_steps, -1
        )

        # Return values
        score_list: List[torch.Tensor] = []
        token_list: List[torch.Tensor] = []
        parents_list: List[torch.Tensor] = []

        # Forward multiple steps
        scores = None
        for i in range(self.speculative_num_steps):
            input_ids, hidden_states, scores, tree_info = select_top_k_tokens(
                i, topk_p, topk_index, hidden_states, scores, self.topk
            )
            score_list.append(tree_info[0])
            token_list.append(tree_info[1])
            parents_list.append(tree_info[2])

            # We don't need to run the last forward. we get 1 token from draft prefill and (#spec steps - 1) tokens here
            if i == self.speculative_num_steps - 1:
                break

            # Set inputs
            forward_batch.input_ids = input_ids
            forward_batch.out_cache_loc = out_cache_loc[i]
            forward_batch.positions.add_(1)
            forward_batch.attn_backend = self.draft_attn_backend.attn_backends[i]
            spec_info.hidden_states = hidden_states

            # Run forward
            logits_output, _ = self.draft_model_runner.forward(
                forward_batch, skip_attn_backend_init=True
            )
            self._detect_nan_if_needed(logits_output)
            probs = torch.softmax(logits_output.next_token_logits, dim=-1)
            topk_p, topk_index = fast_topk(probs, self.topk, dim=-1)
            if self.hot_token_id is not None:
                topk_index = self.hot_token_id[topk_index]
            hidden_states = logits_output.hidden_states

        return score_list, token_list, parents_list
```

**Verify 流程**：
```695:770:python/sglang/srt/speculative/eagle_worker.py
    def verify(self, batch: ScheduleBatch, spec_info: EagleVerifyInput):
        spec_info.prepare_for_verify(batch, self.page_size)
        batch.return_hidden_states = False
        batch.forward_mode = (
            ForwardMode.TARGET_VERIFY
            if not batch.forward_mode.is_idle()
            else ForwardMode.IDLE
        )
        batch.spec_info = spec_info

        model_worker_batch = batch.get_model_worker_batch(
            seq_lens_cpu_cache=spec_info.seq_lens_cpu
        )
        assert model_worker_batch.capture_hidden_mode == spec_info.capture_hidden_mode

        if batch.has_grammar:
            retrieve_next_token_cpu = spec_info.retrive_next_token.cpu()
            retrieve_next_sibling_cpu = spec_info.retrive_next_sibling.cpu()
            draft_tokens_cpu = spec_info.draft_token.view(
                spec_info.retrive_next_token.shape
            ).cpu()

        # Forward
        logits_output, _, can_run_cuda_graph = (
            self.target_worker.forward_batch_generation(
                model_worker_batch, skip_sample=True
            )
        )

        vocab_mask = None
        if batch.has_grammar:
            # Generate the logit mask for structured output.
            # Overlap the CPU operations for bitmask generation with the forward pass.
            vocab_mask = generate_token_bitmask(
                batch.reqs,
                spec_info,
                retrieve_next_token_cpu,
                retrieve_next_sibling_cpu,
                draft_tokens_cpu,
                batch.sampling_info.vocab_size,
            )

            if vocab_mask is not None:
                assert spec_info.grammar is not None
                vocab_mask = vocab_mask.to(spec_info.retrive_next_token.device)
                # NOTE (sk): otherwise, this vocab mask will be the one from the previous extend stage
                # and will be applied to produce wrong results
                batch.sampling_info.vocab_mask = None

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

#### EAGLE 工具函数
- **文件**：`python/sglang/srt/speculative/eagle_utils.py`
- **核心类**：
  - `EagleDraftInput`：Draft 输入数据结构
  - `EagleVerifyInput`：验证输入数据结构
  - `EagleVerifyOutput`：验证输出数据结构
- **关键函数**：
  - `select_top_k_tokens()`：选择 top-k tokens
  - `fast_topk()`：快速 top-k 选择
  - `build_tree_kernel_efficient()`：构建验证树

### 3.3 模型运行器

#### Model Runner
- **文件**：`python/sglang/srt/model_executor/model_runner.py`
- **核心类**：`ModelRunner`
- **关键方法**：
  - `forward()`：模型前向传播入口
  - `forward_decode()`：解码阶段的前向传播

**Forward Decode**：
```1680:1697:python/sglang/srt/model_executor/model_runner.py
    def forward_decode(
        self,
        forward_batch: ForwardBatch,
        skip_attn_backend_init: bool = False,
        pp_proxy_tensors=None,
    ) -> LogitsProcessorOutput:
        if not skip_attn_backend_init:
            self.attn_backend.init_forward_metadata(forward_batch)
        # FIXME: add pp_proxy_tensors arg to all models
        kwargs = {}
        if self.support_pp:
            kwargs["pp_proxy_tensors"] = pp_proxy_tensors
        return self.model.forward(
            forward_batch.input_ids,
            forward_batch.positions,
            forward_batch,
            **kwargs,
        )
```

### 3.4 配置和参数

#### Server Args
- **文件**：`python/sglang/srt/server_args.py`
- **关键参数**：
  - `speculative_algorithm`：推测解码算法（EAGLE/NEXTN）
  - `speculative_num_steps`：推测步数
  - `speculative_eagle_topk`：Top-k 候选数
  - `speculative_num_draft_tokens`：Draft tokens 数量

**MTP 自动配置**：
```639:651:python/sglang/srt/server_args.py
            model_arch = self.get_hf_config().architectures[0]
            if model_arch in ["DeepseekV3ForCausalLM", "Glm4MoeForCausalLM"]:
                # Auto set draft_model_path DeepSeek-V3/R1
                if self.speculative_draft_model_path is None:
                    self.speculative_draft_model_path = self.model_path
                else:
                    logger.warning(
                        "DeepSeek MTP does not require setting speculative_draft_model_path."
                    )
                if self.page_size != 1 and self.attention_backend == "flashinfer":
                    raise ValueError(
                        "Speculative decoding with page_size != 1 is not supported. Please set page_size to 1."
                    )
```

#### Model Config
- **文件**：`python/sglang/srt/configs/model_config.py`
- **关键配置**：
  - `num_nextn_predict_layers`：NextN 预测层数量

## 4. 完整流程

### 4.1 整体流程

```
1. 初始化阶段
   ├─> 加载 Target Model（完整模型）
   ├─> 加载 Draft Model（MTP 模型，使用 NextN 层）
   └─> 初始化 EAGLE Worker

2. 推理循环
   ├─> Draft Forward（生成候选 tokens）
   │   ├─> 从 Target Model 获取 hidden states
   │   ├─> 循环 speculative_num_steps 次：
   │   │   ├─> 选择 top-k tokens
   │   │   ├─> MTP Model Forward
   │   │   │   ├─> Token Embedding
   │   │   │   ├─> 拼接 hidden states（MTP 核心）
   │   │   │   ├─> Decoder Layer
   │   │   │   └─> 生成 logits
   │   │   ├─> Softmax + Top-K
   │   │   └─> 更新 hidden states
   │   └─> 构建候选 token 树
   │
   ├─> Verify（验证候选 tokens）
   │   ├─> Target Model Forward（验证所有候选）
   │   ├─> 树验证算法（接受/拒绝 tokens）
   │   └─> 提取接受的 tokens 和新的 hidden states
   │
   └─> 采样和输出
       ├─> 从接受的 tokens 中采样
       └─> 更新序列，准备下一轮
```

### 4.2 Draft Forward 详细流程

**步骤 1：准备输入**
```python
# 从 EagleDraftInput 获取初始状态
topk_p, topk_index, hidden_states = (
    spec_info.topk_p,      # [batch_size, topk] - 概率
    spec_info.topk_index,  # [batch_size, topk] - token indices
    spec_info.hidden_states # [batch_size, hidden_size] - Target hidden states
)
```

**步骤 2：循环生成候选 tokens**
```python
for i in range(speculative_num_steps):
    # 选择 top-k tokens
    input_ids, hidden_states, scores, tree_info = select_top_k_tokens(
        i, topk_p, topk_index, hidden_states, scores, topk
    )
    
    # 更新 forward_batch
    forward_batch.input_ids = input_ids  # [batch_size * topk]
    forward_batch.positions.add_(1)
    spec_info.hidden_states = hidden_states  # 关键：更新 hidden states
    
    # MTP Model Forward
    logits_output = draft_model_runner.forward(forward_batch)
    
    # 处理输出
    probs = softmax(logits_output.next_token_logits)
    topk_p, topk_index = fast_topk(probs, topk)
    hidden_states = logits_output.hidden_states  # 用于下一步
```

**步骤 3：MTP Model Forward 内部流程**
```python
# 1. Token Embedding
hidden_states = embed_tokens(input_ids)  # [batch_size * topk, hidden_size]

# 2. MTP 核心：拼接 hidden states
hidden_states = eh_proj(
    cat([
        enorm(hidden_states),                    # Token embeddings 归一化
        hnorm(forward_batch.spec_info.hidden_states)  # Target hidden states 归一化
    ], dim=-1)
)  # [batch_size * topk, hidden_size]

# 3. Decoder Layer
hidden_states, residual = decoder(
    positions, hidden_states, forward_batch, residual
)

# 4. 归一化
hidden_states = shared_head.norm(hidden_states, residual)

# 5. 生成 logits
logits = logits_processor(input_ids, hidden_states, lm_head, forward_batch)
```

### 4.3 Verify 详细流程

**步骤 1：准备验证输入**
```python
# 构建验证树结构
spec_info.prepare_for_verify(batch, page_size)
batch.forward_mode = ForwardMode.TARGET_VERIFY
batch.spec_info = spec_info
```

**步骤 2：Target Model Forward**
```python
# Target 模型验证所有候选 tokens
logits_output = target_worker.forward_batch_generation(
    model_worker_batch, skip_sample=True
)

# 提取 hidden states（用于下一轮 draft）
spec_info.hidden_states = logits_output.hidden_states
```

**步骤 3：树验证算法**
```python
# 使用树验证算法接受/拒绝 tokens
res = spec_info.verify(
    batch, logits_output, token_to_kv_pool_allocator, page_size, vocab_mask
)

# res 包含：
# - accepted_indices: 接受的 token 索引
# - draft_input: 下一轮的 EagleDraftInput（包含新的 hidden states）
```

**步骤 4：后处理**
```python
# 提取接受的 tokens
logits_output.next_token_logits = logits_output.next_token_logits[res.accepted_indices]
logits_output.hidden_states = logits_output.hidden_states[res.accepted_indices]

# 准备下一轮 draft
batch.spec_info = res.draft_input
```

## 5. 关键特性

### 5.1 MTP 的核心机制

1. **双输入设计**：
   - Token embeddings：当前要预测的 tokens
   - Target hidden states：来自 target model 的隐藏状态
   - 通过 `eh_proj` 拼接并投影到相同维度

2. **轻量级结构**：
   - 只使用一个 decoder layer（相比完整的 target model）
   - 共享 embedding 和 lm_head（可选）

3. **Hidden States 传递**：
   - 最初来自 target model 的验证阶段
   - 在 draft forward 的每一步更新
   - 通过 `forward_batch.spec_info` 传递

### 5.2 批量处理

- **Batch Size**：`batch_size * topk`（每个序列有 topk 个候选分支）
- **并行计算**：所有候选分支并行计算，提高效率

### 5.3 树结构验证

- 使用树结构组织候选 tokens
- 支持高效的树遍历和验证
- 可以接受多个连续的 tokens

## 6. 使用示例

### 6.1 启动服务器

```bash
python3 -m sglang.launch_server \
    --model-path deepseek-ai/DeepSeek-V3-0324 \
    --speculative-algorithm EAGLE \
    --speculative-num-steps 1 \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 2 \
    --trust-remote-code \
    --tp 8
```

### 6.2 关键参数

- `--speculative-algorithm EAGLE`：使用 EAGLE 算法
- `--speculative-num-steps 1`：推测步数
- `--speculative-eagle-topk 1`：Top-k 候选数
- `--speculative-num-draft-tokens 2`：Draft tokens 数量

## 7. 性能优化

### 7.1 CUDA Graph

- 支持 CUDA Graph 优化 draft forward
- 文件：`python/sglang/srt/speculative/eagle_draft_cuda_graph_runner.py`

### 7.2 Attention Backend

- 支持多种 attention backend：
  - FlashAttention3
  - FlashMLA
  - Triton
  - FlashInfer（需要 `speculative-eagle-topk=1`）

### 7.3 内存优化

- Draft 和 Target 模型共享 embedding 和 lm_head
- 使用 KV cache pool 管理内存

## 8. 总结

SGLang 中的 MTP 实现通过以下关键设计实现了高效的推测解码：

1. **轻量级 Draft Model**：使用 MTP 层（单个 decoder layer）快速生成候选
2. **双输入机制**：结合 token embeddings 和 target hidden states
3. **树结构验证**：高效的候选 token 验证算法
4. **批量并行**：支持 top-k 分支的并行计算

关键代码文件：
- `python/sglang/srt/models/deepseek_nextn.py`：DeepSeek V3 MTP 模型
- `python/sglang/srt/speculative/eagle_worker.py`：EAGLE 推测解码实现
- `python/sglang/srt/speculative/eagle_utils.py`：EAGLE 工具函数和数据结构
- `python/sglang/srt/model_executor/model_runner.py`：模型运行器

