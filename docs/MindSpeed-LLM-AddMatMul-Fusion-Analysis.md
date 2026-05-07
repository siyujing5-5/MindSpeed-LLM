# MindSpeed-LLM MoE Grouped Matmul Add+Matmul 融合算子分析

## 1. 代码结构概览

代码位于：`/mnt/d/code/MindSpeed-LLM/`

### 关键目录
| 目录 | 说明 |
|------|------|
| `mindspeed_llm/core/transformer/moe/` | Megatron 后端 MoE 层 |
| `mindspeed_llm/fsdp2/` | FSDP2 后端 |
| `mindspeed_llm/fsdp2/models/` | FSDP2 各模型实现 |
| `mindspeed_llm/fsdp2/distributed/expert_parallel/` | EP dispatcher |
| `mindspeed_llm/ops/` | FSDP2 自定义算子 |
| `mindspeed_llm/features_manager/` | 特性管理系统 |

外部依赖包 `mindspeed`（华为昇腾 NPU 算子库）

---

## 2. Megatron 后端融合算子分析

### 2.1 融合机制

Megatron 后端通过 `TEGroupedMLP` (继承自 `megatron.core.transformer.moe.experts.GroupedMLP`) 实现融合。

核心流程（`TEGroupedMLP.forward()`，`experts.py:327`）：

```
fc1_output, bias_parallel = self.linear_fc1(permuted_local_hidden_states, tokens_per_expert)
                                     ↓
              skip_bias_add=False → TE 内部融合：matmul + bias 在一个 kernel 完成
                                     ↓
bias_act_output = self.bias_act_func(fc1_output, bias_parallel, permuted_probs)
                                     ↓
output, output_bias = self.linear_fc2(bias_act_output, tokens_per_expert)
                                     ↓
              skip_bias_add=True → TE 分开返回：matmul 和 bias 分离
                                     ↓
output = self._apply_bias(output, output_bias, tokens_per_expert, permuted_probs)
```

### 2.2 skip_bias_add 参数控制的融合行为

在 `megatron/core/extensions/transformer_engine.py:1674`：

```python
self.te_return_bias = skip_bias_add and bias  # 控制是否在 kernel 内融合
```

- `self.linear_fc1`: `skip_bias_add=False` → `te_return_bias=False` → **add + matmul 融合**，kernel 内完成 bias 加法
- `self.linear_fc2`: `skip_bias_add=True` → `te_return_bias=True` → matmul 和 bias 分离返回，外部手动加

### 2.3 TE GroupedLinear 内部

TE 的 `GroupedLinear` 由 `mindspeed.te.pytorch.module.grouped_linear.MindSpeedTEGroupedLinear` 提供（通过 feature manager patch 注入）。

当 `return_bias=False` 时，TE 调用 NPU 的 `npu_grouped_matmul` 并传入 bias 参数，实现一次性 kernel 内完成 `matmul + bias`。

---

## 3. FSDP2 后端当前实现（无融合）

### 3.1 dispatcher.py 中的 experts_computation

文件：`mindspeed_llm/fsdp2/distributed/expert_parallel/dispatcher.py:92-103`

```python
def eager_experts_computation(hidden_states, split_list, gate_up_weights, down_weights, act_fn):
    gate, up = eager_grouped_matmul(hidden_states, split_list, gate_up_weights).chunk(2, dim=-1)
    act = act_fn(gate) * up
    hidden_states = eager_grouped_matmul(act, split_list, down_weights)
    return hidden_states

def fused_experts_computation(hidden_states, split_list, gate_up_weights, down_weights, act_fn):
    gate, up = fused_grouped_matmul(hidden_states, split_list, gate_up_weights).chunk(2, dim=-1)
    act = act_fn(gate) * up
    hidden_states = fused_grouped_matmul(act, split_list, down_weights)
    return hidden_states
```

**问题：这里没有 bias 处理。** bias 是在模型层的 `ep_forward` 中单独处理的。

### 3.2 gpt_oss 模型的 ep_forward

文件：`mindspeed_llm/fsdp2/models/gpt_oss/modeling_gpt_oss.py:200-241`

```python
def ep_forward(self, hidden_states, split_list):
    gate_up_out = fused_grouped_matmul(hidden_states, split_list, gate_up_weights)
    # ⚠️ 这里 bias 是分开加的
    if gate_up_bias is not None:
        expanded_bias = gate_up_bias.repeat_interleave(split_list_tensor, dim=0)
        gate_up_out = gate_up_out + expanded_bias
    # ... activation ...
    output = fused_grouped_matmul(intermediate_activations, split_list, down_weights)
    # ⚠️ 这里 bias 也是分开加的
    if down_bias is not None:
        expanded_down_bias = down_bias.repeat_interleave(split_list_tensor, dim=0)
        output = output + expanded_down_bias
    return output
```

### 3.3 gpt_oss 模型的 forward（NPU fused version）

文件：`mindspeed_llm/fsdp2/models/gpt_oss/modeling_gpt_oss.py:91-129`

```python
class GmmFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, group_list):
        fwd_output = torch_npu.npu_grouped_matmul(
            [x], [weight],
            bias=None,  # ⚠️ bias 未传入
            group_list=group_list,
            split_item=2, group_type=0, group_list_type=1
        )[0]
        return fwd_output
```

在 `GptOssFusedExperts.forward()` 中（line 165-194）：
```python
intermediate_gemm = npu_group_gemm(permuted_hidden_states, self.gate_up_proj, tokens_per_expert)
# 然后手动加 bias：
expanded_gate_up_bias = self.gate_up_proj_bias.repeat_interleave(tokens_per_expert, dim=0)
gate_up = intermediate_gemm + expanded_gate_up_bias
```

---

## 4. 融合算子对比

| 特性 | Megatron (TE) 路径 | FSDP2 当前 | FSDP2 目标 |
|------|-------------------|-----------|-----------|
| Grouped matmul | TE GroupedLinear | mindspeed.ops.grouped_matmul | - |
| Bias 融合(FC1) | ✅ kernel 内融合 | ❌ 分离 add | ✅ 需实现 |
| Bias 融合(FC2) | ❌ 分离（设计如此） | ❌ 分离 add | 保持现状 |
| NPU 底层 API | npu_grouped_matmul(bias=...) | npu_grouped_matmul(bias=None) | bias=传入 |
| 性能 | 减少一次 kernel launch | 多一次 element-wise add | 减少 kernel launch |

---

## 5. FSDP2 适配方案

### 5.1 核心思路

利用 NPU 的 `npu_grouped_matmul` 已经支持 `bias` 参数，将 bias 传入融合：
- FC1 (gate_up_proj): 在 grouped matmul 中融合 bias addition
- FC2 (down_proj): 保持现状（因为后续有 all-to-all combine 操作，分离更灵活）

### 5.2 修改点

#### 修改点 1: `npu_group_gemm` 函数（添加 bias 支持）

文件：`mindspeed_llm/fsdp2/models/gpt_oss/modeling_gpt_oss.py`

```python
# 新增：带 bias 融合的 grouped matmul
class GmmBiasFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, group_list):
        ctx.save_for_backward(x, weight, bias)
        ctx.group_list = group_list
        
        # bias 需要 expand 到与 group_list 匹配的形状
        fwd_output = torch_npu.npu_grouped_matmul(
            [x], [weight],
            bias=[bias],
            group_list=group_list,
            split_item=2, group_type=0, group_list_type=1
        )[0]
        return fwd_output
    
    @staticmethod
    def backward(ctx, grad_output):
        input_tensor, weight, bias = ctx.saved_tensors
        group_list = ctx.group_list
        
        weight_t = torch.transpose(weight, 1, 2)
        grad_input = torch_npu.npu_grouped_matmul(
            [grad_output], [weight_t],
            bias=None,
            group_list=group_list,
            split_item=2, group_type=0, group_list_type=1
        )[0]
        
        grad_weight = torch_npu.npu_grouped_matmul(
            [input_tensor.t()], [grad_output],
            bias=None,
            group_list=group_list,
            split_item=3, group_type=2, group_list_type=1
        )[0]
        
        # bias gradient: sum over tokens
        grad_bias = grad_output.sum(dim=0)
        
        return grad_input, grad_weight, grad_bias, None

def npu_group_gemm_with_bias(x, weight, bias, group_list):
    return GmmBiasFunction.apply(x, weight, bias, group_list)
```

#### 修改点 2: `GptOssFusedExperts.forward` 使用融合版本

```python
# 原来：
intermediate_gemm = npu_group_gemm(permuted_hidden_states, self.gate_up_proj, tokens_per_expert)
expanded_gate_up_bias = self.gate_up_proj_bias.repeat_interleave(tokens_per_expert, dim=0)
gate_up = intermediate_gemm + expanded_gate_up_bias

# 改为（FC1 融合 bias）：
gate_up = npu_group_gemm_with_bias(
    permuted_hidden_states, 
    self.gate_up_proj, 
    self.gate_up_proj_bias, 
    tokens_per_expert
)
# 不再需要手动 expand + add

# FC2 保持分离（与 Megatron 设计一致）：
output_gemm = npu_group_gemm(intermediate_activations, self.down_proj, tokens_per_expert)
expanded_down_bias = self.down_proj_bias.repeat_interleave(tokens_per_expert, dim=0)
output = output_gemm + expanded_down_bias
```

#### 修改点 3: `ep_forward` 使用融合

```python
def ep_forward(self, hidden_states, split_list):
    # FC1: 融合 bias
    gate_up_out = fused_grouped_matmul_with_bias(
        hidden_states, split_list, gate_up_weights, gate_up_bias
    )
    # ... activation ...
    # FC2: 保持分离
    output = fused_grouped_matmul(intermediate_activations, split_list, down_weights)
    if down_bias is not None:
        output = output + down_bias.repeat_interleave(split_list_tensor, dim=0)
    return output
```

#### 修改点 4: `dispatcher.py` 的 `experts_computation`

需要新增带 bias 版本的 `fused_experts_computation` 和 `eager_experts_computation`，接收并传递 bias 到 grouped matmul。

### 5.3 文件清单

| 文件 | 修改内容 |
|------|---------|
| `mindspeed_llm/fsdp2/models/gpt_oss/modeling_gpt_oss.py` | 新增 `GmmBiasFunction`，修改 `GptOssFusedExperts.forward/ep_forward` |
| `mindspeed_llm/fsdp2/models/qwen3/qwen3_moe.py` | 修改 `Qwen3MoeExperts.forward/ep_forward` 支持 bias 融合 |
| `mindspeed_llm/fsdp2/models/qwen3_next/modeling_qwen3_next.py` | 同上 |
| `mindspeed_llm/fsdp2/distributed/expert_parallel/dispatcher.py` | 新增 `fused_grouped_matmul_with_bias` 接口 |
| `mindspeed_llm/features_manager/__init__.py` | 可选：注册新的 GroupedMatmulWithBiasFeature |
