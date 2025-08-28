from dataclasses import dataclass
from typing import List, Optional

import torch

from sglang.srt import operations
from sglang.srt.layers.moe.token_dispatcher import DeepEPConfig
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.operations import Operation


@dataclass
class OperationsStrategy:
    operations: List[Operation]
    deep_gemm_num_sms: Optional[int] = None
    tbo_delta_stages: Optional[int] = None

    @classmethod
    def concat(cls, items: List["OperationsStrategy"]) -> "OperationsStrategy":
        return OperationsStrategy(
            operations=[x for item in items for x in item.operations],
            deep_gemm_num_sms=_assert_all_same(
                [item.deep_gemm_num_sms for item in items]
            ),
            tbo_delta_stages=_assert_all_same(
                [item.tbo_delta_stages for item in items]
            ),
        )

    @staticmethod
    def init_new_tbo(
        layers: torch.nn.ModuleList,
        forward_mode: ForwardMode,
    ) -> "OperationsStrategy":
        layer_name = layers[0].__class__.__name__
        if layer_name == "DeepseekV2DecoderLayer":
            return OperationsStrategy.concat(
                [
                    _compute_moe_deepseek_layer_operations_strategy_tbo(
                        layer, forward_mode
                    )
                    for layer in layers
                ]
            )
        elif layer_name == "Qwen3MoeDecoderLayer":
            return OperationsStrategy.concat(
                [
                    _compute_moe_qwen3_layer_operations_strategy_tbo(
                        layer, forward_mode
                    )
                    for layer in layers
                ]
            )
        else:
            raise NotImplementedError


def _assert_all_same(items: List):
    assert all(item == items[0] for item in items)
    return items[0]


# -------------------------------- Strategy for DeepSeek ---------------------------------------


# TODO can refactor to make it more fancy if we have more complex strategies
def _compute_moe_deepseek_layer_operations_strategy_tbo(
    layer: torch.nn.Module,
    forward_mode: ForwardMode,
) -> OperationsStrategy:
    assert layer.is_layer_sparse, "dense layer TBO not yet implemented"
    if forward_mode == ForwardMode.EXTEND:
        return _compute_moe_deepseek_blog_prefill(layer)
    elif (
        forward_mode == ForwardMode.DECODE or forward_mode == ForwardMode.TARGET_VERIFY
    ):
        return _compute_moe_deepseek_blog_decode(layer)
    else:
        raise NotImplementedError(f"Unsupported {forward_mode=}")


def _compute_moe_deepseek_blog_prefill(layer):
    device_properties = torch.cuda.get_device_properties(device="cuda")
    total_num_sms = device_properties.multi_processor_count
    deep_gemm_num_sms = total_num_sms - DeepEPConfig.get_instance().num_sms

    return OperationsStrategy(
        deep_gemm_num_sms=deep_gemm_num_sms,
        tbo_delta_stages=0,
        operations=[
            layer.op_comm_prepare_attn,
            layer.self_attn.op_prepare,
            layer.self_attn.op_core,
            layer.op_comm_prepare_mlp,
            layer.mlp.op_gate,
            layer.mlp.op_select_experts,
            layer.mlp.op_dispatch_a,
            operations.YieldOperation(),
            layer.mlp.op_dispatch_b,
            layer.mlp.op_experts,
            layer.mlp.op_combine_a,
            operations.YieldOperation(),
            layer.mlp.op_shared_experts,
            layer.mlp.op_combine_b,
            layer.mlp.op_output,
            layer.op_comm_postprocess_layer,
        ],
    )


def _compute_moe_deepseek_blog_decode(layer):
    return OperationsStrategy(
        deep_gemm_num_sms=None,
        tbo_delta_stages=2,
        operations=[
            layer.op_comm_prepare_attn,
            layer.self_attn.op_prepare,
            operations.YieldOperation(),
            layer.self_attn.op_core,
            layer.op_comm_prepare_mlp,
            layer.mlp.op_gate,
            layer.mlp.op_select_experts,
            operations.YieldOperation(),
            layer.mlp.op_dispatch_a,
            layer.mlp.op_shared_experts,
            operations.YieldOperation(),
            layer.mlp.op_dispatch_b,
            layer.mlp.op_experts,
            layer.mlp.op_combine_a,
            operations.YieldOperation(),
            layer.mlp.op_combine_b,
            operations.YieldOperation(),
            layer.mlp.op_output,
            layer.op_comm_postprocess_layer,
        ],
    )


# -------------------------------- Strategy for Qwen3 ---------------------------------------


# TODO: unstable, current strategy is almost the same as DeepSeek, keep redundant code here for
# convenience to adjust strategy
def _compute_moe_qwen3_layer_operations_strategy_tbo(
    layer: torch.nn.Module,
    forward_mode: ForwardMode,
) -> OperationsStrategy:
    assert layer.is_layer_sparse, "qwen3 moe only support sparse layers"
    if forward_mode == ForwardMode.EXTEND:
        return _compute_moe_qwen3_prefill(layer)
    elif (
        forward_mode == ForwardMode.DECODE or forward_mode == ForwardMode.TARGET_VERIFY
    ):
        return _compute_moe_qwen3_decode(layer)
    elif forward_mode == ForwardMode.LONG_DECODE:
        return _compute_moe_qwen3_long_decode(layer)
    else:
        raise NotImplementedError(f"Unsupported {forward_mode=}")


def _compute_moe_qwen3_prefill(layer):
    device_properties = torch.cuda.get_device_properties(device="cuda")
    total_num_sms = device_properties.multi_processor_count
    deep_gemm_num_sms = total_num_sms - DeepEPConfig.get_instance().num_sms

    return OperationsStrategy(
        deep_gemm_num_sms=deep_gemm_num_sms,
        tbo_delta_stages=0,
        operations=[
            layer.op_comm_prepare_attn,
            layer.self_attn.op_prepare,
            layer.self_attn.op_core,
            layer.op_comm_prepare_mlp,
            layer.mlp.op_gate,
            layer.mlp.op_select_experts,
            layer.mlp.op_dispatch_a,
            operations.YieldOperation(),
            layer.mlp.op_dispatch_b,
            layer.mlp.op_experts,
            layer.mlp.op_combine_a,
            operations.YieldOperation(),
            layer.mlp.op_combine_b,
            layer.mlp.op_output,
            layer.op_comm_postprocess_layer,
        ],
    )


def _compute_moe_qwen3_decode(layer):
    return OperationsStrategy(
        deep_gemm_num_sms=None,
        tbo_delta_stages=2,
        operations=[
            layer.op_comm_prepare_attn, # FusedAddRMSNormKernel + TP AllGather
            layer.self_attn.op_prepare, # qkvProj,norm,ropes-> 对应FP8Quant + FP8GEMM
            operations.YieldOperation(),
            layer.self_attn.op_core,   # BatchPrefillWrapper + FP8-O-Proj
            layer.op_comm_prepare_mlp,  # tp=1, 执行层归一化；else: TP AllGather + dp_gather + layernorm.forward_with_allreduce_fusion 将AllReduce和层归一化融合执行，减少通信开销+ tensor_model_parallel_all_reduce在张量并行组内对隐藏状态求和
            layer.mlp.op_gate,          # gate_proj,nvjet_tst_64x8_64x16_2x4_v_bz_TNT算子
            layer.mlp.op_select_experts,# Topk Softmax+ 一堆elementwise
            operations.YieldOperation(),
            layer.mlp.op_dispatch_a,   # FP8 量化 + 异步Dispatch启动
            operations.YieldOperation(),
            layer.mlp.op_dispatch_b,   # 等待异步Dispatch完成并返回output
            layer.mlp.op_experts,      # W13+Silu + W2: 两个FP8算子
            layer.mlp.op_combine_a,    # 启动combine
            operations.YieldOperation(),
            layer.mlp.op_combine_b,    # 等待异步操作完成
            layer.mlp.op_output,       # 获得输出
            layer.op_comm_postprocess_layer, # 从 MOE 的 SCATTERED 模式转换为下一层注意力需要的 TP_ATTN_FULL 模式
            operations.YieldOperation(),
        ],
    )

def _compute_moe_qwen3_long_decode(layer):
    return OperationsStrategy(
        deep_gemm_num_sms=None,
        tbo_delta_stages=2,
        operations=[
            layer.op_comm_prepare_attn_with_prefetch, # FusedAddRMSNormKernel + TP AllGather
            layer.self_attn.op_prepare, # qkvProj,norm,ropes-> 对应FP8Quant + FP8GEMM
            operations.YieldOperation(),
            #layer.self_attn.op_core,   # BatchPrefillWrapper + FP8-O-Proj
            layer.self_attn.op_core,    
            layer.op_comm_prepare_mlp,  # tp=1, 执行层归一化；else: TP AllGather + dp_gather + layernorm.forward_with_allreduce_fusion 将AllReduce和层归一化融合执行，减少通信开销+ tensor_model_parallel_all_reduce在张量并行组内对隐藏状态求和
            layer.mlp.op_gate,          # gate_proj,nvjet_tst_64x8_64x16_2x4_v_bz_TNT算子
            layer.mlp.op_select_experts,# Topk Softmax+ 一堆elementwise
            operations.YieldOperation(),
            layer.mlp.op_dispatch_a,   # FP8 量化 + 异步Dispatch启动
            operations.YieldOperation(),
            layer.mlp.op_dispatch_b,   # 等待异步Dispatch完成并返回output
            layer.mlp.op_experts,      # W13+Silu + W2: 两个FP8算子
            layer.mlp.op_combine_a,    # 启动combine
            operations.YieldOperation(),
            layer.mlp.op_combine_b,    # 等待异步操作完成
            layer.mlp.op_output,       # 获得输出
            layer.op_comm_postprocess_layer, # 从 MOE 的 SCATTERED 模式转换为下一层注意力需要的 TP_ATTN_FULL 模式
            operations.YieldOperation(),
        ],
    )
# SCATTERED: DP_ATTN, EP_MOE 
# TP_ATTN_FULL: TP_ATTN
# FULL: 所有GPU都有完整数据
'''
Layer Input:    TP_ATTN_FULL  (为注意力准备)
    ↓
Attention:      TP_ATTN_FULL  (注意力计算)
    ↓  
MLP Prepare:    TP_ATTN_FULL → SCATTERED (为专家并行准备)
    ↓
MOE Compute:    SCATTERED     (专家并行计算)
    ↓
Layer Output:   SCATTERED → TP_ATTN_FULL (为下一层准备)
'''