#!/bin/bash

LOCAL_IP="0.0.0.0"
MASTER_IP=$1
NODE_NUM=$2
NODE_RANK=$3
IB_DEVICE="mlx5_0,mlx5_1,mlx5_10,mlx5_11,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7,mlx5_8,mlx5_9"
MODEL_NAME=deepseek
MODEL_PATH=/mnt/nvme1n1/DeepSeek-V3.1
MAX_BS=96
MML=128000

pkill -9 python
pkill -9 python3
pkill -9 sglang

GLOO_SOCKET_IFNAME=eth0 SGLANG_SET_CPU_AFFINITY=1 SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=$max_bs \
MC_TE_METRIC=true PYTHONUNBUFFERED=1 SGLANG_DISAGGREGATION_HEARTBEAT_INTERVAL=10000000 \
SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=100000 SGLANG_DISAGGREGATION_WAITING_TIMEOUT=100000 \
python -m sglang.launch_server --model-path $MODEL_PATH --trust-remote-code --served-model-name $MODEL_NAME --host $LOCAL_IP --dist-init-addr ${MASTER_IP}:5757 --nnodes $NODE_NUM --node-rank $NODE_RANK \
        --watchdog-timeout 1000000 --context-length $MML --mem-fraction-static 0.80 --max-running-requests $(($NODE_NUM * 8 * $MAX_BS)) --decode-log-interval 100 \
        --disaggregation-mode decode --disaggregation-ib-device $IB_DEVICE --deepep-mode low_latency --tp-size $(($NODE_NUM * 8)) --dp-size $(($NODE_NUM * 8)) --enable-dp-attention --enable-deepep-moe --moe-dense-tp-size 1 --enable-dp-lm-head \
        --disable-shared-experts-fusion --enable-two-batch-overlap --enable-metrics --tokenizer-worker-num 4
