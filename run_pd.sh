      
#!/bin/bash
set -x

pkill -9 python
pkill -9 python3
pkill -9 sglang

#DEEP_EP_DIR=/sgl-workspace/DeepEP
#DEEP_EP_DIR=/mnt/nvme1n1/wwx/DeepEP
#cd $DEEP_EP_DIR
#NVSHMEM_DIR=/sgl-workspace/nvshmem/install python setup.py install
#cd -

# 安装DeepGEMM
#DEEP_GEMM_DIR=/mnt/nvme1n1/wwx/DeepGEMM
#cd $DEEP_GEMM_DIR
#pip uninstall deep_gemm
#python setup.py install
#cd -

# 安装sglang
#pip install -e "python" --proxy=http://10.14.3.162:3143 -i https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple

cd ./semi-pd-ipc
python setup.py install
cd ..

ulimit -n 524288
ulimit -v unlimited

num_prefill_0=2
#num_prefill=4
num_decode=2
num_prefill_0_tp_size=16
num_decode_tp_size=32
max_bs=32
ib_device="mlx5_0,mlx5_1,mlx5_2,mlx5_3"
local_ip="0.0.0.0"
MML=131072
model_path=/mnt/nvme1n1/DeepSeek-V3.1
MODEL_NAME=deepseek
# model_path=/mnt/nvme1n1/Kimi-K2-Instruct
# MODEL_NAME=kimi

RANK=$1
node_rank=$RANK
echo "RANK: $RANK"

if [ "$RANK" -lt "$num_prefill_0" ]; then
    role="p0";
#elif [ "$RANK" -lt "$num_prefill" ]; then
#    role="p1";
else
    role="d";
fi

# p0
NODE_IP_0=172.27.40.29
# p1
NODE_IP_4=0.0.0.0
# d0
NODE_IP_8=172.27.115.172

eval "master_ip_p0=$NODE_IP_0"
eval "master_ip_p1=$NODE_IP_4"
eval "master_ip_d0=$NODE_IP_8"

echo "master_ip_p0: $master_ip_p0"
echo "master_ip_p1: $master_ip_p1"
echo "master_ip_d0: $master_ip_d0"


if [ "$role" == "p0" ]; then
    # NCCL_NVLS_ENABLE=1
    echo "p0-$node_rank"
    command_parts=(
        "PYTHONUNBUFFERED=1 MC_TE_METRIC=true SGLANG_SET_CPU_AFFINITY=1 SGLANG_DISAGGREGATION_HEARTBEAT_INTERVAL=10000000 SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=100000 SGLANG_DISAGGREGATION_WAITING_TIMEOUT=100000 "
        "python -m sglang.launch_server --model-path $model_path --trust-remote-code --served-model-name $MODEL_NAME --host $local_ip --dist-init-addr ${master_ip_p0}:5959 --nnodes $num_prefill_0 --node-rank $node_rank "
        "--watchdog-timeout 1000000 --chunked-prefill-size 163840 --mem-fraction-static 0.92 --max-running-requests 512 --decode-log-interval 100 "
        "--disaggregation-mode prefill  --disaggregation-ib-device $ib_device  --deepep-mode normal --tp-size $((num_prefill_0 * 8)) --dp-size $((num_prefill_0 * 8)) --enable-dp-attention --moe-a2a-backend deepep --moe-dense-tp-size 1 --enable-dp-lm-head"
        "--disable-shared-experts-fusion --disable-custom-all-reduce --enable-two-batch-overlap --tokenizer-worker-num 4  2>&1 | tee worker_p0.log"
    )

    command="${command_parts[*]}"
elif [ "$role" == "p1" ]; then
    echo "p1-$node_rank"
    command_parts=(
        "PYTHONUNBUFFERED=1 MC_TE_METRIC=true SGLANG_SET_CPU_AFFINITY=1 SGLANG_DISAGGREGATION_HEARTBEAT_INTERVAL=10000000 SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=100000 SGLANG_DISAGGREGATION_WAITING_TIMEOUT=100000 "
        "python -m sglang.launch_server --model-path $model_path --trust-remote-code --served-model-name $MODEL_NAME --host $local_ip --dist-init-addr ${master_ip_p1}:5959 --nnodes 4 --node-rank $((node_rank-$num_prefill_0)) "
        "--watchdog-timeout 1000000 --chunked-prefill-size 163840 --mem-fraction-static 0.75 --max-running-requests 1024 --decode-log-interval 100 "
        "--disaggregation-mode prefill --disaggregation-ib-device $ib_device --deepep-mode normal --tp-size 32 --dp-size 32 --enable-dp-attention --enable-deepep-moe --moe-dense-tp-size 1 --enable-dp-lm-head --expert-distribution-recorder-mode stat --init-expert-location /mnt/nvme1n1/wwx/experts/dis1.pt"
        "--disable-shared-experts-fusion --disable-custom-all-reduce --enable-two-batch-overlap --tokenizer-worker-num 4  2>&1 | tee worker_p1.log"
    )

    command="${command_parts[*]}"
else
    echo "d0-$node_rank"
    command_parts=(
        "GLOO_SOCKET_IFNAME=eth0 SGLANG_SET_CPU_AFFINITY=1 SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=$max_bs MC_TE_METRIC=true PYTHONUNBUFFERED=1 SGLANG_DISAGGREGATION_HEARTBEAT_INTERVAL=10000000 SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=100000 SGLANG_DISAGGREGATION_WAITING_TIMEOUT=100000 "
        "python -m sglang.launch_server --model-path $model_path --trust-remote-code --served-model-name $MODEL_NAME --host $local_ip --dist-init-addr ${master_ip_d0}:5959 --nnodes $num_decode --node-rank $((node_rank-$num_prefill_0))  "
        "--watchdog-timeout 1000000 --context-length $MML --mem-fraction-static 0.92 --max-running-requests $((num_decode * 8 * max_bs)) --decode-log-interval 100 "
        "--disaggregation-mode decode --disaggregation-ib-device $ib_device --deepep-mode low_latency --tp-size $((num_decode * 8)) --dp-size $((num_decode * 8)) --enable-dp-attention --moe-a2a-backend deepep --moe-dense-tp-size 1 --enable-dp-lm-head "
        "--expert-distribution-recorder-mode stat"
        #"--init-expert-location /mnt/nvme1n1/wwx/test.pt --ep-dispatch-algorithm virtual "
        #"--enable-cpu-pinned --pinned-expert-num 64 --num-vexpert-buffer 2 "
        "--disable-shared-experts-fusion --cuda-graph-max-bs $max_bs  --enable-metrics --tokenizer-worker-num 4   2>&1 | tee worker_d0.log"
    )

    command="${command_parts[*]}"
fi


# To execute the command:
eval "$command"

# router
# python3 -m sglang.srt.disaggregation.launch_lb --prefill http://172.27.40.29:30000 --decode http://172.27.115.172:30000 --host 0.0.0.0 --port 8000
# router
# python -m sglang_router.launch_router --pd-disaggregation --prefill http://172.27.40.29:30000 --decode http://172.27.115.172:30000 --host 0.0.0.0 --port 8000 --max-concurrent-requests 16384 --prefill-policy cache_aware --request-timeout-secs 3600 --decode-policy round_robin | tee router.log

# curl http://0.0.0.0:30000/start_expert_distribution_record
# curl http://0.0.0.0:30000/stop_expert_distribution_record
# curl http://0.0.0.0:30000/dump_expert_distribution_record

# benchmark
# curl -H "Content-Type: application/json" -d '{"forward_sleep_time": 90.0}' -X POST "http://172.27.115.172:30000/slow_down"

# python3 -m sglang.bench_one_batch_server --model-path /mnt/nvme1n1/DeepSeek-V3.1 --base-url http://0.0.0.0:8000 --batch-size 4000 --input-len 9000 --output-len 1000 --skip-warmup
# python3 -m sglang.bench_serving --model-path /mnt/nvme1n1/DeepSeek-V3.1 --base-url http://0.0.0.0:8000 --num-prompt 10
# python3 -m sglang.bench_serving --model-path /mnt/nvme1n1/DeepSeek-V3.1 --backend sglang --dataset-name sharegpt --sharegpt-output-len 100 --sharegpt-context-len 131072 --request-rate inf --num-prompts 3000 --flush-cache --host 0.0.0.0 --port 8000
# after 10 minutes
# curl -H "Content-Type: application/json" -d '{"forward_sleep_time": null}' -X POST "http://172.27.115.172:30000/slow_down"
curl -X POST "http://0.0.0.0:8000/v1/chat/completions" -H "Content-Type: application/json" -d '{"model": "deepseek","messages": [{"role": "user", "content": "介绍你自己"}]}'