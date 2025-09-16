
# PD分离集群推理测试指南

## 0. 前置工作
### 0.1 IBGDA
NVSHMEM IBGDA需要开启NVIDIA driver部分功能：
```bash
# This configuration enables traditional IBGDA support.
# Modify /etc/modprobe.d/nvidia.conf:
echo 'options nvidia NVreg_EnableStreamMemOPs=1 NVreg_RegistryDwords="PeerMappingOverride=1;"' | tee -a /etc/modprobe.d/nvidia.conf

# Update kernel configuration:
sudo update-initramfs -u
sudo reboot
```
开启成功后可以通过以下命令校验：
```bash
lsmod | grep nvidia
grep -e "EnableStreamMemOPs" -e "RegistryDwords" /proc/driver/nvidia/params
```
输出 `EnableStreamMemOPs=1`, 可以先跑下DeepEP单测, 确认集群的通信性能是否正常。

### 0.2 sgl-router
sglang官方镜像不提供sgl-router，需要自己源码编译，编译命令可以参考sgl-router下的README，我们内部release的镜像都会把这些装好。

## 1. 启动P实例

### 1.1 环境变量
- `PYTHONUNBUFFERED`: 禁用输出缓冲，让 Python 立即刷新标准输出(stdout)和标准错误(stderr);
- `MC_TE_METRIC`: 可以打印mooncake transfer engine的传输性能;
- `SGLANG_SET_CPU_AFFINITY`: 为GPU进程设置CPU亲和性;
- `SGLANG_DISAGGREGATION_HEARTBEAT_INTERVAL`: Interval (seconds) between health checks to prefill bootstrap servers;
- `SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT`: Timeout (seconds) for receiving destination KV indices during request initialization;
- `SGLANG_DISAGGREGATION_WAITING_TIMEOUT`: Timeout (seconds) for receiving KV Cache after request initialization;

### 1.2 启动命令

下面的命令是在4机上启 dp32 的引擎，分别输入以下命令，node_rank分别为0~3，nnodes为4，ib_device可以通过`ibstat`命令获取。
所有timeout相关的设置都设置的比较大，方便压测。

以32卡实例为例，你需要首先登录4个节点，例如maas-0，maas-1，maas-2，maas-3，首先查看maas-0节点的ip（例如为172.27.9.43），你需要在maas-0上执行：
```bash
bash ./sglang_run_p.sh {YOUR_MASTER_IP} {NODE_NUM} {NODE_RANK}
#bash ./sglang_run_p.sh 172.27.9.43 4 0
```
你需要在maas-1上执行：
```bash
bash ./sglang_run_p.sh {YOUR_MASTER_IP} {NODE_NUM} {NODE_RANK}
#bash ./sglang_run_p.sh 172.27.9.43 4 1
```
以此类推


### 1.3 参数简介

sglang所有参数设置都是系统级的，所以要看每卡的数据就要➗卡数。

- `--tokenizer-worker-num`: 启多个tokenizer同时工作，不设置有可能限制request的发送。
- `--mem-fraction-static`: 能用的gpu显存，影响kv cache block数目。
- `--page-size`: block size, 不同attn后端有不同的默认值, 可以参考server_args.py，。
- `--max-running-requests`: 最大运行request数。
- `--chunked-prefill-size`: 上述命令中，单卡的prefill chunk就等于 163840/32 = 5120。

## 2. 启动D实例

### 2.1 环境变量

- `SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK`: 设置成每个dp rank的最大batch size即可。

### 2.2 启动命令

以32卡实例为例，你需要首先登录4个节点，例如maas-4，maas-5，maas-6，maas-7，首先查看maas-4节点的ip（例如为172.27.9.43），你需要在maas-4上执行：
```bash
bash ./sglang_run_d.sh {YOUR_MASTER_IP} {NODE_NUM} {NODE_RANK}
# bash ./sglang_run_d.sh 172.27.9.43 4 0
```
你需要在maas-5上执行：
```bash
bash ./sglang_run_d.sh {YOUR_MASTER_IP} {NODE_NUM} {NODE_RANK}
# bash ./sglang_run_d.sh 172.27.9.43 4 1
```
以此类推

## 3. 启动router
目前代码base使用的是旧版 python router。

### 旧版

```bash
python -m sglang.srt.disaggregation.launch_lb --prefill http://${PREFILL_NODE0}:30000 --decode http://${DECODE_NODE0}:30000
```
### 新版
sglang把python router移到了sgl-router里

```bash
python -m sglang_router.launch_router --pd-disaggregation \
    --prefill http://10.227.59.91:30000 \
    --decode http://10.227.43.102:30000 \
    --mini-lb
```

## 4. 压测

让D实例处于休眠状态，不阻塞KV Cache传输。
```bash
curl -H "Content-Type: application/json" -d '{"forward_sleep_time": 90.0}' -X POST "http://172.27.255.103:30000/slow_down"
```

当P实例的请求基本发送完成后，执行下述命令恢复D。
```bash
curl -H "Content-Type: application/json" -d '{"forward_sleep_time": null}' -X POST "http://172.27.255.103:30000/slow_down"
```

## 4. Benchmark
benchmark请参考benchmark_llm仓库。
https://gitlab.infini-ai.com/compute/benchmark_llm