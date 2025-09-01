
# compile
python3 -m sglang.compile_deep_gemm --model-path /mnt/user_dir/wwx/models/Qwen3-30B-A3B-Instruct-2507-FP8 --trust-remote-code --ep-size 4 --tp-size 4 --enable-two-batch-overlap --moe-a2a-backend deepep --enable-dp-attention --dp-size 4
# bench
'''
python3 -m sglang.bench_one_batch --model-path /mnt/user_dir/wwx/models/Qwen3-30B-A3B-Instruct-2507-FP8 --batch 32 --input-len 1024 --output-len 1024 --ep-size 4 --tp-size 4 --enable-two-batch-overlap --moe-a2a-backend deepep --enable-dp-attention --dp-size 4

Prefill. latency: 2.39870 s, throughput:  13660.72 token/s
Decode 0. Batch size: 32, latency: 0.53771 s, throughput:     59.51 token/s
Decode 1. Batch size: 32, latency: 0.01878 s, throughput:   1704.02 token/s
Decode 2. Batch size: 32, latency: 0.01780 s, throughput:   1797.88 token/s
Decode 3. Batch size: 32, latency: 0.01765 s, throughput:   1812.91 token/s
Decode 4. Batch size: 32, latency: 0.01754 s, throughput:   1824.19 token/s
Decode.  median latency: 0.01736 s, median throughput:   1843.25 token/s
Total. latency:  3.458 s, throughput:   9770.72 token/s
Benchmark ...
Prefill. latency: 0.80727 s, throughput:  40591.05 token/s
Decode 0. Batch size: 32, latency: 0.01810 s, throughput:   1767.60 token/s
Decode 1. Batch size: 32, latency: 0.01786 s, throughput:   1791.46 token/s
Decode 2. Batch size: 32, latency: 0.01773 s, throughput:   1804.85 token/s
Decode 3. Batch size: 32, latency: 0.01769 s, throughput:   1809.24 token/s
Decode 4. Batch size: 32, latency: 0.01775 s, throughput:   1802.31 token/s
Decode.  median latency: 0.01807 s, median throughput:   1771.17 token/s
Total. latency: 19.314 s, throughput:   3393.21 token/s
'''

'''
python3 -m sglang.bench_one_batch --model-path /mnt/user_dir/wwx/models/Qwen3-30B-A3B-Instruct-2507-FP8 --batch 32 --input-len 1024 --output-len 1024 --ep-size 4 --tp-size 4 --enable-two-batch-overlap --moe-a2a-backend deepep --enable-dp-attention --dp-size 4 --attention-backend flashinfer

Prefill. latency: 52.17298 s, throughput:    628.06 token/s
Decode 0. Batch size: 32, latency: 0.14702 s, throughput:    217.65 token/s
Decode 1. Batch size: 32, latency: 0.01840 s, throughput:   1739.01 token/s
Decode 2. Batch size: 32, latency: 0.01783 s, throughput:   1794.79 token/s
Decode 3. Batch size: 32, latency: 0.01793 s, throughput:   1784.49 token/s
Decode 4. Batch size: 32, latency: 0.01778 s, throughput:   1799.91 token/s
Decode.  median latency: 0.01768 s, median throughput:   1809.45 token/s
Total. latency: 52.853 s, throughput:    639.36 token/s
Benchmark ...
Prefill. latency: 0.83428 s, throughput:  39277.00 token/s
Decode 0. Batch size: 32, latency: 0.01845 s, throughput:   1734.37 token/s
Decode 1. Batch size: 32, latency: 0.01798 s, throughput:   1779.50 token/s
Decode 2. Batch size: 32, latency: 0.01767 s, throughput:   1811.13 token/s
Decode 3. Batch size: 32, latency: 0.01774 s, throughput:   1803.52 token/s
Decode 4. Batch size: 32, latency: 0.01745 s, throughput:   1833.61 token/s
Decode.  median latency: 0.01789 s, median throughput:   1788.63 token/s
Total. latency: 19.074 s, throughput:   3435.95 token/s
'''

'''
python3 -m sglang.bench_one_batch --model-path /mnt/user_dir/wwx/models/Qwen3-30B-A3B-Instruct-2507-FP8 --batch 32 --input-len 1024 --output-len 1024 --ep-size 4 --tp-size 4 --moe-a2a-backend deepep --enable-dp-attention -dp-size 4 

Prefill. latency: 1.76398 s, throughput:  18576.15 token/s
Decode 0. Batch size: 32, latency: 0.13104 s, throughput:    244.21 token/s
Decode 1. Batch size: 32, latency: 0.01056 s, throughput:   3029.78 token/s
Decode 2. Batch size: 32, latency: 0.01032 s, throughput:   3101.91 token/s
Decode 3. Batch size: 32, latency: 0.01020 s, throughput:   3137.35 token/s
Decode 4. Batch size: 32, latency: 0.01001 s, throughput:   3198.23 token/s
Decode.  median latency: 0.00992 s, median throughput:   3225.60 token/s
Total. latency:  2.196 s, throughput:  15387.48 token/s
Benchmark ...
Prefill. latency: 0.80729 s, throughput:  40590.12 token/s
Decode 0. Batch size: 32, latency: 0.01056 s, throughput:   3029.99 token/s
Decode 1. Batch size: 32, latency: 0.01026 s, throughput:   3117.39 token/s
Decode 2. Batch size: 32, latency: 0.01013 s, throughput:   3160.44 token/s
Decode 3. Batch size: 32, latency: 0.01013 s, throughput:   3159.16 token/s
Decode 4. Batch size: 32, latency: 0.01000 s, throughput:   3199.95 token/s
Decode.  median latency: 0.01038 s, median throughput:   3082.18 token/s
Total. latency: 11.445 s, throughput:   5725.98 token/s
'''

python3 -m sglang.compile_deep_gemm --model-path /mnt/user_dir/wwx/models/Qwen3-30B-A3B-Instruct-2507-FP8 --trust-remote-code --ep-size 8 --tp-size 8 --enable-two-batch-overlap --moe-a2a-backend deepep --enable-dp-attention --attention-backend flashinfer --dp-size 8

python3 -m sglang.bench_one_batch --model-path /mnt/user_dir/wwx/models/Qwen3-30B-A3B-Instruct-2507-FP8 --batch 1024 --input-len 1024 --output-len 256 --enable-two-batch-overlap --moe-a2a-backend deepep --enable-dp-attention --dp-size 8 --attention-backend flashinfer --disable-cuda-graph --profile --tp-size 8 --ep-size 8

python3 -m sglang.launch_server --model-path /mnt/user_dir/wwx/models/Qwen3-30B-A3B-Instruct-2507-FP8 --batch 48 --context-length 4096 --ep-size 8 --tp-size 8 --moe-a2a-backend deepep --enable-dp-attention --dp-size 8 --attention-backend flashinfer  --enable-two-batch-overlap --mem-fraction-static 0.846  --cuda-graph-max-bs 48 --host 127.0.0.1 --port 1234


python3 -m sglang.bench_one_batch_server --model-path /mnt/user_dir/wwx/models/Qwen3-30B-A3B-Instruct-2507-FP8/ --base-url http://127.0.0.1:1234 --batch-size 80 --input-len 4000 --output-len 512 --skip-warmup --dataset-path /mnt/user_dir/wwx/datasets/ShareGPT_V3_unfiltered_cleaned_split/

# TBO-Version Benchmark
- Qwen3上TBO的效果比non-TBO略差，
python3 -m sglang.launch_server --model-path /mnt/user_dir/wwx/models/Qwen3-30B-A3B-Instruct-2507-FP8 --context-length 4096 --ep-size 8 --tp-size 8 --moe-a2a-backend deepep --enable-dp-attention --dp-size 8 --attention-backend flashinfer  --enable-two-batch-overlap --mem-fraction-static 0.9  --cuda-graph-max-bs 128  --host 127.0.0.1 --port 1234 --max-running-requests 1024

python3 -m sglang.bench_serving --base-url http://127.0.0.1:1234 --dataset-path /mnt/user_dir/wwx/datasets/ShareGPT_V3_unfiltered_cleaned_split/ --dataset-name random --random-input 2000 --random-output 2000 --num-prompts 1600 --request-rate inf --random-range-ratio 0.0 