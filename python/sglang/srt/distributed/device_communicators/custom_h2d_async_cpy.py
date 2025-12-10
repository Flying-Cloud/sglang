import ctypes
import logging
from contextlib import contextmanager
from typing import List, Optional, Sequence
from typing import Dict, List, Optional, Union, Tuple

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from sglang.srt.distributed.device_communicators.cuda_wrapper import CudaRTLibrary
from sglang.srt.distributed.parallel_state import in_the_same_node_as
from sglang.srt.utils import is_cuda, get_available_gpu_memory
from sglang.srt.moe.expert_host_registry import get_expert_host_registry, ExpertHostRegistry
from sglang.srt.layers.quantization.fp8_kernel import fp8_dtype
from sglang.srt.managers.schedule_batch import global_server_args_dict

from deep_ep import Buffer, Config
import semi_pd_ipc
logger = logging.getLogger(__name__)
class MultiMemCpyNodeManager:
    """
    管理 CUDA graph 中多个 MemCpyNode 的源地址更新
    
    用于 CustomH2DAsyncCpy 场景：
    - 每个 layer 会执行 num_devices * vexpert_num_per_buffer * 2 个 MemCpyNode
    - 每个 expert 有 w13 和 w2 两个拷贝
    - 需要根据 id_pairs 动态更新所有节点的源地址
    """
    def __init__(self, graph: Optional[torch.cuda.CUDAGraph] = None, expert_tensors: Optional[List[List[Tuple[torch.Tensor, torch.Tensor]]]] = None, 
                 num_devices: Optional[int] = None, vexpert_num_per_buffer: Optional[int] = None, registry: Optional[ExpertHostRegistry] = None,
                 rank: Optional[int] = None):
        """
        Args:
            graph: 已捕获的 CUDA graph
            expert_tensors: expert_tensors[pingpong][offset] = (w13_tensor, w2_tensor)
            num_devices: 设备数量
            vexpert_num_per_buffer: 每个 buffer 的 expert 数量
            registry: expert host registry，用于获取 host tensor
        """
        self.graph = graph
        self.expert_tensors = expert_tensors
        self.num_devices = num_devices
        self.vexpert_num_per_buffer = vexpert_num_per_buffer
        self.registry = registry
        self.rank = rank
        self.lib = CudaRTLibrary()
        
        # 获取 graph 句柄
        self.graph_handle = graph.raw_cuda_graph() if graph is not None else None
        self.graph_exec = graph.raw_cuda_graph_exec() if graph is not None else None
        
        # 提取所有 H2D memcpy 节点并建立映射
        self.copy_nodes = []  # 所有节点句柄（按执行顺序）
        self.copy_params_list = []  # 所有节点参数
        self.dst_ptr_to_node_list = {}  # dstPtr -> List[(node_idx, device_id, offset, is_w2, src_ptr_captured, exec_order)]
        # 为了快速查找，也保留一个映射：exec_order -> (node_idx, device_id, offset, is_w2, dst_ptr, src_ptr_captured)
        self.exec_order_to_node_info = {}  # exec_order -> (node_idx, device_id, offset, is_w2, dst_ptr, src_ptr_captured)
        self.layer_counts = 0
    
    def set_graph(self, graph: torch.cuda.CUDAGraph):
        self.graph = graph
        self.graph_handle = graph.raw_cuda_graph()
    
    def _extract_and_map_nodes(self):
        """
        提取所有 H2D memcpy 节点并建立映射
        处理多个节点对应同一 dst_ptr 的情况（通过执行顺序区分）
        """
        if self.rank == 0:
            self.graph_exec = self.graph.raw_cuda_graph_exec()
            # 获取所有节点（按执行顺序）
            nodes = self.lib.cudaGraphGetNodes(self.graph_handle)
            
            # 遍历所有节点，找到 H2D memcpy 节点，记录执行顺序
            h2d_nodes = []
            exec_order = 0
            layer_order = 0
            for node in nodes:
                layer_order = exec_order // (self.num_devices * self.vexpert_num_per_buffer * 2)
                offset      = exec_order %  (self.num_devices * self.vexpert_num_per_buffer * 2)
                device_id   = offset // (2 * self.vexpert_num_per_buffer)
                vexpert_id  = (offset // 2) % self.vexpert_num_per_buffer
                is_w13       = offset % 2 == 0
                node_type = self.lib.cudaGraphNodeGetType(node)
                if node_type == 1:  # CUDA_GRAPH_NODE_TYPE_MEMCPY
                    params = self.lib.cudaGraphMemcpyNodeGetParams(node)
                    if params.kind == 1:  # cudaMemcpyHostToDevice
                        dst_ptr_value = params.dstPtr.ptr.value if hasattr(params.dstPtr.ptr, 'value') else int(params.dstPtr.ptr)
                        src_ptr_value = params.srcPtr.ptr.value if hasattr(params.srcPtr.ptr, 'value') else int(params.srcPtr.ptr)
                        h2d_nodes.append((node, params, dst_ptr_value, src_ptr_value, layer_order, device_id, vexpert_id, is_w13, offset))
                        exec_order += 1
            
            # 初始化 dst_ptr_to_node_list（每个 dst_ptr 对应一个节点列表）
            for pingpong in range(2):
                for offset in range(len(self.expert_tensors[pingpong])):
                    w13_tensor, w2_tensor = self.expert_tensors[pingpong][offset]
                    w13_dst_ptr = ctypes.c_void_p(w13_tensor.data_ptr()).value
                    w2_dst_ptr = ctypes.c_void_p(w2_tensor.data_ptr()).value
                    if w13_dst_ptr not in self.dst_ptr_to_node_list:
                        self.dst_ptr_to_node_list[w13_dst_ptr] = []
                    if w2_dst_ptr not in self.dst_ptr_to_node_list:
                        self.dst_ptr_to_node_list[w2_dst_ptr] = []
            
            # 匹配节点：对于每个 h2d_node，找到对应的 (device_id, offset, is_w2)
            matched_nodes = set()
            for node, params, dst_ptr_value, src_ptr_value, layer_order, device_id0, vexpert_id, is_w13, offset0 in h2d_nodes:
                if node in matched_nodes:
                    continue
                
                # 查找匹配的 (device_id, offset, is_w2)
                matched = False
                for pingpong in range(2):
                    for offset in range(len(self.expert_tensors[pingpong])):
                        w13_tensor, w2_tensor = self.expert_tensors[pingpong][offset]
                        device_id  = offset // self.vexpert_num_per_buffer
                        vexpert_id = offset % self.vexpert_num_per_buffer
                        
                        w13_dst_ptr = ctypes.c_void_p(w13_tensor.data_ptr()).value
                        w2_dst_ptr = ctypes.c_void_p(w2_tensor.data_ptr()).value
                        
                        if dst_ptr_value == w13_dst_ptr:
                            node_idx = len(self.copy_nodes)
                            self.copy_nodes.append(node)
                            params_copy = self.lib.cudaGraphMemcpyNodeGetParams(node)
                            self.copy_params_list.append(params_copy)
                            
                            # 添加到 dst_ptr_to_node_list（支持多个节点对应同一 dst_ptr）
                            node_info = (node_idx, device_id, vexpert_id, False, src_ptr_value, layer_order)
                            self.dst_ptr_to_node_list[dst_ptr_value].append(node_info)
                            self.exec_order_to_node_info[layer_order] = (node_idx, device_id, vexpert_id, False, dst_ptr_value, src_ptr_value)
                            matched_nodes.add(node)
                            matched = True
                            #logger.info(f"匹配到节点 (dst_ptr={hex(dst_ptr_value)}, src_ptr={hex(src_ptr_value)}, layer_order={layer_order}, device_id={device_id0}, vexpert_id={vexpert_id}, is_w13={is_w13}, offset={offset0})")
                            #logger.info(f"对应张量 device_id={device_id}, offset={offset * 2}, is_w13")
                            break
                        elif dst_ptr_value == w2_dst_ptr:
                            node_idx = len(self.copy_nodes)
                            self.copy_nodes.append(node)
                            params_copy = self.lib.cudaGraphMemcpyNodeGetParams(node)
                            self.copy_params_list.append(params_copy)
                            
                            node_info = (node_idx, device_id, vexpert_id, True, src_ptr_value, layer_order)
                            self.dst_ptr_to_node_list[dst_ptr_value].append(node_info)
                            self.exec_order_to_node_info[layer_order] = (node_idx, device_id, vexpert_id, True, dst_ptr_value, src_ptr_value)
                            matched_nodes.add(node)
                            matched = True
                            #logger.info(f"匹配到节点 (dst_ptr={hex(dst_ptr_value)}, src_ptr={hex(src_ptr_value)}, layer_order={layer_order}, device_id={device_id0}, vexpert_id={vexpert_id}, is_w13={is_w13}, offset={offset0})")
                            #logger.info(f"对应张量 device_id={device_id},  offset={offset + 1}, is_w2")
                            break
                    
                if not matched:
                    logger.info(f"警告: 未匹配的节点 (dst_ptr={hex(dst_ptr_value)}, src_ptr={hex(src_ptr_value)}, exec_order={exec_order})")
            
            # 对每个 dst_ptr 的节点列表按执行顺序排序
            for dst_ptr in self.dst_ptr_to_node_list:
                self.dst_ptr_to_node_list[dst_ptr].sort(key=lambda x: x[5])  # 按 layer_order 排序
            
            logger.info(f"提取到 {len(self.copy_nodes)} 个 H2D memcpy 节点")
            logger.info(f"预期节点数: {self.num_devices * self.vexpert_num_per_buffer * 2} (每个 layer)")
            
            # 统计每个 dst_ptr 对应的节点数
            self.layer_counts = exec_order // (self.num_devices * self.vexpert_num_per_buffer * 2)
    
    def update_src_ptrs_from_id_pairs(self, layers_id_pairs: List[List[Tuple[int, int]]]):
        """
        根据 id_pairs 更新所有 MemCpyNode 的源地址
        处理多个节点对应同一 dst_ptr 的情况（通过 layer_exec_order 区分）
        
        Args:
            id_pairs: List[Tuple[int, int]], 长度为 num_devices * vexpert_num_per_buffer
                     每个元素为 (layer_id, expert_id)
            pingpong: pingpong buffer 索引
            layer_exec_order: 当前 layer 在 graph 中的执行顺序（用于区分同一 dst_ptr 的多个节点）
                            默认为 0，如果有多个 layer 使用同一 expert_tensors，需要传入正确的顺序
        """
        
        # 为每个节点更新源地址
        if self.rank == 0:
            updated_count = 0
            for layer_order in range(self.layer_counts):
                # 0~29
                pingpong = layer_order % 2
                id_pairs= layers_id_pairs[layer_order]
                for d in range(self.num_devices):
                    for i in range(self.vexpert_num_per_buffer):
                        layer_id, expert_id = id_pairs[i + d * self.vexpert_num_per_buffer]
                        #logger.info(f"layer_order:{layer_order}, layer_id:{layer_id}, expert_id:{expert_id}")
                        numa_id = 0 if d <= 3 else 1
                        offset = i + d * self.vexpert_num_per_buffer
                        w13_tensor, w2_tensor = self.expert_tensors[pingpong][offset]
                        w13_dst_ptr = ctypes.c_void_p(w13_tensor.data_ptr()).value
                        w2_dst_ptr = ctypes.c_void_p(w2_tensor.data_ptr()).value    
                        element_size = w13_tensor.element_size()
                        w13_size_bytes = self.registry._offset * 2 * element_size
                        w2_size_bytes = self.registry._offset * element_size
                        
                        node_list = self.dst_ptr_to_node_list[w13_dst_ptr]
                        node_idx,_ ,_,_,_,_ = node_list[(layer_order - pingpong) // 2]
                        params = self.copy_params_list[node_idx]
                        if expert_id != -1:
                            host_pinned_tensor = self.registry.get_pinned_tensor(layer_id, expert_id, numa_id)
                            host_ptr = host_pinned_tensor.data_ptr()
                            params.srcPtr.ptr = ctypes.c_void_p(host_ptr)
                            params.extent.width = w13_size_bytes
                        else:
                            #logger.info(f"Expert_Id -1, Before Update: {params.extent.width}, {params.extent.height}, {params.extent.depth}")
                            params.extent.width = 8
                        self.lib.cudaGraphMemcpyNodeSetParams(self.copy_nodes[node_idx], params)
                        updated_count += 1
                        
                        node_list = self.dst_ptr_to_node_list[w2_dst_ptr]
                        node_idx,_ ,_,_,_,_ = node_list[(layer_order - pingpong) // 2]
                        params = self.copy_params_list[node_idx]
                        if expert_id != -1:
                            host_pinned_tensor = self.registry.get_pinned_tensor(layer_id, expert_id, numa_id)
                            host_ptr = host_pinned_tensor.data_ptr()
                            params.srcPtr.ptr = ctypes.c_void_p(host_ptr + w13_size_bytes)
                            params.extent.width = w2_size_bytes
                        else:
                            #logger.info(f"Expert_Id -1, Before Update: {params.extent.width}, {params.extent.height}, {params.extent.depth}")
                            params.extent.width = 8
                        self.lib.cudaGraphMemcpyNodeSetParams(self.copy_nodes[node_idx], params)
                        updated_count += 1

            # 更新 graph 执行器
            if updated_count > 0:
                self.lib.cudaGraphExecUpdate(self.graph_exec, self.graph_handle)
                logger.info(f"已更新 {updated_count} 个节点的源地址")
            else:
                logger.info(f"警告: 没有节点被更新！")
        
DTYPE_TO_ATEN = {
    torch.float32: "at::kFloat",
    torch.float64: "at::kDouble",
    torch.float16: "at::kHalf",
    torch.int64: "at::kLong",
    torch.int32: "at::kInt",
    torch.int16: "at::kShort",
    torch.int8: "at::kChar",
    torch.uint64: "at::kUInt64",
    torch.uint32: "at::kUInt32",
    torch.uint16: "at::kUInt16",
    torch.uint8: "at::kByte",
    torch.uint32: "at::kUInt32",
    torch.uint64: "at::kUInt64",
    torch.bool: "at::kBool",
    torch.bfloat16: "at::kBFloat16",
    torch.complex32: "at::kComplexHalf",
    torch.complex64: "at::kComplexFloat",
    torch.complex128: "at::kComplexDouble",
    torch.float8_e4m3fn: "at::kFloat8_e4m3fn",
    torch.float8_e5m2: "at::kFloat8_e5m2",
    torch.float8_e4m3fnuz: "at::kFloat8_e4m3fnuz",
    torch.float8_e5m2fnuz: "at::kFloat8_e5m2fnuz",
}
def create_shared_buffer(
    size_in_bytes: int, group: Optional[ProcessGroup] = None
) -> List[int]:
    """
    Creates a shared buffer and returns a list of pointers
    representing the buffer on all processes in the group.
    """
    lib = CudaRTLibrary()
    pointer = lib.cudaMalloc(size_in_bytes)
    handle = lib.cudaIpcGetMemHandle(pointer)
    world_size = dist.get_world_size(group=group)
    rank = dist.get_rank(group=group)
    handles = [None] * world_size
    dist.all_gather_object(handles, handle, group=group)

    pointers: List[int] = []
    for i, h in enumerate(handles):
        if i == rank:
            pointers.append(pointer.value)  # type: ignore
        else:
            pointers.append(lib.cudaIpcOpenMemHandle(h).value)  # type: ignore

    return pointers
class CustomH2DAsyncCpy:
    """
    Rank0 进程负责：
    - 在本地卡0..N-1上分配目标设备张量（或复用已有张量），并从锁页内存发起异步 H2D copy；
    - 通过 CUDA IPC 将 dst 设备指针广播给其他进程，使其他进程可见；

    提供两个接口：
    - start_async_copies(host_tensors): 启动每张卡上的异步拷贝，使用独立 stream 并记录事件；
    - wait_all(): 通过事件或 stream 等待所有拷贝完成（Graph 兼容，不调用 torch.cuda.synchronize）。

    说明：
    - 目标设备缓冲采用 PyTorch 在对应设备上分配的张量，并通过 libcudart 的 cudaIpcGetMemHandle 获取句柄。
      该方式依赖 PyTorch 使用 cudaMalloc 的事实，满足 CUDA IPC 要求；
    - 非 Rank0 进程通过 cudaIpcOpenMemHandle 打开，可见相同物理内存（无需在本类中把指针封装为张量）。
    """

    def __init__(self, 
                 group: ProcessGroup = None, 
                 device: Union[int, str, torch.device] = None,
                 num_devices: int = None) -> None:
        assert group is not None
        assert device is not None
        assert num_devices is not None
        self.group = group
        self.num_devices = num_devices
        self.vexpert_num_per_buffer = global_server_args_dict["num_vexpert_buffer"]
        self.layer_num_per_buffer = 2
        self.registry = get_expert_host_registry()
        self.buffer_size = self.vexpert_num_per_buffer * self.registry._numel # expert * (w13 + w2)
        self.rank = dist.get_rank(group=group) % 8
        self.local_rank_group = [i for i in range(dist.get_rank(group=group) // 8 * 8, dist.get_rank(group=group) // 8 * 8 + 8)]
        self.world_size = dist.get_world_size(group=group)
        self.pingpong = 0
        #logger.info(f"rank:{self.rank}, world_size:{self.world_size}")
        if not is_cuda():
            logger.warning("CustomH2DAsyncCpy disabled: CUDA not available.")
            return

        self.device = torch.device(f"cuda:{self.rank}")
        
        self.lib = CudaRTLibrary()      
        # PingPong Buffer, register as pytorch tensor
        # (layer_id - 3) // 2 % 2
        if global_server_args_dict.get("enable_cpu_pinned", False):
            self.storage_tensors0, self.expert_tensors0 = self.create_shared_buffer_v0(
                size_in_bytes=self.buffer_size, group=self.group)
            self.storage_tensors1, self.expert_tensors1 = self.create_shared_buffer_v0(
                size_in_bytes=self.buffer_size, group=self.group)
            self.storage_tensors = [self.storage_tensors0, self.storage_tensors1]
            self.expert_tensors = [self.expert_tensors0, self.expert_tensors1]
            self.memcpy_manager = MultiMemCpyNodeManager(None, self.expert_tensors, self.num_devices, self.vexpert_num_per_buffer, self.registry, self.rank)
            self.empty_pinned = torch.empty((128,), dtype=fp8_dtype, device="cpu", pin_memory=True)
        self.events: List[Optional[torch.cuda.Event]] = [None] * self.num_devices
        if self.rank == 0:
            for i in range(self.num_devices):
                self.events[i] = torch.cuda.Event(blocking=False)

        self.streams: List[Optional[torch.cuda.Stream]] = [None] * self.num_devices
        if self.rank == 0:
            for i in range(self.num_devices):
                # 为GPU0使用高优先级stream，减少资源竞争的影响
                # 高优先级stream可能获得更好的DMA引擎和PCIe带宽分配
                self.streams[i] = torch.cuda.Stream(device=i)

        self._is_capturing = False
    def set_deepep_buffer(self, buffer: Buffer = None):
        assert buffer is not None
        self.buffer = buffer
    def set_graph(self, graph: torch.cuda.CUDAGraph):
        self.memcpy_manager.set_graph(graph)
    # Rank0 Create Buffer and make it visiable to other Rank

    
    def create_shared_buffer_v0(
        self, size_in_bytes: int, group: Optional[ProcessGroup] = None
    ) -> List[int]:
        """
        Creates a shared buffer and returns a list of pointers and handles
        representing the buffer on all processes in the group.
        """
        world_size = dist.get_world_size(group=group)
        handles = [None] * world_size
        # Implement using Pytorch API
        # storage = torch.UntypedStorage(size_in_bytes).cuda()
        #storage_tensor = torch.empty(0, dtype=fp8_dtype, device=self.device
        #                ).set_(storage, storage_offset=0, size=(size_in_bytes,))
        storage_tensor_local = torch.empty(size_in_bytes, dtype=fp8_dtype, device=self.device)

        offs = storage_tensor_local.untyped_storage()._share_cuda_()[3]
        handle = (semi_pd_ipc.get_ipc_handle(storage_tensor_local), offs)
        
        #handle = storage_tensor_local.untyped_storage()._share_cuda_()
        dist.all_gather_object(handles, handle, group=group)
        storage_tensors = []
        expert_tensors = []
        for i,h in enumerate(handles):
            if i not in self.local_rank_group:
                continue
            local_i = i % 8
            target_device = torch.device(f"cuda:{local_i}")
            # SharedStorage: layer_num_per_buffer * vexpert_num_per_layer * expert_size
            # (int device, bytes handle, int storage_size_bytes, int storage_offset_bytes, bytes _ref_counter, int _ref_counter_offset, bytes event_handle, bool event_sync_required)
            #shared_storage = torch.UntypedStorage._new_shared_cuda(*h)
            if self.rank == 0:
                torch.cuda.set_device(target_device)
                if local_i == self.rank:
                    storage_tensor_all = storage_tensor_local
                else:
                    dtype_str = DTYPE_TO_ATEN[fp8_dtype]
                    storage_tensor_all = semi_pd_ipc.convert_ipc_handle_to_tensor(h, size_in_bytes, dtype_str, target_device)       
                
                shared_storage = storage_tensor_all.untyped_storage()
                #logger.info("Create Shared Buffer Success")
                storage_tensor = shared_storage
                for j in range(self.vexpert_num_per_buffer):
                    # Load 第j个虚拟专家
                    # expert_offset = j * self.registry._numel
                    w13_offset    = (self.registry._numel // 3) * 2 * j
                    w2_offset     = (self.registry._numel // 3) * 2 * self.vexpert_num_per_buffer + (self.registry._numel // 3) * j
                    #storage_tensor = torch.empty(
                    #    0, dtype=fp8_dtype, device = target_device
                    #).set_(shared_storage, storage_offset=expert_offset, size=(self.registry._numel,))
                    w13_tensor    = torch.empty(
                        0, dtype=fp8_dtype, device = target_device
                    ).set_(shared_storage, storage_offset=w13_offset, size=self.registry.w13_shape)
                    w2_tensor     = torch.empty(
                        0, dtype=fp8_dtype, device = target_device
                    ).set_(shared_storage, storage_offset=w2_offset, size=self.registry.w2_shape)
                    
                    # storage_tensor.shape:torch.Size([44040192]), w13_tensor.shape:torch.Size([4096, 7168]), w2_tensor.shape:torch.Size([7168, 2048]) 
                    #logger.info(f"storage_tensor.shape:{storage_tensor.shape}, w13_tensor.shape:{w13_tensor.shape}, w2_tensor.shape:{w2_tensor.shape}")
                    expert_tensors.append((w13_tensor, w2_tensor))
                storage_tensors.append(storage_tensor)
            else:
                if local_i == self.rank:
                    storage_tensor_all = storage_tensor_local
                    shared_storage = storage_tensor_all.untyped_storage()
                    storage_tensor = shared_storage
                    for j in range(self.vexpert_num_per_buffer):
                        #expert_offset = j * self.registry._numel
                        w13_offset    = (self.registry._numel // 3) * 2 * j
                        w2_offset     = (self.registry._numel // 3) * 2 * self.vexpert_num_per_buffer + (self.registry._numel // 3) * j
                        #storage_tensor s= torch.empty(
                        #    0, dtype=fp8_dtype, device = target_device
                        #).set_(shared_storage, storage_offset=expert_offset, size=(self.registry._numel,))
                        w13_tensor    = torch.empty(
                            0, dtype=fp8_dtype, device = target_device
                        ).set_(shared_storage, storage_offset=w13_offset, size=self.registry.w13_shape)
                        w2_tensor     = torch.empty(
                            0, dtype=fp8_dtype, device = target_device
                        ).set_(shared_storage, storage_offset=w2_offset, size=self.registry.w2_shape)
                        
                        # storage_tensor.shape:torch.Size([44040192]), w13_tensor.shape:torch.Size([4096, 7168]), w2_tensor.shape:torch.Size([7168, 2048]) 
                        #logger.info(f"storage_tensor.shape:{storage_tensor.shape}, w13_tensor.shape:{w13_tensor.shape}, w2_tensor.shape:{w2_tensor.shape}")
                        expert_tensors.append((w13_tensor, w2_tensor))
                    storage_tensors.append(storage_tensor)
                else:
                    # 每个rank除了 rank0，只可见自己的buffer
                    for j in range(self.vexpert_num_per_buffer):
                        storage_tensor = None
                        w13_tensor,w2_tensor = None,None
                        expert_tensors.append((w13_tensor, w2_tensor))
                    storage_tensors.append(storage_tensor)
        torch.cuda.set_device(self.device)
        # 清理
        torch.cuda.empty_cache()
        return storage_tensors, expert_tensors
    
        
    def create_shared_event(
         self, group: Optional[ProcessGroup] = None
    ) -> List[int]:
        """
        Makes AsynCpy Event Visiable for All Process
        """
        lib = CudaRTLibrary()
        world_size = dist.get_world_size(group=group)
        rank = dist.get_rank(group=group)
        if self.rank == 0:
            handles = []
            for i in range(len(self.events)):
                handles.append(self.events[i].ipc_handle())
        else:
            handles = [None] * world_size
        dist.broadcast_object_list(handles, src=0, group=group)

        events = []
        for i, h in enumerate(handles):
            if i == rank:
                events.append(self.events[i])
            else:
                events.append(lib.cudaIpcOpenEventHandle(h))
        self.events = events
        return events

    def start_async_copies(self, main_stream, layer_id, id_pairs, vexpert_valid) -> None:
        """
        layer_id: int, Id of Layer that start
        id_pairs: Tuple[int, int], Len(id_pairs) = vexpert_num_per_buffer
        """
        registry = get_expert_host_registry()
        self.pingpong = ((layer_id - 3) // 2) % 2
        '''
        # Rank0 Start Copy
        if self.rank == 0:
            for d in range(self.num_devices):
                stream = self.streams[d]
                with torch.cuda.device(d):
                    torch.cuda.set_stream(stream)
                    stream.wait_stream(main_stream)
                    for i in range(self.layer_num_per_buffer):
                        for v in range(self.vexpert_num_per_layer):
                            layer_id = layer_ids[i]
                            expert_id = int(expert_ids[i,d,v].item())
                            numa_id  = 0 if d <= 3 else 1
                            offset = (layer_id - 3) % 2 + vexpert_offset + d * self.layer_num_per_buffer * self.vexpert_num_per_layer
                            host_pinned_tensor = registry.get_pinned_tensor(layer_id,expert_id,numa_id)
                            device_tensor = self.storage_tensors[pingpong][offset]
                            # Start Copy
                            device_tensor.copy_(host_pinned_tensor, non_blocking=True)
                    self.events[d].record(stream)
            # set current stream to current_stream
            torch.cuda.set_stream(main_stream)
        '''
        # Copy Start
        if self.rank == 0:
            # 优化：为GPU0使用不同的策略，避免设备上下文切换和wait_stream的开销
            # 先处理GPU1-7，使用设备上下文切换
            for d in range(self.num_devices):
                stream = self.streams[d]
                with torch.cuda.stream(stream):
                    stream.wait_stream(main_stream)
                    for i in range(self.vexpert_num_per_buffer):
                        layer_id = id_pairs[i + d * self.vexpert_num_per_buffer][0]
                        expert_id= id_pairs[i + d * self.vexpert_num_per_buffer][1]
                        numa_id = 0 if d <= 3 else 1
                        offset = i + d * self.vexpert_num_per_buffer
                        w13_tensor, w2_tensor = self.expert_tensors[self.pingpong][offset]
                        if expert_id != -1:
                            host_pinned_tensor = registry.get_pinned_tensor(layer_id,expert_id,numa_id)
                            host_ptr = host_pinned_tensor.data_ptr()
                            element_size = host_pinned_tensor.element_size()
                            w13_size_bytes = registry._offset * 2 * element_size
                            w2_size_bytes = w2_tensor.numel() * w2_tensor.element_size()
                            w13_src_ptr = host_ptr
                            w2_src_ptr = host_ptr + w13_size_bytes
                        else:
                            host_pinned_tensor = None
                            host_ptr = self.empty_pinned.data_ptr()
                            w13_size_bytes = 8
                            w2_size_bytes = 8
                            w13_src_ptr = host_ptr
                            w2_src_ptr = host_ptr
                        #device_tensor = self.storage_tensors[self.pingpong][offset]
                        '''
                        w13_tensor.copy_(host_pinned_tensor[:registry._offset * 2], non_blocking=True)
                        w2_tensor.copy_(host_pinned_tensor[registry._offset * 2:], non_blocking=True)
                        '''
                        # Start Copy using CUDA API
                        cuda_stream_handle = ctypes.c_void_p(stream.cuda_stream)
                        # Copy w13 (first 2 offsets)
                        self.lib.cudaMemcpyAsync(
                            ctypes.c_void_p(w13_tensor.data_ptr()),
                            ctypes.c_void_p(w13_src_ptr),
                            w13_size_bytes,
                            cuda_stream_handle,
                            kind=1
                        )
                        # Copy w2 (from offset * 2 to end)
                        self.lib.cudaMemcpyAsync(
                            ctypes.c_void_p(w2_tensor.data_ptr()),
                            ctypes.c_void_p(w2_src_ptr),
                            w2_size_bytes,
                            cuda_stream_handle,
                            kind=1
                        )
                    self.events[d].record(stream)
            # 使用上下文管理器后，stream会自动恢复为之前的stream（main_stream）
    
    def ensure_copy_done(self,main_stream, layer_id) -> None:
        # Wait For Copy Finish
        if self.rank == 0:
            # 确保在main_stream上等待事件
            # 在CUDA graph capture期间，torch.cuda.set_stream()不会被记录
            # 但wait_event操作会被记录，所以这里不需要显式设置stream
            # 因为调用者应该已经在main_stream上
            with torch.cuda.stream(main_stream):
                for d in range(self.num_devices):
                    main_stream.wait_event(self.events[d])
        # Rank0在完成所有Stream的拷贝后，通过NVSHMEM向所有Rank发送同步信号
        # 其余Rank在接收到同步信号后，再进行后续的MoE计算，否则在时序紧张时可能出现数据未准备就绪计算就开始，一般来说不会发生这种情况        
        self.buffer.runtime.central_flag_sync_nvshmem(layer_id, self.rank, main_stream.cuda_stream)
    
    def get_weight_tensor(self, offset, layer_id=None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get the weight tensor from the buffer
        """
        if layer_id is not None:
            pingpong = (layer_id - 3) // 2 % 2
        else:
            pingpong = self.pingpong
        return self.expert_tensors[1 - pingpong][offset]
    
    def get_storage(self, offset ,layer_id=None):
        if layer_id is not None:
            pingpong = (layer_id - 3) // 2 % 2
        else:
            pingpong = self.pingpong
        return self.storage_tensors[1 - pingpong][offset]
                    

    @contextmanager
    def capture(self):
        try:
            self._is_capturing = True
            yield
        finally:
            self._is_capturing = False

_GLOBAL_H2DCPY: CustomH2DAsyncCpy | None = None

def get_custom_h2dcpy(group=None,device=None,num_devices=None) -> CustomH2DAsyncCpy:
    global _GLOBAL_H2DCPY
    if _GLOBAL_H2DCPY is None and group is not None:
        _GLOBAL_H2DCPY = CustomH2DAsyncCpy(group = group, device = device, num_devices=num_devices)
    return _GLOBAL_H2DCPY