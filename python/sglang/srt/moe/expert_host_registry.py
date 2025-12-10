import hashlib
from typing import Dict, Tuple

import torch
import torch.distributed as dist

from sglang.srt.distributed import (
    get_tp_group,
    get_world_group,
    init_distributed_environment,
    initialize_model_parallel,
    set_custom_all_reduce,
    set_mscclpp_all_reduce,
)
from ctypes import c_int, c_ulong, c_void_p
from sglang.srt.host_shared_memory import HostSharedMemoryManager
from sglang.srt.distributed.naive_distributed import get_naive_distributed
import logging
import os
import psutil
import numa

logger = logging.getLogger(__name__)
def set_proc_affinity(
    numa_node: int
):
    original_cpu_affinity = os.sched_getaffinity(0)
    # current process
    #pid = os.getpid()
    #p = psutil.Process(pid)
    if numa_node == 0:
        new_cpu_ids = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107]
    else:
        new_cpu_ids = [60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167]
    # set cpu_affinity to current process
    os.sched_setaffinity(0, new_cpu_ids)
    return original_cpu_affinity
class ExpertHostRegistry:
    def __init__(self):
        # key: (layer_id, expert_idx, param_idx) -> (tensor_numa)
        # self._store: Dict[Tuple[int, int, int], Tuple[torch.Tensor, torch.Tensor]] = {}
        self._store: Dict[Tuple[int, int, int],  torch.Tensor] = {}
        # Use a stable base to avoid naming collision across runs in the same tmp namespace
        world = get_world_group()
        unique = f"experts_world{world.world_size}"
        #self._hsm = HostSharedMemoryManager(base_name=f"sgl_expert_{unique}")
        self._numel = 7168 * 2048 * 3
        self._offset = 7168 * 2048
        self.w13_shape = (4096 * 7168,)
        self.w2_shape  = (7168 * 2048,)
    '''
    def init_pinned_copies_v0(
        self, layer_id: int, expert_idx: int, param_idx: int, src: torch.Tensor, numa_node: int = 0
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        param_key_idx = param_idx // 2
        key = (layer_id, expert_idx, param_key_idx, numa_node)
        w13 = not (param_idx == 2)
        w13_idx = param_idx % 2
        # Shape/dtype for shared buffers
        shape = tuple(src.shape)
        dtype = src.dtype
        if key not in self._store:
            if w13:
                shape = (shape[0] * 2, shape[1])
                offs = shape[0] // 2
            # numa binding
            prev_policy_active = self._hsm._maybe_bind_numa(numa_node)
            buf = torch.empty(size=shape, dtype=dtype, device="cpu", pin_memory=True)
            if not w13:
                buf.copy_(src.detach())
            elif w13_idx == 0:
                buf[:offs,:].copy_(src.detach())
            else:
                buf[offs:,:].copy_(src.detach())
            if prev_policy_active is not None and self._hsm._libnuma is not None:
                self._hsm._libnuma.numa_set_preferred(c_int(prev_policy_active))
                self._hsm._libnuma.numa_set_strict(c_int(0))
        else:
            buf = self._store[key]
            shape = buf.shape
            offs  = shape[0] // 2
            if w13_idx == 0:
                buf[:offs,:].copy_(src.detach())
            else:
                buf[offs:,:].copy_(src.detach())
        self._store[key] = buf
        return buf
    '''
    # One Pinned Memory for W13,W2
    def init_pinned_copies(
        self, layer_id: int, expert_idx: int, param_idx: int, src: torch.Tensor, numa_node: int = 0
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        param_key_idx = param_idx // 2
        key = (layer_id, expert_idx, numa_node)
        # w1:0, w3:1, w2: 2
        w13 = not (param_idx == 2)
        w13_idx = param_idx % 2
        # Shape/dtype for shared buffers
        shape = tuple(src.shape)
        dtype = src.dtype
        if key not in self._store.keys():
            if w13:
                shape = (shape[0] * 2, shape[1])
                offs = shape[0] // 2
            # numa binding
            #prev_policy_active = self._hsm._maybe_bind_numa(numa_node)
            
            #prev_cpu_affinity = set_proc_affinity(numa_node)
            numa.set_membind([numa_node])
            buf = torch.empty(size=[self._numel], dtype=dtype, device="cpu", pin_memory=True)
            if param_idx == 0:
                buf[:self._offset].copy_(src.view(-1).detach())
            elif param_idx == 1:
                buf[self._offset: self._offset * 2].copy_(src.view(-1).detach())
            elif param_idx == 2:
                buf[self._offset * 2 :].copy_(src.view(-1).detach())
            #if prev_policy_active is not None and self._hsm._libnuma is not None:
            #    self._hsm._libnuma.numa_set_preferred(c_int(prev_policy_active))
            #    self._hsm._libnuma.numa_set_strict(c_int(0))
            numa.set_localalloc()
            #os.sched_setaffinity(0, prev_cpu_affinity)
        else:
            buf = self._store[key]
            if param_idx == 0:
                buf[:self._offset].copy_(src.view(-1).detach())
            elif param_idx == 1:
                buf[self._offset: self._offset * 2].copy_(src.view(-1).detach())
            elif param_idx == 2:
                buf[self._offset * 2 :].copy_(src.view(-1).detach())
        self._store[key] = buf
        return buf
    '''
    # Method1: Use Shared Memory to allocate pinned memory, sometime fail, do not know why.
    @staticmethod
    def _make_name(layer_id: int, expert_idx: int, param_idx: int, numa: int) -> str:
        base = f"layer{layer_id}_exp{expert_idx}_p{param_idx}_numa{numa}"
        # Shorten to avoid OS limits
        digest = hashlib.md5(base.encode()).hexdigest()
        return f"sgl_exp_{digest}"
    def init_pinned_copies(
        self, layer_id: int, expert_idx: int, param_idx: int, src: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        param_key_idx = param_idx // 2
        key = (layer_id, expert_idx, param_key_idx)
        # Shape/dtype for shared buffers
        shape = tuple(src.shape)
        dtype = src.dtype
        num_bytes = src.numel() * src.element_size()

        # Allocate on NUMA 0 and NUMA 1
        name0 = self._make_name(layer_id, expert_idx, param_key_idx, 0)
        name1 = self._make_name(layer_id, expert_idx, param_key_idx, 1)

        w13 = not (param_idx == 2)
        w13_idx = param_idx % 2
        buf0 = self._hsm.malloc_on_numa_init(shape=shape, dtype=dtype, name=name0, numa_node=0, w13=w13, w13_idx=w13_idx)
        buf1 = self._hsm.malloc_on_numa_init(shape=shape, dtype=dtype, name=name1, numa_node=1, w13=w13, w13_idx=w13_idx)

        # Copy data from the loaded weight
        self._store[key] = (buf0, buf1)
        return buf0, buf1
    
    def create_pinned_copies(
        self, layer_id: int, expert_idx: int, param_idx: int, src: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # w1:param_idx=0, w3:param_idx=1, w2:param_idx=2
        # w1/w3 share one name
        param_key_idx = param_idx // 2
        key = (layer_id, expert_idx, param_key_idx)
        # Shape/dtype for shared buffers
        shape = tuple(src.shape)
        dtype = src.dtype
        num_bytes = src.numel() * src.element_size()
        
        w13 = not (param_idx == 2)
        w13_idx = param_idx % 2
        if key in self._store:
            buf0, buf1 = self._store[key]
            # Copy data from the loaded weight
            if w13:
                # buffer的大小是src的两倍，w13_idx决定了src是copy到buffer的前一半还是后一半
                # buffer的形状:[7168, 2048 * 2]
                if w13_idx == 0:
                    buf0[:shape[0],:].copy_(src.detach().cpu())
                    buf1[:shape[0],:].copy_(src.detach().cpu())
                else:
                    buf0[shape[0]:,:].copy_(src.detach().cpu())
                    buf1[shape[0]:,:].copy_(src.detach().cpu())
            else:
                buf0.copy_(src.detach().cpu())
                buf1.copy_(src.detach().cpu())
            self._store[key] = (buf0, buf1)
            return self._store[key]


        # Allocate on NUMA 0 and NUMA 1
        name0 = self._make_name(layer_id, expert_idx, param_key_idx, 0)
        name1 = self._make_name(layer_id, expert_idx, param_key_idx, 1)

        buf0 = self._hsm.malloc_on_numa_create(shape=shape, dtype=dtype, name=name0, numa_node=0, w13=w13, w13_idx=w13_idx, pinned = False)
        buf1 = self._hsm.malloc_on_numa_create(shape=shape, dtype=dtype, name=name1, numa_node=1, w13=w13, w13_idx=w13_idx, pinned = False)

        # Copy data from the loaded weight
        if w13:
            # buffer的大小是src的两倍，w13_idx决定了src是copy到buffer的前一半还是后一半
            # buffer的形状:[7168, 2048 * 2]
            if w13_idx == 0:
                buf0[:shape[0],:].copy_(src.detach().cpu())
                buf1[:shape[0],:].copy_(src.detach().cpu())
            else:
                buf0[shape[0]:,:].copy_(src.detach().cpu())
                buf1[shape[0]:,:].copy_(src.detach().cpu())
        else:
            buf0.copy_(src.detach().cpu())
            buf1.copy_(src.detach().cpu())

        self._store[key] = (buf0, buf1)
        return buf0, buf1


    def ensure_pinned_copies(
        self, layer_id: int, expert_idx: int, param_idx: int, src: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # param_idx: w13=0, w2=1
        key = (layer_id, expert_idx, param_idx)
        if key in self._store:
            return self._store[key]

        # Shape/dtype for shared buffers
        shape = tuple(src.shape)
        dtype = src.dtype

        # Allocate on NUMA 0 and NUMA 1
        name0 = self._make_name(layer_id, expert_idx, param_idx, 0)
        name1 = self._make_name(layer_id, expert_idx, param_idx, 1)

        buf0 = self._hsm.malloc_on_numa_virtual(shape=shape, dtype=dtype, name=name0, numa_node=0)
        buf1 = self._hsm.malloc_on_numa_virtual(shape=shape, dtype=dtype, name=name1, numa_node=1)

        # Skip Copy
        # buf0.copy_(src.detach().cpu())
        # buf1.copy_(src.detach().cpu())

        self._store[key] = (buf0, buf1)
        return buf0, buf1
    '''
    def get_pinned_tensor(self,layer_id: int, expert_idx: int, numa: int):
        key = (layer_id, expert_idx, numa)
        if key not in self._store.keys():
            logger.info(f"ExpertHostRegistry: {self._store.keys()}")
            raise ValueError(f"ExpertHostRegistry: No pinned memory for layer {layer_id} expert {expert_idx} numa {numa}")
        return self._store[key]


_GLOBAL_REGISTRY: ExpertHostRegistry | None = None


def get_expert_host_registry() -> ExpertHostRegistry:
    global _GLOBAL_REGISTRY
    if _GLOBAL_REGISTRY is None:
        _GLOBAL_REGISTRY = ExpertHostRegistry()
    return _GLOBAL_REGISTRY


