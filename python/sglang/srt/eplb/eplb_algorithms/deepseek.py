# This file is copied from https://github.com/deepseek-ai/EPLB/blob/main/eplb.py since that one is not a pypi package
from math import log2
from typing import Tuple

import torch

from sglang.srt.utils import get_bool_env_var


def balanced_packing(
    weight: torch.Tensor, num_packs: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Pack n weighted objects to m packs, such that each bin contains exactly n/m objects and the weights of all packs
    are as balanced as possible.

    Parameters:
        weight: [X, n], the weight of each item
        num_packs: number of packs

    Returns:
        pack_index: [X, n], the pack index of each item
        rank_in_pack: [X, n], the rank of the item in the pack
    """
    num_layers, num_groups = weight.shape
    assert num_groups % num_packs == 0
    groups_per_pack = num_groups // num_packs

    if groups_per_pack == 1:
        pack_index = torch.arange(
            weight.size(-1), dtype=torch.int64, device=weight.device
        ).expand(weight.shape)
        rank_in_pack = torch.zeros_like(weight, dtype=torch.int64)
        return pack_index, rank_in_pack

    indices = weight.float().sort(-1, descending=True).indices.cpu()
    pack_index = torch.full_like(weight, fill_value=-1, dtype=torch.int64, device="cpu")
    rank_in_pack = torch.full_like(pack_index, fill_value=-1)
    for i in range(num_layers):
        pack_weights = [0] * num_packs
        pack_items = [0] * num_packs
        for group in indices[i]:
            pack = min(
                (i for i in range(num_packs) if pack_items[i] < groups_per_pack),
                key=pack_weights.__getitem__,
            )
            assert pack_items[pack] < groups_per_pack
            pack_index[i, group] = pack
            rank_in_pack[i, group] = pack_items[pack]
            pack_weights[pack] += weight[i, group]
            pack_items[pack] += 1
    return pack_index, rank_in_pack


def replicate_experts(
    weight: torch.Tensor, num_phy: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Replicate `num_log` experts to `num_phy` replicas, such that the maximum load of all replicas is minimized.

    Parameters:
        weight: [X, num_log]
        num_phy: total number of experts after replication

    Returns:
        phy2log: [X, num_phy], logical expert id of each physical expert
        rank: [X, num_phy], the replica rank
        logcnt: [X, num_log], number of replicas for each logical expert
    """
    n, num_log = weight.shape
    num_redundant = num_phy - num_log
    assert num_redundant >= 0
    device = weight.device
    phy2log = torch.arange(num_phy, dtype=torch.int64, device=device).repeat(n, 1)
    rank = torch.zeros(n, num_phy, dtype=torch.int64, device=device)
    logcnt = torch.ones(n, num_log, dtype=torch.int64, device=device)
    arangen = torch.arange(n, dtype=torch.int64, device=device)
    for i in range(num_log, num_phy):
        redundant_indices = (weight / logcnt).max(dim=-1).indices
        phy2log[:, i] = redundant_indices
        rank[:, i] = logcnt[arangen, redundant_indices]
        logcnt[arangen, redundant_indices] += 1
    return phy2log, rank, logcnt


def rebalance_experts_hierarchical(
    weight: torch.Tensor,
    num_physical_experts: int,
    num_groups: int,
    num_nodes: int,
    num_gpus: int,
):
    """
    Parameters:
        weight: [num_moe_layers, num_logical_experts]
        num_physical_experts: number of physical experts after replication
        num_groups: number of expert groups
        num_nodes: number of server nodes, where the intra-node network (e.g, NVLink) is faster
        num_gpus: number of GPUs, must be a multiple of `num_nodes`

    Returns:
        physical_to_logical_map: [num_moe_layers, num_physical_experts]
        logical_to_physical_map: [num_moe_layers, num_logical_experts, X]
        logical_count: [num_moe_layers, num_logical_experts]
    """
    num_layers, num_logical_experts = weight.shape
    assert num_logical_experts % num_groups == 0
    group_size = num_logical_experts // num_groups
    assert num_groups % num_nodes == 0
    groups_per_node = num_groups // num_nodes
    assert num_gpus % num_nodes == 0
    assert num_physical_experts % num_gpus == 0
    phy_experts_per_gpu = num_physical_experts // num_gpus

    def inverse(perm: torch.Tensor) -> torch.Tensor:
        inv = torch.empty_like(perm)
        inv.scatter_(
            1,
            perm,
            torch.arange(perm.size(1), dtype=torch.int64, device=perm.device).expand(
                perm.shape
            ),
        )
        return inv

    # Step 1: pack groups to nodes
    tokens_per_group = weight.unflatten(-1, (num_groups, group_size)).sum(-1)
    group_pack_index, group_rank_in_pack = balanced_packing(tokens_per_group, num_nodes)
    log2mlog = (
        (
            (group_pack_index * groups_per_node + group_rank_in_pack) * group_size
        ).unsqueeze(-1)
        + torch.arange(group_size, dtype=torch.int64, device=group_pack_index.device)
    ).flatten(-2)
    mlog2log = inverse(log2mlog)

    # Step 2: construct redundant experts within nodes
    # [num_layers * num_nodes, num_logical_experts // num_nodes]
    tokens_per_mlog = weight.gather(-1, mlog2log).view(
        -1, num_logical_experts // num_nodes
    )
    phy2mlog, phyrank, mlogcnt = replicate_experts(
        tokens_per_mlog, num_physical_experts // num_nodes
    )

    # Step 3: pack physical_experts to GPUs
    # [num_layers * num_nodes, num_physical_experts // num_nodes]
    tokens_per_phy = (tokens_per_mlog / mlogcnt).gather(-1, phy2mlog)
    pack_index, rank_in_pack = balanced_packing(tokens_per_phy, num_gpus // num_nodes)
    phy2pphy = pack_index * phy_experts_per_gpu + rank_in_pack
    pphy2phy = inverse(phy2pphy)

    pphy2mlog = phy2mlog.gather(
        -1, pphy2phy
    )  # [num_layers * num_nodes, num_log_per_nodes]
    pphy2mlog = (
        pphy2mlog.view(num_layers, num_nodes, -1)
        + torch.arange(
            0,
            num_logical_experts,
            num_logical_experts // num_nodes,
            device=group_pack_index.device,
        ).view(1, -1, 1)
    ).flatten(-2)
    pphy2log = mlog2log.gather(-1, pphy2mlog)
    pphyrank = phyrank.gather(-1, pphy2phy).view(num_layers, -1)
    logcnt = mlogcnt.view(num_layers, -1).gather(-1, log2mlog)
    return pphy2log, pphyrank, logcnt


def rebalance_experts(
    weight: torch.Tensor,
    num_replicas: int,
    num_groups: int,
    num_nodes: int,
    num_gpus: int,
    enable_hierarchical: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Entry point for expert-parallelism load balancer.

    Parameters:
        weight: [layers, num_logical_experts], the load statistics for all logical experts
        num_replicas: number of physical experts, must be a multiple of `num_gpus`
        num_groups: number of expert groups
        num_nodes: number of server nodes, where the intra-node network (e.g, NVLink) is faster
        num_gpus: number of GPUs, must be a multiple of `num_nodes`

    Returns:
        physical_to_logical_map: [layers, num_replicas], the expert index of each replica
        logical_to_physical_map: [layers, num_logical_experts, X], the replica indices for each expert
        expert_count: [layers, num_logical_experts], number of physical replicas for each logical expert
    """

    num_layers, num_logical_experts = weight.shape
    weight = weight.float().cpu()
    if enable_hierarchical:
        # use hierarchical load-balance policy
        phy2log, phyrank, logcnt = rebalance_experts_hierarchical(
            weight, num_replicas, num_groups, num_nodes, num_gpus
        )
    else:
        # use global load-balance policy
        phy2log, phyrank, logcnt = rebalance_experts_hierarchical(
            weight, num_replicas, 1, 1, num_gpus
        )
    maxlogcnt = logcnt.max().item()
    log2phy: torch.Tensor = torch.full(
        (num_layers, num_logical_experts, maxlogcnt),
        -1,
        dtype=torch.int64,
        device=logcnt.device,
    )
    log2phy.view(num_layers, -1).scatter_(
        -1,
        phy2log * maxlogcnt + phyrank,
        torch.arange(num_replicas, dtype=torch.int64, device=log2phy.device).expand(
            num_layers, -1
        ),
    )
    return phy2log, log2phy, logcnt

def replicate_experts_virtual(
    weight: torch.Tensor, 
    vexpert_count: torch.Tensor,
    pinned_to_logical_map: torch.Tensor,
    num_gpus: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    weight: [layers, num_logical_experts]f
    vexpert_count: [layers,], number of virtual expert each layer, 0/1/.../num_vexpert_per_buffer
    pinned_to_logical_map: [layers, num_pinned_experts], logical expert id for pinned expert
    """
    n, num_log = weight.shape
    num_pinned = pinned_to_logical_map.shape[1]
    device = weight.device
    
    max_num_vir = vexpert_count.max().item() * num_gpus
    
    # 初始化
    weight_pinned = weight.gather(-1, pinned_to_logical_map)
    vir2log = torch.zeros(n, max_num_vir, dtype=torch.int64, device=device)
    rank = torch.zeros(n, max_num_vir, dtype=torch.int64, device=device)
    pinned_cnt = torch.ones(n, num_pinned, dtype=torch.int64, device=device)
    global_cnt = torch.ones(n, num_log, dtype=torch.int64, device=device)

    vir2log = torch.full((n, max_num_vir), -1, dtype=torch.int64, device=device)
    
    num_v = vexpert_count.sum(dim=-1).view(-1)
    for copy_round in range(max_num_vir):
        # 创建掩码，标识哪些层还需要继续复制
        mask = (copy_round) < num_v
        
        if not mask.any():
            break
            
        # 计算当前负载并选择要复制的专家
        current_load = weight_pinned / pinned_cnt
        vir_idx = current_load.max(dim=-1).indices
        redundant_indices = torch.gather(pinned_to_logical_map, 1, vir_idx.unsqueeze(dim=1)).view(-1)
        # 只更新还需要复制的层，使用scatter_实现赋值
        target_col = copy_round
        mask_indices = torch.where(mask)[0]  # 获取需要更新的行的索引
        if len(mask_indices) > 0:
            # 使用scatter_更新vir2log：先提取需要更新的行，scatter_，然后赋值回原张量
            # 这样可以确保操作在独立的张量上进行，然后更新原张量
            rows_to_update = vir2log[mask_indices].clone()  # 先克隆需要更新的行
            col_idx = torch.full((len(mask_indices), 1), target_col, dtype=torch.int64, device=device)
            rows_to_update.scatter_(1, col_idx, redundant_indices[mask_indices].unsqueeze(1))
            vir2log[mask_indices] = rows_to_update  # 赋值回原张量
            
            # 同样更新rank
            rank_rows_to_update = rank[mask_indices].clone()
            rank_rows_to_update.scatter_(1, col_idx, 
                                       pinned_cnt[mask_indices, vir_idx[mask_indices]].unsqueeze(1))
            rank[mask_indices] = rank_rows_to_update
            
            # 更新logcnt
            pinned_cnt[mask_indices, vir_idx[mask_indices]] += 1
            global_cnt[mask_indices, redundant_indices[mask_indices]] += 1
    
    return vir2log, rank, global_cnt
def inverse(perm: torch.Tensor) -> torch.Tensor:
    inv = torch.empty_like(perm)
    inv.scatter_(
        1,
        perm,
        torch.arange(perm.size(1), dtype=torch.int64, device=perm.device).expand(
            perm.shape
        ),
    )
    return inv
def allocate_vexpert(
    weight_gpu_sum: torch.Tensor, # [layers, num_gpus]
    balance_init: torch.Tensor,   # [layers//2, 2, num_gpus]
    num_vexpert_per_buffer: int,
    num_gpus: int):
    # return: vexpert_count: [layers//2,2,num_gpus]

    balanceness = balance_init.mean(dim=-1) / balance_init.max(dim=-1).values
    vexpert_count = torch.ones((weight_gpu_sum.shape[0] // 2,2,num_gpus), dtype=torch.int64, device=weight_gpu_sum.device) * num_vexpert_per_buffer // 2
    #weight_gpu_sum_sorted_idx = weight_gpu_sum.sort(dim=-1, descending=True)[1].view(-1,2,num_gpus)
    # vexpert_count分配的逻辑：当前层的balanceness>0.6，则将num_vexpert_per_buffer全部分配给另一层，所有num_gpus都一致
    # 若当前组内的balanceness均<0.6, 则按照以下规则进行分配
    # 1. 首先找到balanceness较大的层，将其Weight_gpu_sum中排名前num_gpus // 4的gpu的vexpert_count置为0，相应的另一层置为num_vexpert_per_buffer
    # 2. 其余gpu在两层中都置为num_vexpert_per_buffer // 2
    # 3. 返回vexpert_count
    
    thre1 = 0.65
    thre2 = 0.5
    #max_bal, max_bal_idx = balanceness.max(dim=1) # [layers//2,2]
    
    # 向量化实现：使用布尔掩码批量处理
    b0 = balanceness[:, 0]  # [layers//2]
    b1 = balanceness[:, 1]  # [layers//2]
    
    # 创建布尔掩码
    b0_gt_thre1 = b0 > thre1  # [layers//2]
    b1_gt_thre1 = b1 > thre1  # [layers//2]
    b0_lt_thre2 = b0 < thre2  # [layers//2]
    b1_lt_thre2 = b1 < thre2  # [layers//2]
    b0_btw = (b0 > thre2) & (b0 < thre1)  # [layers//2]
    b1_btw = (b1 > thre2) & (b1 < thre1)  # [layers//2]
    
    # 情况1: b[0]和b[1]都大于thre1时，vexpert_count置为0
    mask1 = b0_gt_thre1 & b1_gt_thre1  # [layers//2]
    vexpert_count[mask1, 0, :] = 0
    vexpert_count[mask1, 1, :] = 0
    
    # 情况2: 一个大于thre1，一个小于thre2时，置为num_vexpert_per_buffer和0
    mask2a = b0_gt_thre1 & b1_lt_thre2  # [layers//2]
    vexpert_count[mask2a, 0, :] = 0
    vexpert_count[mask2a, 1, :] = num_vexpert_per_buffer
    
    mask2b = b1_gt_thre1 & b0_lt_thre2  # [layers//2]
    vexpert_count[mask2b, 0, :] = num_vexpert_per_buffer
    vexpert_count[mask2b, 1, :] = 0
    
    # 情况3: 一个大于thre1，另一个>thre2 <thre1时，置为0和num_vexpert_per_buffer // 2
    mask3a = b0_gt_thre1 & b1_btw  # [layers//2]
    vexpert_count[mask3a, 0, :] = 0
    vexpert_count[mask3a, 1, :] = num_vexpert_per_buffer // 2
    
    mask3b = b1_gt_thre1 & b0_btw  # [layers//2]
    vexpert_count[mask3b, 0, :] = num_vexpert_per_buffer // 2
    vexpert_count[mask3b, 1, :] = 0
    
    #vexpert_count = torch.ones((weight_gpu_sum.shape[0] // 2,2,num_gpus), dtype=torch.int64, device=weight_gpu_sum.device) * num_vexpert_per_buffer // 2
    # 情况4: 否则都置为num_vexpert_per_buffer // 2 (默认值已在初始化时设置，无需额外操作)
    vexpert_count = vexpert_count.view(-1,num_gpus)
    print(f"vexpert_count: {vexpert_count[:,0]}")
    print(f"Balanceness: {balanceness.view(-1)}")
    return vexpert_count


    

'''
# Original Version with slowest speed
def rebalance_virtual_experts_bak(
    weight: torch.Tensor,
    num_vexpert_per_buffer: int,
    num_replicas: int,
    num_gpus: int,
    logical_to_pinned_map: torch.Tensor, # [layers, num_pinned_experts]
    physical_to_logical_map_non_pinned: torch.Tensor, # [layers, num_logical_experts]
    logical_to_physical_map_non_pinned: torch.Tensor, 
    expert_count_non_pinned: torch.Tensor,

):
    # 按照贪心逻辑，遍历负载最少的pack，分配负载最多的虚拟专家以进行平衡
    num_nodes = num_gpus // 8
    weight = weight[3:].float().cpu()
    num_layers, num_logical_experts = weight.shape

    # logical expert id in each rank
    phy2log_nonpinned = physical_to_logical_map_non_pinned[3:].view(-1, num_logical_experts)
    log2phy_nonpined = logical_to_physical_map_non_pinned[3:]
    expert_count_non_pinned = expert_count_non_pinned[3:]
    # Step1: 计算负载均衡，并分配vexpert_count，这一步决定了每层的虚拟专家数
    weight_gpu_sum = weight.gather(-1,phy2log_nonpinned)\
                .view(-1, num_gpus, num_logical_experts // num_gpus).sum(dim=-1)
    balance_init = weight_gpu_sum.view(-1,2,num_gpus)
    balanceness_init = balance_init.mean(dim=-1) / balance_init.max(dim=-1).values

    vexpert_count = allocate_vexpert(weight_gpu_sum, balance_init, num_vexpert_per_buffer, num_gpus)
    # Step2: 根据vexpert_count分配vexpert_id
    # 从Pinned专家中选择出分配的逻辑专家id, 注意每层的分配数量并不一致
    # 计算逻辑为，取出最大的vexpert_count个虚拟专家
    log2phy_pinned = logical_to_pinned_map[3:]
    vir2log, rank, global_cnt = replicate_experts_virtual(
        weight, vexpert_count, log2phy_pinned, num_gpus
    )
    
    # Step3: Pack virtual Expert to GPUs
    # 计算逻辑为，遍历每个pack，寻找所有pack中目前负载最少的，并分配负载最多的虚拟专家进行平衡
    # 贪心算法遍历
    num_experts_per_gpu = num_logical_experts // num_gpus
    pack_index = torch.full((num_layers, num_replicas), fill_value=-1, dtype=torch.int64)
    rank_in_pack = torch.full((num_layers, num_replicas), fill_value=-1, dtype=torch.int64)
    phy2log = torch.zeros(num_layers, num_replicas, dtype=torch.int64, device=vir2log.device)
    vexpert_id = torch.zeros(num_layers, num_gpus, num_vexpert_per_buffer, dtype=torch.int64, device=vir2log.device)
    weight_new = torch.zeros(num_layers, num_gpus, dtype=torch.float32, device=vir2log.device)
    maxlogcnt = global_cnt.max().item()
    log2phy= torch.full(
        (num_layers, num_logical_experts, maxlogcnt),
        -1,
        dtype=torch.int64,
        device=global_cnt.device,
    )
    log2phy_nodes = torch.full(
        (num_layers, num_logical_experts, num_nodes, maxlogcnt),
        -1,
        dtype=torch.int64,
        device=global_cnt.device,
    )
    logcnt = torch.zeros(num_layers, num_logical_experts, dtype=torch.int64, device=global_cnt.device)
    logcnt_nodes = torch.zeros(num_layers, num_logical_experts, num_nodes, dtype=torch.int64, device=global_cnt.device)
    for i in range(num_layers):
        pack_weights = [0] * num_gpus
        pack_items = [0] * num_gpus
        expert_counts = [0] * num_logical_experts
        max_expert_count = (num_logical_experts + vexpert_count[i].sum().item()) // num_gpus
        normal_expert_count = num_logical_experts // num_gpus
        for j in range(num_logical_experts + vexpert_count[i].sum().item()):
            if j < num_logical_experts:
                # normal expert, j is logical expert id
                pack = log2phy_nonpined[i, j, 0] // num_experts_per_gpu
                pack_index[i, j] =   pack
                rank_in_pack[i, j] = log2phy_nonpined[i, j, 0] % num_experts_per_gpu
                pack_weights[pack] += weight[i,j] / (global_cnt[i, j])
                logical_expert_id = j
                physical_expert_id = pack * max_expert_count + rank_in_pack[i, j]
                phy2log[i, physical_expert_id] = j
            else:
                pack = min(
                    (k for k in range(num_gpus) if pack_items[k] < (vexpert_count[i,k] + normal_expert_count)),
                    key=pack_weights.__getitem__,
                )
                logical_expert_id = vir2log[i, j - num_logical_experts]
                pack_index[i, j] = pack
                rank_in_pack[i, j] = pack_items[pack]
                vexpert_id[i, pack, pack_items[pack] - normal_expert_count] = logical_expert_id
                pack_weights[pack] += weight[i, logical_expert_id] / (global_cnt[i, logical_expert_id])
                expert_count_non_pinned[i, logical_expert_id] += 1
                physical_expert_id = pack * max_expert_count + rank_in_pack[i, j]
                phy2log[i, physical_expert_id] = logical_expert_id
            node_id = pack // 8
            pack_items[pack] += 1
            log2phy[i, logical_expert_id, expert_counts[logical_expert_id]] = physical_expert_id
            log2phy_nodes[i, logical_expert_id, node_id, logcnt_nodes[i, logical_expert_id, node_id]] = physical_expert_id
            logcnt[i, logical_expert_id] += 1
            logcnt_nodes[i, logical_expert_id, node_id] += 1
            expert_counts[logical_expert_id] += 1
        weight_new[i] = torch.tensor(pack_weights)
        # logcnt_nodes[i]: [num_logical_experts, num_nodes]
        # 获得logcnt_nodes[i]为0的索引，并在其中填充logcnt[i]的值
        zero_idx = logcnt_nodes[i] == 0
        log2phy_nodes[i][zero_idx]= log2phy[i].unsqueeze(dim=1).expand(-1, num_nodes, -1)[zero_idx]
        logcnt_nodes[i][zero_idx] = logcnt[i].unsqueeze(dim=1).expand(-1, num_nodes)[zero_idx]
    #balance_after = weight_new.view(-1, num_gpus).sum(dim=-1) / global_cnt.view(-1, num_gpus).sum(dim=-1)
    balanceness_after = weight_new.mean(dim=-1) / weight_new.max(dim=-1).values
    print(f"balanceness_init: {balanceness_init.view(-1).mean()}")
    print(f"balanceness_after: {balanceness_after.mean()}")
    print(f"Improved {(balanceness_after - balanceness_init.view(-1)).mean()}")
    return phy2log, log2phy, logcnt, vexpert_id.view(-1,num_gpus,num_vexpert_per_buffer), vexpert_count.view(-1,num_gpus), log2phy_nodes, logcnt_nodes

def rebalance_virtual_experts(
    weight: torch.Tensor,
    num_vexpert_per_buffer: int,
    num_replicas: int,
    num_gpus: int,
    logical_to_pinned_map: torch.Tensor, # [layers, num_pinned_experts]
    physical_to_logical_map_non_pinned: torch.Tensor, # [layers, num_logical_experts]
    logical_to_physical_map_non_pinned: torch.Tensor, 
    expert_count_non_pinned: torch.Tensor,

):
    # 按照贪心逻辑，遍历负载最少的pack，分配负载最多的虚拟专家以进行平衡
    num_nodes = num_gpus // 8
    weight = weight[3:].float().cpu()
    num_layers, num_logical_experts = weight.shape

    # logical expert id in each rank
    phy2log_nonpinned = physical_to_logical_map_non_pinned[3:].view(-1, num_logical_experts)
    log2phy_nonpined = logical_to_physical_map_non_pinned[3:]
    expert_count_non_pinned = expert_count_non_pinned[3:]
    # Step1: 计算负载均衡，并分配vexpert_count，这一步决定了每层的虚拟专家数
    weight_gpu_sum = weight.gather(-1,phy2log_nonpinned)\
                .view(-1, num_gpus, num_logical_experts // num_gpus).sum(dim=-1)

    balance_init = weight_gpu_sum.view(-1,2,num_gpus)
    balanceness_init = balance_init.mean(dim=-1) / balance_init.max(dim=-1).values
    vexpert_count = allocate_vexpert(weight_gpu_sum, balance_init, num_vexpert_per_buffer, num_gpus)
    #默认采用均匀分配
    #vexpert_count = torch.ones(weight.shape[0],num_gpus,dtype=torch.int64,device=weight.device) * (num_vexpert_per_buffer//2)
    
    # Step2: 根据vexpert_count分配vexpert_id
    # 从Pinned专家中选择出分配的逻辑专家id, 注意每层的分配数量并不一致
    # 计算逻辑为，取出最大的vexpert_count个虚拟专家
    log2phy_pinned = logical_to_pinned_map[3:]
    vir2log, rank, global_cnt = replicate_experts_virtual(
        weight, vexpert_count, log2phy_pinned, num_gpus
    )
    # Step3: Pack virtual Expert to GPUs
    # 计算逻辑为，遍历每个pack，寻找所有pack中目前负载最少的，并分配负载最多的虚拟专家进行平衡
    # 贪心算法遍历
    num_experts_per_gpu = num_logical_experts // num_gpus
    pack_index = torch.full((num_layers, num_replicas), fill_value=-1, dtype=torch.int64)
    phy2log = torch.zeros(num_layers, num_replicas, dtype=torch.int64, device=vir2log.device)
    vexpert_id = torch.full(
        (num_layers, num_gpus, num_vexpert_per_buffer),
        -1,
        dtype=torch.int64,
        device=vir2log.device,
    )
    weight_new = torch.zeros(num_layers, num_gpus, dtype=torch.float32, device=vir2log.device)
    maxlogcnt = global_cnt.max().item()
    log2phy= torch.full(
        (num_layers, num_logical_experts, maxlogcnt),
        -1,
        dtype=torch.int64,
        device=global_cnt.device,
    )
    log2phy_nodes = torch.full(
        (num_layers, num_logical_experts, num_nodes, maxlogcnt),
        -1,
        dtype=torch.int64,
        device=global_cnt.device,
    )
    logcnt = torch.zeros(num_layers, num_logical_experts, dtype=torch.int64, device=global_cnt.device)
    logcnt_nodes = torch.zeros(num_layers, num_logical_experts, num_nodes, dtype=torch.int64, device=global_cnt.device)
    # 预计算每层的vexpert_count总和，避免重复计算
    vexpert_count_sum = vexpert_count.sum(dim=-1)  # [num_layers]
    
    for i in range(num_layers):
        # 使用torch张量替代Python列表，提高性能
        pack_weights = torch.zeros(num_gpus, dtype=torch.float32, device=weight.device)
        pack_items = torch.zeros(num_gpus, dtype=torch.int64, device=weight.device)
        expert_counts = torch.zeros(num_logical_experts, dtype=torch.int64, device=weight.device)
        
        # 预计算值
        vexpert_count_sum_i = vexpert_count_sum[i].item()
        max_expert_count = (num_logical_experts + vexpert_count_sum_i) // num_gpus
        normal_expert_count = num_logical_experts // num_gpus
        
        # 预计算当前层的权重和全局计数，减少索引访问
        weight_i = weight[i]  # [num_logical_experts]
        global_cnt_i = global_cnt[i]  # [num_logical_experts]
        log2phy_nonpined_i = log2phy_nonpined[i]  # [num_logical_experts, maxlogcnt]
        vexpert_count_i = vexpert_count[i]  # [num_gpus]
        
        # 预计算权重贡献（避免在虚拟专家循环中重复计算）
        weight_per_cnt = weight_i / global_cnt_i  # [num_logical_experts]
        
        # 预计算每个GPU的最大容量
        pack_capacity = vexpert_count_i + normal_expert_count  # [num_gpus]
        
        # 预计算pack到node_id的映射（避免在循环中重复计算）
        pack_to_node = torch.arange(num_gpus, dtype=torch.int64, device=weight.device) // 8  # [num_gpus]
        
        # ========== 向量化处理普通专家 ==========
        # 批量计算所有普通专家的物理索引
        phy_indices = log2phy_nonpined_i[:, 0]  # [num_logical_experts]
        packs_normal = phy_indices // num_experts_per_gpu  # [num_logical_experts]
        rank_in_pack_normal = phy_indices % num_experts_per_gpu  # [num_logical_experts]
        
        # 批量更新 pack_index 和 rank_in_pack
        pack_index[i, :num_logical_experts] = packs_normal
        #rank_in_pack[i, :num_logical_experts] = rank_in_pack_normal
        
        # 批量计算权重贡献
        weight_contributions = weight_i / global_cnt_i  # [num_logical_experts]
        
        # 使用 scatter_add_ 批量更新 pack_weights（比循环快得多）
        pack_weights.scatter_add_(0, packs_normal, weight_contributions)
        
        # 批量计算物理专家ID并更新 phy2log
        physical_expert_ids_normal = packs_normal * max_expert_count + rank_in_pack_normal  # [num_logical_experts]
        logical_expert_ids_normal = torch.arange(num_logical_experts, dtype=torch.int64, device=weight.device)
        phy2log[i, physical_expert_ids_normal] = logical_expert_ids_normal
        
        # 批量更新 pack_items（使用 bincount）
        pack_items_normal_counts = torch.bincount(packs_normal, minlength=num_gpus)
        pack_items += pack_items_normal_counts
        
        # 批量更新 expert_counts, logcnt, log2phy
        # 计算节点ID（批量）
        node_ids_normal = packs_normal // 8  # [num_logical_experts]
        logical_indices = torch.arange(num_logical_experts, dtype=torch.int64, device=weight.device)
        
        # 对于普通专家，每个逻辑专家在 log2phy 中的位置是 expert_counts[logical_id]（初始为0）
        # 批量更新 log2phy（每个逻辑专家在位置0，因为 expert_counts 初始为0）
        expert_count_vals = expert_counts[logical_indices].long()  # [num_logical_experts]
        log2phy[i, logical_indices, expert_count_vals] = physical_expert_ids_normal
        
        # 批量更新 logcnt
        logcnt[i, logical_indices] += 1
        
        # 批量读取当前的 logcnt_nodes 值（在递增之前）
        logcnt_nodes_vals = logcnt_nodes[i, logical_indices, node_ids_normal]  # [num_logical_experts]
        
        # 批量更新 log2phy_nodes（使用 advanced indexing）
        log2phy_nodes[i, logical_indices, node_ids_normal, logcnt_nodes_vals.long()] = physical_expert_ids_normal
        
        # 批量更新 logcnt_nodes（使用 advanced indexing）
        logcnt_nodes[i, logical_indices, node_ids_normal] += 1
        
        # 批量更新 expert_counts（每个逻辑专家递增1）
        expert_counts[logical_indices] += 1
        
        # ========== 处理虚拟专家（贪心算法，需要按顺序） ==========
        total_items = num_logical_experts + vexpert_count_sum_i
        # 预分配临时张量用于GPU选择，避免每次循环都分配
        temp_pack_weights = torch.empty_like(pack_weights)
        
        for j in range(num_logical_experts, total_items):
            # 优化GPU选择：使用torch操作替代Python生成器
            # 找到所有未满的GPU
            available_mask = pack_items < pack_capacity
            if not available_mask.any():
                break
            
            # 在未满的GPU中选择负载最小的（使用copy_+masked_fill，比clone更高效）
            temp_pack_weights.copy_(pack_weights)
            temp_pack_weights[~available_mask] = float('inf')
            pack = temp_pack_weights.argmin().item()
            
            logical_expert_id = vir2log[i, j - num_logical_experts].item()
            pack_items_val = pack_items[pack].item()
            pack_index[i, j] = pack
            #rank_in_pack[i, j] = pack_items_val
            vexpert_id[i, pack, pack_items_val - normal_expert_count] = logical_expert_id
            
            # 使用预计算的权重贡献
            weight_val = weight_per_cnt[logical_expert_id]
            pack_weights[pack] += weight_val
            expert_count_non_pinned[i, logical_expert_id] += 1
            physical_expert_id = pack * max_expert_count + pack_items_val
            phy2log[i, physical_expert_id] = logical_expert_id
            
            # 使用预计算的node_id映射
            node_id = pack_to_node[pack].item()
            pack_items[pack] += 1
            expert_count_val = expert_counts[logical_expert_id].item()
            log2phy[i, logical_expert_id, expert_count_val] = physical_expert_id
            logcnt_nodes_val = logcnt_nodes[i, logical_expert_id, node_id].item()
            log2phy_nodes[i, logical_expert_id, node_id, logcnt_nodes_val] = physical_expert_id
            logcnt[i, logical_expert_id] += 1
            logcnt_nodes[i, logical_expert_id, node_id] += 1
            expert_counts[logical_expert_id] += 1
        
        weight_new[i] = pack_weights
        # logcnt_nodes[i]: [num_logical_experts, num_nodes]
        # 获得logcnt_nodes[i]为0的索引，并在其中填充logcnt[i]的值
        # 优化：避免使用unsqueeze+expand，直接使用broadcasting
        zero_idx = logcnt_nodes[i] == 0  # [num_logical_experts, num_nodes]
        if zero_idx.any():
            # 使用更高效的broadcasting方式
            log2phy_expanded = log2phy[i].unsqueeze(1)  # [num_logical_experts, 1, maxlogcnt]
            logcnt_expanded = logcnt[i].unsqueeze(1)  # [num_logical_experts, 1]
            log2phy_nodes[i][zero_idx] = log2phy_expanded.expand(-1, num_nodes, -1)[zero_idx]
            logcnt_nodes[i][zero_idx] = logcnt_expanded.expand(-1, num_nodes)[zero_idx]
    balanceness_after = weight_new.mean(dim=-1) / weight_new.max(dim=-1).values
    print(f"balanceness_init: {balanceness_init.view(-1).mean()}")
    print(f"balanceness_after: {balanceness_after.mean()}")
    print(f"Improved {(balanceness_after - balanceness_init.view(-1)).mean()}")
    return phy2log, log2phy, logcnt, vexpert_id.view(-1,num_gpus,num_vexpert_per_buffer), vexpert_count.view(-1,num_gpus), log2phy_nodes, logcnt_nodes
'''
def rebalance_virtual_experts(
    weight: torch.Tensor,
    num_vexpert_per_buffer: int,
    num_replicas: int,
    num_gpus: int,
    logical_to_pinned_map: torch.Tensor, # [layers, num_pinned_experts]
    physical_to_logical_map_non_pinned: torch.Tensor, # [layers, num_logical_experts]
    logical_to_physical_map_non_pinned: torch.Tensor, 
    expert_count_non_pinned: torch.Tensor,

):
    # 按照贪心逻辑，遍历负载最少的pack，分配负载最多的虚拟专家以进行平衡
    num_nodes = num_gpus // 8
    weight = weight[3:].float().cpu()
    num_layers, num_logical_experts = weight.shape
    assert num_replicas == (num_vexpert_per_buffer * num_gpus + num_logical_experts)
    # logical expert id in each rank
    phy2log_nonpinned = physical_to_logical_map_non_pinned[3:].view(-1, num_logical_experts)
    log2phy_nonpined = logical_to_physical_map_non_pinned[3:]
    expert_count_non_pinned = expert_count_non_pinned[3:]
    # Step1: 计算负载均衡，并分配vexpert_count，这一步决定了每层的虚拟专家数
    weight_gpu_sum = weight.gather(-1,phy2log_nonpinned)\
                .view(-1, num_gpus, num_logical_experts // num_gpus).sum(dim=-1)

    balance_init = weight_gpu_sum.view(-1,2,num_gpus)
    balanceness_init = balance_init.mean(dim=-1) / balance_init.max(dim=-1).values
    vexpert_count = allocate_vexpert(weight_gpu_sum, balance_init, num_vexpert_per_buffer, num_gpus)
    #默认采用均匀分配
    #vexpert_count = torch.ones(weight.shape[0],num_gpus,dtype=torch.int64,device=weight.device) * (num_vexpert_per_buffer//2)
    
    # Step2: 根据vexpert_count分配vexpert_id
    # 从Pinned专家中选择出分配的逻辑专家id, 注意每层的分配数量并不一致
    # 计算逻辑为，取出最大的vexpert_count个虚拟专家
    log2phy_pinned = logical_to_pinned_map[3:]
    vir2log, rank, global_cnt = replicate_experts_virtual(
        weight, vexpert_count, log2phy_pinned, num_gpus
    )
    # Step3: Pack virtual Expert to GPUs
    # 计算逻辑为，遍历每个pack，寻找所有pack中目前负载最少的，并分配负载最多的虚拟专家进行平衡
    # 贪心算法遍历
    num_experts_per_gpu = num_logical_experts // num_gpus
    pack_index = torch.full((num_layers, num_replicas), fill_value=-1, dtype=torch.int64)
    vexpert_id = torch.full(
        (num_layers, num_gpus, num_vexpert_per_buffer),
        -1,
        dtype=torch.int64,
        device=vir2log.device,
    )
    weight_new = torch.zeros(num_layers, num_gpus, dtype=torch.float32, device=vir2log.device)
    maxlogcnt = 10
    phy2log = torch.full(
        (num_layers, num_replicas),
        -1,
        dtype=torch.int64,
        device=vir2log.device,
    )
    log2phy= torch.full(
        (num_layers, num_logical_experts, maxlogcnt),
        -1,
        dtype=torch.int64,
        device=global_cnt.device,
    )
    log2phy_nodes = torch.full(
        (num_layers, num_logical_experts, num_nodes, maxlogcnt),
        -1,
        dtype=torch.int64,
        device=global_cnt.device,
    )
    log2phy_null = torch.full(
        (num_layers, num_logical_experts, 1),
        -1,
        dtype=torch.int64,
        device=global_cnt.device,
    )
    logcnt = torch.zeros(num_layers, num_logical_experts, dtype=torch.int64, device=global_cnt.device)
    logcnt_nodes = torch.zeros(num_layers, num_logical_experts, num_nodes, dtype=torch.int64, device=global_cnt.device)
    # 预计算每层的vexpert_count总和，避免重复计算
    vexpert_count_sum = vexpert_count.sum(dim=-1)  # [num_layers]
    
    for i in range(num_layers):
        # 使用torch张量替代Python列表，提高性能
        pack_weights = torch.zeros(num_gpus, dtype=torch.float32, device=weight.device)
        pack_items = torch.zeros(num_gpus, dtype=torch.int64, device=weight.device)
        expert_counts = torch.zeros(num_logical_experts, dtype=torch.int64, device=weight.device)
        
        # 预计算值
        vexpert_count_sum_i = vexpert_count_sum[i].item()
        max_expert_count = (num_logical_experts + vexpert_count_sum_i) // num_gpus
        max_expert_count_with_null = num_replicas // num_gpus
        normal_expert_count = num_logical_experts // num_gpus
        
        # 预计算当前层的权重和全局计数，减少索引访问
        weight_i = weight[i]  # [num_logical_experts]
        global_cnt_i = global_cnt[i]  # [num_logical_experts]
        log2phy_nonpined_i = log2phy_nonpined[i]  # [num_logical_experts, maxlogcnt]
        vexpert_count_i = vexpert_count[i]  # [num_gpus]
        
        # 预计算权重贡献（避免在虚拟专家循环中重复计算）
        weight_per_cnt = weight_i / global_cnt_i  # [num_logical_experts]
        
        # 预计算每个GPU的最大容量
        pack_capacity = vexpert_count_i + normal_expert_count  # [num_gpus]
        
        # 预计算pack到node_id的映射（避免在循环中重复计算）
        pack_to_node = torch.arange(num_gpus, dtype=torch.int64, device=weight.device) // 8  # [num_gpus]
        
        # ========== 向量化处理普通专家 ==========
        # 批量计算所有普通专家的物理索引
        phy_indices = log2phy_nonpined_i[:, 0]  # [num_logical_experts]
        packs_normal = phy_indices // num_experts_per_gpu  # [num_logical_experts]
        rank_in_pack_normal = phy_indices % num_experts_per_gpu  # [num_logical_experts]
        
        # 批量更新 pack_index 和 rank_in_pack
        pack_index[i, :num_logical_experts] = packs_normal
        #rank_in_pack[i, :num_logical_experts] = rank_in_pack_normal
        
        # 批量计算权重贡献
        weight_contributions = weight_i / global_cnt_i  # [num_logical_experts]
        
        # 使用 scatter_add_ 批量更新 pack_weights（比循环快得多）
        pack_weights.scatter_add_(0, packs_normal, weight_contributions)
        
        # 批量计算物理专家ID并更新 phy2log
        physical_expert_ids_normal = packs_normal * max_expert_count_with_null + rank_in_pack_normal  # [num_logical_experts]
        logical_expert_ids_normal = torch.arange(num_logical_experts, dtype=torch.int64, device=weight.device)
        phy2log[i, physical_expert_ids_normal] = logical_expert_ids_normal
        
        # 批量更新 pack_items（使用 bincount）
        pack_items_normal_counts = torch.bincount(packs_normal, minlength=num_gpus)
        pack_items += pack_items_normal_counts
        
        # 批量更新 expert_counts, logcnt, log2phy
        # 计算节点ID（批量）
        node_ids_normal = packs_normal // 8  # [num_logical_experts]
        logical_indices = torch.arange(num_logical_experts, dtype=torch.int64, device=weight.device)
        
        # 对于普通专家，每个逻辑专家在 log2phy 中的位置是 expert_counts[logical_id]（初始为0）
        # 批量更新 log2phy（每个逻辑专家在位置0，因为 expert_counts 初始为0）
        expert_count_vals = expert_counts[logical_indices] # [num_logical_experts]
        log2phy[i, logical_indices, expert_count_vals.long()] = physical_expert_ids_normal
        log2phy_null[i, logical_indices, 0] = physical_expert_ids_normal
        
        # 批量更新 logcnt
        logcnt[i, logical_indices] += 1
        
        # 批量读取当前的 logcnt_nodes 值（在递增之前）
        logcnt_nodes_vals = logcnt_nodes[i, logical_indices, node_ids_normal]  # [num_logical_experts]
        
        # 批量更新 log2phy_nodes（使用 advanced indexing）
        log2phy_nodes[i, logical_indices, node_ids_normal, logcnt_nodes_vals.long()] = physical_expert_ids_normal
        
        # 批量更新 logcnt_nodes（使用 advanced indexing）
        logcnt_nodes[i, logical_indices, node_ids_normal] += 1
        
        # 批量更新 expert_counts（每个逻辑专家递增1）
        expert_counts[logical_indices] += 1
        
        # ========== 处理虚拟专家（贪心算法，需要按顺序） ==========
        total_items = num_logical_experts + vexpert_count_sum_i
        # 预分配临时张量用于GPU选择，避免每次循环都分配
        temp_pack_weights = torch.empty_like(pack_weights)
        
        null_experts_num = 0 if i % 2 == 0 else num_vexpert_per_buffer - vexpert_count_i[0]
        for j in range(num_logical_experts, total_items):
            # 优化GPU选择：使用torch操作替代Python生成器
            # 找到所有未满的GPU
            available_mask = pack_items < pack_capacity
            if not available_mask.any():
                break
            
            # 在未满的GPU中选择负载最小的（使用copy_+masked_fill，比clone更高效）
            temp_pack_weights.copy_(pack_weights)
            temp_pack_weights[~available_mask] = float('inf')
            pack = temp_pack_weights.argmin().item()
            
            logical_expert_id = vir2log[i, j - num_logical_experts].item()
            pack_items_val = pack_items[pack].item()
            pack_index[i, j] = pack
            #rank_in_pack[i, j] = pack_items_val
            vexpert_id[i, pack, pack_items_val - normal_expert_count] = logical_expert_id
            
            # 使用预计算的权重贡献
            weight_val = weight_per_cnt[logical_expert_id]
            pack_weights[pack] += weight_val
            expert_count_non_pinned[i, logical_expert_id] += 1
            physical_expert_id = pack * max_expert_count_with_null + pack_items_val + null_experts_num
            phy2log[i, physical_expert_id] = logical_expert_id
            
            # 使用预计算的node_id映射
            node_id = pack_to_node[pack].item()
            pack_items[pack] += 1
            expert_count_val = expert_counts[logical_expert_id].item()
            log2phy[i, logical_expert_id, expert_count_val] = physical_expert_id
            logcnt_nodes_val = logcnt_nodes[i, logical_expert_id, node_id].item()
            log2phy_nodes[i, logical_expert_id, node_id, logcnt_nodes_val] = physical_expert_id
            logcnt[i, logical_expert_id] += 1
            logcnt_nodes[i, logical_expert_id, node_id] += 1
            expert_counts[logical_expert_id] += 1
        
        weight_new[i] = pack_weights
        # logcnt_nodes[i]: [num_logical_experts, num_nodes]
        # 获得logcnt_nodes[i]为0的索引，并在其中填充logcnt[i]的值
        # 优化：避免使用unsqueeze+expand，直接使用broadcasting
        zero_idx = logcnt_nodes[i] == 0  # [num_logical_experts, num_nodes]
        if zero_idx.any():
            # 使用更高效的broadcasting方式
            log2phy_expanded = log2phy[i].unsqueeze(1)  # [num_logical_experts, 1, maxlogcnt]
            logcnt_expanded = logcnt[i].unsqueeze(1)  # [num_logical_experts, 1]
            log2phy_nodes[i][zero_idx] = log2phy_expanded.expand(-1, num_nodes, -1)[zero_idx]
            logcnt_nodes[i][zero_idx] = logcnt_expanded.expand(-1, num_nodes)[zero_idx]
    balanceness_after = weight_new.mean(dim=-1) / weight_new.max(dim=-1).values
    print(f"balanceness_init: {balanceness_init.view(-1)}")
    print(f"balanceness_after: {balanceness_after.view(-1)}")
    print(f"balanceness_init: {balanceness_init.view(-1).mean()}")
    print(f"balanceness_after: {balanceness_after.mean()}")
    print(f"Improved {(balanceness_after - balanceness_init.view(-1)).mean()}")
    return phy2log.cuda().to(torch.int32), log2phy.cuda().to(torch.int32), logcnt.cuda().to(torch.int32), vexpert_id.view(-1,num_gpus,num_vexpert_per_buffer).cuda().to(torch.int32), vexpert_count.view(-1,num_gpus).cuda().to(torch.int32), log2phy_nodes.cuda().to(torch.int32), logcnt_nodes.cuda().to(torch.int32), log2phy_null.cuda().to(torch.int32)
def rebalance_virtual_experts_v1(
    weight: torch.Tensor, # [layers, num_logical_experts]
    num_vexpert_per_buffer: int,
    num_replicas: int,
    num_gpus: int,
    logical_to_pinned_map: torch.Tensor, # [layers, num_pinned_experts]
    physical_to_logical_map_non_pinned: torch.Tensor, # [layers, num_logical_experts]
    logical_to_physical_map_non_pinned: torch.Tensor, 
    expert_count_non_pinned: torch.Tensor,
    logical_node_count: torch.Tensor, # [num_nodes, num_layers, num_logical_experts]
    rank_ratio: torch.Tensor, # [num_gpus,num_layers]
):
    """
    流量均衡算法：提高每个rank上的流量集中度，即尽可能集中在节点内路由
    Step1: 计算当前的流量均衡度, 定义为mean(rank_ratio)
    Step2: 贪心遍历rank, 找到rank_ratio最小的rank, 分配虚拟专家使得rank_ratio增大
           rank 对应 node_id = rank // 8, 对每个pinned expert而言，分配该虚拟专家增加的流量=logical_node_count[node_id,layer_id,expert_id]
           改善后的rank_ratio = (rank_ratio * mean_gpu_count + logical_node_count[node_id,layer_id,expert_id]) / (mean_gpu_count + weight[layer_id,expert_id])
    Step3: 重复Step2, 直到遍历完所有rank
    """
    logical_node_count = logical_node_count.float().cpu()
    rank_ratio = rank_ratio[:,:].float().cpu()
    num_nodes = num_gpus // 8
    weight = weight[3:].float().cpu()
    num_layers, num_logical_experts = weight.shape

    # logical expert id in each rank
    phy2log_nonpinned = physical_to_logical_map_non_pinned[3:].view(-1, num_logical_experts)
    log2phy_nonpined = logical_to_physical_map_non_pinned[3:]
    expert_count_non_pinned = expert_count_non_pinned[3:]
    # Step1: 计算负载均衡，并分配vexpert_count，这一步决定了每层的虚拟专家数
    weight_gpu_sum = weight.gather(-1,phy2log_nonpinned)\
                .view(-1, num_gpus, num_logical_experts // num_gpus).sum(dim=-1)
    balance_init = weight_gpu_sum.view(-1,2,num_gpus)

    vexpert_count = allocate_vexpert(weight_gpu_sum, balance_init, num_vexpert_per_buffer, num_gpus)
    
    # Step2: 根据vexpert_count分配vexpert_id
    # 从Pinned专家中选择出分配的逻辑专家id, 注意每层的分配数量并不一致
    # 计算逻辑为，取出最大的vexpert_count个虚拟专家
    log2phy_pinned = logical_to_pinned_map[3:]
    # Step3: Pack virtual Expert to GPUs
    # 计算逻辑为，遍历每个pack，寻找所有pack中目前负载最少的，并分配负载最多的虚拟专家进行平衡
    # 贪心算法遍历
    num_experts_per_gpu = num_logical_experts // num_gpus
    pack_index = torch.full((num_layers, num_replicas), fill_value=-1, dtype=torch.int64)
    rank_in_pack = torch.full((num_layers, num_replicas), fill_value=-1, dtype=torch.int64)
    phy2log = torch.zeros(num_layers, num_replicas, dtype=torch.int64, device=weight.device)
    vexpert_id = torch.zeros(num_layers, num_gpus, num_vexpert_per_buffer, dtype=torch.int64, device=weight.device)
    maxlogcnt = num_gpus
    log2phy= torch.full(
        (num_layers, num_logical_experts, maxlogcnt),
        -1,
        dtype=torch.int64,
        device=weight.device,
    )
    log2phy_nodes = torch.full(
        (num_layers, num_logical_experts, num_nodes, maxlogcnt),
        -1,
        dtype=torch.int64,
        device=weight.device,
    )
    logcnt = torch.zeros(num_layers, num_logical_experts, dtype=torch.int64, device=weight.device)
    logcnt_nodes = torch.zeros(num_layers, num_logical_experts, num_nodes, dtype=torch.int64, device=weight.device)
    mean_gpu_count = weight.sum(dim=-1) / num_gpus  # 流量是均匀分布在各个卡上的
    global_cnt = torch.ones(weight.shape[0],weight.shape[1],dtype=torch.int64,device=weight.device)
    new_ratios = torch.zeros_like(rank_ratio)
    for i in range(num_layers):
        pack_items = [0] * num_gpus
        expert_counts = [0] * num_logical_experts
        max_expert_count = (num_logical_experts + vexpert_count[i].sum().item()) // num_gpus
        normal_expert_count = num_logical_experts // num_gpus
        pack_ratio = rank_ratio[:,i].clone().tolist()
        for j in range(num_logical_experts + vexpert_count[i].sum().item()):
            if j < num_logical_experts:
                # normal expert, j is logical expert id
                pack = log2phy_nonpined[i, j, 0] // num_experts_per_gpu
                pack_index[i, j] =   pack
                rank_in_pack[i, j] = log2phy_nonpined[i, j, 0] % num_experts_per_gpu
                logical_expert_id = j
                physical_expert_id = pack * max_expert_count + rank_in_pack[i, j]
                phy2log[i, physical_expert_id] = j
            else:
                # 分配虚拟专家
                pack = min(
                    (k for k in range(num_gpus) if pack_items[k] < (vexpert_count[i,k] + normal_expert_count)),
                    key=pack_ratio.__getitem__,
                )
                node_id = pack // 8
                # 选择在node_id上负载最大的专家
                loads = logical_node_count[node_id,i,log2phy_pinned[i]] / global_cnt[i, log2phy_pinned[i]]
                max_load,max_load_idx = loads.max(dim=-1)
                logical_expert_id = log2phy_pinned[i,max_load_idx]
                global_cnt[i, logical_expert_id] += 1
                # 重新计算pack_Ratio
                new_ratio = (pack_ratio[pack] * mean_gpu_count[i] + max_load) / (mean_gpu_count[i])
                pack_ratio[pack] = new_ratio
                pack_index[i, j] = pack
                rank_in_pack[i, j] = pack_items[pack]
                vexpert_id[i, pack, pack_items[pack] - normal_expert_count] = logical_expert_id
                expert_count_non_pinned[i, logical_expert_id] += 1
                physical_expert_id = pack * max_expert_count + rank_in_pack[i, j]
                phy2log[i, physical_expert_id] = logical_expert_id
            node_id = pack // 8
            pack_items[pack] += 1
            log2phy[i, logical_expert_id, expert_counts[logical_expert_id]] = physical_expert_id
            log2phy_nodes[i, logical_expert_id, node_id, logcnt_nodes[i, logical_expert_id, node_id]] = physical_expert_id
            logcnt[i, logical_expert_id] += 1
            logcnt_nodes[i, logical_expert_id, node_id] += 1
            expert_counts[logical_expert_id] += 1
        new_ratios[:,i] = torch.tensor(pack_ratio).to(weight.device)
        # logcnt_nodes[i]: [num_logical_experts, num_nodes]
        # 获得logcnt_nodes[i]为0的索引，并在其中填充logcnt[i]的值
        zero_idx = logcnt_nodes[i] == 0
        log2phy_nodes[i][zero_idx]= log2phy[i].unsqueeze(dim=1).expand(-1, num_nodes, -1)[zero_idx]
        logcnt_nodes[i][zero_idx] = logcnt[i].unsqueeze(dim=1).expand(-1, num_nodes)[zero_idx]
    # 打印当前的rank_ratio
    print(f"ratio before: {rank_ratio.flatten().mean()}")
    print(f"ratio after: {new_ratios.flatten().mean()}")
    return phy2log, log2phy, logcnt, vexpert_id.view(-1,num_gpus,num_vexpert_per_buffer), vexpert_count.view(-1,num_gpus), log2phy_nodes, logcnt_nodes
    


__all__ = ["rebalance_experts", "rebalance_virtual_experts", "rebalance_virtual_experts_v1"]
