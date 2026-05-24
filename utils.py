import torch
from torch_geometric.data import Data

def gen_distance_matrix(coords):
    """生成欧氏距离矩阵"""
    # coords: [N, 2]
    distances = torch.cdist(coords, coords, p=2)
    distances.fill_diagonal_(1e9) # 屏蔽自环
    return distances

def generate_pyg_data(batch_size, n_nodes, k_sparse, device):
    """
    高并发生成批次化的 PyG 稀疏图数据
    返回包含 batch_size 个 Data 对象的列表，便于 DataLoader 组装
    """
    data_list = []
    # 一次性在 GPU 上生成所有坐标以提升吞吐量
    batch_coords = torch.rand(batch_size, n_nodes, 2, device=device)
    
    for b in range(batch_size):
        coords = batch_coords[b]
        dist_mat = gen_distance_matrix(coords)
        
        # 严格执行拓扑稀疏化
        topk_vals, topk_indices = torch.topk(dist_mat, k=k_sparse, dim=1, largest=False)
        
        row = torch.arange(n_nodes, device=device).repeat_interleave(k_sparse)
        col = topk_indices.flatten()
        edge_index = torch.stack([row, col], dim=0)
        
        edge_attr = topk_vals.flatten().unsqueeze(-1)
        
        # 封装为 PyG 标准格式，同时携带稠密距离矩阵供 ACO 评估真实成本使用
        true_dist = torch.cdist(coords, coords, p=2)
        data = Data(x=coords, edge_index=edge_index, edge_attr=edge_attr, dist_mat=true_dist)
        data_list.append(data)
        
    return data_list