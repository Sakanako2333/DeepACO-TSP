import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric.nn as gnn

class SparseGNNLayer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.U = nn.Linear(dim, dim)
        self.V = nn.Linear(dim, dim)
        self.P = nn.Linear(dim, dim)
        self.Q = nn.Linear(dim, dim)
        self.R = nn.Linear(dim, dim)
        self.bn_node = gnn.BatchNorm(dim)
        self.bn_edge = gnn.BatchNorm(dim)

    def forward(self, x, edge_index, edge_attr):
        row, col = edge_index
        
        # 物理级稀疏运算：仅计算存在的边
        e_in = self.P(edge_attr) + self.Q(x[row]) + self.R(x[col])
        e_out = edge_attr + self.bn_edge(e_in)
        e_out = F.silu(e_out)
        
        gate = torch.sigmoid(e_out)
        msg = gate * self.V(x[col])
        
        aggr_msg = torch.zeros_like(x)
        # 将 row 的维度从 [E] 扩展为 [E, dim] 以匹配 msg
        row_expanded = row.unsqueeze(-1).expand_as(msg) 
        aggr_msg.scatter_add_(0, row_expanded, msg)
        
        h_in = self.U(x) + aggr_msg
        h_out = x + self.bn_node(h_in)
        h_out = F.silu(h_out)
        
        return h_out, e_out

class DeepACOModel(nn.Module):
    def __init__(self, hidden_dim=32):
        super().__init__()
        self.node_embed = nn.Linear(2, hidden_dim)
        self.edge_embed = nn.Linear(1, hidden_dim)
        
        # 严格对齐原版层数
        self.layers = nn.ModuleList([SparseGNNLayer(hidden_dim) for _ in range(12)])
        
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, pyg_batch):
        """
        架构核心：稀疏前向推理与稠密掩码投影
        """
        x, edge_index, edge_attr = pyg_batch.x, pyg_batch.edge_index, pyg_batch.edge_attr
        h = self.node_embed(x)
        e = self.edge_embed(edge_attr)
        
        for layer in self.layers:
            h, e = layer(h, edge_index, e)
            
        sparse_eta = self.decoder(e).squeeze(-1) 
        
        # 将稀疏预测结果散布回稠密矩阵格式，非 KNN 邻居强制赋予极小值阻断误探
        B = pyg_batch.num_graphs
        N = x.shape[0] // B
        device = x.device
        
        dense_eta = torch.full((B, N, N), -1e4, device=device)
        batch_idx = pyg_batch.batch[edge_index[0]]
        row_idx = edge_index[0] % N
        col_idx = edge_index[1] % N
        
        dense_eta[batch_idx, row_idx, col_idx] = sparse_eta
        return dense_eta