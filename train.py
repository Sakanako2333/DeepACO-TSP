import torch
import torch.optim as optim
import os
import argparse
import time
from torch_geometric.loader import DataLoader

from model import DeepACOModel
from utils import generate_pyg_data
from aco_core import EliteACOCore

def train():
    parser = argparse.ArgumentParser(description='DeepACO 严格修正版训练框架')
    parser.add_argument('--nodes', type=int, default=50)
    parser.add_argument('--k_sparse', type=int, default=20)
    parser.add_argument('--epochs', type=int, default=50, help='增加训练轮数以保证收敛')
    parser.add_argument('--steps_per_epoch', type=int, default=128)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--n_ants', type=int, default=20)
    parser.add_argument('--lr', type=float, default=3e-4)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = f"outputs/tsp{args.nodes}_Baseline/checkpoints"
    os.makedirs(out_dir, exist_ok=True)

    model = DeepACOModel().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    aco_tools = EliteACOCore(n_ants=args.n_ants, use_ls=False)

    print(f"[Training] 启动 TSP{args.nodes} | 纯净 REINFORCE 模式")
    start_time = time.time()

    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0
        
        # 实时生成图数据流
        data_list = generate_pyg_data(args.batch_size * args.steps_per_epoch, args.nodes, args.k_sparse, device)
        loader = DataLoader(data_list, batch_size=args.batch_size, shuffle=True)
        
        for step, batch_data in enumerate(loader):
            eta = model(batch_data)
            
            # 提取正确的距离矩阵用于评价成本
            B = batch_data.num_graphs
            dist_mat = batch_data.dist_mat.view(B, args.nodes, args.nodes)
            
            # 采样纯路径，屏蔽局部搜索干扰
            tours, log_probs = aco_tools.sample_paths_for_rl(eta)
            costs = aco_tools.calculate_lengths(dist_mat, tours)
            
            # REINFORCE 基准对齐
            baseline = costs.mean(dim=1, keepdim=True)
            advantage = costs - baseline
            
            reinforce_loss = torch.sum(advantage.detach() * log_probs) / (args.batch_size * args.n_ants)
            
            optimizer.zero_grad()
            reinforce_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0) 
            optimizer.step()
            
            epoch_loss += reinforce_loss.item()
            
        print(f"Epoch {epoch+1}/{args.epochs} | Avg Loss: {epoch_loss/args.steps_per_epoch:.4f}")

    print(f"训练完成，耗时: {time.time() - start_time:.2f} 秒")
    torch.save(model.state_dict(), f"{out_dir}/deepaco_tsp{args.nodes}.pth")

if __name__ == "__main__":
    train()