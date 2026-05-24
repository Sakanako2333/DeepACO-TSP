import torch
import os

def generate_tsp_data(num_instances, num_nodes, k_sparse=10, save_name=None):
    """
    生成 TSP 实例数据
    :param save_name: 如果提供文件名，则保存到 data/ 文件夹下
    :return: 包含 coords, dist_mat, knn_idx 的字典
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. 随机坐标生成 [Batch, Nodes, 2]
    coords = torch.rand((num_instances, num_nodes, 2), device=device)
    
    # 2. 计算欧式距离矩阵 [Batch, Nodes, Nodes]
    dist_mat = torch.cdist(coords, coords)
    
    # 3. 图稀疏化：提取每个城市的 k 个最近邻 
    real_k = min(k_sparse + 1, num_nodes)
    _, idx = torch.topk(dist_mat, k=real_k, largest=False)
    
    # 封装数据字典
    data_dict = {
        "coords": coords,
        "dist_mat": dist_mat,
        "knn_idx": idx[:, :, 1:] # 排除自身
    }
    
    # 4. 如果指定了文件名，则执行持久化保存
    if save_name:
        os.makedirs("data", exist_ok=True)
        torch.save(data_dict, os.path.join("data", save_name))
        print(f"数据已备份至: data/{save_name}")
    
    return data_dict

if __name__ == "__main__":
    # 预生成训练集
    generate_tsp_data(640, 20, k_sparse=10, save_name="train_tsp20.pt")