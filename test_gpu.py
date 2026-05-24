import torch
import time

def test():
    print(f"CUDA 是否可用: {torch.cuda.is_available()}")
    print(f"显卡型号: {torch.cuda.get_device_name(0)}")
    
    # 模拟一个简单的深度学习计算
    start = time.time()
    a = torch.randn(10000, 10000).cuda()
    b = torch.randn(10000, 10000).cuda()
    c = torch.matmul(a, b)
    torch.cuda.synchronize()
    print(f"10000维矩阵乘法耗时: {time.time() - start:.4f}s (5080 表现)")

if __name__ == "__main__":
    test()