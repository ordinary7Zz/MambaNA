import torch
import torch.nn as nn
import torch.nn.functional as F




# 假设输入参数
B, C, H, W = 2, 64, 8, 8   # batch, channels, height, width
num_heads = 8
head_dim = C // num_heads  # = 8
N = H * W

# 输入：图像格式 (B, C, H, W) → reshape 为序列格式 (B, N, C)
x = torch.randn(B, C, H, W)
x = x.view(B, C, N).permute(0, 2, 1)  # (B, N, C)
print(f"Input shape: {x.shape}")      # (2, 64, 64)

# 定义 QKV 全连接层
qkv_proj = nn.Linear(C, 3 * C)
qkv = qkv_proj(x)  # (B, N, 3*C)
print(f"QKV shape: {qkv.shape}")      # (2, 64, 192)

# 拆分 Q, K, V
q, k, v = qkv.chunk(3, dim=-1)  # 每个都是 (B, N, C)
print(f"Q shape: {q.shape}")   # (2, 64, 64)

# 拆分成多头：reshape → (B, N, num_heads, head_dim) → transpose → (B, num_heads, N, head_dim)
def split_heads(tensor):
    return tensor.view(B, N, num_heads, head_dim).transpose(1, 2)

q = split_heads(q)  # (B, num_heads, N, head_dim)
k = split_heads(k)
v = split_heads(v)
print(f"Q (after split): {q.shape}")  # (2, 8, 64, 8)
print(f"K (after split): {k.shape}")
print(f"V (after split): {v.shape}")

# 注意力计算
attn_scores = torch.matmul(q, k.transpose(-2, -1)) / (head_dim ** 0.5)  # (B, num_heads, N, N)
attn_weights = F.softmax(attn_scores, dim=-1)
print(f"Attention weights shape: {attn_weights.shape}")  # (2, 8, 64, 64)

# 聚合 V
attn_output = torch.matmul(attn_weights, v)  # (B, num_heads, N, head_dim)
print(f"Attention output per head: {attn_output.shape}")

# 合并多头输出
attn_output = attn_output.transpose(1, 2).contiguous().view(B, N, C)  # (B, N, C)
print(f"Final output shape: {attn_output.shape}")

# 可选：reshape 回图像格式
output_image = attn_output.permute(0, 2, 1).view(B, C, H, W)  # (B, C, H, W)
print(f"Output image shape: {output_image.shape}")

