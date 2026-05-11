import torch
import torch.nn as nn
import math
from torch_geometric.nn.models.schnet import GaussianSmearing


class SpectralFilterLayer(nn.Module):
    """
    谱滤波器层 — 对齐 S²GNN (Geisler et al., 2024) 的设计，针对小样本脑网络优化。

    公式（对应论文 Eq. 6，修正后）:
        H^l = f_θ2( V [ g_θ(λ) ⊙ V^T f_θ(H_t^l) ] )

    其中:
        f_θ:  GFT 前的 Gating 机制（轻量自适应变换，替代原 f_θ1 MLP）
              f_θ(H) = H ⊙ σ'(H · W_gate + b)
              参照 S²GNN §3 的 feature transformation 设计

        g_θ(λ): 谱滤波器（对应论文 Eq. 7，修正后）
              g_θ(λ) = GaussianSmearing(λ) · W ⊙ Window(λ)
              - GaussianSmearing: 每个特征值展开为 num_gaussians 维高斯基
              - W ∈ R^{num_gaussians × num_filters}: 线性映射（无激活，无bias）
              - 支持参数共享：num_filters < dim 时，多个特征通道共享同一滤波器
              参照 S²GNN §3.3 Figure 7 的设计

        f_θ2: IGFT 后的轻量变换（单层 Linear + 激活）
              保留此组件以适配下一层 Transformer 的输入分布

        V, V^T: 图傅里叶变换 / 逆变换

    相比原实现的改动:
        1. f_θ1 (2层MLP, ~2d²参数) → Gating (1个W_gate, ~d²参数)：参数减半
        2. 滤波器 MLP (Linear+ReLU+Linear) → Linear (无激活无bias)：防过拟合
        3. 新增 num_filters 参数共享：num_filters个滤波器服务dim个通道
        4. f_θ2 从2层MLP简化为单层 Linear+SiLU
    """

    def __init__(self,
                 dim: int,
                 num_freqs: int = 50,
                 num_gaussians: int = 50,
                 num_filters: int = None,
                 window_type: str = 'tukey',
                 frequency_cutoff: float = None):
        """
        Args:
            dim:              特征维度 d (= forward_dim)
            num_freqs:        特征向量数量 k
            num_gaussians:    高斯基函数的数量 (S²GNN 默认 ~10-50)
            num_filters:      独立滤波器数量（None 则等于 dim，即不共享）
                              S²GNN 实践：常设为 dim 的 1/4 ~ 1/2
            window_type:      窗函数类型 ('tukey', 'exp', None)
            frequency_cutoff: 频率截断 (λ_cut)
        """
        super().__init__()

        self.dim = dim
        self.num_freqs = num_freqs
        self.window_type = window_type
        self.frequency_cutoff = frequency_cutoff

        # ========== 参数共享设置 ==========
        # 如果 num_filters < dim，则多个通道共享同一个滤波器
        # S²GNN Table 6: 常见设置如 dim=128, filters=64（共享比2:1）
        if not num_filters:  # None or 0
            num_filters = dim // 4
        self.num_filters = min(num_filters, dim)

        # ========== f_θ: GFT 前的 Gating 机制 ==========
        # S²GNN §3: f_θ(H) = H ⊙ σ'(H·W_G + b)
        # σ' = SiLU (smooth approximation of ReLU, used by S²GNN)
        # 参数量: dim × dim + dim ≈ d² （原 f_θ1 两层MLP 约 2d²）
        self.gate_linear = nn.Linear(dim, dim)

        # ========== g_θ(λ): 谱滤波器 (S²GNN §3.3 Fig. 7) ==========
        # Step 1: Gaussian Smearing — 每个 λ_i 展开为 num_gaussians 维
        stop = frequency_cutoff if frequency_cutoff else 2.0
        self.gaussian_smearing = GaussianSmearing(0.0, stop, num_gaussians)

        # Step 2: Linear 映射（无激活，无bias）— 与 S²GNN 完全一致
        # [num_gaussians] → [num_filters]
        # S²GNN: "bias omitted, similar to SchNet"
        self.filter_linear = nn.Linear(num_gaussians, self.num_filters, bias=False)

        # ========== f_θ2: IGFT 后的轻量变换 ==========
        # 保留以适配 Transformer 输入分布，但简化为单层
        # 参数量: dim × dim + dim ≈ d² （原两层MLP 约 2d²）
        self.f_theta_2 = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
        )

        # ========== 窗函数 ==========
        if window_type == 'tukey':
            self.window_fn = self.tukey_window
        elif window_type == 'exp':
            self.window_fn = self.exponential_window
        else:
            self.window_fn = None

    def tukey_window(self, eigenvalues, alpha=0.5):
        """Tukey 窗函数 — 抑制截断边界的 Gibbs 振荡（S²GNN §3.3 Fig. 8）"""
        max_eigval = eigenvalues.max(dim=1, keepdim=True).values
        if self.frequency_cutoff:
            max_eigval = torch.clamp(max_eigval, max=self.frequency_cutoff)

        eigval_normalized = eigenvalues / (max_eigval + 1e-8)

        window = torch.cos(torch.pi * (eigval_normalized - alpha) / (2 - 2 * alpha))
        window = window.clamp_min(0)
        window[eigval_normalized <= alpha] = 1

        return window

    def exponential_window(self, eigenvalues, tau=1. / math.log(10)):
        """指数窗函数（类似 Hyena 的 exponential window）"""
        max_eigval = eigenvalues.max(dim=1, keepdim=True).values
        if self.frequency_cutoff:
            max_eigval = torch.clamp(max_eigval, max=self.frequency_cutoff)

        eigval_normalized = eigenvalues / (max_eigval + 1e-8)
        window = torch.exp(-torch.abs(eigval_normalized) / tau)

        return window

    def compute_filter(self, eigenvalues):
        """
        计算谱滤波器 g_θ(λ)（对应修正后的 Eq. 7）

        g_θ(λ) = GaussianSmearing(λ) · W ⊙ Window(λ)

        支持参数共享：当 num_filters < dim 时，
        通过 repeat_interleave 将 num_filters 个滤波器扩展到 dim 个通道。

        Args:
            eigenvalues: [B, k]

        Returns:
            filter: [B, k, dim]
        """
        B, k = eigenvalues.shape

        # Step 1: Gaussian Smearing
        # [B, k] → [B*k] → [B*k, num_gaussians] → [B, k, num_gaussians]
        eigenvalues_flat = eigenvalues.reshape(-1)
        basis = self.gaussian_smearing(eigenvalues_flat)    # [B*k, num_gaussians]

        # Step 2: Linear 映射（S²GNN: 无激活，无 bias）
        # [B*k, num_gaussians] → [B*k, num_filters]
        filter_values = self.filter_linear(basis)            # [B*k, num_filters]
        filter_values = filter_values.view(B, k, self.num_filters)  # [B, k, num_filters]

        # Step 3: 参数共享 — 将 num_filters 扩展到 dim
        if self.num_filters < self.dim:
            # 每个滤波器负责 ceil(dim / num_filters) 个通道
            # 例如 dim=125, num_filters=16 → 每个滤波器服务约8个通道
            filter_values = filter_values.repeat_interleave(
                math.ceil(self.dim / self.num_filters), dim=-1
            )[:, :, :self.dim]                              # [B, k, dim]

        # Step 4: 窗函数
        if self.window_fn is not None:
            window = self.window_fn(eigenvalues)             # [B, k]
            filter_values = filter_values * window.unsqueeze(-1)  # [B, k, dim]

        return filter_values

    def gft(self, H, eigenvectors):
        """
        Graph Fourier Transform: V^T @ H
        [B, N, d] → [B, k, d]
        """
        B, N, d = H.shape

        if eigenvectors.dim() == 2:
            eigenvectors = eigenvectors.unsqueeze(0).expand(B, -1, -1)

        H_hat = torch.einsum('bnk,bnd->bkd', eigenvectors, H)
        return H_hat

    def igft(self, H_hat, eigenvectors):
        """
        Inverse Graph Fourier Transform: V @ H_hat
        [B, k, d] → [B, N, d]
        """
        B = H_hat.shape[0]

        if eigenvectors.dim() == 2:
            eigenvectors = eigenvectors.unsqueeze(0).expand(B, -1, -1)

        H = torch.einsum('bnk,bkd->bnd', eigenvectors, H_hat)
        return H

    def forward(self, H, eigenvalues, eigenvectors):
        """
        前向传播（对应修正后的 Eq. 6）:

            H^l = f_θ2( V [ g_θ(λ) ⊙ V^T f_θ(H) ] )

        数据流:
            H [B,N,d] → Gating [B,N,d] → GFT [B,k,d] → ⊙ filter [B,k,d]
                       → IGFT [B,N,d] → f_θ2 [B,N,d]

        Args:
            H:            [B, N, d] 输入节点特征
            eigenvalues:  [B, k]    特征值
            eigenvectors: [B, N, k] 或 [N, k] 特征向量

        Returns:
            H_out: [B, N, d] 输出节点特征
        """
        # Step 1: Gating — 轻量级逐图自适应（替代原 f_θ1 MLP）
        # f_θ(H) = H ⊙ SiLU(H · W_gate + b)
        # SiLU = x * sigmoid(x)，是 S²GNN 使用的 σ' 函数
        H_gated = H * torch.nn.functional.silu(self.gate_linear(H))  # [B, N, d]

        # Step 2: GFT — 空间域 → 频域
        # V^T @ f_θ(H): [B, N, d] → [B, k, d]
        H_hat = self.gft(H_gated, eigenvectors)

        # Step 3: 谱滤波器 g_θ(λ)
        # [B, k] → [B, k, d]
        filter_g = self.compute_filter(eigenvalues)

        # Step 4: 频域滤波（逐元素乘法）
        # g_θ(λ) ⊙ V^T f_θ(H): [B, k, d]
        H_hat_filtered = H_hat * filter_g

        # Step 5: IGFT — 频域 → 空间域
        # V @ (...): [B, k, d] → [B, N, d]
        H_spatial = self.igft(H_hat_filtered, eigenvectors)

        # Step 6: f_θ2 — 轻量后变换
        # [B, N, d] → [B, N, d]
        H_out = self.f_theta_2(H_spatial)

        return H_out