import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
from models.cluster_pooling import DEC
from torch.nn import TransformerEncoderLayer
from typing import List, Optional, Tuple
from torch import Tensor
from models.HAFilter import SpectralFilterLayer
import math


# ======================== Trick 1: DropPath (Stochastic Depth) ========================
class DropPath(nn.Module):
    """
    Drop paths (Stochastic Depth) per sample.
    Used in Vision Transformer, Swin Transformer, etc.
    Randomly drops entire residual branches during training for regularization.
    """
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: Tensor) -> Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        # Create random tensor with shape (batch_size, 1, 1, ...) for broadcasting
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor = torch.floor(random_tensor + keep_prob)
        output = x / keep_prob * random_tensor
        return output


class InterpretableTransformerEncoder(TransformerEncoderLayer):
    """Transformer encoder that stores attention weights for interpretability"""
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1, activation=F.relu,
                 layer_norm_eps=1e-5, batch_first=False, norm_first=False,
                 device=None, dtype=None) -> None:
        super().__init__(d_model, nhead, dim_feedforward, dropout, activation,
                         layer_norm_eps, batch_first, norm_first, device=device, dtype=dtype)
        self.attention_weights: Optional[Tensor] = None

    def _sa_block(self, x: Tensor,
                  attn_mask: Optional[Tensor],
                  key_padding_mask: Optional[Tensor],
                  is_causal: bool = False) -> Tensor:
        x, weights = self.self_attn(x, x, x,
                                    attn_mask=attn_mask,
                                    key_padding_mask=key_padding_mask,
                                    need_weights=True,
                                    is_causal=is_causal)
        self.attention_weights = weights
        return self.dropout1(x)

    def get_attention_weights(self) -> Optional[Tensor]:
        return self.attention_weights


class HAMBGT(nn.Module):
    def __init__(self, args):
        super().__init__()
        forward_dim = args.node_num
        node_sz = args.node_num
        cluster_num = args.cluster_num
        layers = args.layers
        dropout = args.dropout

        orthogonal = args.bnt_orthogonal
        freeze_center = args.bnt_freeze_center
        project_assignment = args.bnt_project_assignment
        pooling = args.pooling

        self.PE_mode = args.PE_mode
        k = args.num_eigenvectors
        if self.PE_mode == 'HE' or self.PE_mode == 'evectors':
            forward_dim = node_sz + k
        else:
            forward_dim = node_sz

        # ======================== Trick 2: Pre-LayerNorm ========================
        self.input_ln = nn.LayerNorm(forward_dim)

        # ======================== Trick 3: Feature Normalization ========================
        self.fc_norm = nn.BatchNorm1d(node_sz)

        self.trans_layers = nn.ModuleList()
        self.spectral_layers = nn.ModuleList()
        self.layer_norms_1 = nn.ModuleList()  # LayerNorm after transformer
        self.layer_norms_2 = nn.ModuleList()  # LayerNorm after spectral filter
        self.drop_paths = nn.ModuleList()     # DropPath for each layer

        # ======================== Trick 1: Stochastic Depth schedule ========================
        drop_path_rate = getattr(args, 'drop_path_rate', 0.1)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, layers)]

        # ======================== 滤波器参数共享 ========================
        # S²GNN 实践：num_filters 常设为 dim 的 1/4 ~ 1/2
        # 在小样本场景（ABIDE ~95, ADNI ~468）下尤为重要
        num_filters =  args.num_spec_filters  # getattr(args, '', 0) or

        for i in range(layers):
            transformer = InterpretableTransformerEncoder(
                d_model=forward_dim,
                nhead=2,
                dim_feedforward=1024,
                batch_first=True,
                dropout=dropout,
                norm_first=True,
            )
            self.trans_layers.append(transformer)

            spectral_filter = SpectralFilterLayer(
                dim=forward_dim,
                num_freqs=args.num_eigenvectors,
                num_gaussians=getattr(args, 'num_gaussians', 50),
                num_filters=num_filters,
                window_type='tukey',
                frequency_cutoff=args.frequency_cutoff,
            )
            self.spectral_layers.append(spectral_filter)

            self.layer_norms_1.append(nn.LayerNorm(forward_dim))
            self.layer_norms_2.append(nn.LayerNorm(forward_dim))
            self.drop_paths.append(DropPath(dpr[i]))

        self.dropout = nn.Dropout(dropout)

        # ======================== Trick 4: Final LayerNorm before readout ========================
        self.final_norm = nn.LayerNorm(forward_dim)

        # Orthogonal clustering readout
        self.pooling = pooling
        if pooling:
            encoder_hidden_size = 32
            self.encoder = nn.Sequential(
                nn.Linear(forward_dim * node_sz, encoder_hidden_size),
                nn.LeakyReLU(),
                nn.Linear(encoder_hidden_size, encoder_hidden_size),
                nn.LeakyReLU(),
                nn.Linear(encoder_hidden_size, forward_dim * node_sz)
            )
            self.dec = DEC(cluster_number=cluster_num, hidden_dimension=forward_dim, encoder=self.encoder,
                           orthogonal=orthogonal, freeze_center=freeze_center, project_assignment=project_assignment)

        self.dim_reduction = nn.Sequential(
            nn.Linear(forward_dim, 8),
            nn.LeakyReLU()
        )

        if pooling:
            self.fc = nn.Sequential(
                nn.Linear(8 * cluster_num, 256),
                nn.LeakyReLU(),
                nn.Dropout(dropout),
                nn.Linear(256, 32),
                nn.LeakyReLU(),
                nn.Dropout(dropout),
                nn.Linear(32, 2)
            )

        # ======================== Trick 5: Weight Initialization ========================
        self._init_weights()

    def _init_weights(self):
        """
        Proper weight initialization following best practices:
        - Xavier uniform for linear layers (good for sigmoid/tanh activations)
        - Kaiming for layers followed by ReLU/LeakyReLU
        - Zero init for biases
        - Small init for LayerNorm
        """
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                if 'fc' in name or 'dim_reduction' in name or 'encoder' in name:
                    nn.init.kaiming_normal_(module.weight, a=0.01, nonlinearity='leaky_relu')
                else:
                    nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                if module.weight is not None:
                    nn.init.ones_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm1d):
                if module.weight is not None:
                    nn.init.ones_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)


    def forward(self, data):
        FC = data['FC']
        eigenvalues = data['evalues']    # [B, k]
        eigenvectors = data['evectors']  # [B, N, k]
        B, N, _ = FC.shape

        # ======================== Trick 3: Normalize FC features ========================
        FC_normed = self.fc_norm(FC.reshape(B * N, -1)).reshape(B, N, -1)

        if self.PE_mode == 'HE':
            X = torch.concat([FC_normed, data['HE']], dim=2)
        elif self.PE_mode == 'evectors':
            X = torch.concat([FC_normed, data['evectors']], dim=2)
        else:
            X = FC_normed

        X = self.input_ln(X)

        H = X
        for i, (trans_layer, spectral_layer) in enumerate(zip(self.trans_layers, self.spectral_layers)):
            # Transformer layer with Pre-LN (handled internally by norm_first=True)
            Ht = trans_layer(H)  # [B, N, d]

            # Spectral filtering
            Ht_filtered = spectral_layer(Ht, eigenvalues, eigenvectors)  # [B, N, d]

            # Residual + DropPath + LayerNorm
            H = H + self.drop_paths[i](Ht_filtered)
            H = self.layer_norms_2[i](H)
            H = self.dropout(H)

        # Final normalization before readout
        H = self.final_norm(H)

        # ======================== BUG FIX: Use H instead of X ========================
        graph_level_topo, assignment = self.dec(H)
        graph_level_topo = self.dim_reduction(graph_level_topo)
        graph_level_topo = graph_level_topo.reshape(B, -1)
        result = self.fc(graph_level_topo)

        return result