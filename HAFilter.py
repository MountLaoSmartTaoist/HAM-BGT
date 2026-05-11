import torch
import torch.nn as nn
import math
from torch_geometric.nn.models.schnet import GaussianSmearing

class SpectralFilterLayer(nn.Module):

    def __init__(self,
                 dim: int,
                 num_freqs: int = 50,
                 num_gaussians: int = 50,
                 num_filters: int = None,
                 window_type: str = 'tukey',
                 frequency_cutoff: float = None):
        super().__init__()

        self.dim = dim
        self.num_freqs = num_freqs
        self.window_type = window_type
        self.frequency_cutoff = frequency_cutoff

        if not num_filters:
            num_filters = dim // 4
        self.num_filters = min(num_filters, dim)

        self.gate_linear = nn.Linear(dim, dim)

        stop = frequency_cutoff if frequency_cutoff else 2.0
        self.gaussian_smearing = GaussianSmearing(0.0, stop, num_gaussians)

        self.filter_linear = nn.Linear(num_gaussians, self.num_filters, bias=False)

        self.f_theta_2 = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
        )

        if window_type == 'tukey':
            self.window_fn = self.tukey_window
        elif window_type == 'exp':
            self.window_fn = self.exponential_window
        else:
            self.window_fn = None

    def tukey_window(self, eigenvalues, alpha=0.5):
        max_eigval = eigenvalues.max(dim=1, keepdim=True).values
        if self.frequency_cutoff:
            max_eigval = torch.clamp(max_eigval, max=self.frequency_cutoff)

        eigval_normalized = eigenvalues / (max_eigval + 1e-8)

        window = torch.cos(torch.pi * (eigval_normalized - alpha) / (2 - 2 * alpha))
        window = window.clamp_min(0)
        window[eigval_normalized <= alpha] = 1

        return window

    def exponential_window(self, eigenvalues, tau=1. / math.log(10)):
        max_eigval = eigenvalues.max(dim=1, keepdim=True).values
        if self.frequency_cutoff:
            max_eigval = torch.clamp(max_eigval, max=self.frequency_cutoff)

        eigval_normalized = eigenvalues / (max_eigval + 1e-8)
        window = torch.exp(-torch.abs(eigval_normalized) / tau)

        return window

    def compute_filter(self, eigenvalues):
        B, k = eigenvalues.shape

        eigenvalues_flat = eigenvalues.reshape(-1)
        basis = self.gaussian_smearing(eigenvalues_flat)

        filter_values = self.filter_linear(basis)
        filter_values = filter_values.view(B, k, self.num_filters)

        if self.num_filters < self.dim:
            filter_values = filter_values.repeat_interleave(
                math.ceil(self.dim / self.num_filters), dim=-1
            )[:, :, :self.dim]

        if self.window_fn is not None:
            window = self.window_fn(eigenvalues)
            filter_values = filter_values * window.unsqueeze(-1)

        return filter_values

    def gft(self, H, eigenvectors):
        B, N, d = H.shape

        if eigenvectors.dim() == 2:
            eigenvectors = eigenvectors.unsqueeze(0).expand(B, -1, -1)

        H_hat = torch.einsum('bnk,bnd->bkd', eigenvectors, H)
        return H_hat

    def igft(self, H_hat, eigenvectors):
        B = H_hat.shape[0]

        if eigenvectors.dim() == 2:
            eigenvectors = eigenvectors.unsqueeze(0).expand(B, -1, -1)

        H = torch.einsum('bnk,bkd->bnd', eigenvectors, H_hat)
        return H

    def forward(self, H, eigenvalues, eigenvectors):
        H_gated = H * torch.nn.functional.silu(self.gate_linear(H))

        H_hat = self.gft(H_gated, eigenvectors)

        filter_g = self.compute_filter(eigenvalues)

        H_hat_filtered = H_hat * filter_g

        H_spatial = self.igft(H_hat_filtered, eigenvectors)

        H_out = self.f_theta_2(H_spatial)

        return H_out