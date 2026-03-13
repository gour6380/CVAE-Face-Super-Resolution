from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class ConvEncoder(nn.Module):
    def __init__(self, in_channels: int, base_channels: int):
        super().__init__()
        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        c4 = base_channels * 8
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=4, stride=2, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(c1, c2, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, c2),
            nn.SiLU(inplace=True),
            nn.Conv2d(c2, c3, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, c3),
            nn.SiLU(inplace=True),
            nn.Conv2d(c3, c4, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, c4),
            nn.SiLU(inplace=True),
        )
        self.out_channels = c4
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        fmap = self.features(x)
        pooled = self.pool(fmap).flatten(1)
        return fmap, pooled


class ConditionalDecoder(nn.Module):
    def __init__(self, cond_channels: int, latent_dim: int, base_channels: int):
        super().__init__()
        c4 = base_channels * 8
        c3 = base_channels * 4
        c2 = base_channels * 2
        c1 = base_channels
        c0 = max(base_channels // 2, 16)

        self.film = nn.Linear(latent_dim, cond_channels * 2)
        self.decode = nn.Sequential(
            nn.ConvTranspose2d(c4, c3, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, c3),
            nn.SiLU(inplace=True),
            nn.ConvTranspose2d(c3, c2, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, c2),
            nn.SiLU(inplace=True),
            nn.ConvTranspose2d(c2, c1, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, c1),
            nn.SiLU(inplace=True),
            nn.ConvTranspose2d(c1, c0, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, c0),
            nn.SiLU(inplace=True),
            nn.Conv2d(c0, 3, kernel_size=3, stride=1, padding=1),
            nn.Tanh(),
        )

    def forward(self, cond_feat: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.film(z).chunk(2, dim=1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        h = cond_feat * (1.0 + 0.1 * gamma) + 0.1 * beta
        return self.decode(h)


class CVAE_SR(nn.Module):
    def __init__(self, latent_dim: int, base_channels: int, img_size: int = 512):
        super().__init__()
        if img_size != 512:
            raise ValueError("This implementation expects 512x512 targets and conditions.")
        self.latent_dim = latent_dim
        self.base_channels = base_channels
        self.img_size = img_size

        self.cond_encoder = ConvEncoder(in_channels=3, base_channels=base_channels)
        self.posterior_encoder = ConvEncoder(in_channels=6, base_channels=base_channels)

        encoded_dim = self.cond_encoder.out_channels
        self.prior_head = nn.Linear(encoded_dim, latent_dim * 2)
        self.posterior_head = nn.Linear(encoded_dim, latent_dim * 2)
        self.decoder = ConditionalDecoder(cond_channels=encoded_dim, latent_dim=latent_dim, base_channels=base_channels)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def encode_prior(self, condition: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cond_feat, cond_pooled = self.cond_encoder(condition)
        prior_params = self.prior_head(cond_pooled)
        p_mu, p_logvar = prior_params.chunk(2, dim=1)
        p_logvar = torch.clamp(p_logvar, min=-12.0, max=8.0)
        return cond_feat, p_mu, p_logvar

    def encode_posterior(self, condition: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        post_input = torch.cat([condition, target], dim=1)
        _, post_pooled = self.posterior_encoder(post_input)
        posterior_params = self.posterior_head(post_pooled)
        q_mu, q_logvar = posterior_params.chunk(2, dim=1)
        q_logvar = torch.clamp(q_logvar, min=-12.0, max=8.0)
        return q_mu, q_logvar

    def forward(
        self,
        condition: torch.Tensor,
        target: Optional[torch.Tensor] = None,
        sample_from_prior: bool = False,
    ) -> dict[str, torch.Tensor]:
        cond_feat, p_mu, p_logvar = self.encode_prior(condition)

        if target is not None:
            q_mu, q_logvar = self.encode_posterior(condition, target)
        else:
            q_mu, q_logvar = p_mu, p_logvar

        if sample_from_prior:
            z = self.reparameterize(p_mu, p_logvar)
        elif self.training:
            z = self.reparameterize(q_mu, q_logvar)
        else:
            z = q_mu

        recon = self.decoder(cond_feat, z)
        return {
            "recon": recon,
            "q_mu": q_mu,
            "q_logvar": q_logvar,
            "p_mu": p_mu,
            "p_logvar": p_logvar,
        }
