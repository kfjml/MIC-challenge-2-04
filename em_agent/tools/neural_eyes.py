from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from em_agent.contracts import (
    BeliefState,
    CENTRE_52,
    HI_Z_ORACLE,
    LO_Z_ORACLE,
    ObservationLog,
    PARAM_IDX,
    PARAM_NAMES,
    PRIOR_SIGMA_52,
    level_known_mask,
    oracle_importance_weights,
    physical_prior_belief,
)


class FourierScalarEmb(nn.Module):
    """Multi-scale sinusoidal encoding preserving both tiny (1e-3) and large (O(10)) variations."""

    def __init__(self, n_freqs: int = 8, max_freq: float = 64.0):
        super().__init__()
        freqs = torch.logspace(0.0, math.log10(max_freq), n_freqs, dtype=torch.float32) * math.pi
        self.register_buffer("freqs", freqs)

    @property
    def out_dim(self) -> int:
        return 1 + 2 * int(self.freqs.numel())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        ang = xf * self.freqs
        return torch.cat([xf, torch.sin(ang), torch.cos(ang)], dim=-1).to(x.dtype)


class Global64Stem(nn.Module):
    """Sparse-safe 64x64 global CNN + 16-head spatial soft-argmax + 2D log-FFT."""

    def __init__(self, d_out: int = 160):
        super().__init__()
        lin16 = torch.linspace(-1.0, 1.0, 16)
        yy16, xx16 = torch.meshgrid(lin16, lin16, indexing="ij")
        yy16 = -yy16
        rr16 = torch.sqrt(xx16 * xx16 + yy16 * yy16)
        self.register_buffer("grid16_x", xx16.reshape(1, 1, 256))
        self.register_buffer("grid16_y", yy16.reshape(1, 1, 256))
        self.register_buffer("grid16_r", rr16.reshape(1, 1, 256))


        self.img_conv1 = nn.Sequential(
            nn.Conv2d(1, 24, kernel_size=5, stride=2, padding=2),   # 64 -> 32
            nn.SiLU(),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),  # 32 -> 16
            nn.SiLU(),
        )
        self.spatial_attn16 = nn.Conv2d(48, 16, kernel_size=1)
        self.img_conv2 = nn.Sequential(
            nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1),  # 16 -> 8
            nn.SiLU(),
            nn.Conv2d(64, 16, kernel_size=1),                       # 16*8*8 = 1024
            nn.SiLU(),
        )

        self.fft_conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=5, stride=2, padding=2),   # 64 -> 32
            nn.SiLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),  # 32 -> 16
            nn.SiLU(),
            nn.Conv2d(32, 8, kernel_size=3, stride=2, padding=1),   # 16 -> 8 -> 512
            nn.SiLU(),
        )


        lin64 = torch.linspace(-1.0, 1.0, 64)
        yy64, xx64 = torch.meshgrid(-lin64, lin64, indexing="ij")
        self.register_buffer("grid64_x", xx64.reshape(1, 4096))
        self.register_buffer("grid64_y", yy64.reshape(1, 4096))
        self.geom_emb = FourierScalarEmb(n_freqs=6, max_freq=32.0)  # 13 dims

        self.proj = nn.Sequential(
            nn.Linear(1024 + 512 + 48 + 4 + 7 + 3 * self.geom_emb.out_dim, 320),
            nn.LayerNorm(320),
            nn.SiLU(),
            nn.Linear(320, d_out),
            nn.LayerNorm(d_out),
            nn.SiLU(),
        )

    def forward(self, img64: torch.Tensor) -> torch.Tensor:

        BT, H, W = img64.shape
        x_raw = img64.unsqueeze(1)
        x_norm = x_raw * (1.0 / 14.0)

        f16 = self.img_conv1(x_norm)  # (BT, 48, 16, 16)
        attn_logits = self.spatial_attn16(f16).reshape(BT, 16, 256)
        attn_w = F.softmax(attn_logits.float(), dim=-1).to(f16.dtype)
        ex = (attn_w * self.grid16_x.to(f16.dtype)).sum(dim=-1)
        ey = (attn_w * self.grid16_y.to(f16.dtype)).sum(dim=-1)
        er = (attn_w * self.grid16_r.to(f16.dtype)).sum(dim=-1)
        spatial_coords = torch.cat([ex, ey, er], dim=-1)  # (BT, 48)

        f8_flat = self.img_conv2(f16).reshape(BT, -1)  # (BT, 1024)

        with torch.amp.autocast("cuda", enabled=False):
            fft_mag = torch.fft.fftshift(torch.abs(torch.fft.fft2(img64.float())), dim=(-2, -1))
            log_fft = (torch.log1p(fft_mag) * 0.1).unsqueeze(1)
        fft_flat = self.fft_conv(log_fft.to(x_norm.dtype)).reshape(BT, -1)  # (BT, 512)

        flat = img64.reshape(BT, -1)
        mean_val = flat.mean(dim=-1, keepdim=True) * (1.0 / 14.0)
        max_val = flat.amax(dim=-1, keepdim=True) * (1.0 / 14.0)
        nz_frac = (flat > 1e-4).to(f16.dtype).mean(dim=-1, keepdim=True)
        border = torch.cat([img64[:, 0, :], img64[:, -1, :], img64[:, :, 0], img64[:, :, -1]], dim=-1)
        edge_max = border.amax(dim=-1, keepdim=True) * (1.0 / 14.0)
        raw_stats = torch.cat([mean_val, max_val, nz_frac, edge_max], dim=-1)


        with torch.amp.autocast("cuda", enabled=False):
            lin_f = torch.expm1(flat.float().clamp(0.0, 16.0))
            tot_f = lin_f.sum(dim=-1, keepdim=True)
            has_f = (tot_f > 1e-3).float()
            w_f = lin_f / tot_f.clamp_min(1e-6)
            gx = (w_f * self.grid64_x).sum(dim=-1, keepdim=True) * has_f
            gy = (w_f * self.grid64_y).sum(dim=-1, keepdim=True) * has_f
            dx = self.grid64_x - gx
            dy = self.grid64_y - gy
            vx = (w_f * dx * dx).sum(dim=-1, keepdim=True) * has_f
            vy = (w_f * dy * dy).sum(dim=-1, keepdim=True) * has_f
            vxy = (w_f * dx * dy).sum(dim=-1, keepdim=True) * has_f
            log_r = torch.log((vx + vy).clamp_min(1e-6)) * 0.5 * has_f
            border_lin = torch.expm1(border.float().clamp(0.0, 16.0)).sum(dim=-1, keepdim=True)
            border_frac = (border_lin / tot_f.clamp_min(1e-6)).clamp(0.0, 1.0) * has_f
            g_emb = torch.cat([
                self.geom_emb(gx), self.geom_emb(gy), self.geom_emb(log_r * 0.25),
                gx, gy, vx.sqrt(), vy.sqrt(), vxy, log_r * 0.25, border_frac,
            ], dim=-1)

        return (
            self.proj(torch.cat([f8_flat, fft_flat, spatial_coords, raw_stats, g_emb.to(f16.dtype)], dim=-1)),
            torch.cat([gx, gy], dim=-1),
        )


class PatchBin4ViTStem(nn.Module):

    def __init__(self, d_patch: int = 128, d_out: int = 160, n_heads: int = 4, n_layers: int = 2):
        super().__init__()

        lin16 = (torch.arange(16, dtype=torch.float32) + 0.5) / 16.0 - 0.5
        yy, xx = torch.meshgrid(-lin16, lin16, indexing="ij")
        self.register_buffer("loc_x", xx.reshape(1, 1, 256))
        self.register_buffer("loc_y", yy.reshape(1, 1, 256))


        self.p_conv1 = nn.Sequential(
            nn.Conv2d(1, 24, kernel_size=3, stride=1, padding=1),   # 16x16
            nn.SiLU(),
            nn.Conv2d(24, 32, kernel_size=3, stride=2, padding=1),  # 8x8
            nn.SiLU(),
        )

        self.subpix_conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 8, kernel_size=1),
        )
        self.p_conv2 = nn.Sequential(
            nn.Conv2d(32, 48, kernel_size=3, stride=2, padding=1),  # 4x4
            nn.SiLU(),
            nn.Conv2d(48, 16, kernel_size=1),                       # 16*4*4 = 256
            nn.SiLU(),
        )


        self.coord_emb = FourierScalarEmb(n_freqs=10, max_freq=128.0)  # 21 dims per coord
        self.sum_emb = FourierScalarEmb(n_freqs=6, max_freq=32.0)      # 13 dims


        in_dim = 256 + 16 + 2 + 2 * self.coord_emb.out_dim + self.sum_emb.out_dim + 4 + 1
        self.tok_proj = nn.Sequential(
            nn.Linear(in_dim, d_patch),
            nn.LayerNorm(d_patch),
            nn.SiLU(),
        )


        layer = nn.TransformerEncoderLayer(
            d_model=d_patch,
            nhead=n_heads,
            dim_feedforward=d_patch * 3,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.patch_vit = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.vit_norm = nn.LayerNorm(d_patch)


        self.readout_q = nn.Parameter(torch.randn(1, 4, d_patch) * 0.25)
        self.readout_attn = nn.MultiheadAttention(d_patch, n_heads, dropout=0.0, batch_first=True)
        self.readout_norm = nn.LayerNorm(d_patch)


        self.geom4_dim = 2 * self.coord_emb.out_dim + 7 * 6 + 9 + 3 * self.coord_emb.out_dim
        self.out_proj = nn.Sequential(
            nn.Linear(4 * d_patch + self.geom4_dim, d_out * 2),
            nn.LayerNorm(d_out * 2),
            nn.SiLU(),
            nn.Linear(d_out * 2, d_out),
            nn.LayerNorm(d_out),
            nn.SiLU(),
        )

    def forward(self, patches16: torch.Tensor, patch_meta: torch.Tensor) -> torch.Tensor:


        BT, M, H, W = patches16.shape
        x = patches16.reshape(BT * M, 1, H, W)
        x_norm = x * (1.0 / 14.0)


        h8 = self.p_conv1(x_norm)
        h4_flat = self.p_conv2(h8).reshape(BT * M, -1)  # (BTM, 256)


        sp_logits = self.subpix_conv(x_norm).reshape(BT * M, 8, 256)
        sp_w = F.softmax(sp_logits.float(), dim=-1).to(x_norm.dtype)
        sp_dx = (sp_w * self.loc_x.to(x_norm.dtype)).sum(dim=-1)  # (BTM, 8)
        sp_dy = (sp_w * self.loc_y.to(x_norm.dtype)).sum(dim=-1)  # (BTM, 8)


        with torch.amp.autocast("cuda", enabled=False):
            lin_cnt = torch.expm1(x.float().clamp(0.0, 16.0)).reshape(BT * M, 1, 256)
            cnt_sum = lin_cnt.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            w_flux = lin_cnt / cnt_sum
            flux_dx = (w_flux * self.loc_x).sum(dim=-1)  # (BTM, 1) in [-0.5, 0.5] patch units
            flux_dy = (w_flux * self.loc_y).sum(dim=-1)  # (BTM, 1)

        meta_f = patch_meta.reshape(BT * M, 4).float()
        valid = (meta_f[:, 3:4] > 0.0).float()

        patch_span_norm = 32.0 / 1024.0
        exact_x = (meta_f[:, 0:1] + flux_dx * patch_span_norm) * valid
        exact_y = (meta_f[:, 1:2] + flux_dy * patch_span_norm) * valid

        ex_emb = self.coord_emb(exact_x)
        ey_emb = self.coord_emb(exact_y)
        ls_emb = self.sum_emb((meta_f[:, 2:3] * (1.0 / 14.0)) * valid)
        meta_scaled = torch.cat([
            exact_x, exact_y, meta_f[:, 2:3] * (1.0 / 14.0), meta_f[:, 3:4] * 1e4
        ], dim=-1) * valid

        tok_in = torch.cat([
            h4_flat,
            sp_dx, sp_dy,
            flux_dx.to(h4_flat.dtype), flux_dy.to(h4_flat.dtype),
            ex_emb.to(h4_flat.dtype), ey_emb.to(h4_flat.dtype),
            ls_emb.to(h4_flat.dtype),
            meta_scaled.to(h4_flat.dtype),
            valid.to(h4_flat.dtype),
        ], dim=-1)
        tok = self.tok_proj(tok_in).reshape(BT, M, -1)  # (BT, 24, d_patch)


        pad_mask = (patch_meta[:, :, 3] <= 0.0)  # (BT, M) bool
        all_pad = pad_mask.all(dim=1, keepdim=True)
        pad_mask = pad_mask & (~all_pad)

        tok = self.vit_norm(self.patch_vit(tok, src_key_padding_mask=pad_mask))
        q = self.readout_q.expand(BT, -1, -1).to(tok.dtype)
        pooled, _ = self.readout_attn(q, tok, tok, key_padding_mask=pad_mask, need_weights=False)
        pooled = self.readout_norm(pooled)


        with torch.amp.autocast("cuda", enabled=False):
            ex_m = exact_x.reshape(BT, M)
            ey_m = exact_y.reshape(BT, M)
            ls_m = meta_f[:, 2].reshape(BT, M)
            v_m = valid.reshape(BT, M)


            p0_x = ex_m[:, 0:1]
            p0_y = ey_m[:, 0:1]
            p0_ls = ls_m[:, 0:1]
            p0_v = v_m[:, 0:1]


            pk_dx = (ex_m[:, 1:8] - p0_x) * v_m[:, 1:8] * p0_v
            pk_dy = (ey_m[:, 1:8] - p0_y) * v_m[:, 1:8] * p0_v
            pk_r = torch.sqrt((pk_dx * pk_dx + pk_dy * pk_dy).clamp_min(1e-10)) * v_m[:, 1:8] * p0_v
            pk_lr = torch.log(pk_r.clamp_min(1e-4)) * 0.25 * v_m[:, 1:8] * p0_v
            pk_dr = ((ls_m[:, 1:8] - p0_ls) * 0.1) * v_m[:, 1:8] * p0_v
            pk_rel = torch.cat([pk_dx, pk_dy, pk_r, pk_lr, pk_dr, v_m[:, 1:8]], dim=-1)  # (BT, 42)


            w_all = torch.expm1(ls_m.clamp(0.0, 18.0)) * v_m
            w_sum = w_all.sum(dim=-1, keepdim=True)
            has_p = (w_sum > 1e-3).float()
            w_n = w_all / w_sum.clamp_min(1e-6)
            cx4 = (w_n * ex_m).sum(dim=-1, keepdim=True) * has_p
            cy4 = (w_n * ey_m).sum(dim=-1, keepdim=True) * has_p

            rim_v = v_m[:, 8:24]
            rim_cnt = rim_v.sum(dim=-1, keepdim=True)
            has_rim = (rim_cnt > 0.5).float()
            rdx = (ex_m[:, 8:24] - cx4) * rim_v
            rdy = (ey_m[:, 8:24] - cy4) * rim_v
            rr = torch.sqrt((rdx * rdx + rdy * rdy).clamp_min(1e-10))
            rr_mean = (rr * rim_v).sum(dim=-1, keepdim=True) / rim_cnt.clamp_min(1.0) * has_rim
            rr_var = (((rr - rr_mean) ** 2) * rim_v).sum(dim=-1, keepdim=True) / rim_cnt.clamp_min(1.0) * has_rim
            rr_min = rr.masked_fill(rim_v < 0.5, 10.0).amin(dim=-1, keepdim=True) * has_rim
            rr_max = (rr * rim_v).amax(dim=-1, keepdim=True) * has_rim
            log_rr = torch.log(rr_mean.clamp_min(1e-4)) * 0.25 * has_rim
            rcov_xx = (rdx * rdx * rim_v).sum(dim=-1, keepdim=True) / rim_cnt.clamp_min(1.0) * has_rim
            rcov_yy = (rdy * rdy * rim_v).sum(dim=-1, keepdim=True) / rim_cnt.clamp_min(1.0) * has_rim
            rcov_xy = (rdx * rdy * rim_v).sum(dim=-1, keepdim=True) / rim_cnt.clamp_min(1.0) * has_rim
            rim_frac = rim_cnt / 16.0

            geom4 = torch.cat([
                self.coord_emb(p0_x), self.coord_emb(p0_y),
                pk_rel,
                self.coord_emb(cx4), self.coord_emb(cy4), self.coord_emb(log_rr),
                rr_min, rr_mean, rr_max, rr_var.sqrt(), log_rr, rcov_xx, rcov_yy, rcov_xy, rim_frac,
            ], dim=-1)

        geom6_f32 = torch.cat([p0_x, p0_y, cx4, cy4, log_rr, rr_mean], dim=-1)
        return self.out_proj(torch.cat([pooled.reshape(BT, -1), geom4.to(pooled.dtype)], dim=-1)), geom6_f32


class DualStreamVisionStem(nn.Module):
    """Fuses 64x64 Global CNN + Native bin=4 24-Patch ViT into a single per-frame visual token."""

    def __init__(self, d_obs: int = 256):
        super().__init__()
        self.global_stem = Global64Stem(d_out=160)
        self.patch_stem = PatchBin4ViTStem(d_patch=128, d_out=160, n_heads=4, n_layers=2)
        self.fuse = nn.Sequential(
            nn.Linear(320, d_obs),
            nn.LayerNorm(d_obs),
            nn.SiLU(),
        )

    def forward(
        self, img64: torch.Tensor, patches16: torch.Tensor, patch_meta: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T = img64.shape[:2]
        g, g2_f32 = self.global_stem(img64.reshape(B * T, 64, 64))
        p, p6_f32 = self.patch_stem(patches16.reshape(B * T, 24, 16, 16), patch_meta.reshape(B * T, 24, 4))
        obs_feat = self.fuse(torch.cat([g, p], dim=-1)).reshape(B, T, -1)
        geom8_f32 = torch.cat([p6_f32, g2_f32], dim=-1).reshape(B, T, 8)
        return obs_feat, geom8_f32


class SetContextEncoder(nn.Module):

    def __init__(
        self,
        d_obs: int = 256,
        d_model: int = 256,
        d_param: int = 20,
        d_ctx: int = 384,
        n_layers: int = 4,
        n_heads: int = 8,
    ):
        super().__init__()
        self.curr_emb = FourierScalarEmb(n_freqs=12, max_freq=256.0)  # 25 dims (1e-3 hyst resolution!)
        self.lens_emb = FourierScalarEmb(n_freqs=4, max_freq=16.0)    # 9 dims per lens -> 81 dims


        in_dim = d_obs + 9 * self.lens_emb.out_dim + 9 + 10 + 1 + 9 + self.curr_emb.out_dim + 1 + 19
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=0.02,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d_model)


        self.action_key_proj = nn.Sequential(
            nn.Linear(43, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )


        self.param_queries = nn.Parameter(torch.randn(1, 52, d_model) * 0.8)
        self.known_q_proj = nn.Sequential(
            nn.Linear(2, 64),
            nn.SiLU(),
            nn.Linear(64, d_model),
        )
        nn.init.zeros_(self.known_q_proj[-1].weight)
        nn.init.zeros_(self.known_q_proj[-1].bias)


        self.n_heads = n_heads
        self.elem_bias1 = nn.Parameter(torch.tensor([3.0, 3.0, 3.0, 3.0, 0.5, 0.0, 0.0, 0.0], dtype=torch.float32))
        self.elem_bias2 = nn.Parameter(torch.tensor([1.5, 1.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32))
        self.hyst_pair_bias = nn.Parameter(torch.tensor([4.0, 4.0, 4.0, 4.0, 1.0, 0.0, 0.0, 0.0], dtype=torch.float32))
        self.param_attn1 = nn.MultiheadAttention(d_model, n_heads, dropout=0.0, batch_first=True)
        self.param_norm1 = nn.LayerNorm(d_model)
        self.param_ffn1 = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )
        self.param_norm2 = nn.LayerNorm(d_model)
        self.param_attn2 = nn.MultiheadAttention(d_model, n_heads, dropout=0.0, batch_first=True)
        self.param_norm3 = nn.LayerNorm(d_model)
        self.param_proj = nn.Sequential(
            nn.Linear(d_model, d_param),
            nn.LayerNorm(d_param),
            nn.SiLU(),
        )

        self.ctx_proj = nn.Sequential(
            nn.Linear(52 * d_param + 2 * d_model + 104, d_ctx),
            nn.LayerNorm(d_ctx),
            nn.SiLU(),
            nn.Linear(d_ctx, d_ctx),
            nn.LayerNorm(d_ctx),
        )

    def forward(
        self,
        obs_feat: torch.Tensor,
        geom8_f32: torch.Tensor,
        lens_cmd: torch.Tensor,
        defl_cmd: torch.Tensor,
        specimen: torch.Tensor,
        pub_approach_dir: torch.Tensor,
        rel_log_curr: torch.Tensor,
        has_curr: torch.Tensor,
        frame_mask: torch.Tensor,
        known_mask: torch.Tensor,
        known_z: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = obs_feat.shape
        pad_mask = frame_mask < 0.5  # True where padded
        all_pad = pad_mask.all(dim=1, keepdim=True)
        pad_mask = pad_mask & (~all_pad)
        valid_f = (~pad_mask).float()


        with torch.amp.autocast("cuda", enabled=False):
            lc_f = lens_cmd.float()
            dc_f = defl_cmd.float().reshape(B, T, 10)
            sp_f = specimen.float()
            pd_f = pub_approach_dir.float()
            rc_f = rel_log_curr.float()
            hc_f = has_curr.float()
            gm_f = geom8_f32.float()

            d2_l = ((lc_f.unsqueeze(2) - lc_f.unsqueeze(1)) ** 2).sum(dim=-1)
            d2_d = ((dc_f.unsqueeze(2) - dc_f.unsqueeze(1)) ** 2).sum(dim=-1)
            d2_s = (sp_f.unsqueeze(2) - sp_f.unsqueeze(1)) ** 2
            d2_opt = d2_l + 0.04 * d2_d + 10.0 * d2_s  # (B, T, T)

            l_on = (lc_f > 1e-4)
            both_on = l_on.unsqueeze(2) & l_on.unsqueeze(1)  # (B, T, T, 9)
            opp_dir = (pd_f.unsqueeze(2) * pd_f.unsqueeze(1)) < -0.5  # (B, T, T, 9)
            flipped_l = both_on & opp_dir  # (B, T, T, 9)
            has_opp = flipped_l.any(dim=-1)  # (B, T, T)
            valid_pair = (valid_f.unsqueeze(2) > 0.5) & (valid_f.unsqueeze(1) > 0.5)
            is_match = has_opp & valid_pair & (d2_opt < 0.015)

            logits_m = (-d2_opt / 2e-4).masked_fill(~is_match, -1e9)
            any_match = is_match.any(dim=-1)  # (B, T)
            w_match = F.softmax(logits_m, dim=-1) * any_match.float().unsqueeze(-1)  # (B, T, T)


            pair_rc = torch.bmm(w_match, rc_f.unsqueeze(-1)).squeeze(-1)
            pair_hc = torch.bmm(w_match, hc_f.unsqueeze(-1)).squeeze(-1)
            curr_valid_pair = any_match.float() * hc_f * (pair_hc > 0.5).float()
            delta_curr_50 = ((rc_f - pair_rc) * 50.0 * curr_valid_pair).clamp(-10.0, 10.0).unsqueeze(-1)

            pair_gm = torch.bmm(w_match, gm_f)
            delta_geom_25 = ((gm_f - pair_gm) * 25.0 * any_match.float().unsqueeze(-1)).clamp(-10.0, 10.0)


            signed_flip = (both_on.float() * (pd_f.unsqueeze(2) - pd_f.unsqueeze(1)) * 0.5)  # (B, T, T, 9)
            pair_flip_lens = (w_match.unsqueeze(-1) * signed_flip).sum(dim=2)  # (B, T, 9)
            has_hyst_pair = any_match.float().unsqueeze(-1)  # (B, T, 1)
            hyst_contrast = torch.cat([delta_curr_50, delta_geom_25, pair_flip_lens, has_hyst_pair], dim=-1)  # (B, T, 19)

        l_scaled = lens_cmd * 0.5
        l_four = self.lens_emb(l_scaled.unsqueeze(-1)).reshape(B, T, -1)
        d_scaled = defl_cmd.reshape(B, T, 10) * 0.1
        c_emb = self.curr_emb((rel_log_curr * 0.25 * has_curr).unsqueeze(-1)) * has_curr.unsqueeze(-1)

        tok = torch.cat([
            obs_feat,
            l_four,
            l_scaled,
            d_scaled,
            specimen.unsqueeze(-1),
            pub_approach_dir,
            c_emb,
            has_curr.unsqueeze(-1),
            hyst_contrast.to(obs_feat.dtype),
        ], dim=-1)

        x = self.in_proj(tok)
        x = self.out_norm(self.transformer(x, src_key_padding_mask=pad_mask))  # (B, T, d_model)


        lens_on = (lens_cmd > 1e-4).to(x.dtype)
        defl_on = (defl_cmd.abs().sum(dim=-1) > 1e-4).to(x.dtype)
        act_key_in = torch.cat([
            lens_on, l_scaled.to(x.dtype), defl_on, d_scaled.to(x.dtype),
            specimen.unsqueeze(-1).to(x.dtype), pub_approach_dir.to(x.dtype),
        ], dim=-1)
        k_frames = x + self.action_key_proj(act_key_in)


        lens_on_bt = (lens_cmd > 1e-4).float()                     # (B, T, 9)
        defl_on_bt = (defl_cmd.abs().sum(dim=-1) > 1e-4).float()   # (B, T, 5)
        ap_on_bt = torch.ones((B, T, 1), device=x.device, dtype=torch.float32)
        elem_active = torch.cat([
            lens_on_bt.repeat_interleave(4, dim=-1),               # (B, T, 36)
            defl_on_bt.repeat_interleave(3, dim=-1),               # (B, T, 15)
            ap_on_bt,                                              # (B, T, 1)
        ], dim=-1).transpose(1, 2)                                 # (B, 52, T)

        hyst_pair_act = torch.zeros((B, 52, T), device=x.device, dtype=torch.float32)
        hyst_pair_act[:, 2:36:4, :] = pair_flip_lens.abs().transpose(1, 2)
        pad_bias = pad_mask.float().unsqueeze(1).unsqueeze(2) * (-1e4)  # (B, 1, 1, T)
        attn_bias1 = (
            self.elem_bias1.view(1, self.n_heads, 1, 1) * elem_active.unsqueeze(1)
            + self.hyst_pair_bias.view(1, self.n_heads, 1, 1) * hyst_pair_act.unsqueeze(1)
            + pad_bias
        ).reshape(B * self.n_heads, 52, T).to(x.dtype)
        attn_bias2 = (
            self.elem_bias2.view(1, self.n_heads, 1, 1) * elem_active.unsqueeze(1)
            + 0.5 * self.hyst_pair_bias.view(1, self.n_heads, 1, 1) * hyst_pair_act.unsqueeze(1)
            + pad_bias
        ).reshape(B * self.n_heads, 52, T).to(x.dtype)


        km_pair = torch.stack([known_mask, known_z * known_mask], dim=-1)  # (B, 52, 2)
        q0 = self.param_queries.expand(B, -1, -1).to(x.dtype) + (
            self.known_q_proj(km_pair.to(x.dtype)) * known_mask.unsqueeze(-1).to(x.dtype)
        )

        p1, _ = self.param_attn1(q0, k_frames, x, attn_mask=attn_bias1, need_weights=False)
        p1 = self.param_norm1(p1)
        p1 = self.param_norm2(p1 + self.param_ffn1(p1))

        p2, _ = self.param_attn2(p1 + 0.25 * q0, k_frames, x, attn_mask=attn_bias2, need_weights=False)
        p_raw = self.param_norm3(p1 + p2)
        p_emb = self.param_proj(p_raw)  # (B, 52, d_param)


        fm = (~pad_mask).to(x.dtype).unsqueeze(-1)
        x_mean = (x * fm).sum(dim=1) / fm.sum(dim=1).clamp_min(1.0)
        x_masked_max = x.masked_fill(pad_mask.unsqueeze(-1), -1e4).amax(dim=1)

        z_ctx = self.ctx_proj(torch.cat([
            p_emb.reshape(B, -1),
            x_mean,
            x_masked_max,
            known_mask.to(x.dtype),
            (known_z * known_mask).to(x.dtype),
        ], dim=-1))
        return z_ctx, p_emb


class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int = 128):
        super().__init__()
        half = dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / max(half - 1, 1))
        self.register_buffer("freqs", freqs)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        args = t.float() * self.freqs.unsqueeze(0) * (2.0 * math.pi)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1).to(t.dtype)


class FiLMResBlock(nn.Module):
    def __init__(self, d_hid: int = 448, d_cond: int = 448):
        super().__init__()
        self.norm = nn.LayerNorm(d_hid, elementwise_affine=False)
        self.fc1 = nn.Linear(d_hid, d_hid * 2)
        self.fc2 = nn.Linear(d_hid * 2, d_hid)
        self.film = nn.Sequential(nn.SiLU(), nn.Linear(d_cond, d_hid * 2))
        nn.init.normal_(self.film[-1].weight, std=0.02)
        nn.init.zeros_(self.film[-1].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return self.forward_modulated(x, *self.film(cond).chunk(2, dim=-1))

    def forward_modulated(self, x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        h = self.norm(x) * (1.0 + scale) + shift
        h = self.fc2(F.silu(self.fc1(h)))
        return x + h


class MaskedOTCFMHead(nn.Module):
    """Joint 52D Conditional OT-CFM head supporting arbitrary known_mask subsets."""

    def __init__(
        self,
        d_theta: int = 52,
        d_param: int = 20,
        d_ctx: int = 384,
        d_hid: int = 448,
        n_blocks: int = 6,
        sigma_min: float = 1e-4,
    ):
        super().__init__()
        self.d_theta = d_theta
        self.sigma_min = sigma_min
        self.time_emb = SinusoidalTimeEmb(128)
        self.cond_mlp = nn.Sequential(
            nn.Linear(d_ctx + 128, d_hid),
            nn.SiLU(),
            nn.Linear(d_hid, d_hid),
        )

        self.in_proj = nn.Linear(d_theta * 2 + 128 + d_theta * d_param, d_hid)
        self.blocks = nn.ModuleList([FiLMResBlock(d_hid, d_hid) for _ in range(n_blocks)])
        self.out_norm = nn.LayerNorm(d_hid)
        self.out_proj = nn.Linear(d_hid, d_theta)
        nn.init.xavier_uniform_(self.out_proj.weight, gain=0.1)
        nn.init.zeros_(self.out_proj.bias)

    def velocity(
        self,
        theta_t: torch.Tensor,
        t: torch.Tensor,
        z_ctx: torch.Tensor,
        p_flat: torch.Tensor,
        known_mask: torch.Tensor,
    ) -> torch.Tensor:
        t_e = self.time_emb(t)
        cond = self.cond_mlp(torch.cat([z_ctx, t_e], dim=-1))
        h = self.in_proj(torch.cat([theta_t, known_mask, t_e, p_flat], dim=-1))
        for blk in self.blocks:
            h = blk(h, cond)
        return self.out_proj(self.out_norm(h))

    def cfm_loss(
        self,
        theta_1: torch.Tensor,
        z_ctx: torch.Tensor,
        p_emb: torch.Tensor,
        known_mask: torch.Tensor,
        known_z: torch.Tensor,
        n_t_repeats: int = 4,
    ) -> torch.Tensor:
        B, D = theta_1.shape
        p_flat = p_emb.reshape(B, -1)
        if n_t_repeats > 1:
            theta_1 = theta_1.unsqueeze(1).expand(B, n_t_repeats, D).reshape(B * n_t_repeats, D)
            z_ctx = z_ctx.unsqueeze(1).expand(B, n_t_repeats, -1).reshape(B * n_t_repeats, -1)
            p_flat = p_flat.unsqueeze(1).expand(B, n_t_repeats, -1).reshape(B * n_t_repeats, -1)
            known_mask = known_mask.unsqueeze(1).expand(B, n_t_repeats, D).reshape(B * n_t_repeats, D)
            known_z = known_z.unsqueeze(1).expand(B, n_t_repeats, D).reshape(B * n_t_repeats, D)

        M = theta_1.shape[0]
        theta_0 = torch.randn_like(theta_1)
        t = torch.rand((M, 1), device=theta_1.device, dtype=theta_1.dtype)
        s = 1.0 - self.sigma_min
        theta_t = (1.0 - s * t) * theta_0 + t * theta_1

        km_bool = known_mask > 0.5
        theta_t = torch.where(km_bool, known_z.to(theta_t.dtype), theta_t)
        u_target = theta_1 - s * theta_0
        v_pred = self.velocity(theta_t, t, z_ctx, p_flat, known_mask.to(theta_t.dtype))
        free = (~km_bool).float()
        sq = ((v_pred.float() - u_target.float()) ** 2) * free
        return sq.sum() / free.sum().clamp_min(1.0)

    @torch.no_grad()
    def sample(
        self,
        z_ctx: torch.Tensor,
        p_emb: torch.Tensor,
        known_mask: torch.Tensor,
        known_z: torch.Tensor,
        n_samples: int = 256,
        n_steps: int = 40,
    ) -> torch.Tensor:
        """Integrate the same Heun flow, sharing conditioning across posterior draws."""
        if n_steps < 1 or n_samples < 1:
            raise ValueError("n_steps and n_samples must be positive")
        B, C = z_ctx.shape
        device = z_ctx.device


        ts = torch.linspace(0.0, 1.0, n_steps + 1, device=device, dtype=torch.float32)
        times = self.time_emb(ts[:, None])[:, None, :].expand(-1, B, -1)
        contexts = z_ctx.float().expand(n_steps + 1, B, C)
        cond = self.cond_mlp(torch.cat([contexts, times], dim=-1))
        modulation = [blk.film(cond).unsqueeze(2).chunk(2, dim=-1) for blk in self.blocks]


        mask = known_mask.float()
        features = torch.cat([
            mask.expand(n_steps + 1, -1, -1), times,
            p_emb.float().reshape(B, -1).expand(n_steps + 1, -1, -1),
        ], dim=-1)
        w = self.in_proj.weight
        theta_w = w[:, :self.d_theta].contiguous()
        offset = F.linear(features, w[:, self.d_theta:], self.in_proj.bias).unsqueeze(2)

        def at(state: torch.Tensor, i: int) -> torch.Tensor:
            h = F.linear(state, theta_w) + offset[i]
            for blk, (shift, scale) in zip(self.blocks, modulation):
                h = blk.forward_modulated(h, shift[i], scale[i])
            return self.out_proj(self.out_norm(h)).float()

        known = (mask > 0.5).unsqueeze(1)
        fixed = known_z.float().unsqueeze(1)
        x = torch.randn((B, n_samples, self.d_theta), device=device, dtype=torch.float32)
        x = torch.where(known, fixed, x)
        for i, dt in enumerate(ts.diff().unbind()):
            v0 = at(x, i)
            predictor = torch.where(known, fixed, x + dt * v0)
            v1 = at(predictor, i + 1)
            x = torch.where(known, fixed, x + (0.5 * dt) * (v0 + v1))
        return x


class EMNeuralEyesModel(nn.Module):
    """Unified Dual-Stream Patch-ViT + Permutation-Equivariant Set Transformer + Masked 52D OT-CFM."""

    def __init__(self, d_obs: int = 256, d_model: int = 256, d_param: int = 20, d_ctx: int = 384):
        super().__init__()
        self.vision_stem = DualStreamVisionStem(d_obs=d_obs)
        self.ctx_encoder = SetContextEncoder(
            d_obs=d_obs, d_model=d_model, d_param=d_param, d_ctx=d_ctx, n_layers=4, n_heads=8
        )
        self.cfm_head = MaskedOTCFMHead(
            d_theta=52, d_param=d_param, d_ctx=d_ctx, d_hid=448, n_blocks=6
        )


        self.aux_p_weight = nn.Parameter(torch.randn(52, d_param) * (1.0 / math.sqrt(d_param)))
        self.aux_p_bias = nn.Parameter(torch.zeros(52))
        self.aux_z_head = nn.Linear(d_ctx, 52)

    def encode_context(
        self,
        img64: torch.Tensor,
        patches16: torch.Tensor,
        patch_meta: torch.Tensor,
        lens_cmd: torch.Tensor,
        defl_cmd: torch.Tensor,
        specimen: torch.Tensor,
        pub_approach_dir: torch.Tensor,
        rel_log_curr: torch.Tensor,
        has_curr: torch.Tensor,
        frame_mask: torch.Tensor,
        known_mask: torch.Tensor,
        known_z: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        obs_feat, geom8_f32 = self.vision_stem(img64, patches16, patch_meta)
        return self.ctx_encoder(
            obs_feat, geom8_f32, lens_cmd, defl_cmd, specimen, pub_approach_dir,
            rel_log_curr, has_curr, frame_mask, known_mask, known_z,
        )

    def forward_loss(
        self,
        Z: torch.Tensor,
        img64: torch.Tensor,
        patches16: torch.Tensor,
        patch_meta: torch.Tensor,
        lens_cmd: torch.Tensor,
        defl_cmd: torch.Tensor,
        specimen: torch.Tensor,
        pub_approach_dir: torch.Tensor,
        rel_log_curr: torch.Tensor,
        has_curr: torch.Tensor,
        frame_mask: torch.Tensor,
        known_mask: torch.Tensor,
        known_z: torch.Tensor,
        aux_weight: float = 0.05,
        n_t_repeats: int = 4,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        z_ctx, p_emb = self.encode_context(
            img64, patches16, patch_meta, lens_cmd, defl_cmd, specimen,
            pub_approach_dir, rel_log_curr, has_curr, frame_mask, known_mask, known_z,
        )
        loss_cfm = self.cfm_head.cfm_loss(Z, z_ctx, p_emb, known_mask, known_z, n_t_repeats=n_t_repeats)
        if aux_weight > 0.0:
            free = (known_mask < 0.5).float()
            denom = free.sum().clamp_min(1.0)
            mu_p = (p_emb.float() * self.aux_p_weight.unsqueeze(0).float()).sum(dim=-1) + self.aux_p_bias.float()
            mu_z = self.aux_z_head(z_ctx).float()
            mse_p = (((Z.float() - mu_p) ** 2) * free).sum() / denom
            mse_z = (((Z.float() - mu_z) ** 2) * free).sum() / denom
            loss_aux = 0.5 * (mse_p + mse_z)
            loss = loss_cfm + aux_weight * loss_aux
        else:
            loss_aux = torch.tensor(0.0, device=Z.device)
            loss = loss_cfm
        return loss, {
            "loss": float(loss.detach().item()),
            "cfm": float(loss_cfm.detach().item()),
            "aux": float(loss_aux.detach().item()),
        }

    @torch.no_grad()
    def sample_posterior(
        self,
        img64: torch.Tensor,
        patches16: torch.Tensor,
        patch_meta: torch.Tensor,
        lens_cmd: torch.Tensor,
        defl_cmd: torch.Tensor,
        specimen: torch.Tensor,
        pub_approach_dir: torch.Tensor,
        rel_log_curr: torch.Tensor,
        has_curr: torch.Tensor,
        frame_mask: torch.Tensor,
        known_mask: torch.Tensor,
        known_z: torch.Tensor,
        n_samples: int = 256,
        n_steps: int = 40,
    ) -> torch.Tensor:
        z_ctx, p_emb = self.encode_context(
            img64, patches16, patch_meta, lens_cmd, defl_cmd, specimen,
            pub_approach_dir, rel_log_curr, has_curr, frame_mask, known_mask, known_z,
        )
        return self.cfm_head.sample(z_ctx, p_emb, known_mask, known_z, n_samples=n_samples, n_steps=n_steps)


def suggest_adjustments(
    belief: BeliefState,
    known_mask: np.ndarray | None = None,
    top_k: int = 6,
) -> list[dict[str, Any]]:
    """Derive structured microscopist-readable adjustments & branch warnings from `belief.samples`."""
    free = np.ones(52, dtype=bool) if known_mask is None else (~np.asarray(known_mask, dtype=bool))
    zm = np.asarray(belief.z_mean, dtype=np.float64)
    zsd = np.asarray(belief.z_sd, dtype=np.float64)
    samples = np.asarray(belief.samples, dtype=np.float64) if belief.samples is not None else None

    suggestions: list[dict[str, Any]] = []


    if samples is not None and len(samples) >= 16:
        branch_keys = [
            ("objective_lens", "gain"),
            ("c1_lens", "gain"),
            ("c2_lens", "gain"),
            ("projector_lens_1", "gain"),
        ]
        for el, key in branch_keys:
            j = PARAM_IDX[(el, key)]
            if not free[j]:
                continue
            vals = samples[:, j]
            sd_j = float(np.std(vals))
            if sd_j > 0.25:

                centered = vals - np.mean(vals)
                m2 = float(np.mean(centered ** 2)) + 1e-12
                skew = float(np.mean(centered ** 3)) / (m2 ** 1.5)
                kurt = float(np.mean(centered ** 4)) / (m2 ** 2)
                bc = (skew ** 2 + 1.0) / max(kurt, 1.0)
                q10, q90 = float(np.percentile(vals, 10)), float(np.percentile(vals, 90))
                if bc > 0.55 or (q90 - q10) > 1.2:
                    suggestions.append({
                        "kind": "branch_ambiguity",
                        "param": PARAM_NAMES[j],
                        "z_mean": round(float(zm[j]), 3),
                        "z_sd": round(sd_j, 3),
                        "bimodality_coeff": round(bc, 3),
                        "p10_p90_sigma": [round(q10, 3), round(q90, 3)],
                        "action_hint": f"Acquire multi-lens Bragg or deflected probe exciting {el} to split branch modes.",
                    })


    offsets = []
    for j in np.where(free)[0]:
        snr = abs(float(zm[j])) / max(float(zsd[j]), 0.05)
        if abs(float(zm[j])) >= 0.5 and snr >= 2.0:
            phys_delta = float(zm[j]) * float(PRIOR_SIGMA_52[j])
            offsets.append((abs(float(zm[j])), j, phys_delta, snr))
    offsets.sort(reverse=True)
    for _, j, phys_delta, snr in offsets[:top_k]:
        suggestions.append({
            "kind": "detected_offset",
            "param": PARAM_NAMES[j],
            "z_mean": round(float(zm[j]), 3),
            "z_sd": round(float(zsd[j]), 3),
            "phys_delta": round(phys_delta, 6),
            "snr": round(snr, 2),
        })


    unc = sorted([(float(zsd[j]), j) for j in np.where(free)[0]], reverse=True)
    for sd_v, j in unc[:min(4, top_k)]:
        suggestions.append({
            "kind": "high_uncertainty",
            "param": PARAM_NAMES[j],
            "z_mean": round(float(zm[j]), 3),
            "z_sd": round(sd_v, 3),
            "action_hint": f"Probe {PARAM_NAMES[j].split('.')[0]} to contract uncertainty.",
        })

    return suggestions


def posterior_weights(
    samples: np.ndarray, known_mask: np.ndarray,
) -> tuple[np.ndarray, float, bool]:
    samples = np.asarray(samples, dtype=np.float64)
    if not len(samples) or not np.isfinite(samples).all():
        raise ValueError("Expected finite, non-empty neural posterior samples")
    free = ~np.asarray(known_mask, dtype=bool)
    in_support = ((samples[:, free] >= LO_Z_ORACLE[free])
                  & (samples[:, free] <= HI_Z_ORACLE[free])).all(axis=1)
    ess = 0.0
    if in_support.any():
        w = oracle_importance_weights(samples, known_mask)
        ess = float(1.0 / np.sum(w ** 2))
        if ess >= max(8.0, 0.05 * len(samples)):
            return w, ess, False
    return np.full(len(samples), 1.0 / len(samples)), ess, True


class NeuralEyes:
    """High-level inference wrapper for Tool 2 (`neural_eyes`)."""

    physical_level: str | None = None

    def __init__(self, checkpoint_path: str | Path, device: str | None = None):
        self.checkpoint_path = Path(checkpoint_path)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
        cfg = ckpt.get("model_cfg", {})
        self.model = EMNeuralEyesModel(**cfg).to(self.device)
        self.physical_level = ckpt.get("physical_level")
        self.model.physical_level = self.physical_level
        state = ckpt["ema_state_dict"] if "ema_state_dict" in ckpt else ckpt["model_state_dict"]
        self.model.load_state_dict(state)
        self.model.eval()
        self.ckpt_meta = {k: v for k, v in ckpt.items() if k not in ("model_state_dict", "ema_state_dict", "optimizer")}

    @torch.no_grad()
    def infer(
        self,
        obs_log: ObservationLog,
        n_samples: int = 256,
        n_steps: int = 40,
        reweight_oracle_prior: bool = True,
        seed: int | None = None,
    ) -> BeliefState:
        """Infer calibrated 52D BeliefState from an ObservationLog in ~0.12 s."""
        t0 = time.perf_counter()
        if self.physical_level is not None:
            km, kz = level_known_mask(self.physical_level)
            if (obs_log.level != self.physical_level
                    or not np.array_equal(obs_log.known_mask, km)
                    or not np.array_equal(obs_log.known_z[km], kz[km])):
                raise ValueError(f"Checkpoint requires the {self.physical_level} physical level")
            reweight_oracle_prior = False
        T = len(obs_log.frames)
        if T == 0:
            belief = physical_prior_belief(obs_log.known_mask, obs_log.known_z)
            belief.source = "neural_eyes_empty"
            return belief
        if seed is not None:
            torch.manual_seed(int(seed))

        narr = obs_log.to_neural_arrays()

        def _t(arr: np.ndarray) -> torch.Tensor:
            return torch.from_numpy(np.ascontiguousarray(arr)).unsqueeze(0).to(self.device)

        frame_mask = torch.ones((1, T), device=self.device, dtype=torch.float32)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
            samples_t = self.model.sample_posterior(
                img64=_t(narr["img_64"]),
                patches16=_t(narr["patches_16"]),
                patch_meta=_t(narr["patch_meta"]),
                lens_cmd=_t(narr["lens_cmd"]),
                defl_cmd=_t(narr["defl_cmd"]),
                specimen=_t(narr["specimen"]),
                pub_approach_dir=_t(narr["pub_approach_dir"]),
                rel_log_curr=_t(narr["rel_log_curr"]),
                has_curr=_t(narr["has_curr"]),
                frame_mask=frame_mask,
                known_mask=_t(narr["known_mask"]),
                known_z=_t(narr["known_z"]),
                n_samples=n_samples,
                n_steps=n_steps,
            )

        samples = samples_t[0].float().cpu().numpy().astype(np.float64)
        km = np.asarray(obs_log.known_mask, dtype=bool)
        kz = np.asarray(obs_log.known_z, dtype=np.float64)
        free = ~km


        ess = float(n_samples)
        fallback = False
        if reweight_oracle_prior and np.any(free):
            w, ess, fallback = posterior_weights(samples, km)
        else:
            w = np.full(n_samples, 1.0 / n_samples)
        z_mean = w @ samples
        diff = samples - z_mean[None, :]
        cov_z = (diff * w[:, None]).T @ diff
        z_sd = np.sqrt(np.maximum(np.diag(cov_z), 0.0))
        samples_out = samples
        if reweight_oracle_prior and np.any(free) and not fallback:
            rng = np.random.default_rng(seed if seed is not None else 0)
            cdf = np.cumsum(w)
            cdf[-1] = 1.0
            u = (np.arange(n_samples) + rng.random()) / float(n_samples)
            samples_out = samples[np.searchsorted(cdf, u, side="right")]


        z_mean[km] = kz[km]
        z_sd[km] = 0.0
        samples_out[:, km] = kz[None, km]
        cov_z[km, :] = 0.0
        cov_z[:, km] = 0.0

        elapsed = time.perf_counter() - t0
        belief = BeliefState(
            z_mean=z_mean,
            z_sd=z_sd,
            samples=samples_out,
            cov_z=cov_z,
            source="neural_eyes_v2",
            metadata={
                "infer_seconds": round(elapsed, 4),
                "n_frames": T,
                "n_samples": n_samples,
                "reweight_oracle_prior": reweight_oracle_prior,
                "physical_level": self.physical_level,
                "importance_ess": round(ess, 1),
                "importance_fallback": fallback,
                "checkpoint": str(self.checkpoint_path.name),
            },
        )
        belief.adjustments = suggest_adjustments(belief, known_mask=km)
        return belief
