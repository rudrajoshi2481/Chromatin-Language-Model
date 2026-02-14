"""
Hi-C Foundation Model - Multi-Task Multi-Modal Architecture
==============================================================
Inspired by scFoundation (xTrimoGene) principles:
  - Attention-weighted lookup table for continuous value embedding
  - Asymmetric encoder (visible only) / decoder (all positions)
  - Read-depth-aware indicators (S, T total counts)

Inputs:  contact_matrix + cell_line_id + distance + DNA_sequence + gene_features
Outputs: reconstructed contacts, enhanced contacts (4K), cell-type logits,
         latent z, seq→contact prediction

Architecture:
  1. scFoundation-style value embedding (attention over lookup table)
  2. DNA sequence encoder (k-mer embedding + 1D CNN)
  3. Gene annotation encoder (MLP)
  4. Cell-line embedding
  5. Multi-scale wavelet decomposition (3 levels)
  6. Multi-modal fusion layer
  7. Asymmetric Encoder (unmasked bins only)
  8. Decoder (encoder output + [MASK] tokens → full sequence)
  9. Latent bottleneck (VAE: mu, logvar → z)
  10. Task heads:
      a. Contact reconstruction (MLM)
      b. Enhancement (multi-scale wavelet reconstruct, 4K capable)
      c. Cell-type classification
      d. Sequence → Contact prediction
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional

from utils import MultiScaleWavelet, MultiScaleWaveletReconstruct


# ---------------------------------------------------------------------------
# scFoundation-style Continuous Value Embedding
# ---------------------------------------------------------------------------

class ScFoundationValueEmbedding(nn.Module):
    """
    scFoundation-style embedding: continuous scalar → attention-weighted
    combination of learnable lookup table vectors.

    For each bin's contact row (W floats), project to attention scores
    over a lookup table of b tokens, then weighted-sum the table.
    """

    def __init__(self, input_dim: int, d_model: int, num_tokens: int = 100):
        super().__init__()
        self.num_tokens = num_tokens
        self.d_model = d_model
        # Lookup table T ∈ R^{b × d}
        self.lookup = nn.Parameter(torch.randn(num_tokens, d_model) * 0.02)
        # v1 = leakyReLU(x · w1)
        self.w1 = nn.Linear(input_dim, num_tokens)
        # v2 = v1 · w2 + α · v1
        self.w2 = nn.Linear(num_tokens, num_tokens)
        self.alpha = nn.Parameter(torch.tensor(0.1))
        # Zero embedding (for fully masked bins)
        self.zero_embed = nn.Parameter(torch.randn(d_model) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, W, input_dim) → (B, W, d_model)"""
        # Check if bin is all-zero (masked)
        is_zero = (x.abs().sum(dim=-1, keepdim=True) < 1e-6)  # (B, W, 1)

        v1 = F.leaky_relu(self.w1(x))                         # (B, W, b)
        v2 = self.w2(v1) + self.alpha * v1                    # (B, W, b)
        v3 = F.softmax(v2, dim=-1)                             # (B, W, b)
        emb = torch.matmul(v3, self.lookup)                    # (B, W, d)

        # Replace zero-bin embeddings
        emb = torch.where(is_zero, self.zero_embed.unsqueeze(0).unsqueeze(0), emb)
        return emb


# ---------------------------------------------------------------------------
# DNA Sequence Encoder
# ---------------------------------------------------------------------------

class SequenceEncoder(nn.Module):
    """
    Encode DNA k-mer tokens per bin into a fixed-dim embedding.
    Architecture: Embedding → 1D Conv → Pool → Linear
    """

    def __init__(self, vocab_size: int = 4097, embed_dim: int = 64,
                 conv_channels: int = 64, output_dim: int = 128):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=4096)
        self.conv = nn.Sequential(
            nn.Conv1d(embed_dim, conv_channels, kernel_size=7, padding=3),
            nn.GELU(),
            nn.Conv1d(conv_channels, conv_channels, kernel_size=5, padding=2),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.proj = nn.Linear(conv_channels, output_dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """
        tokens: (B, W, seq_len) int64 k-mer token IDs
        Returns: (B, W, output_dim)
        """
        B, W, S = tokens.shape
        tokens_flat = tokens.reshape(B * W, S)                # (B*W, S)
        emb = self.embed(tokens_flat)                          # (B*W, S, embed_dim)
        emb = emb.transpose(1, 2)                             # (B*W, embed_dim, S)
        conv_out = self.conv(emb).squeeze(-1)                  # (B*W, conv_channels)
        out = self.proj(conv_out)                              # (B*W, output_dim)
        return out.reshape(B, W, -1)


# ---------------------------------------------------------------------------
# Wavelet-Enhanced DNA Sequence Encoder (Hyena-inspired long convolutions)
# ---------------------------------------------------------------------------

class WaveletSequenceEncoder(nn.Module):
    """
    Hyena-inspired DNA sequence encoder: instead of just short 1D convolutions,
    apply learnable wavelet-like multi-scale long convolutions to capture both
    local motifs (short k-mers) and long-range regulatory patterns.

    Architecture: Embedding → Multi-scale 1D wavelet conv → Gated fusion → Pool → Linear

    The key insight from Hyena (Poli et al., 2023): long convolutions with
    learnable filters can capture long-range dependencies in O(N log N).
    We adapt this for DNA by using wavelet-initialized filters at 3 scales.
    """

    def __init__(self, vocab_size: int = 4097, embed_dim: int = 64,
                 conv_channels: int = 64, output_dim: int = 128,
                 num_scales: int = 3):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=4096)
        self.num_scales = num_scales

        # Multi-scale 1D convolutions (Hyena-inspired long filters)
        # Scale 0: local motifs (kernel=7), Scale 1: medium (kernel=15), Scale 2: long-range (kernel=31)
        self.scale_convs = nn.ModuleList()
        self.scale_gates = nn.ModuleList()
        for i in range(num_scales):
            k = 7 * (2 ** i)  # 7, 14, 28
            k = k if k % 2 == 1 else k + 1  # ensure odd: 7, 15, 29
            self.scale_convs.append(nn.Sequential(
                nn.Conv1d(embed_dim, conv_channels, kernel_size=k, padding=k // 2,
                          groups=min(embed_dim, conv_channels)),  # depthwise for efficiency
                nn.GELU(),
            ))
            # Learnable gate per scale (data-dependent mixing)
            self.scale_gates.append(nn.Sequential(
                nn.Conv1d(embed_dim, conv_channels, kernel_size=1),
                nn.Sigmoid(),
            ))

        # Fuse multi-scale features
        self.fusion = nn.Sequential(
            nn.Conv1d(conv_channels * num_scales, conv_channels, kernel_size=1),
            nn.GELU(),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.proj = nn.Linear(conv_channels, output_dim)

        self._init_wavelet_filters()

    def _init_wavelet_filters(self):
        """Initialize conv filters with wavelet-like patterns (Haar basis)."""
        for i, conv_seq in enumerate(self.scale_convs):
            conv = conv_seq[0]  # the Conv1d layer
            k = conv.kernel_size[0]
            # Initialize with Haar-like wavelet: low-pass averaging
            with torch.no_grad():
                half = k // 2
                for g in range(conv.weight.shape[0]):
                    conv.weight.data[g] = 0
                    c_in = g % conv.weight.shape[1]
                    # Smooth Gaussian-like initialization
                    x = torch.linspace(-2, 2, k)
                    conv.weight.data[g, c_in] = torch.exp(-x ** 2 / (0.5 * (i + 1)))
                    conv.weight.data[g, c_in] /= conv.weight.data[g, c_in].sum() + 1e-8

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """
        tokens: (B, W, seq_len) int64 k-mer token IDs
        Returns: (B, W, output_dim)
        """
        B, W, S = tokens.shape
        tokens_flat = tokens.reshape(B * W, S)                # (B*W, S)
        emb = self.embed(tokens_flat)                          # (B*W, S, embed_dim)
        emb_t = emb.transpose(1, 2)                           # (B*W, embed_dim, S)

        # Multi-scale wavelet convolutions with gating
        scale_outs = []
        for conv, gate in zip(self.scale_convs, self.scale_gates):
            h = conv(emb_t)                                    # (B*W, C, S)
            g = gate(emb_t)                                    # (B*W, C, S)
            scale_outs.append(h * g)                           # gated output

        # Fuse scales
        multi = torch.cat(scale_outs, dim=1)                   # (B*W, C*num_scales, S)
        fused = self.fusion(multi)                             # (B*W, C, S)
        pooled = self.pool(fused).squeeze(-1)                  # (B*W, C)
        out = self.proj(pooled)                                # (B*W, output_dim)
        return out.reshape(B, W, -1)


# ---------------------------------------------------------------------------
# Hybrid Conv2d Refinement Head
# ---------------------------------------------------------------------------

class ContactRefineHead(nn.Module):
    """
    Small Conv2d stack that refines the MLP reconstruction output.
    Takes the rough per-pixel MLP prediction and applies spatial convolutions
    to enforce local coherence — the key missing ingredient for sharp outputs.

    This is a residual refinement: output = MLP_pred + refine(MLP_pred)
    so it can only help, never hurt (initialized near zero).
    """

    def __init__(self, hidden_channels: int = 16):
        super().__init__()
        self.refine = nn.Sequential(
            nn.Conv2d(1, hidden_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_channels, 1, kernel_size=3, padding=1),
        )
        # Initialize last conv near zero so refinement starts as identity
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, W, W) — raw MLP reconstruction output
        Returns: (B, W, W) — refined output with spatial coherence
        """
        x_2d = x.unsqueeze(1)                                 # (B, 1, W, W)
        residual = self.refine(x_2d).squeeze(1)                # (B, W, W)
        refined = x + residual                                 # residual connection
        refined = F.softplus(refined)                          # ensure non-negative
        refined = (refined + refined.transpose(1, 2)) / 2.0   # enforce symmetry
        return refined


# ---------------------------------------------------------------------------
# Gene Annotation Encoder
# ---------------------------------------------------------------------------

class GeneEncoder(nn.Module):
    """Encode per-bin gene features into embeddings."""

    def __init__(self, feature_dim: int = 4, embed_dim: int = 32,
                 output_dim: int = 128):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(feature_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, output_dim),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """features: (B, W, feature_dim) → (B, W, output_dim)"""
        return self.mlp(features)


# ---------------------------------------------------------------------------
# Latent Bottleneck (VAE)
# ---------------------------------------------------------------------------

class LatentBottleneck(nn.Module):
    def __init__(self, d_model: int, latent_dim: int):
        super().__init__()
        self.to_mu = nn.Linear(d_model, latent_dim)
        self.to_logvar = nn.Linear(d_model, latent_dim)
        self.from_z = nn.Linear(latent_dim, d_model)

    def forward(self, h: torch.Tensor):
        mu = self.to_mu(h)
        logvar = self.to_logvar(h)
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            z = mu + eps * std
        else:
            z = mu
        h_recon = self.from_z(z)
        return z, mu, logvar, h_recon


# ---------------------------------------------------------------------------
# Main Model
# ---------------------------------------------------------------------------

class HiCFoundationModel(nn.Module):
    """
    Multi-task multi-modal Hi-C foundation model.
    """

    def __init__(self, d_model: int = 128, nhead: int = 8,
                 num_encoder_layers: int = 4, num_decoder_layers: int = 2,
                 dim_feedforward: int = 512, dropout: float = 0.1,
                 max_bins: int = 64, num_cell_lines: int = 4,
                 cell_embed_dim: int = 32, latent_dim: int = 64,
                 value_embed_tokens: int = 100,
                 use_wavelet: bool = True, wavelet_channels: int = 4,
                 wavelet_scales: int = 3,
                 use_seq: bool = True, kmer_vocab_size: int = 4097,
                 kmer_embed_dim: int = 64, seq_conv_channels: int = 64,
                 use_genes: bool = True, gene_feature_dim: int = 4,
                 gene_embed_dim: int = 32,
                 use_wavelet_seq: bool = True,
                 use_refine_head: bool = True):
        super().__init__()
        self.d_model = d_model
        self.max_bins = max_bins
        self.use_wavelet = use_wavelet
        self.use_seq = use_seq
        self.use_genes = use_genes
        self.use_wavelet_seq = use_wavelet_seq
        self.use_refine_head = use_refine_head

        # --- scFoundation-style value embedding ---
        self.value_embed = ScFoundationValueEmbedding(
            max_bins, d_model, num_tokens=value_embed_tokens
        )
        self.pos_embed = nn.Embedding(max_bins, d_model)
        self.cell_embed = nn.Embedding(num_cell_lines, cell_embed_dim)
        self.cell_proj = nn.Linear(cell_embed_dim, d_model)
        self.mask_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        # --- RDA total count indicators (scFoundation) ---
        self.rda_source_proj = nn.Linear(1, d_model)
        self.rda_target_proj = nn.Linear(1, d_model)

        # --- DNA Sequence Encoder ---
        if use_seq:
            if use_wavelet_seq:
                self.seq_encoder = WaveletSequenceEncoder(
                    vocab_size=kmer_vocab_size, embed_dim=kmer_embed_dim,
                    conv_channels=seq_conv_channels, output_dim=d_model,
                    num_scales=3
                )
            else:
                self.seq_encoder = SequenceEncoder(
                    vocab_size=kmer_vocab_size, embed_dim=kmer_embed_dim,
                    conv_channels=seq_conv_channels, output_dim=d_model
                )

        # --- Gene Annotation Encoder ---
        if use_genes:
            self.gene_encoder = GeneEncoder(
                feature_dim=gene_feature_dim, embed_dim=gene_embed_dim,
                output_dim=d_model
            )

        # --- Multi-scale Wavelet ---
        if use_wavelet:
            self.wavelet = MultiScaleWavelet(num_scales=wavelet_scales)
            # Per-bin wavelet features: each scale produces 4 channels (1 low + 3 high)
            # We extract row-wise features and pool across columns per bin
            total_wav_feat = wavelet_channels * wavelet_scales  # 4 * 3 = 12
            self.wavelet_proj = nn.Sequential(
                nn.Linear(total_wav_feat, d_model),
                nn.GELU(),
            )

        # --- Multi-modal Fusion ---
        n_streams = 2  # contact + cell
        if use_wavelet: n_streams += 1
        if use_seq: n_streams += 1
        if use_genes: n_streams += 1
        self.fusion = nn.Sequential(
            nn.Linear(d_model * n_streams, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )

        # --- Asymmetric Encoder (scFoundation: visible bins only) ---
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True, activation='gelu',
            norm_first=True,  # Pre-LN (scFoundation: better gradient flow)
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_encoder_layers)

        # --- Decoder (all positions) ---
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True, activation='gelu',
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_decoder_layers)
        self.norm = nn.LayerNorm(d_model)

        # --- Latent bottleneck ---
        self.latent = LatentBottleneck(d_model, latent_dim)

        # --- Task Head 1: Contact reconstruction (MLM) ---
        self.contact_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

        # --- Task Head 1b: Conv2d refinement (sharpens MLP output) ---
        if use_refine_head:
            self.refine_head = ContactRefineHead(hidden_channels=16)

        # --- Task Head 2: Enhancement (multi-scale wavelet, 4K capable) ---
        if use_wavelet:
            self.enhance_head = MultiScaleWaveletReconstruct(
                num_scales=wavelet_scales, base_channels=32, upscale_factor=1
            )

        # --- Task Head 3: Cell-type classification ---
        self.classify_head = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, num_cell_lines),
        )

        # --- Task Head 4: Sequence → Contact prediction ---
        # Uses a dedicated transformer decoder: seq embeddings attend to
        # positional queries via cross-attention, then pairwise contact head
        if use_seq:
            s2c_dec_layer = nn.TransformerDecoderLayer(
                d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
                dropout=dropout, batch_first=True, activation='gelu',
                norm_first=True,
            )
            self.seq2contact_decoder = nn.TransformerDecoder(
                s2c_dec_layer, num_layers=2
            )
            self.seq2contact_head = nn.Sequential(
                nn.Linear(d_model * 2, d_model),
                nn.GELU(),
                nn.Linear(d_model, 1),
            )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

    def forward(self, masked_contact: torch.Tensor,
                mask_labels: torch.Tensor,
                distance: torch.Tensor,
                cell_line_id: torch.Tensor,
                low_res_contact: torch.Tensor = None,
                seq_tokens: torch.Tensor = None,
                gene_features: torch.Tensor = None,
                rda_source_tc: torch.Tensor = None,
                rda_target_tc: torch.Tensor = None) -> dict:
        B, W, _ = masked_contact.shape
        device = masked_contact.device

        # 1. scFoundation-style value embedding
        contact_emb = self.value_embed(masked_contact)         # (B, W, d)

        # 2. Positional embedding
        pos_emb = self.pos_embed(torch.arange(W, device=device))  # (W, d)
        contact_emb = contact_emb + pos_emb.unsqueeze(0)

        # 3. Cell-line embedding (broadcast to all bins)
        cell_emb = self.cell_proj(self.cell_embed(cell_line_id))   # (B, d)
        cell_emb_exp = cell_emb.unsqueeze(1).expand(-1, W, -1)

        # 4. Collect modality streams for fusion
        streams = [contact_emb, cell_emb_exp]

        # 5. Multi-scale wavelet features (per-bin, spatially aware)
        if self.use_wavelet:
            mat_2d = masked_contact.unsqueeze(1)               # (B, 1, W, W)
            wav_out = self.wavelet(mat_2d)                     # dict of lows, highs
            # Extract per-bin features: for each scale, take row-wise pooling
            # so bin i gets the wavelet features from row i of the feature map
            scale_feats = []
            for low, high in zip(wav_out['lows'], wav_out['highs']):
                cat = torch.cat([low, high], dim=1)            # (B, 4, H_s, W_s)
                # Interpolate rows back to W bins, then pool across columns
                if cat.shape[2] != W:
                    cat = F.interpolate(cat, size=(W, cat.shape[3]),
                                        mode='bilinear', align_corners=False)
                per_bin = cat.mean(dim=-1)                     # (B, 4, W) — pool cols
                per_bin = per_bin.transpose(1, 2)              # (B, W, 4)
                scale_feats.append(per_bin)
            wav_feat = torch.cat(scale_feats, dim=-1)          # (B, W, 4*num_scales)
            wav_emb = self.wavelet_proj(wav_feat)              # (B, W, d)
            streams.append(wav_emb)

        # 6. DNA sequence embedding
        if self.use_seq and seq_tokens is not None:
            seq_emb = self.seq_encoder(seq_tokens)             # (B, W, d)
            streams.append(seq_emb)
        elif self.use_seq:
            streams.append(torch.zeros(B, W, self.d_model, device=device))

        # 7. Gene annotation embedding
        if self.use_genes and gene_features is not None:
            gene_emb = self.gene_encoder(gene_features)        # (B, W, d)
            streams.append(gene_emb)
        elif self.use_genes:
            streams.append(torch.zeros(B, W, self.d_model, device=device))

        # 8. Multi-modal fusion
        fused = self.fusion(torch.cat(streams, dim=-1))        # (B, W, d)

        # 9. Asymmetric encoder: only unmasked bins
        visible_mask = (mask_labels < 0.5)
        enc_inputs, enc_pad_mask = self._gather_visible(fused, visible_mask)

        # Add RDA indicators as extra tokens (scFoundation principle)
        if rda_source_tc is not None and rda_target_tc is not None:
            s_tok = self.rda_source_proj(rda_source_tc.unsqueeze(-1)).unsqueeze(1)
            t_tok = self.rda_target_proj(rda_target_tc.unsqueeze(-1)).unsqueeze(1)
            enc_inputs = torch.cat([s_tok, t_tok, enc_inputs], dim=1)
            rda_pad = torch.zeros(B, 2, dtype=torch.bool, device=device)
            enc_pad_mask = torch.cat([rda_pad, enc_pad_mask], dim=1)

        enc_out = self.encoder(enc_inputs, src_key_padding_mask=enc_pad_mask)

        # Strip RDA tokens from encoder output before passing to decoder
        if rda_source_tc is not None and rda_target_tc is not None:
            enc_out_for_dec = enc_out[:, 2:]
            enc_pad_for_dec = enc_pad_mask[:, 2:]
        else:
            enc_out_for_dec = enc_out
            enc_pad_for_dec = enc_pad_mask

        # 10. Decoder: all positions
        dec_input = self._build_decoder_input(
            enc_out_for_dec, visible_mask, pos_emb, B, W, device
        )
        dec_out = self.decoder(dec_input, enc_out_for_dec,
                               memory_key_padding_mask=enc_pad_for_dec)
        dec_out = self.norm(dec_out)                           # (B, W, d)

        # 11. Latent bottleneck
        pooled = dec_out.mean(dim=1)                           # (B, d)
        z, mu, logvar, h_recon = self.latent(pooled)

        # 12a. Contact reconstruction head (MLM) + optional refinement
        if self.use_refine_head:
            pred_contact = self._reconstruct_contacts(dec_out, apply_activation=False)
            pred_contact = self.refine_head(pred_contact)
        else:
            pred_contact = self._reconstruct_contacts(dec_out)

        # 12b. Enhancement head (multi-scale wavelet)
        enhanced = None
        if self.use_wavelet and low_res_contact is not None:
            lr_2d = low_res_contact.unsqueeze(1)
            lr_wav = self.wavelet(lr_2d)
            enhanced = self.enhance_head(lr_wav['lows'], lr_wav['highs'])
            enhanced = F.softplus(enhanced.squeeze(1))
            if enhanced.shape[-1] != W:
                enhanced = F.interpolate(
                    enhanced.unsqueeze(1), size=(W, W), mode='bilinear',
                    align_corners=False
                ).squeeze(1)
            enhanced = (enhanced + enhanced.transpose(1, 2)) / 2.0

        # 12c. Cell-type classification
        cell_logits = self.classify_head(z)

        # 12d. Sequence → Contact prediction (cross-attention decoder)
        seq2contact = None
        if self.use_seq and seq_tokens is not None:
            seq_emb_for_pred = self.seq_encoder(seq_tokens)    # (B, W, d)
            # Positional queries attend to sequence memory via cross-attention
            s2c_query = pos_emb.unsqueeze(0).expand(B, -1, -1)  # (B, W, d)
            s2c_out = self.seq2contact_decoder(s2c_query, seq_emb_for_pred)  # (B, W, d)
            # Pairwise contact prediction (same as MLM head)
            s2c_i = s2c_out.unsqueeze(2).expand(-1, -1, W, -1)
            s2c_j = s2c_out.unsqueeze(1).expand(-1, W, -1, -1)
            s2c_pairs = torch.cat([s2c_i, s2c_j], dim=-1)
            seq2contact = self.seq2contact_head(s2c_pairs).squeeze(-1)
            seq2contact = (seq2contact + seq2contact.transpose(1, 2)) / 2.0
            seq2contact = F.softplus(seq2contact)

        return {
            'pred_contact': pred_contact,
            'enhanced': enhanced,
            'cell_logits': cell_logits,
            'z': z,
            'mu': mu,
            'logvar': logvar,
            'dec_out': dec_out,
            'seq2contact': seq2contact,
        }

    def _gather_visible(self, embeds, visible_mask):
        B, W, D = embeds.shape
        max_vis = max(int(visible_mask.sum(dim=1).max().item()), 1)
        gathered = torch.zeros(B, max_vis, D, device=embeds.device)
        pad_mask = torch.ones(B, max_vis, dtype=torch.bool, device=embeds.device)
        for b in range(B):
            vis_idx = visible_mask[b].nonzero(as_tuple=True)[0]
            n = len(vis_idx)
            gathered[b, :n] = embeds[b, vis_idx]
            pad_mask[b, :n] = False
        return gathered, pad_mask

    def _build_decoder_input(self, enc_out, visible_mask, pos_emb, B, W, device):
        dec_input = self.mask_token.expand(B, W, -1).clone()
        dec_input = dec_input + pos_emb.unsqueeze(0)
        for b in range(B):
            vis_idx = visible_mask[b].nonzero(as_tuple=True)[0]
            n = len(vis_idx)
            dec_input[b, vis_idx] = enc_out[b, :n]
        return dec_input

    def _reconstruct_contacts(self, z, apply_activation=True):
        B, W, D = z.shape
        z_i = z.unsqueeze(2).expand(-1, -1, W, -1)
        z_j = z.unsqueeze(1).expand(-1, W, -1, -1)
        pairs = torch.cat([z_i, z_j], dim=-1)
        out = self.contact_head(pairs).squeeze(-1)
        out = (out + out.transpose(1, 2)) / 2.0
        if apply_activation:
            out = F.softplus(out)
        return out

    def get_latent(self, contact, distance, cell_line_id,
                   seq_tokens=None, gene_features=None):
        B, W, _ = contact.shape
        device = contact.device
        mask_labels = torch.zeros(B, W, device=device)
        out = self.forward(contact, mask_labels, distance, cell_line_id,
                          seq_tokens=seq_tokens, gene_features=gene_features)
        return out['z'], out['mu']

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_model(cfg) -> HiCFoundationModel:
    return HiCFoundationModel(
        d_model=cfg.d_model,
        nhead=cfg.nhead,
        num_encoder_layers=cfg.num_encoder_layers,
        num_decoder_layers=cfg.num_decoder_layers,
        dim_feedforward=cfg.dim_feedforward,
        dropout=cfg.dropout,
        max_bins=cfg.max_bins,
        num_cell_lines=cfg.num_cell_lines,
        cell_embed_dim=cfg.cell_embed_dim,
        latent_dim=cfg.latent_dim,
        value_embed_tokens=cfg.value_embed_tokens,
        use_wavelet=cfg.use_wavelet,
        wavelet_channels=cfg.wavelet_channels,
        wavelet_scales=cfg.wavelet_scales,
        use_seq=cfg.use_seq,
        kmer_vocab_size=cfg.kmer_vocab_size,
        kmer_embed_dim=cfg.kmer_embed_dim,
        seq_conv_channels=cfg.seq_conv_channels,
        use_genes=cfg.use_genes,
        gene_feature_dim=cfg.gene_feature_dim,
        gene_embed_dim=cfg.gene_embed_dim,
        use_wavelet_seq=getattr(cfg, 'use_wavelet_seq', True),
        use_refine_head=getattr(cfg, 'use_refine_head', True),
    )
