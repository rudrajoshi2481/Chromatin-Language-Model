"""
Hi-C Foundation Model v2 - Enhanced Biological Knowledge Space
================================================================
Key changes from v1:
  1. CrossModalAttentionFusion: modalities attend to each other via
     multi-head cross-attention instead of simple concatenation + MLP.
     This lets the model learn "DNA motif X in bin i correlates with
     gene feature Y in bin j" — biological context awareness.
  2. EnhancedGeneEncoder: 12-dim input with deeper MLP + residual.
  3. RegulatoryHead: new task predicting per-bin regulatory elements
     (promoter, enhancer, exon, intron, intergenic).
  4. All v1 components preserved — can load v1 weights for shared layers.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import MultiScaleWavelet, MultiScaleWaveletReconstruct


# ---------------------------------------------------------------------------
# v1 components (unchanged, copied for isolation)
# ---------------------------------------------------------------------------

class ScFoundationValueEmbedding(nn.Module):
    """scFoundation-style: continuous scalar → attention-weighted lookup table."""

    def __init__(self, input_dim: int, d_model: int, num_tokens: int = 100):
        super().__init__()
        self.num_tokens = num_tokens
        self.d_model = d_model
        self.lookup = nn.Parameter(torch.randn(num_tokens, d_model) * 0.02)
        self.w1 = nn.Linear(input_dim, num_tokens)
        self.w2 = nn.Linear(num_tokens, num_tokens)
        self.alpha = nn.Parameter(torch.tensor(0.1))
        self.zero_embed = nn.Parameter(torch.randn(d_model) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        is_zero = (x.abs().sum(dim=-1, keepdim=True) < 1e-6)
        v1 = F.leaky_relu(self.w1(x))
        v2 = self.w2(v1) + self.alpha * v1
        v3 = F.softmax(v2, dim=-1)
        emb = torch.matmul(v3, self.lookup)
        emb = torch.where(is_zero, self.zero_embed.unsqueeze(0).unsqueeze(0), emb)
        return emb


class WaveletSequenceEncoder(nn.Module):
    """Hyena-inspired multi-scale wavelet DNA encoder."""

    def __init__(self, vocab_size: int = 4097, embed_dim: int = 64,
                 conv_channels: int = 64, output_dim: int = 128,
                 num_scales: int = 3):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=4096)
        self.num_scales = num_scales

        self.scale_convs = nn.ModuleList()
        self.scale_gates = nn.ModuleList()
        for i in range(num_scales):
            k = 7 * (2 ** i)
            k = k if k % 2 == 1 else k + 1
            self.scale_convs.append(nn.Sequential(
                nn.Conv1d(embed_dim, conv_channels, kernel_size=k, padding=k // 2,
                          groups=min(embed_dim, conv_channels)),
                nn.GELU(),
            ))
            self.scale_gates.append(nn.Sequential(
                nn.Conv1d(embed_dim, conv_channels, kernel_size=1),
                nn.Sigmoid(),
            ))

        self.fusion = nn.Sequential(
            nn.Conv1d(conv_channels * num_scales, conv_channels, kernel_size=1),
            nn.GELU(),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.proj = nn.Linear(conv_channels, output_dim)
        self._init_wavelet_filters()

    def _init_wavelet_filters(self):
        for i, conv_seq in enumerate(self.scale_convs):
            conv = conv_seq[0]
            k = conv.kernel_size[0]
            with torch.no_grad():
                for g in range(conv.weight.shape[0]):
                    conv.weight.data[g] = 0
                    c_in = g % conv.weight.shape[1]
                    x = torch.linspace(-2, 2, k)
                    conv.weight.data[g, c_in] = torch.exp(-x ** 2 / (0.5 * (i + 1)))
                    conv.weight.data[g, c_in] /= conv.weight.data[g, c_in].sum() + 1e-8

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        B, W, S = tokens.shape
        tokens_flat = tokens.reshape(B * W, S)
        emb = self.embed(tokens_flat)
        emb_t = emb.transpose(1, 2)
        scale_outs = []
        for conv, gate in zip(self.scale_convs, self.scale_gates):
            h = conv(emb_t)
            g = gate(emb_t)
            scale_outs.append(h * g)
        multi = torch.cat(scale_outs, dim=1)
        fused = self.fusion(multi)
        pooled = self.pool(fused).squeeze(-1)
        out = self.proj(pooled)
        return out.reshape(B, W, -1)


class SequenceEncoder(nn.Module):
    """Simple CNN DNA encoder (fallback if wavelet_seq disabled)."""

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
        B, W, S = tokens.shape
        tokens_flat = tokens.reshape(B * W, S)
        emb = self.embed(tokens_flat)
        emb = emb.transpose(1, 2)
        conv_out = self.conv(emb).squeeze(-1)
        out = self.proj(conv_out)
        return out.reshape(B, W, -1)


class ContactRefineHead(nn.Module):
    """Conv2d refinement with distance channel — uses clamp instead of sigmoid
    to preserve sharp TAD boundaries."""

    def __init__(self, hidden_channels: int = 32):
        super().__init__()
        C = hidden_channels
        # Encoder path: local + dilated for multi-scale
        self.conv1 = nn.Sequential(nn.Conv2d(2, C, 3, padding=1), nn.GELU())
        self.conv2 = nn.Sequential(nn.Conv2d(C, C, 3, padding=1), nn.GELU())
        self.conv3 = nn.Sequential(nn.Conv2d(C, C, 3, padding=2, dilation=2), nn.GELU())
        self.conv4 = nn.Sequential(nn.Conv2d(C, C, 3, padding=4, dilation=4), nn.GELU())
        # Merge multi-scale features + skip
        self.merge = nn.Sequential(
            nn.Conv2d(C * 3, C, 1), nn.GELU(),
            nn.Conv2d(C, 1, 1),
        )
        nn.init.zeros_(self.merge[-1].weight)
        nn.init.zeros_(self.merge[-1].bias)

    def forward(self, x: torch.Tensor, distance: torch.Tensor = None) -> torch.Tensor:
        x_2d = x.unsqueeze(1)  # (B, 1, W, W)
        if distance is not None:
            d = distance.unsqueeze(1).float()
            d = d / (d.max() + 1e-8)
            inp = torch.cat([x_2d, d], dim=1)  # (B, 2, W, W)
        else:
            inp = torch.cat([x_2d, torch.zeros_like(x_2d)], dim=1)
        h1 = self.conv1(inp)
        h2 = self.conv2(h1)
        h3 = self.conv3(h2)
        h4 = self.conv4(h2)  # parallel dilated branch
        multi = torch.cat([h2, h3, h4], dim=1)  # (B, 3C, W, W)
        residual = self.merge(multi).squeeze(1)
        refined = x + residual
        refined = refined.clamp(0, 1)  # hard clamp preserves sharp edges
        refined = (refined + refined.transpose(1, 2)) / 2.0
        return refined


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
# v2 NEW: Enhanced Gene Encoder (12-dim input, deeper)
# ---------------------------------------------------------------------------

class EnhancedGeneEncoder(nn.Module):
    """
    Encode 12-dim per-bin gene features into embeddings.
    Deeper than v1 (2-layer MLP → 3-layer with residual + LayerNorm).
    The extra depth helps the model learn non-linear relationships between
    gene features (e.g., promoter overlap + high gene density → active region).
    """

    def __init__(self, feature_dim: int = 12, embed_dim: int = 64,
                 output_dim: int = 128):
        super().__init__()
        self.proj_in = nn.Linear(feature_dim, embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Linear(embed_dim * 2, embed_dim),
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.proj_out = nn.Linear(embed_dim, output_dim)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """features: (B, W, feature_dim) → (B, W, output_dim)"""
        h = self.proj_in(features)
        h = h + self.mlp(h)  # residual
        h = self.norm(h)
        return self.proj_out(h)


# ---------------------------------------------------------------------------
# v2 NEW: Cross-Modal Attention Fusion
# ---------------------------------------------------------------------------

class CrossModalAttentionFusion(nn.Module):
    """
    Replace v1's simple concat+MLP fusion with cross-modal attention.

    Each modality stream (contact, cell, wavelet, seq, gene) attends to all
    other streams via multi-head attention. This lets the model learn:
      - "DNA motif at bin i → expect high contact with bin j (which has promoter)"
      - "Gene-dense region + specific cell line → particular contact pattern"
      - "Wavelet high-freq features + exon overlap → sharp TAD boundary"

    Architecture:
      1. Project each stream to d_model
      2. Concatenate all streams along a "modality" dimension
      3. Run self-attention across modalities (per bin position)
      4. Pool back to single d_model vector per bin
    """

    def __init__(self, d_model: int, n_streams: int, nhead: int = 4,
                 num_layers: int = 1, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.n_streams = n_streams

        # Per-stream type embeddings (like token type embeddings in BERT)
        self.stream_type_embed = nn.Embedding(n_streams, d_model)

        # Cross-modal self-attention (operates across modality dimension)
        attn_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=dropout, batch_first=True, activation='gelu',
            norm_first=True,
        )
        self.cross_attn = nn.TransformerEncoder(attn_layer, num_layers=num_layers)

        # Output projection: pool across modalities → single vector per bin
        self.output_proj = nn.Sequential(
            nn.Linear(d_model * n_streams, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )

    def forward(self, streams: List[torch.Tensor]) -> torch.Tensor:
        """
        streams: list of (B, W, d_model) tensors, one per modality
        Returns: (B, W, d_model) fused representation
        """
        B, W, D = streams[0].shape
        n = len(streams)

        # Add modality type embeddings
        type_ids = torch.arange(n, device=streams[0].device)
        type_embs = self.stream_type_embed(type_ids)  # (n, d)

        # Stack streams: (B, W, n_streams, d_model)
        stacked = torch.stack(streams, dim=2)
        stacked = stacked + type_embs.unsqueeze(0).unsqueeze(0)

        # Reshape for attention: treat each bin position independently
        # (B*W, n_streams, d_model)
        flat = stacked.reshape(B * W, n, D)

        # Cross-modal self-attention
        attended = self.cross_attn(flat)  # (B*W, n_streams, d_model)

        # Pool: concatenate all modality outputs and project
        pooled = attended.reshape(B * W, n * D)
        out = self.output_proj(pooled)  # (B*W, d_model)

        return out.reshape(B, W, D)


# ---------------------------------------------------------------------------
# v2 NEW: Regulatory Element Prediction Head
# ---------------------------------------------------------------------------

class RegulatoryHead(nn.Module):
    """
    Predict per-bin regulatory element labels from decoder output.
    Multi-label binary classification: [promoter, enhancer, exon, intron, intergenic]

    This head learns to associate the fused multi-modal representation
    with biological function — the key "knowledge space" connection.
    """

    def __init__(self, d_model: int, num_classes: int = 5):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, dec_out: torch.Tensor) -> torch.Tensor:
        """
        dec_out: (B, W, d_model) — decoder output per bin
        Returns: (B, W, num_classes) — logits per bin per class
        """
        return self.head(dec_out)


# ---------------------------------------------------------------------------
# v2 Main Model
# ---------------------------------------------------------------------------

class HiCFoundationModelV2(nn.Module):
    """
    Multi-task multi-modal Hi-C foundation model v2.

    Key difference from v1: CrossModalAttentionFusion replaces concat+MLP,
    EnhancedGeneEncoder handles 12-dim features, and RegulatoryHead adds
    a new biological prediction task.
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
                 use_genes: bool = True, gene_feature_dim: int = 12,
                 gene_embed_dim: int = 64,
                 use_wavelet_seq: bool = True,
                 use_refine_head: bool = True,
                 # v2 new params
                 use_cross_modal_attention: bool = True,
                 cross_modal_heads: int = 4,
                 cross_modal_layers: int = 1,
                 use_regulatory_head: bool = True,
                 regulatory_classes: int = 5):
        super().__init__()
        self.d_model = d_model
        self.max_bins = max_bins
        self.use_wavelet = use_wavelet
        self.use_seq = use_seq
        self.use_genes = use_genes
        self.use_wavelet_seq = use_wavelet_seq
        self.use_refine_head = use_refine_head
        self.use_cross_modal = use_cross_modal_attention
        self.use_regulatory = use_regulatory_head

        # --- scFoundation-style value embedding ---
        self.value_embed = ScFoundationValueEmbedding(
            max_bins, d_model, num_tokens=value_embed_tokens)
        self.pos_embed = nn.Embedding(max_bins, d_model)
        self.cell_embed = nn.Embedding(num_cell_lines, cell_embed_dim)
        self.cell_proj = nn.Linear(cell_embed_dim, d_model)
        self.mask_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        # --- RDA indicators ---
        self.rda_source_proj = nn.Linear(1, d_model)
        self.rda_target_proj = nn.Linear(1, d_model)

        # --- DNA Sequence Encoder ---
        if use_seq:
            if use_wavelet_seq:
                self.seq_encoder = WaveletSequenceEncoder(
                    vocab_size=kmer_vocab_size, embed_dim=kmer_embed_dim,
                    conv_channels=seq_conv_channels, output_dim=d_model,
                    num_scales=3)
            else:
                self.seq_encoder = SequenceEncoder(
                    vocab_size=kmer_vocab_size, embed_dim=kmer_embed_dim,
                    conv_channels=seq_conv_channels, output_dim=d_model)

        # --- Gene Annotation Encoder (v2: enhanced 12-dim) ---
        if use_genes:
            self.gene_encoder = EnhancedGeneEncoder(
                feature_dim=gene_feature_dim, embed_dim=gene_embed_dim,
                output_dim=d_model)

        # --- Multi-scale Wavelet ---
        if use_wavelet:
            self.wavelet = MultiScaleWavelet(num_scales=wavelet_scales)
            total_wav_feat = wavelet_channels * wavelet_scales
            self.wavelet_proj = nn.Sequential(
                nn.Linear(total_wav_feat, d_model),
                nn.GELU(),
            )

        # --- Multi-modal Fusion (v2: cross-attention or v1-style concat) ---
        n_streams = 2  # contact + cell
        if use_wavelet: n_streams += 1
        if use_seq: n_streams += 1
        if use_genes: n_streams += 1

        if use_cross_modal_attention:
            self.fusion = CrossModalAttentionFusion(
                d_model=d_model, n_streams=n_streams,
                nhead=cross_modal_heads, num_layers=cross_modal_layers,
                dropout=dropout)
        else:
            # Fallback to v1-style concat + MLP
            self.fusion = nn.Sequential(
                nn.Linear(d_model * n_streams, d_model),
                nn.GELU(),
                nn.LayerNorm(d_model),
            )

        # --- Asymmetric Encoder ---
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True, activation='gelu',
            norm_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_encoder_layers)

        # --- Decoder ---
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True, activation='gelu',
            norm_first=True)
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_decoder_layers)
        self.norm = nn.LayerNorm(d_model)

        # --- Latent bottleneck ---
        self.latent = LatentBottleneck(d_model, latent_dim)

        # --- Task Head 1: Contact reconstruction (MLM) ---
        # Input: pair embeddings (d_model*2) + distance feature (1)
        self.contact_head = nn.Sequential(
            nn.Linear(d_model * 2 + 1, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        if use_refine_head:
            self.refine_head = ContactRefineHead(hidden_channels=32)

        # --- Task Head 2: Enhancement ---
        if use_wavelet:
            self.enhance_head = MultiScaleWaveletReconstruct(
                num_scales=wavelet_scales, base_channels=32, upscale_factor=1)

        # --- Task Head 3: Cell-type classification ---
        self.classify_head = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, num_cell_lines),
        )

        # --- Task Head 4: Sequence → Contact (v2: content-aware) ---
        if use_seq:
            s2c_dec_layer = nn.TransformerDecoderLayer(
                d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
                dropout=dropout, batch_first=True, activation='gelu',
                norm_first=True)
            self.seq2contact_decoder = nn.TransformerDecoder(
                s2c_dec_layer, num_layers=2)
            self.seq2contact_head = nn.Sequential(
                nn.Linear(d_model * 2, d_model),
                nn.GELU(),
                nn.Linear(d_model, 1),
            )
            # v2: project seq+gene into query space (content-aware, not just positional)
            self.s2c_query_proj = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.GELU(),
            )

        # --- Task Head 5 (NEW): Regulatory element prediction ---
        if use_regulatory_head:
            self.regulatory_head = RegulatoryHead(
                d_model=d_model, num_classes=regulatory_classes)

        # --- v2: Knowledge-conditioned enhancement ---
        # Inject decoder (knowledge-aware) features into enhancement path
        if use_wavelet:
            self.enhance_knowledge_proj = nn.Sequential(
                nn.Linear(d_model, 32),
                nn.GELU(),
            )
            # Combine wavelet reconstruction with knowledge features
            self.enhance_combine = nn.Sequential(
                nn.Conv2d(2, 8, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv2d(8, 1, kernel_size=3, padding=1),
            )
            nn.init.zeros_(self.enhance_combine[-1].weight)
            nn.init.zeros_(self.enhance_combine[-1].bias)

        # --- v2: Knowledge injection into seq2contact ---
        # Additive injection: gene knowledge shapes the seq2contact prediction
        if use_seq and use_genes:
            self.s2c_knowledge_inject = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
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

        # 1. Contact embedding
        contact_emb = self.value_embed(masked_contact)
        pos_emb = self.pos_embed(torch.arange(W, device=device))
        contact_emb = contact_emb + pos_emb.unsqueeze(0)

        # 2. Cell-line embedding
        cell_emb = self.cell_proj(self.cell_embed(cell_line_id))
        cell_emb_exp = cell_emb.unsqueeze(1).expand(-1, W, -1)

        # 3. Collect modality streams
        streams = [contact_emb, cell_emb_exp]

        # 4. Wavelet features
        if self.use_wavelet:
            mat_2d = masked_contact.unsqueeze(1)
            wav_out = self.wavelet(mat_2d)
            scale_feats = []
            for low, high in zip(wav_out['lows'], wav_out['highs']):
                cat = torch.cat([low, high], dim=1)
                if cat.shape[2] != W:
                    cat = F.interpolate(cat, size=(W, cat.shape[3]),
                                        mode='bilinear', align_corners=False)
                per_bin = cat.mean(dim=-1).transpose(1, 2)
                scale_feats.append(per_bin)
            wav_feat = torch.cat(scale_feats, dim=-1)
            wav_emb = self.wavelet_proj(wav_feat)
            streams.append(wav_emb)

        # 5. DNA sequence embedding
        if self.use_seq and seq_tokens is not None:
            seq_emb = self.seq_encoder(seq_tokens)
            streams.append(seq_emb)
        elif self.use_seq:
            streams.append(torch.zeros(B, W, self.d_model, device=device))

        # 6. Gene annotation embedding (v2: 12-dim)
        if self.use_genes and gene_features is not None:
            gene_emb = self.gene_encoder(gene_features)
            streams.append(gene_emb)
        elif self.use_genes:
            streams.append(torch.zeros(B, W, self.d_model, device=device))

        # 7. Multi-modal fusion (v2: cross-attention or v1 concat)
        if self.use_cross_modal:
            fused = self.fusion(streams)
        else:
            fused = self.fusion(torch.cat(streams, dim=-1))

        # 8. Asymmetric encoder: only unmasked bins
        visible_mask = (mask_labels < 0.5)
        enc_inputs, enc_pad_mask = self._gather_visible(fused, visible_mask)

        if rda_source_tc is not None and rda_target_tc is not None:
            s_tok = self.rda_source_proj(rda_source_tc.unsqueeze(-1)).unsqueeze(1)
            t_tok = self.rda_target_proj(rda_target_tc.unsqueeze(-1)).unsqueeze(1)
            enc_inputs = torch.cat([s_tok, t_tok, enc_inputs], dim=1)
            rda_pad = torch.zeros(B, 2, dtype=torch.bool, device=device)
            enc_pad_mask = torch.cat([rda_pad, enc_pad_mask], dim=1)

        enc_out = self.encoder(enc_inputs, src_key_padding_mask=enc_pad_mask)

        if rda_source_tc is not None and rda_target_tc is not None:
            enc_out_for_dec = enc_out[:, 2:]
            enc_pad_for_dec = enc_pad_mask[:, 2:]
        else:
            enc_out_for_dec = enc_out
            enc_pad_for_dec = enc_pad_mask

        # 9. Decoder: all positions
        dec_input = self._build_decoder_input(
            enc_out_for_dec, visible_mask, pos_emb, B, W, device)
        dec_out = self.decoder(dec_input, enc_out_for_dec,
                               memory_key_padding_mask=enc_pad_for_dec)
        dec_out = self.norm(dec_out)

        # 10. Latent bottleneck
        pooled = dec_out.mean(dim=1)
        z, mu, logvar, h_recon = self.latent(pooled)

        # 11a. Contact reconstruction (with distance conditioning)
        if self.use_refine_head:
            pred_contact = self._reconstruct_contacts(dec_out, distance=distance, apply_activation=False)
            pred_contact = self.refine_head(pred_contact, distance=distance)
        else:
            pred_contact = self._reconstruct_contacts(dec_out, distance=distance)

        # 11b. Enhancement (v2: knowledge-conditioned)
        enhanced = None
        if self.use_wavelet and low_res_contact is not None:
            lr_2d = low_res_contact.unsqueeze(1)
            lr_wav = self.wavelet(lr_2d)
            enhanced_raw = self.enhance_head(lr_wav['lows'], lr_wav['highs'])
            enhanced_raw = enhanced_raw.squeeze(1).clamp(0, 1)
            if enhanced_raw.shape[-1] != W:
                enhanced_raw = F.interpolate(
                    enhanced_raw.unsqueeze(1), size=(W, W), mode='bilinear',
                    align_corners=False).squeeze(1)
            # v2: inject knowledge from decoder into enhancement
            # dec_out has biological context; use it to modulate enhancement
            know_feat = self.enhance_knowledge_proj(dec_out)  # (B, W, 32)
            # Build knowledge-aware spatial map: outer product of per-bin features
            kf_i = know_feat.mean(dim=-1)  # (B, W) — per-bin knowledge score
            know_map = kf_i.unsqueeze(2) * kf_i.unsqueeze(1)  # (B, W, W)
            know_map = know_map / (know_map.abs().max() + 1e-8)  # normalize
            # Combine: wavelet enhancement + knowledge residual
            combined = torch.stack([enhanced_raw, know_map], dim=1)  # (B, 2, W, W)
            residual = self.enhance_combine(combined).squeeze(1)  # (B, W, W)
            enhanced = enhanced_raw + residual
            enhanced = enhanced.clamp(0, 1)
            enhanced = (enhanced + enhanced.transpose(1, 2)) / 2.0

        # 11c. Cell-type classification
        cell_logits = self.classify_head(z)

        # 11d. Sequence → Contact (v2: content-aware + padding-masked)
        seq2contact = None
        if self.use_seq and seq_tokens is not None:
            # Detect padding at TOKEN level: bins where all tokens == padding_idx
            PAD_IDX = 4096
            is_pad_token = (seq_tokens == PAD_IDX)  # (B, W, S)
            is_pad_bin = is_pad_token.all(dim=-1)   # (B, W) True = padded
            valid_bin_mask = (~is_pad_bin).float()   # (B, W) 1 = real

            seq_emb_for_pred = self.seq_encoder(seq_tokens)  # (B, W, d)
            # Zero out embeddings for padded bins
            seq_emb_for_pred = seq_emb_for_pred * valid_bin_mask.unsqueeze(-1)

            # v2: inject gene knowledge additively (only for valid bins)
            if self.use_genes and gene_features is not None and hasattr(self, 's2c_knowledge_inject'):
                gene_emb_for_s2c = self.gene_encoder(gene_features)  # (B, W, d)
                gene_inject = self.s2c_knowledge_inject(gene_emb_for_s2c)  # (B, W, d)
                # Only inject where we have real sequence
                seq_emb_for_pred = seq_emb_for_pred + gene_inject * valid_bin_mask.unsqueeze(-1)

            # v2: use CONTENT-AWARE query (seq_emb + pos), not just pos_emb
            s2c_query = self.s2c_query_proj(seq_emb_for_pred) + pos_emb.unsqueeze(0)
            # Zero query for padded bins so decoder ignores them
            s2c_query = s2c_query * valid_bin_mask.unsqueeze(-1)
            s2c_out = self.seq2contact_decoder(s2c_query, seq_emb_for_pred)

            s2c_i = s2c_out.unsqueeze(2).expand(-1, -1, W, -1)
            s2c_j = s2c_out.unsqueeze(1).expand(-1, W, -1, -1)
            s2c_pairs = torch.cat([s2c_i, s2c_j], dim=-1)
            seq2contact = self.seq2contact_head(s2c_pairs).squeeze(-1)
            seq2contact = (seq2contact + seq2contact.transpose(1, 2)) / 2.0
            seq2contact = F.softplus(seq2contact)

            # Zero out padded regions: if bin i OR bin j is padded → 0
            pad_mask_2d = valid_bin_mask.unsqueeze(2) * valid_bin_mask.unsqueeze(1)  # (B, W, W)
            seq2contact = seq2contact * pad_mask_2d

        # 11e. (NEW) Regulatory element prediction
        regulatory_logits = None
        if self.use_regulatory:
            regulatory_logits = self.regulatory_head(dec_out)

        return {
            'pred_contact': pred_contact,
            'enhanced': enhanced,
            'cell_logits': cell_logits,
            'z': z,
            'mu': mu,
            'logvar': logvar,
            'dec_out': dec_out,
            'seq2contact': seq2contact,
            'regulatory_logits': regulatory_logits,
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

    def _reconstruct_contacts(self, z, distance=None, apply_activation=True):
        B, W, D = z.shape
        z_i = z.unsqueeze(2).expand(-1, -1, W, -1)
        z_j = z.unsqueeze(1).expand(-1, W, -1, -1)
        pairs = torch.cat([z_i, z_j], dim=-1)  # (B, W, W, 2D)
        # Add normalized distance as explicit feature
        if distance is not None:
            d_norm = distance.float() / (distance.float().max() + 1e-8)
            d_feat = d_norm.unsqueeze(-1)  # (B, W, W, 1)
            pairs = torch.cat([pairs, d_feat], dim=-1)  # (B, W, W, 2D+1)
        else:
            pairs = torch.cat([pairs, torch.zeros(B, W, W, 1, device=z.device)], dim=-1)
        out = self.contact_head(pairs).squeeze(-1)
        out = (out + out.transpose(1, 2)) / 2.0
        if apply_activation:
            out = out.clamp(0, 1)  # hard clamp preserves sharp edges
        return out

    def load_v1_weights(self, v1_state_dict: dict, strict: bool = False):
        """Load v1 model weights into v2 model (shared layers only)."""
        # Map v1 gene_encoder (4-dim MLP) to v2 gene_encoder (12-dim deeper MLP)
        # Skip gene_encoder weights since dimensions changed
        filtered = {}
        for k, v in v1_state_dict.items():
            if 'gene_encoder' in k:
                continue  # skip — dimensions changed
            if 'fusion' in k and not isinstance(self.fusion, type(None)):
                continue  # skip — architecture changed
            filtered[k] = v

        missing, unexpected = self.load_state_dict(filtered, strict=False)
        print(f"Loaded v1 weights: {len(filtered)} params loaded, "
              f"{len(missing)} missing (new v2 layers), "
              f"{len(unexpected)} unexpected")
        return missing, unexpected

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_model_v2(cfg) -> HiCFoundationModelV2:
    return HiCFoundationModelV2(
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
        use_cross_modal_attention=getattr(cfg, 'use_cross_modal_attention', True),
        cross_modal_heads=getattr(cfg, 'cross_modal_heads', 4),
        cross_modal_layers=getattr(cfg, 'cross_modal_layers', 1),
        use_regulatory_head=getattr(cfg, 'use_regulatory_head', True),
        regulatory_classes=getattr(cfg, 'regulatory_classes', 5),
    )
