import torch
import torch.nn as nn
from flash_attn import flash_attn_varlen_qkvpacked_func
from einops import rearrange

class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super(TimeEmbedding, self).__init__()
        self.dim = dim
        self.linear1 = nn.Linear(dim, dim * 4)
        self.activation = nn.SiLU()
        self.linear2 = nn.Linear(dim * 4, dim)

    def forward(self, t):
        half_dim = self.dim // 2
        emb = torch.log(torch.tensor(10000.0, device=t.device)) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device) * -emb)
        emb = t[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        emb = self.linear1(emb)
        emb = self.activation(emb)
        emb = self.linear2(emb)
        return emb
    
class ResNetBlock(nn.Module):
    def __init__(self, in_channels, out_channels, time_emb_dim, kernel_size=5, dilation=1, dropout=0.1):
        super(ResNetBlock, self).__init__()
        # Add dilated convolutions for larger receptive field
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, padding='same', dilation=dilation)
        self.time_emb_proj = nn.Linear(time_emb_dim, out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size = 3, padding='same', dilation=dilation)
        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(out_channels)
        self.norm2 = nn.LayerNorm(out_channels)
        self.residual_conv = nn.Conv1d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else nn.Identity()
        self.activation = nn.SiLU()  # SiLU often works better than Mish
    
    def forward(self, x, x_mask, time_emb):
        """
        Args:
            x: [B, T, C] input features
            time_emb: [B, time_emb_dim] time embedding
            x_mask: [B, T] mask (1 for valid, 0 for padding)
        """
        x = rearrange(x, 'b t c -> b c t')
        x_mask_expanded = rearrange(x_mask, 'b t -> b 1 t')
        x = x * x_mask_expanded
        residual = self.residual_conv(x)

        # First conv block
        out = self.conv1(x)
        out = rearrange(out, 'b c t -> b t c')
        out = self.norm1(out)
        out = self.activation(out)
        out = self.dropout(out)

        # Add time embedding
        time_emb = self.time_emb_proj(time_emb)
        time_emb = rearrange(time_emb, 'b c -> b 1 c')
        out = out + time_emb
        
        # Second conv block
        out = rearrange(out, 'b t c -> b c t')
        out = self.conv2(out* x_mask_expanded)
        out = rearrange(out, 'b c t -> b t c')
        out = self.norm2(out)
        out = self.activation(out)
        out = self.dropout(out)

        # Add residual
        residual = rearrange(residual, 'b c t -> b t c')
        out = out + residual
        
        return out
    
class MultiHeadSelfAttn(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.1):
        super(MultiHeadSelfAttn, self).__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert self.embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"

        self.qkv_proj = nn.Linear(embed_dim, 3 * embed_dim, bias=False)  # Remove bias for better scaling
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def pack_for_flashattn(self, qkv, mask):
        mask_flat = mask.flatten()

        qkv = rearrange(qkv, 'b t three h h_dim -> (b t) three h h_dim')

        qkv_packed = qkv[mask_flat]

        return qkv_packed

    def unpack_from_flashattn(self, out_packed, mask):
        out = torch.zeros(mask.size(0) * mask.size(1), self.num_heads, self.head_dim, device=out_packed.device, dtype=out_packed.dtype)

        mask_flat = mask.flatten()
        out[mask_flat] = out_packed

        out = rearrange(out, '(b t) h h_dim -> b t h h_dim', b=mask.size(0), t=mask.size(1))
        return out

    def forward(self, x, cu_seqlens, x_mask):
        qkv = self.qkv_proj(x)
        qkv = rearrange(qkv, 'b t (three h h_dim) -> b t three h h_dim', three=3, h=self.num_heads, h_dim=self.head_dim)

        qkv_packed = self.pack_for_flashattn(qkv, x_mask)

        attn_output = flash_attn_varlen_qkvpacked_func(
            qkv_packed, cu_seqlens, max_seqlen=x_mask.size(1), dropout_p=self.dropout.p if self.training else 0.0, causal=False
        )
        
        attn_output = self.unpack_from_flashattn(attn_output, x_mask)
        attn_output = rearrange(attn_output, 'b t h h_dim -> b t (h h_dim)')

        attn_output = self.out_proj(attn_output)
        return attn_output

class AdaptiveLayerNorm(nn.Module):
    """Adaptive Layer Norm conditioned on time embedding for CFM"""
    def __init__(self, hidden_size, cond_dim):
        super().__init__()
        self.ln = nn.LayerNorm(hidden_size, elementwise_affine=False)
        self.linear = nn.Linear(cond_dim, hidden_size * 2)
        
    def forward(self, x, cond):
        scale, shift = self.linear(cond).chunk(2, dim=-1)
        return self.ln(x) * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
    
class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, ff_dim, time_emb_dim, dropout=0.1):
        super(TransformerBlock, self).__init__()
        self.attn = MultiHeadSelfAttn(embed_dim, num_heads, dropout)
        
        # Use AdaLN
        self.norm1 = AdaptiveLayerNorm(embed_dim, time_emb_dim)
        self.norm2 = AdaptiveLayerNorm(embed_dim, time_emb_dim)
            
        # Use SwiGLU for better performance
        self.ff = nn.Sequential(
            nn.Linear(embed_dim, ff_dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim * 2, embed_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x, cu_seqlens, x_mask, time_emb):
        # Pre-norm architecture
        normed = self.norm1(x, time_emb)
        attn_output = self.attn(normed, cu_seqlens, x_mask)
        x = x + attn_output

        normed = self.norm2(x, time_emb)
        ff_output = self.ff(normed)
        x = x + ff_output

        return x


class DownBlock(nn.Module):
    """Combined ResNet + Transformer block"""
    def __init__(self, in_channels, mid_channels, out_channel, num_heads, ff_dim, time_emb_dim, dropout=0.1):
        super(DownBlock, self).__init__()
        self.resnet = ResNetBlock(in_channels, mid_channels, time_emb_dim, dropout=dropout)
        self.transformer = TransformerBlock(mid_channels, num_heads, ff_dim, time_emb_dim, dropout=dropout)
        self.out_proj = nn.Linear(mid_channels, out_channel)

    def forward(self, x, cu_seqlens, x_mask, time_emb):
        x = self.resnet(x, x_mask, time_emb)
        x = self.transformer(x, cu_seqlens, x_mask, time_emb)
        x = self.out_proj(x)
        return x

class Midblock(nn.Module):
    def __init__(self, channels, num_heads, ff_dim, time_emb_dim, dropout=0.1):
        super(Midblock, self).__init__()
        self.resnet = ResNetBlock(channels, channels, time_emb_dim, kernel_size=3, dropout=dropout)
        self.transformer = TransformerBlock(channels, num_heads, ff_dim, time_emb_dim, dropout=dropout)

    def forward(self, x, cu_seqlens, x_mask, time_emb):
        x = self.resnet(x, x_mask, time_emb)
        x = self.transformer(x, cu_seqlens, x_mask, time_emb)
        return x

class UpBlock(nn.Module):
    """Upsampling block with skip connection and normalization"""
    def __init__(self, in_channels, mid_channel, out_channels, num_heads, ff_dim, time_emb_dim, dropout=0.1):
        super(UpBlock, self).__init__()
        self.norm = nn.LayerNorm(in_channels)
        self.resnet = ResNetBlock(in_channels, mid_channel, time_emb_dim, kernel_size=3, dropout=dropout)
        self.transformer = TransformerBlock(mid_channel, num_heads, ff_dim, time_emb_dim, dropout=dropout)
        self.out_proj = nn.Linear(mid_channel, out_channels)

    def forward(self, x, skip, cu_seqlens, x_mask, time_emb):
        x = x + skip  # Add skip connection first experiment
        x = self.norm(x)  # Then normalize
        x = self.resnet(x, x_mask, time_emb)
        x = self.transformer(x, cu_seqlens, x_mask, time_emb)
        x = self.out_proj(x)
        return x


class Decoder(nn.Module):
    """U-Net style decoder with automatic architecture from config"""
    def __init__(self, config):
        super(Decoder, self).__init__()
        self.config = config
        
        # Initial projection from encoder output to first channel dim
        self.init_proj = nn.Sequential(
            nn.Linear(config.input_dim, config.latent_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.latent_dim, config.channels[0])
        )
        
        # Build downsampling blocks (encoder path)
        self.down_blocks = nn.ModuleList()
        for i in range(config.num_blocks):
            in_ch = config.channels[2*i]
            mid_ch = config.channels[2*i + 1]
            out_ch = config.channels[2*i + 2]
            self.down_blocks.append(
                DownBlock(
                    in_channels=in_ch,
                    mid_channels=mid_ch,
                    out_channel=out_ch,
                    num_heads=config.num_heads,
                    ff_dim=out_ch * config.ff_multiplier,
                    time_emb_dim=config.time_emb_dim,
                    dropout=config.dropout
                )
            )

        # Build middle blocks
        self.mid_blocks = nn.ModuleList()
        for _ in range(config.num_blocks):
            self.mid_blocks.append(
                Midblock(
                    channels=config.channels[-1],
                    num_heads=config.num_heads,
                    ff_dim=config.channels[-1] * config.ff_multiplier,
                    time_emb_dim=config.time_emb_dim,
                    dropout=config.dropout
                )
            )

        # Build upsampling blocks (decoder path)
        self.up_blocks = nn.ModuleList()
        for i in reversed(range(config.num_blocks)):
            in_ch = config.channels[2*i + 2]
            mid_ch = config.channels[2*i + 1]
            out_ch = config.channels[2*i]
            self.up_blocks.append(
                UpBlock(
                    in_channels=in_ch,
                    mid_channel=mid_ch,
                    out_channels=out_ch,
                    num_heads=config.num_heads,
                    ff_dim=out_ch * config.ff_multiplier,
                    time_emb_dim=config.time_emb_dim,
                    dropout=config.dropout
                )
            )
        
        # Final projection back to input dimension
        self.final_proj = nn.Sequential(
            nn.Linear(config.channels[0], config.latent_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.latent_dim, config.input_dim)
        )

    def sequence_mask(self, lengths, max_len=None):
        """Generate mask from lengths: [B, T] with True for valid positions"""
        if max_len is None:
            max_len = lengths.max()
        batch_size = lengths.size(0)
        ids = torch.arange(0, max_len, device=lengths.device).unsqueeze(0).expand(batch_size, -1)
        mask = ids < lengths.unsqueeze(1)
        return mask
    
    def cum_seq_lens(self, lengths):
        """Compute cumulative sequence lengths for FlashAttention"""
        batch_size = lengths.size(0)
        cu_seqlens = torch.zeros(batch_size + 1, device=lengths.device, dtype=torch.int32)
        cu_seqlens[1:] = torch.cumsum(lengths, dim=0)
        return cu_seqlens
    
    def forward(self, x, x_lens, time_emb):
        """
        Args:
            x: Input tensor [batch, time, features]
            x_lens: Lengths of each sequence in the batch [batch]
            time_emb: Time embedding [batch, time_emb_dim]
        """
        x_mask = self.sequence_mask(x_lens)
        cu_seqlens = self.cum_seq_lens(x_lens)

        x = self.init_proj(x)

        # Downsampling path with skip connections
        skip_connections = []
        for down_block in self.down_blocks:
            x = down_block(x, cu_seqlens, x_mask, time_emb)
            skip_connections.append(x)

        # Middle blocks
        for mid_block in self.mid_blocks:
            x = mid_block(x, cu_seqlens, x_mask, time_emb)

        # Upsampling path with skip connections
        for up_block in self.up_blocks:
            skip = skip_connections.pop()
            x = up_block(x, skip, cu_seqlens, x_mask, time_emb)

        x = self.final_proj(x)
        x = x * x_mask.unsqueeze(-1)
            
        return x