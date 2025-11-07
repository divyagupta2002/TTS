import torch 
from torch import nn
from rotary_embedding_torch import RotaryEmbedding
from flash_attn import flash_attn_varlen_func
from einops import rearrange

class DurationPredictor(nn.Module):
    def __init__(self, embed_dim, hidden_dim, kernel_size=5, p_dropout=0.1):
        super().__init__()
        self.conv_1 = nn.Conv1d(embed_dim, hidden_dim, kernel_size, padding='same')
        self.norm_1 = nn.LayerNorm(hidden_dim)
        self.conv_2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding='same')
        self.norm_2 = nn.LayerNorm(hidden_dim)
        self.proj = nn.Conv1d(hidden_dim, 1, kernel_size=1)
        self.drop = nn.Dropout(p_dropout)
        self.activation = nn.ReLU()

    def forward(self, x, x_mask):
        """
        Args:
            x: [B, T, D] input features
            x_mask: [B, T] mask
        """
        x_mask_expanded = rearrange(x_mask, 'b t -> b 1 t')

        x = rearrange(x, 'b t c -> b c t')
        x = self.conv_1(x * x_mask_expanded)
        x = rearrange(x, 'b c t -> b t c')
        x = self.norm_1(x)
        x = self.activation(x)
        x = self.drop(x)
        
        x = rearrange(x, 'b t c -> b c t')
        x = self.conv_2(x * x_mask_expanded)
        x = rearrange(x, 'b c t -> b t c')
        x = self.norm_2(x)
        x = self.activation(x)
        x = self.drop(x)
        
        x = rearrange(x, 'b t c -> b c t')
        x = self.proj(x * x_mask_expanded)
        x = rearrange(x, 'b 1 t -> b t')
        x = self.activation(x)

        return x 

class MultiHeadSlidingAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, window_size=2, dropout=0.1):
        super(MultiHeadSlidingAttention, self).__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.window_size = window_size
        assert self.embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"

        self.qkv_proj = nn.Linear(embed_dim, 3 * embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.rotary_emb = RotaryEmbedding(dim=self.head_dim // 2)

    def pack_for_flashattn(self, q, k, v, mask):
        mask_flat = mask.flatten()

        # rearrange for contiguous packed layout
        q = rearrange(q, 'b t h h_dim -> (b t) h h_dim')     
        k = rearrange(k, 'b t h h_dim -> (b t) h h_dim')
        v = rearrange(v, 'b t h h_dim -> (b t) h h_dim')

        q_packed = q[mask_flat]
        k_packed = k[mask_flat]
        v_packed = v[mask_flat]

        return q_packed, k_packed, v_packed

    def unpack_from_flashattn(self, out_packed, mask):
        out = torch.zeros(mask.size(0) * mask.size(1), self.num_heads, self.head_dim, device=out_packed.device, dtype=out_packed.dtype)

        mask_flat = mask.flatten()
        out[mask_flat] = out_packed

        out = rearrange(out, '(b t) h h_dim -> b t h h_dim', b=mask.size(0), t=mask.size(1))
        return out


    def forward(self, x, cu_seqlens, x_mask):
        qkv = self.qkv_proj(x)
        qkv = rearrange(qkv, 'b t (three h h_dim) -> b t three h h_dim', three=3, h=self.num_heads, h_dim=self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # Each is [b, t, h, h_dim] need (batch, heads, seq len, dimension of head)
        
        q = rearrange(q, 'b t h h_dim -> b h t h_dim')
        k = rearrange(k, 'b t h h_dim -> b h t h_dim')

        q = self.rotary_emb.rotate_queries_or_keys(q)
        k = self.rotary_emb.rotate_queries_or_keys(k)

        q = rearrange(q, 'b h t h_dim -> b t h h_dim')
        k = rearrange(k, 'b h t h_dim -> b t h h_dim')

        q_flat, k_flat, v_flat= self.pack_for_flashattn(q, k, v, x_mask)

        attn_output = flash_attn_varlen_func(
            q_flat, k_flat, v_flat,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=cu_seqlens,
            max_seqlen_q=x_mask.size(1),
            max_seqlen_k=x_mask.size(1),
            dropout_p=self.dropout.p if self.training else 0.0,
            causal=False,
            window_size=(self.window_size, self.window_size)
        )

        attn_output = self.unpack_from_flashattn(attn_output, x_mask)
        attn_output = rearrange(attn_output, 'b t h h_dim -> b t (h h_dim)')

        attn_output = self.out_proj(attn_output)
        return attn_output

class EncBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, ff_dim, window_size=2, dropout=0.1):
        super(EncBlock, self).__init__()
        self.attn = MultiHeadSlidingAttention(embed_dim, num_heads, window_size, dropout)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.ff = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, embed_dim),
            nn.Dropout(dropout)
        )
        self.norm2 = nn.LayerNorm(embed_dim)

    def forward(self, x, x_lens, x_mask):
        attn_output = self.attn(x, x_lens, x_mask)
        x = x + attn_output
        x = self.norm1(x)

        ff_output = self.ff(x)
        x = x + ff_output
        x = self.norm2(x)

        return x

class Encoder(nn.Module):
    def __init__(self, phoneme_size, embed_dim, num_heads, ff_dim, num_layers, window_size=2, dropout=0.1):
        super(Encoder, self).__init__()
        self.embedding = nn.Embedding(phoneme_size, embed_dim)
        self.layers = nn.ModuleList([
            EncBlock(embed_dim, num_heads, ff_dim, window_size, dropout)
            for _ in range(num_layers)
        ])

    def forward(self, x, x_lens, x_mask):
        x = self.embedding(x)
        for layer in self.layers:
            x = layer(x, x_lens, x_mask)
        return x
    

class TextEncoder(nn.Module):
    def __init__(self, config):
        super(TextEncoder, self).__init__()
        self.encoder = Encoder(
            phoneme_size=config.phoneme_size,
            embed_dim=config.embed_dim,
            num_heads=config.num_heads,
            ff_dim=config.ff_dim,
            num_layers=config.num_layers,
            window_size=config.window_size,
            dropout=config.dropout
        )
        self.proj = nn.Linear(config.embed_dim, config.proj_dim)
        self.duration_predictor = DurationPredictor(
            embed_dim=config.embed_dim,
            hidden_dim=config.dur_pred_hidden_dim,
            p_dropout=config.dropout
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
    
    def forward(self, x, x_lens):
        x_mask = self.sequence_mask(x_lens)
        cu_seq_lens = self.cum_seq_lens(x_lens)

        enc_output = self.encoder(x, cu_seq_lens, x_mask=x_mask)

        proj_output = self.proj(enc_output)
        proj_output = proj_output * x_mask.unsqueeze(-1)
        dur_pred = self.duration_predictor(enc_output, x_mask)
        dur_pred = dur_pred * x_mask

        return proj_output, dur_pred