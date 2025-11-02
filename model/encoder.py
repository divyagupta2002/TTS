import torch 
from torch import nn
from rotary_embedding_torch import RotaryEmbedding
from flash_attn import flash_attn_varlen_func
from einops import rearrange

class DurationPredictor(nn.Module):
    def __init__(self, embed_dim, hidden_dim, kernel_size=3, p_dropout=0.1):
        super().__init__()
        self.conv_1 = nn.Conv1d(embed_dim, hidden_dim, kernel_size, padding='same')
        self.norm_1 = nn.LayerNorm(hidden_dim)
        self.conv_2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size, padding='same')
        self.norm_2 = nn.LayerNorm(hidden_dim)
        self.proj = nn.Conv1d(hidden_dim, 1, kernel_size=1)
        self.drop = nn.Dropout(p_dropout)
        self.activation = nn.Mish()
        self.activation_out = nn.ReLU()

    def forward(self, x, x_mask):
        """
        Args:
            x: [B, T, D] input features
            x_mask: [B, T] mask
        """
        x = rearrange(x, 'b t c -> b c t')
        x_mask_expanded = rearrange(x_mask, 'b t -> b 1 t')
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
        # x = self.activation_out(x)
        x = x * x_mask_expanded
        x = rearrange(x, 'b 1 t -> b t')
        return x 

class MultiHeadSidingAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, window_size=2, dropout=0.1):
        super(MultiHeadSidingAttention, self).__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.window_size = window_size
        assert self.embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"

        self.qkv_proj = nn.Linear(embed_dim, 3 * embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.rotary_emb = RotaryEmbedding(dim=self.head_dim // 2)

    def pack_for_flashattn(self, q, k, v, seq_lens, mask):
        # cumulative sequence lengths
        cu_seqlens = torch.zeros(seq_lens.size(0) + 1, dtype=torch.int32, device=seq_lens.device)
        cu_seqlens[1:] = torch.cumsum(seq_lens, dim=0)

        mask_flat = mask.reshape(-1)

        # rearrange for contiguous packed layout
        q = rearrange(q, 'b h t h_dim -> (b t) h h_dim')
        k = rearrange(k, 'b h t h_dim -> (b t) h h_dim')
        v = rearrange(v, 'b h t h_dim -> (b t) h h_dim')

        q_packed = q[mask_flat]
        k_packed = k[mask_flat]
        v_packed = v[mask_flat]

        return q_packed, k_packed, v_packed, cu_seqlens

    def unpack_from_flashattn(self, out_packed, seq_lens, max_len=None):
        B = seq_lens.numel()
        max_len = max_len or seq_lens.max().item()

        out_padded = torch.zeros((B, max_len, self.num_heads, self.head_dim), device=out_packed.device, dtype=out_packed.dtype)
        start = 0
        for b in range(B):
            seqlen = seq_lens[b].item()
            end = start + seqlen
            out_padded[b, :seqlen] = out_packed[start:end]
            start = end
        return out_padded


    def forward(self, x, x_lens, x_mask):
        qkv = self.qkv_proj(x)
        qkv = self.dropout(qkv)
        qkv = rearrange(qkv, 'b t (three h h_dim) -> three b h t h_dim', h=self.num_heads, h_dim=self.head_dim, three=3)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Apply rotary embeddings
        q = self.rotary_emb.rotate_queries_or_keys(q)
        k = self.rotary_emb.rotate_queries_or_keys(k)

        q_flat, k_flat, v_flat, cu_seqlens = self.pack_for_flashattn(q, k, v, x_lens, x_mask)

        attn_output = flash_attn_varlen_func(
            q_flat, k_flat, v_flat,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=cu_seqlens,
            max_seqlen_q=x_lens.max().item(),
            max_seqlen_k=x_lens.max().item(),
            dropout_p=self.dropout.p if self.training else 0.0,
            causal=False,
            window_size=(self.window_size, self.window_size)
        )

        attn_output = self.unpack_from_flashattn(attn_output, x_lens)
        attn_output = rearrange(attn_output, 'b t h h_dim -> b t (h h_dim)')
        attn_output = self.out_proj(attn_output)
        attn_output = self.dropout(attn_output)
        return attn_output

class EncBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, ff_dim, window_size=2, dropout=0.1):
        super(EncBlock, self).__init__()
        self.attn = MultiHeadSidingAttention(embed_dim, num_heads, window_size, dropout)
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
    def __init__(self, phoneme_size, embed_dim, num_heads, ff_dim, num_layers, window_size, dropout, dur_pred_hidden_dim, proj_dim):
        super(TextEncoder, self).__init__()
        self.encoder = Encoder(phoneme_size, embed_dim, num_heads, ff_dim, num_layers, window_size, dropout)
        self.proj = nn.Linear(embed_dim, proj_dim)
        self.duration_predictor = DurationPredictor(proj_dim, dur_pred_hidden_dim, p_dropout=dropout)

    def sequence_mask(self, lengths, max_len=None):
        """Generate mask from lengths: [B, T] with True for valid positions"""
        if max_len is None:
            max_len = lengths.max()
        batch_size = lengths.size(0)
        ids = torch.arange(0, max_len, device=lengths.device).unsqueeze(0).expand(batch_size, -1)
        mask = ids < lengths.unsqueeze(1)
        return mask
    
    def forward(self, x, x_lens):
        x_mask = self.sequence_mask(x_lens)
        enc_output = self.encoder(x, x_lens, x_mask=x_mask)
        proj_output = self.proj(enc_output)

        dur_pred = self.duration_predictor(proj_output, x_mask)

        return proj_output, dur_pred