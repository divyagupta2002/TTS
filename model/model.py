
import torch
from torch import nn

from model.encoder import TextEncoder
from model.decoder import Decoder, TimeEmbedding

class TTSModel(nn.Module):
    def __init__(self, phoneme_size, encoder_config, decoder_config):
        super(TTSModel, self).__init__()
        self.text_encoder = TextEncoder(
            phoneme_size=phoneme_size,
            embed_dim=encoder_config.embed_dim,
            num_heads=encoder_config.num_heads,
            ff_dim=encoder_config.ff_dim,
            num_layers=encoder_config.num_layers,
            window_size=encoder_config.window_size,
            dropout=encoder_config.dropout,
            dur_pred_hidden_dim=encoder_config.dur_pred_hidden_dim,
            proj_dim=encoder_config.proj_dim
        )
        self.decoder = Decoder(config=decoder_config)
        self.time_embedding = TimeEmbedding(decoder_config.time_emb_dim)

    def sequence_mask(self, lengths, max_len=None):
        """Generate mask from lengths: [B, T] with True for valid positions"""
        if max_len is None:
            max_len = lengths.max()
        batch_size = lengths.size(0)
        ids = torch.arange(0, max_len, device=lengths.device).unsqueeze(0).expand(batch_size, -1)
        mask = ids < lengths.unsqueeze(1)
        return mask

    def condition_input(self, expanded_proj, x1, t):
        """OT-CFM interpolation: x_t = (1-t)*x_0 + t*x_1"""
        # t should be [B] -> [B, 1, 1] for broadcasting
        t = t.view(-1, 1, 1)
        conditioned_input = (1 - t) * expanded_proj + t * x1
        return conditioned_input

    def positional_encoding(self, length, dim, device):
        """Generate sinusoidal positional encoding"""
        position = torch.arange(0, length, device=device).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, dim, 2, device=device) * (-torch.log(torch.tensor(10000.0)) / dim))
        pe = torch.zeros(length, dim, device=device)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe

    def forward(self, phonemes, target, phoneme_lens, target_lens):
        """
        Training forward pass for OT-CFM.
        
        Args:
            phonemes: [B, max(phoneme_lens)] phoneme indices
            target: [B, max(target_lens), feat_dim] target audio features
            phoneme_lens: [B] actual lengths of phoneme sequences
            target_lens: [B] actual lengths of target sequences
            
        Returns:
            velocity: [B, max(target_lens), feat_dim] predicted velocity field
            log_dur: [B, max(phoneme_lens)] predicted log durations
            mas_output: [B, max(phoneme_lens), max(target_lens)] alignment matrix
            target_mask: [B, max(target_lens)] mask for valid audio positions
        """
        proj_output, dur = self.text_encoder(phonemes, x_lens=phoneme_lens)

        audio_lens = dur.sum(dim=1).long()
        mean_projs = proj_output.mean(dim=1)
        
        # expand the mean projections to match target length
        max_target_len = target.size(1)
        expanded_proj = mean_projs.unsqueeze(1).expand(-1, max_target_len, -1)

        # apply sinusoidal positional encoding to th expanded projections
        pos_enc = self.positional_encoding(max_target_len, target.size(2), phonemes.device)
        expanded_proj = expanded_proj + pos_enc.unsqueeze(0)

        # Sample random time steps for CFM (uniform in [0, 1])
        t = torch.rand(phonemes.size(0), device=phonemes.device)
        time_emb = self.time_embedding(t)
        
        # Create interpolated input: x_t = (1-t)*x_0 + t*x_1
        conditioned_input = self.condition_input(expanded_proj, target, t)
        
        velocities = self.decoder(conditioned_input, x_lens=target_lens, time_emb=time_emb)
        
        return velocities, audio_lens

    @torch.inference_mode()
    def synthesize(self, phonemes, phoneme_lens, num_steps=10):
        """
        Inference synthesis using OT-CFM.
        
        Args:
            phonemes: [B, max(phoneme_lens)] phoneme indices
            phoneme_lens: [B] actual lengths of phoneme sequences
            num_steps: number of ODE integration steps
        Returns:
            synthesized_features: [B, T, feat_dim] synthesized audio features
            synthesized_lens: [B] lengths of synthesized audio features
        """
        proj_output, dur = self.text_encoder(phonemes, x_lens=phoneme_lens)
        
        audio_lens = dur.sum(dim=1).long()
        mean_projs = proj_output.mean(dim=1)
        
        max_audio_len = audio_lens.max()
        expanded_proj = mean_projs.unsqueeze(1).expand(-1, max_audio_len, -1)

        # apply sinusoidal positional encoding to th expanded projections
        pos_enc = self.positional_encoding(max_audio_len, proj_output.size(2), phonemes.device)
        expanded_proj = expanded_proj + pos_enc.unsqueeze(0)

        dt = 1.0 / num_steps
        for step in range(num_steps):
            t = torch.full((phonemes.size(0),), step * dt, device=phonemes.device)
            time_emb = self.time_embedding(t)
            velocity = self.decoder(expanded_proj, x_lens=audio_lens, time_emb=time_emb)
            expanded_proj = expanded_proj + velocity * dt
            
        return expanded_proj, audio_lens