
import torch
from torch import nn

from model.encoder import TextEncoder
from model.decoder import Decoder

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

class TTSModel(nn.Module):
    def __init__(self, encoder_config, decoder_config):
        super(TTSModel, self).__init__()
        self.text_encoder = TextEncoder(config=encoder_config)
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
            gt_vel: [B, max(target_lens), feat_dim] ground truth velocity field
            gt_dur: [B] ground truth log durations
        """
        proj_output, dur = self.text_encoder(phonemes, x_lens=phoneme_lens)

        audio_lens = dur.sum(dim=1)
        mean_projs = proj_output.mean(dim=1)
        
        # expand the mean projections to match target length
        max_target_len = target.size(1)
        expanded_proj = mean_projs.unsqueeze(1).expand(-1, max_target_len, -1)

        pos_enc = self.positional_encoding(max_target_len, target.size(2), phonemes.device)
        expanded_proj = expanded_proj + pos_enc.unsqueeze(0)

        # get tarhet velocity (x1 - x0) and ground truth duration
        gt_vel = target - expanded_proj
        gt_dur = target_lens.log()

        # Sample random time steps for CFM (uniform in [0, 1])
        t = torch.rand(phonemes.size(0), device=phonemes.device)
        time_emb = self.time_embedding(t)
        
        # Create interpolated input: x_t = (1-t)*x_0 + t*x_1
        conditioned_input = self.condition_input(expanded_proj, target, t)
        
        velocities = self.decoder(conditioned_input, x_lens=target_lens, time_emb=time_emb)
        
        return velocities, audio_lens, gt_vel, gt_dur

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
        
        audio_lens = torch.exp(dur.sum(dim=1))
        mean_projs = proj_output.mean(dim=1)

        print("Mean projections shape:", mean_projs.shape)
        print("Audio lengths:", audio_lens)
        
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