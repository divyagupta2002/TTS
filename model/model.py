
import torch
from torch import nn

from model.encoder import TextEncoder
from model.decoder import Decoder, TimeEmbedding

from super_monotonic_align import maximum_path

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

    def expand_input(self, x, path):
        """Expand text features to audio length using alignment path"""
        x_expanded = torch.matmul(path.transpose(1, 2), x)
        return x_expanded

    def condition_input(self, expanded_proj, x1, t):
        """OT-CFM interpolation: x_t = (1-t)*x_0 + t*x_1"""
        # t should be [B] -> [B, 1, 1] for broadcasting
        t = t.view(-1, 1, 1)
        conditioned_input = (1 - t) * expanded_proj + t * x1
        return conditioned_input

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
        batch_size = phonemes.size(0)
        
        # Encode text with mask
        proj_output, log_dur = self.text_encoder(phonemes, x_lens=phoneme_lens)

        # Compute alignment using MAS with proper masking
        # scores: [B, T_text, T_audio]
        scores = torch.matmul(proj_output, target.transpose(1, 2))
        scores = scores / (proj_output.size(-1) ** 0.5)

        # Create masks
        phonemes_mask = self.sequence_mask(phoneme_lens, phonemes.size(1))
        target_mask = self.sequence_mask(target_lens, target.size(1))

        score_mask = torch.matmul(phonemes_mask.unsqueeze(-1).float(), target_mask.unsqueeze(1).float()).bool()
        
        # Get alignment path
        mas_output = maximum_path(scores, mask=score_mask)
        
        # Expand text features to audio length
        expanded_proj = self.expand_input(proj_output, mas_output)
        
        # Sample random time steps for CFM (uniform in [0, 1])
        t = torch.rand(batch_size, device=phonemes.device)
        
        # Get time embeddings
        time_emb = self.time_embedding(t)
        
        # Create interpolated input: x_t = (1-t)*x_0 + t*x_1
        conditioned_input = self.condition_input(expanded_proj, target, t)
        
        # Mask the conditioned input to avoid leaking padding
        conditioned_input = conditioned_input * target_mask.unsqueeze(-1).float()
        
        # Predict velocity field with mask
        velocity = self.decoder(conditioned_input, x_lens=target_lens, time_emb=time_emb)

        # Mask the velocity output
        velocity = velocity * target_mask.unsqueeze(-1).float()
        
        return velocity, log_dur, mas_output

    @torch.inference_mode()
    def synthesize(self, phonemes, phoneme_lens, num_steps=10):
        """
        Inference using OT-CFM with Euler integration.
        
        Args:
            phonemes: [B, max(phoneme_lens)] phoneme indices
            phoneme_lens: [B] actual lengths of phoneme sequences
            num_steps: Number of integration steps for ODE solver
            
        Returns:
            output: [B, max(audio_len), feat_dim] synthesized audio features
            audio_lens: [B] predicted audio lengths
        """
        batch_size = phonemes.size(0)
        device = phonemes.device
        
        # Encode text
        proj_output, log_dur_pred = self.text_encoder(phonemes, x_lens=phoneme_lens)
        
        # Get durations from predictions and mask them
        phoneme_mask = self.sequence_mask(phoneme_lens, phonemes.size(1))
        dur = torch.clamp(torch.exp(log_dur_pred) - 1, min=1, max=10_000)
        dur = dur * phoneme_mask.float()  # Zero out padding durations
        dur = dur.round().long()
        print(dur)
        # Compute audio lengths
        audio_lens = dur.sum(dim=1)
        max_audio_len = audio_lens.max().item()
        
        # Create alignment path: [B, T_text, T_audio]
        path = torch.zeros(batch_size, phonemes.size(1), max_audio_len, device=device)
        for b in range(batch_size):
            pos = 0
            for i in range(phoneme_lens[b]):
                dur_i = dur[b, i].item()
                if pos < max_audio_len:
                    end_pos = pos + dur_i
                    path[b, i, pos:end_pos] = 1.0
                    pos = end_pos
        
        # Expand text features to audio length
        expanded_proj = self.expand_input(proj_output, path)
        
        # Create audio mask
        audio_mask = self.sequence_mask(audio_lens, max_audio_len)
        
        # Start from x_0 (text features)
        x = expanded_proj * audio_mask.unsqueeze(-1).float()
        
        # Euler integration for ODE: dx/dt = v(x, t)
        dt = 1.0 / num_steps
        for step in range(num_steps):
            t = torch.full((batch_size,), step * dt, device=device)
            time_emb = self.time_embedding(t)
            
            # Predict velocity with masking
            velocity = self.decoder(x, x_lens=audio_lens, time_emb=time_emb)
            velocity = velocity * audio_mask.unsqueeze(-1).float()
            
            # Euler step: x_{t+dt} = x_t + v(x_t, t) * dt
            x = x + velocity * dt
        
        return x, audio_lens
    