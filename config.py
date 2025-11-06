from dataclasses import dataclass, field
from typing import List, Dict

@dataclass
class DataConfig:
    """Data configuration"""
    audio_arr_dir: str = "LJSpeech-1.1/emb_arrays"
    transcript_file: str = "LJSpeech-1.1/metadata_abbreviated.csv"
    val_split: float = 0.1
    batch_size: int = 128
    # This should ideally be generated from your dataset's vocabulary
    char2idx: Dict[str, int] = field(default_factory=lambda: {' ': 0, '!': 1, '"': 2, "'": 3, '(': 4, ')': 5, ',': 6, '-': 7, '.': 8, ':': 9, ';': 10, '?': 11, 'A': 12, 'B': 13, 'C': 14, 'D': 15, 'E': 16, 'F': 17, 'G': 18, 'H': 19, 'I': 20, 'J': 21, 'K': 22, 'L': 23, 'M': 24, 'N': 25, 'O': 26, 'P': 27, 'Q': 28, 'R': 29, 'S': 30, 'T': 31, 'U': 32, 'V': 33, 'W': 34, 'X': 35, 'Y': 36, 'Z': 37, '[': 38, ']': 39, 'a': 40, 'b': 41, 'c': 42, 'd': 43, 'e': 44, 'f': 45, 'g': 46, 'h': 47, 'i': 48, 'j': 49, 'k': 50, 'l': 51, 'm': 52, 'n': 53, 'o': 54, 'p': 55, 'q': 56, 'r': 57, 's': 58, 't': 59, 'u': 60, 'v': 61, 'w': 62, 'x': 63, 'y': 64, 'z': 65, 'à': 66, 'â': 67, 'è': 68, 'é': 69, 'ê': 70, 'ü': 71, '’': 72, '“': 73, '”': 74})

@dataclass
class TrainingConfig:
    """Training configuration"""
    learning_rate: float = 0.01
    epochs: int = 15
    warmup_steps: int = 100
    grad_clip: float = 1.0
    logdir: str = "logs/exp_v2.4"
    snapshot_path: str = "snapshotsv2.4/model.pt"
    eval_every: int = 1
    save_every: int = 5

@dataclass
class EncoderConfig:
    """Text Encoder configuration"""
    phoneme_size: int = len(DataConfig().char2idx)
    embed_dim: int = 384
    num_heads: int = 4
    ff_dim: int = 1024
    num_layers: int = 6
    window_size: int = 3
    dropout: float = 0.1
    dur_pred_hidden_dim: int = 256
    proj_dim: int = 2048

@dataclass
class DecoderConfig:
    """Decoder configuration with symmetric U-Net_1D structure"""
    input_dim: int = 2048  # Input feature dimension (from encoder projection)
    channels: List[int] = field(default_factory=lambda: [384, 256, 192, 128, 64])  # Channel progression
    num_heads: int = 4  # Heads per level
    ff_multiplier: int = 2  # FFN hidden dim = channels * ff_multiplier
    time_emb_dim: int = 256
    num_blocks: int = 2
    dropout: float = 0.1
    latent_dim: int = 1024  # Latent dimension for final projection

@dataclass
class ModelConfig:
    """Full TTS Model configuration"""
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    decoder: DecoderConfig = field(default_factory=DecoderConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
