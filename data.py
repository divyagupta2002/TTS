import os
import pandas as pd
import numpy as np
from typing import List, Tuple, Optional

import torch
from torch.utils.data import Dataset, random_split
from torch.nn.utils.rnn import pad_sequence
import torchaudio
from einops import rearrange
from neucodec.neucodec import DistillNeuCodec
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SpeechDataset(Dataset):
    def __init__(self, audio_arr_dir: str, transcript_file: str, char2idx: dict):
        self.audio_arr_dir = audio_arr_dir
        self.files = os.listdir(audio_arr_dir)
        self.transcripts_lookup = self._load_transcripts(transcript_file)
        self.char_idx = char2idx
        
        if len(self.files) != len(self.transcripts_lookup):
            logger.warning(f"Number of audio files ({len(self.files)}) and transcripts ({len(self.transcripts_lookup)}) do not match!")
        
    def _load_transcripts(self, transcript_file: str):
        df = pd.read_csv(transcript_file, sep='|', header=None, names=['filename', 'normalized_transcription'])
        df.set_index('filename', inplace=True)
        return df['normalized_transcription'].to_dict()
    
    def __len__(self) -> int:
        return len(self.files)

    def char_idxs(self, text: str) -> List[int]:
        return [self.char_idx[c] for c in text]
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, torch.Tensor, int]:
        file_name = self.files[idx]
        audio_path = os.path.join(self.audio_arr_dir, file_name)
        audio_arr = np.load(audio_path)
        audio_tensor = torch.tensor(audio_arr, dtype=torch.float32)
        
        transcript = self.transcripts_lookup[file_name.replace('.npy', '')]
        tokens = self.char_idxs(str(transcript))
        token_tensor = torch.tensor(tokens, dtype=torch.long)

        return token_tensor, token_tensor.shape[0], audio_tensor, audio_tensor.shape[0]
    
def collate_fn(batch: List[Tuple[torch.Tensor, int, torch.Tensor, int]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    token_seqs, token_lens, audio_seqs, audio_lens = zip(*batch)
    
    padded_tokens = pad_sequence(token_seqs, batch_first=True, padding_value=0)
    padded_audios = pad_sequence(audio_seqs, batch_first=True, padding_value=0.0)
    
    token_lens_tensor = torch.tensor(token_lens, dtype=torch.long)
    audio_lens_tensor = torch.tensor(audio_lens, dtype=torch.long)
    
    return padded_tokens, token_lens_tensor, padded_audios, audio_lens_tensor

def load_codec_model(device: torch.device) -> DistillNeuCodec:
    model_path = "neuphonic/distill-neucodec"
    
    codec = DistillNeuCodec.from_pretrained(model_path)
    codec.to(device)
    codec.eval()
    logger.info(f"Loaded codec model from {model_path} to {device}")
    
    return codec

def create_train_val_datasets(
    audio_arr_dir: str,
    transcript_file: str,
    char2idx: dict,
    val_split: float = 0.1
) -> Tuple[Dataset, Dataset]:
    dataset = SpeechDataset(audio_arr_dir, transcript_file, char2idx)
    val_size = int(len(dataset) * val_split)
    train_size = len(dataset) - val_size
    
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    logger.info(f"Created train dataset of size {train_size} and validation dataset of size {val_size}")
    
    return train_dataset, val_dataset


def encode_audio(audio_path:str, codec: DistillNeuCodec) -> torch.Tensor:
    waveform, sample_rate = torchaudio.load(audio_path)
    waveform = waveform.unsqueeze(0).to(codec.device)  # [1, 1, T]
    with torch.no_grad():
        emb, fsq_codes = codec.encode(waveform)
    encoded = emb.permute(0, 2, 1).squeeze(0).cpu().numpy()  # [T, C]
    return encoded


def decode_emb(emb: torch.Tensor, codec: DistillNeuCodec) -> torch.Tensor:
    emb = rearrange(emb, 'B T C -> B C T')
    with torch.no_grad():
        waveform = codec.decode_emb(emb)
    return waveform.squeeze(0).cpu()  # [1, T]
