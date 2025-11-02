import os
import argparse
import logging

import torch
import torchaudio

from model.model import TTSModel
from config import ModelConfig
from data import load_codec_model, decode_emb

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_model_checkpoint(model: TTSModel, ckpt_path: str) -> TTSModel:
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    state_dict = checkpoint['model_state_dict']
    
    # handle torch.compile wrapped models
    if any(key.startswith('_orig_mod.') for key in state_dict.keys()):
        state_dict = {k.replace('_orig_mod.', ''): v for k, v in state_dict.items()}
    
    # handle DDP wrapped models
    if any(key.startswith('module.') for key in state_dict.keys()):
        state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
    
    model.load_state_dict(state_dict)
    
    epoch = checkpoint.get('epochs', 0)
    logger.info(f"Checkpoint loaded from {ckpt_path} (epoch {epoch})")
    
    return model

@torch.inference_mode()
def synthesize_audio(
    model: TTSModel,
    codec,
    text: str,
    output_path: str,
    char2idx: dict,
    num_steps: int = 10
):
    model.eval()
    
    # encode text to phoneme indices
    phonemes = torch.tensor([char2idx.get(c, 0) for c in text], dtype=torch.long).unsqueeze(0).to(device)
    phoneme_lens = torch.tensor([len(text)], dtype=torch.long).to(device)
    
    with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
        audio_features, audio_lens = model.synthesize(phonemes, phoneme_lens, num_steps=num_steps)
    
    # decode audio features using codec
    audio_waveform = decode_emb(audio_features, codec)
    
    # save audio
    torchaudio.save(output_path, audio_waveform, 24_000)
    logger.info(f"Synthesized audio saved to {output_path}")

def main():
    parser = argparse.ArgumentParser(description="TTS Inference Script")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--text", type=str, required=True, help="Input text to synthesize")
    parser.add_argument("--output", type=str, required=True, help="Output audio file path")
    parser.add_argument("--num_steps", type=int, default=10, help="Number of ODE integration steps")
    
    args = parser.parse_args()
    
    config = ModelConfig()
    
    # initialize model
    model = TTSModel(
        phoneme_size=config.phoneme_size,
        encoder_config=config.encoder,
        decoder_config=config.decoder
    ).to(device)
    
    # load checkpoint
    model = load_model_checkpoint(model, args.ckpt)
    
    # load codec
    codec = load_codec_model(device)
    
    # synthesize
    synthesize_audio(
        model,
        codec,
        args.text,
        args.output,
        config.data.char2idx,
        num_steps=args.num_steps
    )

if __name__ == "__main__":
    main()
