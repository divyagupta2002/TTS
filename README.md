# Text-to-Speech (TTS) with Conditional Flow Matching

A PyTorch implementation of a Text-to-Speech system using Conditional Flow Matching (CFM) with a Transformer-based encoder-decoder architecture.

## Overview

This TTS system converts text to speech by:
1. **Text Encoding**: Converting text to phoneme-level representations using a Transformer encoder with sliding window attention
2. **Duration Prediction**: Predicting alignment between text and audio
3. **Audio Generation**: Using Conditional Flow Matching to generate audio features from text
4. **Neural Codec**: Converting audio features to waveforms using [NeuCodec](https://github.com/neuphonic/neucodec)

## Architecture

### Text Encoder
- **Multi-head sliding window attention** with rotary positional embeddings
- **Duration predictor** for text-audio alignment
- **Monotonic Alignment Search (MAS)** for finding optimal alignment paths

### Decoder (CFM-based)
- **U-Net architecture** with ResNet blocks and Transformer layers
- **Adaptive Layer Normalization** conditioned on timestep embeddings
- **Flash Attention** for efficient self-attention computation

### Audio Codec
- Uses **DistillNeuCodec** from [Neuphonic](https://github.com/neuphonic/neucodec)
- Encodes/decodes 24kHz audio to/from continuous embeddings
- **Important**: Requires the `decode_emb()` method (see [Setup Notes](#neucodec-setup))

## Features

- ✅ Distributed training with PyTorch DDP
- ✅ Mixed precision training (bfloat16)
- ✅ Flash Attention for efficient memory usage
- ✅ Rotary positional embeddings
- ✅ Conditional Flow Matching for fast inference
- ✅ TensorBoard logging
- ✅ Checkpoint resumption

## Requirements

```bash
pip install -r requirements.txt
```

**Main dependencies:**
- PyTorch 2.0+
- Flash Attention 2
- Rotary Embedding Torch
- NeuCodec (with modifications - see below)
- TensorBoard
- einops
- pandas

## NeuCodec Setup

⚠️ **Important**: The official NeuCodec repository doesn't include the `decode_emb()` method needed for this project. You need to add it manually:

### Option 1: Install from local modified version
```bash
# The neucodec folder in this repo already includes the modification
cd neucodec
pip install -e .
```

### Option 2: Modify official NeuCodec
If you install from the official repo, add this method to the `NeuCodec` class in `neucodec/model.py`:

```python
def decode_emb(self, emb: torch.Tensor) -> torch.Tensor:
    """
    Decode continuous embeddings directly to audio (bypasses quantization).
    
    Args:
        emb: torch.Tensor [B, 2048, F], prior embedding from encoder
            - B: batch size
            - 2048: embedding dimension
            - F: number of frames (at 50Hz, frame_rate)

    Returns:
        recon: torch.Tensor [B, 1, T], reconstructed 24kHz audio waveform
            - B: batch size
            - 1: mono channel
            - T: time samples (T ≈ F * 480, since hop_length=480)
    """
    # Project from 2048 to 1024 dimensions
    out = self.fc_post_a(emb.transpose(1, 2)).transpose(1, 2)
    
    # Generate audio through vocoder (skip quantization)
    recon = self.generator(out.transpose(1, 2), vq=False)[0]
    
    return recon
```

This method is essential for:
- Converting the continuous embeddings from the flow matching model to audio
- Bypassing the discrete quantization step during inference
- Maintaining differentiability for potential fine-tuning

## Dataset Preparation

This implementation uses the [LJSpeech dataset](https://keithito.com/LJ-Speech-Dataset/):

1. **Download LJSpeech**:
```bash
wget https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2
tar -xvjf LJSpeech-1.1.tar.bz2
```

2. **Preprocess audio to embeddings**:
```bash
python preprocess_audio.py --audio_dir LJSpeech-1.1/wavs --output_dir LJSpeech-1.1/emb_arrays
```

This converts 16kHz WAV files → 24kHz → NeuCodec embeddings (saves as `.npy` files).

3. **Verify structure**:
```
LJSpeech-1.1/
├── metadata.csv              # Full transcripts
├── metadata_abbreviated.csv  # Subset for quick testing
├── wavs/                     # Original audio files
├── wavs_16k/                 # Downsampled (optional)
└── emb_arrays/               # Preprocessed embeddings
    ├── LJ001-0001.npy
    ├── LJ001-0002.npy
    └── ...
```

## Training

### Single GPU
```bash
python train.py
```

### Multi-GPU (DDP)
```bash
torchrun --nproc_per_node=4 train.py
```

### Configuration
Edit `config.py` to adjust:
- **Model dimensions**: `embed_dim`, `num_heads`, `num_layers`
- **Training params**: `learning_rate`, `batch_size`, `epochs`
- **Decoder channels**: `channels=[384, 256, 192, 128, 64]`
- **Paths**: `audio_arr_dir`, `transcript_file`, `logdir`

### Monitoring
```bash
tensorboard --logdir logs/exp_3
```

Metrics logged:
- Training loss (velocity + duration)
- Validation loss
- Learning rate

## Inference

```bash
python infer.py \
    --ckpt snapshots/model_best.pt \
    --text "Hello, this is a test." \
    --output output.wav \
    --num_steps 10
```

**Parameters:**
- `--ckpt`: Path to trained checkpoint
- `--text`: Input text to synthesize
- `--output`: Output WAV file path
- `--num_steps`: Number of ODE integration steps (higher = better quality, slower)

## Project Structure

```
.
├── model/
│   ├── encoder.py          # Text encoder with sliding attention
│   ├── decoder.py          # CFM decoder with U-Net architecture
│   └── model.py           # Main TTSModel
├── neucodec/              # Modified NeuCodec (includes decode_emb)
├── config.py              # Configuration dataclasses
├── data.py                # Dataset and data loading
├── train.py               # Distributed training script
├── infer.py               # Inference script
├── requirements.txt       # Python dependencies
├── logs/                  # TensorBoard logs
├── snapshots/            # Model checkpoints
└── LJSpeech-1.1/         # Dataset directory
```

## Key Implementation Details

### Conditional Flow Matching
- Uses **Optimal Transport (OT)** conditional paths
- Linear interpolation: `x_t = t * x1 + (1-t) * x0`
- Target velocity: `v_t = x1 - x0`
- Training: Predict velocity at random timesteps
- Inference: Euler ODE integration from noise to audio

### Alignment
- **Monotonic Alignment Search** finds optimal text-audio alignment
- Duration predictor learns from MAS ground truth
- Inference uses predicted durations (no MAS needed)

### Attention Mechanism
- **Sliding window attention** (encoder): Reduces memory for long sequences
- **Full self-attention** (decoder): Captures global audio dependencies
- **Flash Attention 2** for both: Efficient memory and speed

### Training Tips
1. Start with a small subset (`metadata_abbreviated.csv`) to validate pipeline
2. Use gradient clipping (`grad_clip=1.0`) to stabilize training
3. Warmup learning rate for first 100 steps
4. Monitor duration prediction loss - should decrease steadily
5. Increase `num_steps` gradually during inference (start with 5)

## Known Issues & Limitations

1. **Vocabulary**: Current `char2idx` has 75 characters. Extend for multilingual support.
2. **Duration predictor**: Uses ReLU activation - consider Softplus for smoother gradients
3. **Batch size**: Reduce if OOM errors occur (try 64 or 32)
4. **Inference speed**: ~10 steps = good quality, ~32 steps = best quality

## Citation

This implementation is based on:
- [Conditional Flow Matching](https://arxiv.org/abs/2210.02747)
- [VoiceBox](https://arxiv.org/abs/2306.15687) (duration modeling)
- [Rotary Embeddings](https://arxiv.org/abs/2104.09864)
- [Flash Attention](https://arxiv.org/abs/2205.14135)

NeuCodec:
```bibtex
@misc{neucodec2024,
  author = {Neuphonic},
  title = {NeuCodec: High-Quality Neural Audio Codec},
  year = {2024},
  publisher = {GitHub},
  url = {https://github.com/neuphonic/neucodec}
}
```

## License

This project is for research and educational purposes. Check individual component licenses:
- NeuCodec: Apache 2.0
- LJSpeech: Public Domain

## Troubleshooting

### "AttributeError: 'NeuCodec' object has no attribute 'decode_emb'"
- **Cause**: Official NeuCodec doesn't have this method
- **Fix**: Use the modified version in `neucodec/` or add the method manually (see [NeuCodec Setup](#neucodec-setup))

### OOM during training
- Reduce `batch_size` in `config.py`
- Reduce `channels` or `num_layers`
- Use gradient checkpointing (not implemented yet)

### Poor audio quality
- Train longer (30+ epochs)
- Increase `num_steps` during inference (16-32)
- Check if duration predictor is converging
- Verify audio preprocessing (sample rate, normalization)

### Validation loss not decreasing
- Check data quality (transcripts match audio?)
- Reduce learning rate
- Increase warmup steps
- Verify alignment quality (visualize MAS paths)

## Future Improvements

- [ ] Add gradient checkpointing for larger models
- [ ] Implement speaker embeddings for multi-speaker TTS
- [ ] Add phoneme-based tokenization (e.g., IPA, ARPABET)
- [ ] Distillation for faster inference
- [ ] ONNX export for deployment
- [ ] Web demo interface

## Acknowledgments

- **Neuphonic** for NeuCodec
- **Keith Ito** for LJSpeech dataset
- **PyTorch** and **HuggingFace** teams
- **Flash Attention** authors

## Contact

For questions or issues, please open a GitHub issue or contact the maintainers.

---

**Happy synthesizing! 🎤🎵**
