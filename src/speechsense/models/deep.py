"""Compact PyTorch CNN (log-Mel) and LSTM (sequential MFCC) emotion classifiers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from speechsense.exceptions import ModelingError


@dataclass(frozen=True)
class CNNConfig:
    """Configuration for the compact 2D Log-Mel spectrogram CNN."""

    in_channels: int = 1
    num_classes: int = 8
    base_channels: int = 16
    hidden_dim: int = 64
    dropout: float = 0.35
    use_masked_pooling: bool = True

    def __post_init__(self) -> None:
        if self.in_channels <= 0 or self.num_classes <= 1:
            raise ModelingError("in_channels must be >= 1 and num_classes must be >= 2.")
        if self.base_channels <= 0 or self.hidden_dim <= 0:
            raise ModelingError("base_channels and hidden_dim must be positive.")
        if not (0.0 <= self.dropout < 1.0):
            raise ModelingError("dropout must be in [0, 1).")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LSTMConfig:
    """Configuration for the compact sequential MFCC LSTM classifier."""

    input_size: int = 40
    num_classes: int = 8
    hidden_size: int = 64
    num_layers: int = 2
    bidirectional: bool = True
    dropout: float = 0.3
    head_hidden_dim: int = 64
    temporal_downsample: int = 2

    def __post_init__(self) -> None:
        if self.input_size <= 0 or self.num_classes <= 1:
            raise ModelingError("input_size must be >= 1 and num_classes must be >= 2.")
        if self.hidden_size <= 0 or self.num_layers <= 0 or self.head_hidden_dim <= 0:
            raise ModelingError("hidden_size, num_layers, and head_hidden_dim must be positive.")
        if not (0.0 <= self.dropout < 1.0):
            raise ModelingError("dropout must be in [0, 1).")
        if self.temporal_downsample < 1:
            raise ModelingError("temporal_downsample must be >= 1.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    """Count total or trainable parameters in a PyTorch module."""
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def _validate_lengths(lengths: Tensor, batch_size: int, max_time: int) -> Tensor:
    if lengths.ndim != 1 or lengths.shape[0] != batch_size:
        raise ModelingError(
            f"lengths must be 1D with batch size {batch_size}, got shape {tuple(lengths.shape)}."
        )
    if lengths.dtype not in (torch.int32, torch.int64, torch.int16, torch.uint8):
        raise ModelingError(f"lengths must have integer dtype, got {lengths.dtype}.")
    lengths_long = lengths.to(dtype=torch.int64)
    if torch.any(lengths_long < 1) or torch.any(lengths_long > max_time):
        raise ModelingError(
            f"lengths entries must lie in [1, {max_time}], got "
            f"[{int(lengths_long.min())}, {int(lengths_long.max())}]."
        )
    return lengths_long


class LogMelCNN(nn.Module):
    """Compact 4-block 2D CNN over fixed-shape log-Mel spectrograms ``(B, 1, F, T)``."""

    def __init__(self, config: CNNConfig) -> None:
        super().__init__()
        self.config = config
        c1 = config.base_channels
        c2 = c1 * 2
        c3 = c1 * 4
        c4 = c1 * 6
        spatial_drop = config.dropout * 0.5

        self.features = nn.Sequential(
            nn.Conv2d(config.in_channels, c1, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(c1, c2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=spatial_drop),
            nn.Conv2d(c2, c3, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c3),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=spatial_drop),
            nn.Conv2d(c3, c4, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c4),
            nn.ReLU(inplace=True),
        )
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(p=config.dropout),
            nn.Linear(c4 * 2, config.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=config.dropout),
            nn.Linear(config.hidden_dim, config.num_classes),
        )

    def forward(self, x: Tensor, lengths: Tensor | None = None) -> Tensor:
        if x.ndim != 4 or x.shape[1] != self.config.in_channels:
            raise ModelingError(
                f"LogMelCNN expects 4D input (B, {self.config.in_channels}, n_mels, T), "
                f"got shape {tuple(x.shape)}."
            )
        if x.shape[2] < 8 or x.shape[3] < 8:
            raise ModelingError(
                f"LogMelCNN spatial dims must be >= 8 for 3 pooling stages, got {tuple(x.shape)}."
            )

        batch_size, _, _, orig_time = x.shape
        feat = self.features(x)  # (B, C4, F', T')
        pooled_time = feat.shape[3]

        if self.config.use_masked_pooling and lengths is not None:
            valid_lengths = _validate_lengths(lengths, batch_size, orig_time)
            # Three stride-2 MaxPool2d layers divide time length by 8 (floor), clamped >= 1.
            down_lengths = torch.clamp(valid_lengths // 8, min=1, max=pooled_time).to(feat.device)
            time_grid = torch.arange(pooled_time, device=feat.device).unsqueeze(0)
            mask = (time_grid < down_lengths.unsqueeze(1)).unsqueeze(1)  # (B, 1, T')

            freq_mean = feat.mean(dim=2)  # (B, C4, T')
            mask_f = mask.to(dtype=freq_mean.dtype)
            t_mean = (freq_mean * mask_f).sum(dim=2) / mask_f.sum(dim=2).clamp(min=1.0)

            freq_max = feat.amax(dim=2)  # (B, C4, T')
            neg_inf = torch.finfo(freq_max.dtype).min
            t_max = freq_max.masked_fill(~mask, neg_inf).amax(dim=2)
            pooled = torch.cat([t_mean, t_max], dim=1)
        else:
            t_mean = self.adaptive_pool(feat).flatten(1)
            t_max = feat.amax(dim=(2, 3))
            pooled = torch.cat([t_mean, t_max], dim=1)

        return self.classifier(pooled)


class MFCCLSTM(nn.Module):
    """Compact padded-sequence LSTM classifier over MFCC sequences ``(B, T, n_mfcc)``."""

    def __init__(self, config: LSTMConfig) -> None:
        super().__init__()
        self.config = config
        self.lstm = nn.LSTM(
            input_size=config.input_size,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            batch_first=True,
            dropout=config.dropout if config.num_layers > 1 else 0.0,
            bidirectional=config.bidirectional,
        )
        out_dim = config.hidden_size * (2 if config.bidirectional else 1)
        self.classifier = nn.Sequential(
            nn.Dropout(p=config.dropout),
            nn.Linear(out_dim * 2, config.head_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=config.dropout),
            nn.Linear(config.head_hidden_dim, config.num_classes),
        )

    def forward(self, x: Tensor, lengths: Tensor | None = None) -> Tensor:
        if x.ndim != 3 or x.shape[2] != self.config.input_size:
            raise ModelingError(
                f"MFCCLSTM expects 3D input (B, T, {self.config.input_size}), "
                f"got shape {tuple(x.shape)}."
            )

        batch_size, max_time, _ = x.shape
        if lengths is None:
            valid_lengths = torch.full((batch_size,), max_time, dtype=torch.int64)
        else:
            valid_lengths = _validate_lengths(lengths, batch_size, max_time)

        ds = self.config.temporal_downsample
        if ds > 1:
            # Exact padding-invariant stride: max sampled index (k-1)*ds < valid_len.
            x = x[:, ::ds, :]
            valid_lengths = torch.clamp((valid_lengths + ds - 1) // ds, min=1, max=x.shape[1])
            max_time = x.shape[1]

        lengths_cpu = valid_lengths.to(device="cpu", dtype=torch.int64)
        packed = pack_padded_sequence(x, lengths_cpu, batch_first=True, enforce_sorted=False)
        packed_out, (h_n, _) = self.lstm(packed)
        seq_out, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=max_time)

        # Extract true final unpadded hidden state(s) from the top LSTM layer.
        last_state = torch.cat([h_n[-2], h_n[-1]], dim=1) if self.config.bidirectional else h_n[-1]

        # Masked mean pooling strictly over unpadded frames.
        time_grid = torch.arange(max_time, device=seq_out.device).unsqueeze(0)
        mask = (time_grid < valid_lengths.to(seq_out.device).unsqueeze(1)).unsqueeze(2)
        mask_f = mask.to(dtype=seq_out.dtype)
        mean_pool = (seq_out * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)

        pooled = torch.cat([last_state, mean_pool], dim=1)
        return self.classifier(pooled)


def build_deep_model(model_type: str, config_dict: dict[str, Any]) -> nn.Module:
    """Instantiate a CNN or LSTM model from a serialized config dict."""
    normalized = model_type.strip().lower()
    if normalized == "cnn":
        return LogMelCNN(CNNConfig(**config_dict))
    if normalized == "lstm":
        return MFCCLSTM(LSTMConfig(**config_dict))
    raise ModelingError(f"Unsupported deep model_type: {model_type!r} (expected 'cnn' or 'lstm').")
