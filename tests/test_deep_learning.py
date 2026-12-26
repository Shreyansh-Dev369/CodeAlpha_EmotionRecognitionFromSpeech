"""Focused synthetic CPU unit tests and smoke runs for LogMelCNN and MFCCLSTM."""

from __future__ import annotations

from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("sklearn")

from torch.utils.data import DataLoader  # noqa: E402

from speechsense.config import EMOTION_LABELS  # noqa: E402
from speechsense.data.deep_datasets import (  # noqa: E402
    LogMelDataset,
    MFCCSequenceDataset,
    apply_masked_channel_normalization,
    compute_balanced_class_weights,
    compute_masked_channel_stats,
)
from speechsense.exceptions import ModelingError  # noqa: E402
from speechsense.models.deep import (  # noqa: E402
    MFCCLSTM,
    CNNConfig,
    LogMelCNN,
    LSTMConfig,
    count_parameters,
)
from speechsense.models.trainer import (  # noqa: E402
    TrainingConfig,
    load_deep_checkpoint,
    save_deep_checkpoint,
    train_classifier,
)
from speechsense.utils import set_global_seed  # noqa: E402


def test_cnn_and_lstm_shapes_and_compact_param_counts() -> None:
    cnn = LogMelCNN(CNNConfig(num_classes=8))
    lstm = MFCCLSTM(LSTMConfig(input_size=40, num_classes=8))

    assert count_parameters(cnn) < 250_000
    assert count_parameters(lstm) < 250_000

    x_mel = torch.randn(4, 1, 64, 474)
    lens_mel = torch.tensor([240, 300, 410, 474], dtype=torch.int64)
    logits_cnn = cnn(x_mel, lens_mel)
    assert logits_cnn.shape == (4, 8)
    assert torch.isfinite(logits_cnn).all()

    x_mfcc = torch.randn(4, 474, 40)
    logits_lstm = lstm(x_mfcc, lens_mel)
    assert logits_lstm.shape == (4, 8)
    assert torch.isfinite(logits_lstm).all()

    # Invalid shapes raise cleanly
    with pytest.raises(ModelingError, match="4D input"):
        cnn(torch.randn(4, 64, 474))
    with pytest.raises(ModelingError, match="3D input"):
        lstm(torch.randn(4, 1, 474, 40))


def test_train_vs_eval_mode_and_finite_loss() -> None:
    set_global_seed(11)
    model = LogMelCNN(CNNConfig(num_classes=8, dropout=0.5))
    x = torch.randn(4, 1, 64, 96)
    lengths = torch.tensor([60, 72, 80, 96], dtype=torch.int64)
    targets = torch.tensor([0, 2, 5, 7], dtype=torch.int64)

    model.train()
    out_train_1 = model(x, lengths)
    out_train_2 = model(x, lengths)
    loss = torch.nn.CrossEntropyLoss()(out_train_1, targets)
    assert torch.isfinite(loss)
    assert not torch.allclose(out_train_1, out_train_2)

    model.eval()
    with torch.inference_mode():
        out_eval_1 = model(x, lengths)
        out_eval_2 = model(x, lengths)
    assert torch.allclose(out_eval_1, out_eval_2)


def test_lstm_padding_invariance_and_length_validation() -> None:
    set_global_seed(7)
    lstm = MFCCLSTM(
        LSTMConfig(
            input_size=12,
            num_classes=8,
            hidden_size=16,
            num_layers=2,
            temporal_downsample=2,
        )
    )
    lstm.eval()

    x_a = torch.randn(2, 50, 12)
    x_b = x_a.clone()
    lengths = torch.tensor([19, 36], dtype=torch.int64)
    # Fill trailing padded timesteps with extreme values; stride + pack must ignore them.
    x_b[0, 19:, :] = 999.0
    x_b[1, 36:, :] = -999.0

    with torch.inference_mode():
        out_a = lstm(x_a, lengths)
        out_b = lstm(x_b, lengths)
    assert torch.allclose(out_a, out_b, atol=1e-5)

    with pytest.raises(ModelingError, match="lengths entries must lie"):
        lstm(x_a, torch.tensor([0, 36], dtype=torch.int64))
    with pytest.raises(ModelingError, match="lengths entries must lie"):
        lstm(x_a, torch.tensor([19, 51], dtype=torch.int64))


def test_masked_channel_normalization_and_class_weights() -> None:
    rng = np.random.default_rng(3)
    X_train = rng.normal(loc=2.0, scale=1.5, size=(6, 4, 20)).astype(np.float32)
    lengths = np.array([10, 12, 8, 15, 20, 11], dtype=np.int64)
    # Contaminate padded region of train; stats must ignore it.
    for i, valid_len in enumerate(lengths):
        X_train[i, :, valid_len:] = 1000.0

    stats = compute_masked_channel_stats(X_train, lengths)
    assert all(abs(m - 2.0) < 1.0 for m in stats.mean)

    normed = apply_masked_channel_normalization(X_train, lengths, stats)
    assert np.allclose(normed[0, :, 10:], 0.0)
    assert np.all(np.isfinite(normed))

    y_train = np.array([0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7], dtype=np.int64)
    weights = compute_balanced_class_weights(y_train, num_classes=8)
    assert weights.shape == (8,)
    assert float(weights[0]) > float(weights[1])
    assert torch.isclose(weights.mean(), torch.tensor(1.0), atol=1e-5)


def test_checkpoint_save_load_round_trip(tmp_path: Path) -> None:
    set_global_seed(99)
    cfg = LSTMConfig(input_size=12, num_classes=8, hidden_size=16, num_layers=1, dropout=0.0)
    model = MFCCLSTM(cfg)
    model.eval()

    x = torch.randn(3, 25, 12)
    lengths = torch.tensor([10, 18, 25], dtype=torch.int64)
    with torch.inference_mode():
        orig_logits = model(x, lengths)

    ckpt_path = tmp_path / "lstm.pt"
    save_deep_checkpoint(
        ckpt_path,
        model=model,
        model_type="lstm",
        model_config=cfg.to_dict(),
        metadata={"split_id": "abc123", "emotion_labels": list(EMOTION_LABELS)},
    )
    loaded, meta = load_deep_checkpoint(ckpt_path, map_location="cpu")
    assert meta["split_id"] == "abc123"
    with torch.inference_mode():
        loaded_logits = loaded(x, lengths)
    assert torch.allclose(orig_logits, loaded_logits, atol=1e-6)


@pytest.mark.parametrize("model_type", ["cnn", "lstm"])
def test_reproducible_cpu_smoke_training_loop(tmp_path: Path, model_type: str) -> None:
    rng = np.random.default_rng(21)
    n_train, n_val = 16, 8
    y_train = np.arange(n_train, dtype=np.int64) % 8
    y_val = np.arange(n_val, dtype=np.int64) % 8
    len_train = np.full(n_train, 24, dtype=np.int64)
    len_val = np.full(n_val, 24, dtype=np.int64)

    channels = 16 if model_type == "cnn" else 12
    X_train = rng.normal(size=(n_train, channels, 32)).astype(np.float32)
    X_val = rng.normal(size=(n_val, channels, 32)).astype(np.float32)

    if model_type == "cnn":
        train_ds: LogMelDataset | MFCCSequenceDataset = LogMelDataset(
            X_train, len_train, y_train, augment=False
        )
        val_ds: LogMelDataset | MFCCSequenceDataset = LogMelDataset(
            X_val, len_val, y_val, augment=False
        )
        m_cfg = CNNConfig(base_channels=8, hidden_dim=16, num_classes=8, dropout=0.1).to_dict()
        model_a = LogMelCNN(CNNConfig(**m_cfg))
        model_b = LogMelCNN(CNNConfig(**m_cfg))
    else:
        train_ds = MFCCSequenceDataset(X_train, len_train, y_train, augment=False)
        val_ds = MFCCSequenceDataset(X_val, len_val, y_val, augment=False)
        m_cfg = LSTMConfig(
            input_size=channels, hidden_size=12, num_layers=1, head_hidden_dim=16, dropout=0.0
        ).to_dict()
        model_a = MFCCLSTM(LSTMConfig(**m_cfg))
        model_b = MFCCLSTM(LSTMConfig(**m_cfg))

    t_cfg = TrainingConfig(
        model_type=model_type,
        epochs=2,
        batch_size=8,
        learning_rate=1e-3,
        early_stopping_patience=2,
        augment=False,
        seed=42,
        device="cpu",
    )
    cw = compute_balanced_class_weights(y_train, 8)

    def _run(model: torch.nn.Module, subdir: str) -> dict[str, object]:
        gen = torch.Generator().manual_seed(42)
        tr_loader = DataLoader(train_ds, batch_size=8, shuffle=True, generator=gen)
        va_loader = DataLoader(val_ds, batch_size=8, shuffle=False)
        return train_classifier(
            model=model,
            model_config=m_cfg,
            train_loader=tr_loader,
            val_loader=va_loader,
            config=t_cfg,
            emotion_labels=EMOTION_LABELS,
            output_dir=tmp_path / subdir,
            class_weights=cw,
        )

    set_global_seed(42)
    model_b.load_state_dict(model_a.state_dict())
    res_a = _run(model_a, f"{model_type}_a")
    res_b = _run(model_b, f"{model_type}_b")

    assert res_a["epochs_completed"] == 2
    assert res_a["history"][0]["train_loss"] == pytest.approx(  # type: ignore[index]
        res_b["history"][0]["train_loss"],
        abs=1e-5,  # type: ignore[index]
    )
    assert Path(str(res_a["checkpoint_path"])).is_file()
    assert Path(str(res_a["history_path"])).is_file()
    assert Path(str(res_a["config_path"])).is_file()
    loaded, _ = load_deep_checkpoint(Path(str(res_a["checkpoint_path"])))
    assert loaded is not None
