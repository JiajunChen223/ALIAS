import json

import numpy as np
import pytest
import torch

from alias.data import TrainingSampler
from alias.evaluate import main as evaluate
from alias.predict import main as predict
from alias.runtime import load_checkpoint
from alias.train import main as train


def make_inputs(tmp_path):
    rng = np.random.default_rng(3)
    r = rng.random((2, 3), dtype=np.float32)
    r /= r.sum(axis=1, keepdims=True)
    target = rng.random((20, 20, 3), dtype=np.float32)
    np.save(tmp_path / "response.npy", r)
    np.savez(tmp_path / "scene.npz", target=target)
    np.save(
        tmp_path / "origins.npy",
        np.array([[0, 0], [0, 4], [4, 0], [4, 4]], dtype=np.int64),
    )
    manifest = {
        "split": "train",
        "response": "response.npy",
        "records": [
            {
                "scene_id": "synthetic",
                "split": "train",
                "path": "scene.npz",
                "origins": "origins.npy",
            }
        ],
    }
    config = {
        "dataset": "synthetic_unit_test",
        "hsi_channels": 3,
        "msi_channels": 2,
        "geometry": {"scale": 2, "kernel_size": 4, "sigma": 1.0, "phase": [1, 1]},
        "bands": [0, 1, 2],
        "data_mode": "simulated",
        "model": {"variant": "full"},
        "training": {
            "seed": 0,
            "updates": 2,
            "learning_rate": 0.001,
            "gradient_clip_norm": 10.0,
            "batch_size": 1,
            "crop_size": 16,
        },
    }
    for name, value in [("train.json", manifest), ("config.json", config)]:
        (tmp_path / name).write_text(json.dumps(value))
    return config, manifest


def test_sampler_resume_and_train_split(tmp_path):
    config, manifest = make_inputs(tmp_path)
    sampler = TrainingSampler(tmp_path / "train.json", config)
    sampler.next_batch()
    state = sampler.state_dict()
    expected = sampler.next_batch()
    restored = TrainingSampler(tmp_path / "train.json", config)
    restored.load_state_dict(state)
    actual = restored.next_batch()
    for key in expected:
        np.testing.assert_array_equal(expected[key], actual[key])
    manifest["records"][0]["split"] = "test"
    (tmp_path / "train.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="training record"):
        TrainingSampler(tmp_path / "train.json", config)


def test_cpu_synthetic_cli_roundtrip(tmp_path):
    config, _ = make_inputs(tmp_path)
    train(
        [
            "--config",
            str(tmp_path / "config.json"),
            "--manifest",
            str(tmp_path / "train.json"),
            "--output",
            str(tmp_path / "run"),
            "--device",
            "cpu",
            "--save-every",
            "1",
        ]
    )
    checkpoint = load_checkpoint(tmp_path / "run/last.pt")
    assert checkpoint["successful_updates"] == 2
    assert all(torch.isfinite(v).all() for v in checkpoint["model"].values())
    sampler = TrainingSampler(tmp_path / "train.json", config)
    batch = sampler.next_batch()
    np.savez(
        tmp_path / "observations.npz",
        lr_hsi=batch["lr_hsi"][0],
        hr_msi=batch["hr_msi"][0],
    )
    np.save(tmp_path / "reference.npy", batch["target"][0])
    predict(
        [
            "--checkpoint",
            str(tmp_path / "run/last.pt"),
            "--input",
            str(tmp_path / "observations.npz"),
            "--output",
            str(tmp_path / "prediction.npy"),
            "--device",
            "cpu",
        ]
    )
    result = np.load(tmp_path / "prediction.npy", allow_pickle=False)
    assert result.shape == (16, 16, 3) and np.isfinite(result).all()
    evaluation = {
        "records": [
            {
                "scene_id": "synthetic",
                "reference": "reference.npy",
                "prediction": "prediction.npy",
            }
        ]
    }
    (tmp_path / "evaluation.json").write_text(json.dumps(evaluation))
    evaluate(
        [
            "--config",
            str(tmp_path / "config.json"),
            "--manifest",
            str(tmp_path / "evaluation.json"),
            "--output",
            str(tmp_path / "scores.json"),
        ]
    )
    scores = json.loads((tmp_path / "scores.json").read_text())
    assert scores["scene_count"] == 1
    assert set(scores["macro"]) == {"MPSNR_dB", "MSSIM_Wang", "SAM_degrees", "ERGAS"}


def test_observed_sensor_rr_sampling(tmp_path):
    config, manifest = make_inputs(tmp_path)
    config["data_mode"] = "observed_rr"
    config["geometry"] = {"scale": 3, "kernel_size": 9, "sigma": 2.0, "phase": [1, 1]}
    config["training"]["crop_size"] = 12
    rng = np.random.default_rng(9)
    np.savez(
        tmp_path / "scene.npz",
        hsi=rng.random((24, 24, 3), dtype=np.float32),
        msi=rng.random((72, 72, 2), dtype=np.float32),
    )
    sampler = TrainingSampler(tmp_path / "train.json", config)
    batch = sampler.next_batch()
    assert batch["target"].shape == (1, 12, 12, 3)
    assert batch["lr_hsi"].shape == (1, 4, 4, 3)
    assert batch["hr_msi"].shape == (1, 12, 12, 2)
    assert batch["region_mask"].all() and batch["lr_region_mask"].all()
