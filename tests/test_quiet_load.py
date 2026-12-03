"""Load-time notices go through logging, never stdout.

A caller that uses stdout as its channel (an MCP server over stdio, a JSON pipe) must not get loose
text in the middle of its protocol just because a checkpoint was loaded. The notices still reach a
user who never configured logging: they are WARNINGs, which Python's last-resort handler prints to
stderr.
"""
import json
import logging

import numpy as np
import torch

import vegaml
import vegaml._api as api
from vegaml._common import VegaEngine, adapter_state, attach_adapter, set_cpu_threads

CFG = {
    "backbone_name": "dummy", "d_model": 12, "feature_layers": [0, 1], "option_layers": [1],
    "latent_dim": 8, "world_dim": 8, "proj_hidden": 16, "n_steps": 4, "dt_max": 0.5,
    "settle_eps": 1e-3, "dropout": 0.0, "feature_dropout": 0.0, "ssm_state": 4,
    "max_len": 512, "opt_max_tokens": 32,
}
CALIBRATION = {
    "theta": np.zeros((3, 5)).tolist(),
    "conformal": {"choice": {"0.1": 0.5}, "boolean": {"0.1": 0.5}, "score": {"0.1": 0.5}},
    "abstain_threshold": {"0.1": 0.3}, "default_risk": "0.1", "unbound_threshold": 100.0,
}


class _Perception:
    """Stands in for the frozen reader, so a checkpoint loads with no weights and no network."""

    def __init__(self, backbone, device, feature_layers, option_layers, quantize=None):
        self.feature_layers = list(feature_layers)
        self.option_layers = list(option_layers)


def _model_dir(path, calibration=None):
    cfg = dict(CFG, calibration=calibration) if calibration else dict(CFG)
    (path / "vega_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    torch.manual_seed(0)
    engine = VegaEngine(12, 2, 1, cfg).eval()
    from safetensors.torch import save_file
    save_file(engine.state_dict(), str(path / "engine.safetensors"))
    (path / "adapters").mkdir()
    return engine


def _adapter_meta(name, **extra):
    return dict({"name": name, "rank": 2, "alpha": 2.0, "calibration": {"theta": np.zeros((3, 5)).tolist()}},
                **extra)


def _load(monkeypatch, path, **kw):
    monkeypatch.setattr(api, "Perception", _Perception)
    monkeypatch.setattr(torch, "get_num_threads", lambda: 1)   # keep the thread notice out of these tests
    return vegaml.load(str(path), device="cpu", **kw)


def _records(caplog, logger):
    return [r for r in caplog.records if r.name == logger]


def test_thread_notice_goes_to_logging_not_stdout(monkeypatch, capsys, caplog):
    caplog.set_level(logging.WARNING, logger="vegaml._common")
    monkeypatch.setattr(torch, "get_num_threads", lambda: 4)

    assert set_cpu_threads() == 4

    assert capsys.readouterr().out == ""
    [rec] = _records(caplog, "vegaml._common")
    assert rec.levelno == logging.WARNING
    assert rec.getMessage() == (
        "vega: 4 torch threads on CPU, torch's default. The best value here belongs to the "
        "reader: on the shipped Qwen3.5 readers one thread measured 4.9x faster than four, "
        "with identical answers, while a plain-transformer reader preferred four. Pass "
        "threads=N to vegaml.load(); bench/cpu_path.py sweeps it on this box.")


def test_load_notices_go_to_logging_not_stdout(tmp_path, monkeypatch, capsys, caplog):
    caplog.set_level(logging.WARNING, logger="vegaml._api")
    _model_dir(tmp_path)   # no calibration block
    (tmp_path / "adapters" / "a.json").write_text(json.dumps(_adapter_meta("ungated")), encoding="utf-8")
    foreign = _adapter_meta("foreign", gate_trained=True, base_engine_sha256="0" * 64)
    (tmp_path / "adapters" / "b.json").write_text(json.dumps(foreign), encoding="utf-8")

    _load(monkeypatch, tmp_path)

    assert capsys.readouterr().out == ""
    recs = _records(caplog, "vegaml._api")
    assert [r.levelno for r in recs] == [logging.WARNING] * 3
    assert [r.getMessage() for r in recs] == [
        "vega: no calibration block in vega_config.json, so probabilities are raw and "
        "prediction_set is None. vegaml.calibrate(model_dir, examples, questions) "
        "refits it on your own labelled examples.",
        "vega: adapter 'ungated' has no trained gate (fitted without replay data); load it with "
        "adapters=\"on\" to use it",
        "vega: adapter 'foreign' was trained on a different base engine - skipped",
    ]


def test_all_adapters_on_notice_goes_to_logging_not_stdout(tmp_path, monkeypatch, capsys, caplog):
    caplog.set_level(logging.WARNING, logger="vegaml._api")
    engine = _model_dir(tmp_path, calibration=CALIBRATION)
    from safetensors.torch import save_file
    for name in ("first", "second"):
        j = attach_adapter(engine, rank=2, alpha=2.0)
        save_file(adapter_state(engine, j), str(tmp_path / "adapters" / (name + ".safetensors")))
        (tmp_path / "adapters" / (name + ".json")).write_text(
            json.dumps(_adapter_meta(name, gate_trained=True)), encoding="utf-8")

    _load(monkeypatch, tmp_path, adapters="on")

    assert capsys.readouterr().out == ""
    [rec] = _records(caplog, "vegaml._api")
    assert rec.levelno == logging.WARNING
    assert rec.getMessage() == "vega: 2 adapters all on at once; \"auto\" lets each question pick"
