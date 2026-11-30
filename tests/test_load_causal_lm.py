"""Readers whose parts do not all support sdpa (Gemma 4 E2B/E4B: an audio tower without it) still load: sdpa
everywhere it exists, eager only for the audio part. Other load errors are not swallowed."""

import pytest

transformers = pytest.importorskip("transformers")

from vegaml._common import load_causal_lm  # noqa: E402


class _Cfg(transformers.PretrainedConfig):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.text_config = transformers.PretrainedConfig()
        self.vision_config = transformers.PretrainedConfig()
        self.audio_config = transformers.PretrainedConfig()


def test_plain_reader_gets_sdpa(monkeypatch):
    seen = []
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained",
                        lambda path, **kw: seen.append(kw["attn_implementation"]) or "model")
    assert load_causal_lm("x", dtype="bf16") == "model"
    assert seen == ["sdpa"]


def test_audio_part_without_sdpa_falls_back_only_there(monkeypatch):
    seen = []

    def fake(path, **kw):
        seen.append(kw["attn_implementation"])
        if kw["attn_implementation"] == "sdpa":
            raise ValueError("Gemma4AudioModel does not support an attention implementation through "
                             "torch.nn.functional.scaled_dot_product_attention yet.")
        return "model"

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", fake)
    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", lambda path, **kw: _Cfg())
    assert load_causal_lm("x") == "model"
    assert seen[0] == "sdpa"
    assert seen[1] == {"text_config": "sdpa", "vision_config": "sdpa", "audio_config": "eager"}


def test_other_errors_are_not_swallowed(monkeypatch):
    def fake(path, **kw):
        raise ValueError("some other problem")

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", fake)
    with pytest.raises(ValueError, match="some other problem"):
        load_causal_lm("x")
