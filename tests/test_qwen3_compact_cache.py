import hashlib

import torch

from gae_wam.datasets.lerobot.robot_video_dataset import RobotVideoDataset


def test_compact_qwen_cache_expands_to_configured_context_length(tmp_path):
    prompt = "robot instruction"
    context_len = 8
    hidden_dim = 4
    token_indices = torch.tensor([0, 3, 7], dtype=torch.int16)
    compact_hidden = torch.arange(12, dtype=torch.bfloat16).reshape(3, hidden_dim)
    digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    torch.save(
        {
            "cache_format": "qwen3_flux2_compact_v1",
            "qwen_context_len": context_len,
            "text_hidden_states": compact_hidden,
            "text_attention_mask": torch.ones(3, dtype=torch.bool),
            "text_token_indices": token_indices,
        },
        tmp_path / f"{digest}.qwen3_flux2_len{context_len}.pt",
    )

    dataset = RobotVideoDataset.__new__(RobotVideoDataset)
    dataset.qwen_text_cache_dir = str(tmp_path)
    dataset.qwen_text_cache_format = "qwen3_flux2"
    dataset.qwen_context_len = context_len
    hidden, mask = dataset._get_cached_qwen_context(prompt)

    assert hidden.shape == (context_len, hidden_dim)
    assert mask.tolist() == [True, False, False, True, False, False, False, True]
    assert torch.equal(hidden[token_indices.long()], compact_hidden)
    assert torch.count_nonzero(hidden[~mask]) == 0
