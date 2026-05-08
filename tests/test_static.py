from pathlib import Path

import yaml


def test_default_config_has_four_channels():
    config = yaml.safe_load(Path("configs/default.yaml").read_text(encoding="utf-8"))
    assert len(config["data"]["channel_indices"]) == 4
    assert config["data"]["channel_indices"] == [2, 1, 0, 3]
