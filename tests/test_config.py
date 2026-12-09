import pytest

from clinical_risk.config import Config, load_config


def test_unknown_keys_are_rejected(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("seeed: 1\n")
    with pytest.raises(ValueError, match="Unknown"):
        load_config(path)


def test_lists_become_tuples_and_fingerprint_tracks_settings(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("budgets: [0.1, 0.2]\n")
    config = load_config(path)
    assert config.budgets == (0.1, 0.2)
    assert config.fingerprint() != Config().fingerprint()
    assert Config(results_dir="elsewhere").fingerprint() == Config().fingerprint()
