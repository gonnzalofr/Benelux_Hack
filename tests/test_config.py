import pytest

from benelux_hack import config


@pytest.fixture
def env_file(tmp_path, monkeypatch):
    monkeypatch.delenv("ROBOT_FOLLOWER_PORT", raising=False)
    monkeypatch.delenv("ROBOT_LEADER_PORT", raising=False)
    path = tmp_path / ".env"
    path.write_text("# comment\nROBOT_FOLLOWER_PORT='COM7'\nROBOT_LEADER_PORT=\n", encoding="utf-8")
    return path


def test_reads_quoted_value_from_env_file(env_file):
    assert config.get("ROBOT_FOLLOWER_PORT", env_file) == "COM7"


def test_real_env_var_wins_over_file(env_file, monkeypatch):
    monkeypatch.setenv("ROBOT_FOLLOWER_PORT", "/dev/ttyACM0")
    assert config.get("ROBOT_FOLLOWER_PORT", env_file) == "/dev/ttyACM0"


def test_require_explains_how_to_fix_empty_value(env_file):
    with pytest.raises(RuntimeError, match="ROBOT_LEADER_PORT is not set"):
        config.require("ROBOT_LEADER_PORT", path=env_file)
