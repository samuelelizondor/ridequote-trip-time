"""Tests for src/logger.py: configure_logging sends records to the terminal and a log file.

Unit tests check the format, the level, the optional file, that a second call never duplicates
lines and keeps other handlers; the integration test uses the logging settings in config.yaml.
"""

import logging

import pytest

from src.logger import configure_logging

FORMAT = "%(levelname)s | %(name)s | %(message)s"


@pytest.fixture(name="root")
def fixture_root():
    """The root logger; handlers and level added by a test are removed afterwards."""
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    yield root
    for handler in [added for added in root.handlers if added not in handlers]:
        root.removeHandler(handler)
        handler.close()
    root.setLevel(level)


def test_unit_logs_to_terminal_and_new_log_folder_in_one_format(tmp_path, root, capsys):
    """Records at or above the level reach the terminal and the file; the log folder is created."""
    log_file = tmp_path / "logs" / "pipeline.log"

    configure_logging("INFO", FORMAT, log_file)
    logging.getLogger("src.demo").info("Loaded %s rows", 3)
    logging.getLogger("src.demo").debug("below the level")

    assert "INFO | src.demo | Loaded 3 rows" in log_file.read_text(encoding="utf-8")
    assert "INFO | src.demo | Loaded 3 rows" in capsys.readouterr().err
    assert "below the level" not in log_file.read_text(encoding="utf-8")
    assert root.level == logging.INFO


def test_unit_second_call_replaces_only_its_own_handlers(tmp_path, root):
    """Calling twice never duplicates lines, and a handler added by someone else stays."""
    log_file = tmp_path / "pipeline.log"
    other = logging.NullHandler()
    root.addHandler(other)
    before = len(root.handlers)

    configure_logging("INFO", FORMAT, log_file)
    configure_logging("INFO", FORMAT, log_file)
    logging.getLogger("src.demo").info("once")

    assert len(root.handlers) == before + 2
    assert other in root.handlers
    assert log_file.read_text(encoding="utf-8").count("once") == 1


def test_unit_without_log_file_logs_to_terminal_only(root):
    """With no log file (the API's case) only the terminal handler is added."""
    before = len(root.handlers)

    configure_logging("WARNING", FORMAT)

    assert len(root.handlers) == before + 1
    assert root.level == logging.WARNING


def test_unit_unknown_level_raises_before_any_change(root):
    """A typo in the level stops with a clear ValueError and leaves the handlers untouched."""
    before = list(root.handlers)

    with pytest.raises(ValueError, match="Unknown log level 'LOUD'"):
        configure_logging("LOUD", FORMAT)
    assert root.handlers == before


def test_integration_config_yaml_settings_configure_logging(tmp_path, root):
    """The level and format in config.yaml produce the pipeline's log line shape."""
    from src.config import CONFIG_PATH, load_config

    settings = load_config(CONFIG_PATH)["logging"]
    log_file = tmp_path / "pipeline.log"

    configure_logging(settings["level"], settings["format"], log_file)
    logging.getLogger("src.main").info("RideQuote pipeline: start")

    assert " | INFO | src.main | RideQuote pipeline: start" in log_file.read_text(
        encoding="utf-8"
    )
