"""Logging setup: one format, the terminal and an optional log file, for every entry point.

Inputs: the level and format from SETTINGS["logging"], and the log file from SETTINGS["paths"].
Outputs: the root logger configured; every module's logging.getLogger(__name__) writes through it.
Used by: main.py (terminal and logs/pipeline.log); later api.py (terminal only).
Why: the pipeline and the API log the same way from one setup, and no module ever prints.
"""

import logging
from pathlib import Path

HANDLER_NAMES = ("pipeline-terminal", "pipeline-file")


def configure_logging(
    level: str, log_format: str, log_file: Path | None = None
) -> None:
    """Send log records to the terminal and, when given, to a log file, in one format.

    Inputs: level, a logging level name such as "INFO"; log_format, a logging format string;
    log_file, the file to append to (its folder is created), or None for the terminal only.
    Outputs: None; ValueError if level is not a logging level name, before anything changes.
    Why: a second call replaces only the handlers it added before, so lines are never duplicated
    and handlers added by others, such as pytest's capture, stay in place.
    """
    if not isinstance(logging.getLevelName(level), int):
        raise ValueError(
            f"Unknown log level {level!r}; use DEBUG, INFO, WARNING, ERROR or CRITICAL"
        )
    root = logging.getLogger()
    for handler in [old for old in root.handlers if old.get_name() in HANDLER_NAMES]:
        root.removeHandler(handler)
        handler.close()
    handlers = {HANDLER_NAMES[0]: logging.StreamHandler()}
    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers[HANDLER_NAMES[1]] = logging.FileHandler(log_file, encoding="utf-8")
    formatter = logging.Formatter(log_format)
    for name, handler in handlers.items():
        handler.set_name(name)
        handler.setFormatter(formatter)
        root.addHandler(handler)
    root.setLevel(level)
