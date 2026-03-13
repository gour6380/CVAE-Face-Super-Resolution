from __future__ import annotations

from pathlib import Path

from logger import close_writer, create_logger, create_tensorboard_writer


def test_create_logger_writes_file(tmp_path):
    log_file = tmp_path / "app.log"
    logger = create_logger(log_file, name="test.logger")
    logger.info("hello")
    assert log_file.exists()
    assert "hello" in log_file.read_text(encoding="utf-8")


def test_tensorboard_writer_optional(tmp_path):
    writer = create_tensorboard_writer(tmp_path / "tb")
    # If tensorboard dependency is installed, writer is active; otherwise None fallback is allowed.
    if writer is not None:
        writer.add_scalar("test/value", 1.0, 1)
    close_writer(writer)
    assert (tmp_path / "tb").exists()
