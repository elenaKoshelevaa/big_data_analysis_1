import logging
import os
from logging.handlers import RotatingFileHandler

_FORMAT = "%(asctime)s %(levelname)s %(name)s %(message)s"


def _file_handler(filename: str, level: int = logging.NOTSET) -> RotatingFileHandler:
    handler = RotatingFileHandler(f"logs/{filename}", maxBytes=5_000_000,
                                  backupCount=5, encoding="utf-8")
    handler.setFormatter(logging.Formatter(_FORMAT))
    handler.setLevel(level)
    return handler


def setup_logging() -> None:
    os.makedirs("logs", exist_ok=True)

    src_logger = logging.getLogger("src")
    if src_logger.handlers:
        return
    src_logger.setLevel(logging.INFO)
    src_logger.addHandler(_file_handler("application.log"))
    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter(_FORMAT))
    src_logger.addHandler(console)

    # ошибки и предупреждения камеры дополнительно в отдельный файл
    logging.getLogger("src.capture").addHandler(
        _file_handler("camera_errors.log", logging.WARNING))

    for name, filename in (("ai_events", "ai_events.log"),
                           ("system_monitoring", "system_monitoring.log")):
        logger = logging.getLogger(name)
        logger.setLevel(logging.INFO)
        logger.addHandler(_file_handler(filename))
