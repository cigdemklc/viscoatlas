"""ViscoAtlas: evaluation of machine learning models for the
temperature-dependent viscosity of pure hydrocarbons.

The library behind the scripts in scripts/. Every module takes its constants
from `viscoatlas.config`. See README.md.
"""

import logging

__version__ = "1.0.0"
_QUIET = ("matplotlib", "fontTools", "PIL", "optuna")


def setup_logging(level: int = logging.INFO) -> None:
    """Timestamped console logging; third-party loggers are set to WARNING."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
        handlers=[logging.StreamHandler()],
    )
    for name in _QUIET:
        logging.getLogger(name).setLevel(max(level, logging.WARNING))
