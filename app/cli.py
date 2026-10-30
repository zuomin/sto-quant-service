"""console script: sto-quant-serve"""

from __future__ import annotations

import os


def main() -> None:
    import uvicorn

    from .config import ConfigError, Settings
    from .main import create_app

    try:
        settings = Settings.from_env()
    except ConfigError as e:
        raise SystemExit(f"配置错误: {e}") from e
    uvicorn.run(
        create_app(settings),
        host=os.environ.get("QS_HOST", "0.0.0.0"),  # noqa: S104
        port=int(os.environ.get("QS_PORT", "8000")),
        log_level=os.environ.get("QS_LOG_LEVEL", "info"),
    )


if __name__ == "__main__":
    main()
