"""Build the Lambda deployment asset at build/lambda.

Assembles a self-contained directory the CDK stack points ``Code.from_asset``
at: the two handler modules at the top level (so ``collector_handler.handler``
resolves), the ``ai_sentiment_scraper`` package, and the pure-Python runtime
dependencies it needs (requests, pydantic, pydantic_core, loguru, tenacity,
and their transitive deps). Run this before ``cdk synth`` / ``cdk deploy``:

    python scripts/build_lambda_asset.py

No Docker required. Dependencies are installed with pip targeting the asset
dir. All of the runtime deps are pure-Python or ship manylinux wheels that work
on the Lambda Python 3.12 runtime; we request linux wheels explicitly so a
Windows build host still produces a Linux-compatible bundle.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ASSET = ROOT / "build" / "lambda"
HANDLER_SRC = ROOT / "src" / "ai_sentiment_scraper" / "infra" / "lambda"
PKG_SRC = ROOT / "src" / "ai_sentiment_scraper"

# Runtime deps the collector/reaper actually need at import+run time.
RUNTIME_DEPS = [
    "requests==2.32.3",
    "pydantic==2.9.2",
    "python-dotenv==1.0.1",
    "tenacity==9.0.0",
    "loguru==0.7.2",
    # YouTube adapter client (optional source; included so the Lambda can
    # build a YouTube client when YOUTUBE_API_KEY is provided).
    "google-api-python-client==2.149.0",
]


def main() -> None:
    if ASSET.exists():
        shutil.rmtree(ASSET)
    ASSET.mkdir(parents=True)

    # 1) Handlers at the asset root so handler="collector_handler.handler" works.
    for name in ("collector_handler.py", "reaper_handler.py"):
        shutil.copy2(HANDLER_SRC / name, ASSET / name)

    # 2) The package itself (minus the heavy infra/lambda asset + __pycache__).
    dest_pkg = ASSET / "ai_sentiment_scraper"
    shutil.copytree(
        PKG_SRC, dest_pkg,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )

    # 3) Runtime deps, as Linux/py3.12 wheels, installed into the asset root.
    cmd = [
        sys.executable, "-m", "pip", "install",
        "--target", str(ASSET),
        "--platform", "manylinux2014_x86_64",
        "--implementation", "cp",
        "--python-version", "3.12",
        "--only-binary=:all:",
        "--upgrade",
        *RUNTIME_DEPS,
    ]
    print("Installing runtime deps into asset:", " ".join(RUNTIME_DEPS))
    subprocess.run(cmd, check=True)

    print(f"Lambda asset built at: {ASSET}")


if __name__ == "__main__":
    main()

