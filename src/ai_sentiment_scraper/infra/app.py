"""CDK app entry point (``cdk synth`` / ``cdk deploy`` / ``cdk destroy``).

Run via the CDK CLI with the ``aws`` extra installed. Reads deployment config
from the environment and builds the stack. The manual ``cdk destroy`` retains
the S3 bucket by default (Requirement 14.1/14.2); set
``FORCE_DELETE_BUCKET=1`` to opt into emptying+deleting the bucket after the
data has been pulled (Requirement 14.3).
"""

from __future__ import annotations

import os


def main() -> None:
    import aws_cdk as cdk
    from ai_sentiment_scraper.infra.config import load_deployment_config
    from ai_sentiment_scraper.infra.stack import build_stack

    app = cdk.App()
    cfg = load_deployment_config()
    force = os.environ.get("FORCE_DELETE_BUCKET", "").strip() in ("1", "true", "yes")
    build_stack(app, "AiSentimentScraperStack", cfg, force_delete_bucket=force)
    app.synth()


if __name__ == "__main__":
    main()
