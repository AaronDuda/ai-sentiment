"""AWS CDK infrastructure-as-code.

Defines the scheduled serverless batch pipeline: collector Lambda,
reaper Lambda, S3 storage (versioned + retained), Secrets Manager, and
least-privilege IAM.

The CDK app (``app.py`` / ``stack.py``) and the Lambda handlers require the
optional ``aws`` extra (aws-cdk-lib, constructs, boto3) and import it lazily,
so this package imports cleanly without those installed. The pure config and
self-destruct-threshold logic below have no heavy dependencies.
"""

from .config import DeploymentConfig, load_deployment_config
from .reaper_logic import ReaperDecision, should_self_destruct

__all__ = [
    "DeploymentConfig",
    "load_deployment_config",
    "ReaperDecision",
    "should_self_destruct",
]
