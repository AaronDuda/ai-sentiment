"""Environment-based configuration and credential loading.

Implements Requirement 8 (Credentials & Configuration): every platform API
key and LLM gate credential is loaded from environment variables or a ``.env``
file via :mod:`python-dotenv` -- never from hardcoded values in source code.

The loader validates two things *before any collection work begins*:

1. ``GATE_PROVIDER`` is one of ``openai``, ``anthropic``, or ``local``
   (Requirement 8.5). An unset or invalid value raises :class:`ConfigError`
   naming the offending value and the accepted set.
2. Every *enabled* platform and the *selected* gate provider has its required
   credential(s) present (Requirement 8.4). A missing credential raises
   :class:`ConfigError` naming the credential and the platform / provider it
   belongs to.

Only the credentials of enabled platforms and the selected gate provider are
required: a platform absent from the job is never asked for its credentials
(Requirement 1.8 / 8.4).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable, Mapping

from dotenv import load_dotenv

__all__ = [
    "ConfigError",
    "Platform",
    "GateProvider",
    "PLATFORM_CREDENTIALS",
    "GATE_PROVIDER_CREDENTIALS",
    "AppConfig",
    "load_config",
]


class ConfigError(Exception):
    """Raised when configuration or credentials are missing or invalid.

    The message always names the offending field/credential and, where
    applicable, the platform or gate provider it belongs to, so an operator
    can fix the environment without reading source.
    """


class Platform(str, Enum):
    """Collection platforms that may be enabled in a job."""

    YOUTUBE = "youtube"
    TWITTER = "twitter"
    REDDIT = "reddit"
    HACKERNEWS = "hackernews"
    LINKEDIN = "linkedin"


class GateProvider(str, Enum):
    """Supported LLM gate providers selected via ``GATE_PROVIDER``."""

    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    LOCAL = "local"


# Required environment variable(s) per platform. Platforms that need no
# credentials (Hacker News, and LinkedIn which is disabled by default) map to
# an empty tuple so they are never flagged as missing a credential.
PLATFORM_CREDENTIALS: Mapping[Platform, tuple[str, ...]] = {
    Platform.YOUTUBE: ("YOUTUBE_API_KEY",),
    Platform.TWITTER: ("X_BEARER_TOKEN",),
    Platform.REDDIT: ("REDDIT_CLIENT_ID", "REDDIT_CLIENT_SECRET", "REDDIT_USER_AGENT"),
    Platform.HACKERNEWS: (),
    Platform.LINKEDIN: (),
}

# Required environment variable(s) per gate provider.
GATE_PROVIDER_CREDENTIALS: Mapping[GateProvider, tuple[str, ...]] = {
    GateProvider.OPENAI: ("OPENAI_API_KEY",),
    GateProvider.ANTHROPIC: ("ANTHROPIC_API_KEY",),
    GateProvider.LOCAL: ("LOCAL_LLM_ENDPOINT", "LOCAL_LLM_MODEL"),
}

_ACCEPTED_GATE_PROVIDERS = ", ".join(p.value for p in GateProvider)


@dataclass(frozen=True)
class AppConfig:
    """Validated application configuration resolved from the environment.

    Holds the selected gate provider, the set of enabled platforms, and the
    resolved credential values keyed by their environment variable name. The
    credential values are read from the environment, never from source
    literals.
    """

    gate_provider: GateProvider
    enabled_platforms: frozenset[Platform]
    credentials: Mapping[str, str] = field(default_factory=dict)

    def get_credential(self, name: str) -> str:
        """Return a resolved credential value by its env var name.

        Raises :class:`ConfigError` if the credential was not loaded (i.e. it
        belongs to a platform/provider that was not enabled/selected).
        """
        try:
            return self.credentials[name]
        except KeyError as exc:
            raise ConfigError(
                f"Credential {name!r} was not loaded; it belongs to a platform "
                f"or gate provider that is not enabled."
            ) from exc


def _coerce_platform(value: Platform | str) -> Platform:
    """Coerce a platform name/enum into a :class:`Platform`.

    Raises :class:`ConfigError` naming the invalid value and accepted set.
    """
    if isinstance(value, Platform):
        return value
    try:
        return Platform(value.strip().lower())
    except ValueError as exc:
        accepted = ", ".join(p.value for p in Platform)
        raise ConfigError(
            f"Invalid platform {value!r}. Accepted platforms are: {accepted}."
        ) from exc


def _resolve_gate_provider(raw: str | None) -> GateProvider:
    """Validate and resolve the ``GATE_PROVIDER`` value (Requirement 8.5)."""
    if raw is None or raw.strip() == "":
        raise ConfigError(
            "GATE_PROVIDER is unset. It must be one of: "
            f"{_ACCEPTED_GATE_PROVIDERS}."
        )
    normalized = raw.strip().lower()
    try:
        return GateProvider(normalized)
    except ValueError as exc:
        raise ConfigError(
            f"Invalid GATE_PROVIDER value {raw!r}. "
            f"It must be one of: {_ACCEPTED_GATE_PROVIDERS}."
        ) from exc


def load_config(
    enabled_platforms: Iterable[Platform | str],
    *,
    env: Mapping[str, str] | None = None,
    dotenv_path: str | os.PathLike[str] | None = None,
    load_dotenv_file: bool = True,
) -> AppConfig:
    """Load and validate configuration from the environment.

    Args:
        enabled_platforms: The platforms the job intends to collect from. Only
            these platforms' credentials are required (Requirement 8.4 / 1.8).
        env: Optional explicit environment mapping to read from. Defaults to
            :data:`os.environ`. Primarily a testing seam; credential values are
            still never taken from source literals.
        dotenv_path: Optional explicit path to a ``.env`` file. When ``None``,
            :func:`dotenv.load_dotenv` discovers one by walking up from the CWD.
        load_dotenv_file: When ``True`` (default) and ``env`` is not supplied,
            load a ``.env`` file into the process environment before reading.

    Returns:
        A validated, frozen :class:`AppConfig`.

    Raises:
        ConfigError: If ``GATE_PROVIDER`` is unset/invalid, or if any enabled
            platform or the selected gate provider is missing a required
            credential. Raised before any collection work begins.
    """
    # Populate os.environ from a .env file so credentials come from the
    # environment, not source. Skipped when an explicit env mapping is passed.
    if env is None:
        if load_dotenv_file:
            load_dotenv(dotenv_path=dotenv_path, override=False)
        source: Mapping[str, str] = os.environ
    else:
        source = env

    gate_provider = _resolve_gate_provider(source.get("GATE_PROVIDER"))

    platforms = frozenset(_coerce_platform(p) for p in enabled_platforms)

    # Collect the full set of required credentials: one entry per
    # (env var name -> owner description) so error messages can name the owner.
    required: dict[str, str] = {}
    for platform in platforms:
        for var in PLATFORM_CREDENTIALS[platform]:
            required[var] = f"platform {platform.value!r}"
    for var in GATE_PROVIDER_CREDENTIALS[gate_provider]:
        required[var] = f"gate provider {gate_provider.value!r}"

    resolved: dict[str, str] = {}
    for var, owner in required.items():
        value = source.get(var)
        if value is None or value.strip() == "":
            raise ConfigError(
                f"Missing required credential {var!r} for {owner}. "
                f"Set it in the environment or your .env file before collection."
            )
        resolved[var] = value

    return AppConfig(
        gate_provider=gate_provider,
        enabled_platforms=platforms,
        credentials=resolved,
    )
