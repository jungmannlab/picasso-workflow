from dotenv import load_dotenv, find_dotenv, dotenv_values

try:
    from picasso_workflow._version import __version__
except ImportError:
    __version__ = "unknown"

# import logging
from loguru import logger
import os
import re
import sys
import yaml
from pathlib import Path
import importlib.resources

# Redirect numba's on-disk cache to a per-user writable directory BEFORE the
# import below pulls in picasso (and, through it, numba). On a shared/read-only
# install numba cannot write its default cache next to the package. See
# picasso_workflow._env.configure_numba_cache.
from picasso_workflow._env import configure_numba_cache

configure_numba_cache()

# These pull in picasso/numba; kept below configure_numba_cache() on purpose
# (E402 is expected -- the cache dir must be set first).
from picasso_workflow.workflow import (  # noqa: E402
    WorkflowRunner,
    AggregationWorkflowRunner,
)
from picasso_workflow import standard_singledataset_workflows  # noqa: E402
from picasso_workflow import standard_aggregation_workflows  # noqa: E402

# Runtime diagnostics captured during import (logging destination, .env and
# config.yaml sources). Populated by config_logger() / _log_dotenv() /
# load_config() below and surfaced read-only by the GUI "Doctor" tab; holds
# no secret values.
DIAGNOSTICS: dict = {}


# configure logger
def config_logger():
    # logger = logging.getLogger(__name__)
    # logger.setLevel(logging.DEBUG)
    # formatter = logging.Formatter(
    #     "%(asctime)s | %(name)s | %(funcName)s | %(levelname)s -> %(message)s"
    # )
    job_id = os.getenv("SLURM_JOB_ID")  # Get the job ID from the environment
    rank_id = os.getenv("SLURM_PROCID")
    # Log destination, in priority order:
    #   1. PW_LOG_DIR, if set — lets the submitting tooling co-locate the
    #      workflow log with the job's other artefacts (e.g. the SLURM
    #      stdout/stderr in a shared per-run directory).
    #   2. On SLURM, cwd/logs — next to the job's stdout/stderr logs.
    #   3. Local/GUI launches (cwd is unpredictable — Windows shortcut,
    #      macOS .app, etc.): anchor under the user's home so the log stays
    #      discoverable.
    pw_log_dir = os.getenv("PW_LOG_DIR")
    if pw_log_dir:
        log_dir = Path(pw_log_dir)
    elif job_id is not None:
        log_dir = Path.cwd() / "logs"
    else:
        log_dir = Path.home() / ".picasso_workflow" / "logs"
    # Tag the filename by job/rank on SLURM so parallel ranks don't clash.
    if job_id is not None:
        logfile = str(
            log_dir / f"picasso-workflow-job{job_id}-rank{rank_id}.log"
        )
    else:
        logfile = str(log_dir / "picasso-workflow.log")
    log_dir.mkdir(parents=True, exist_ok=True)
    # file_handler = handlers.RotatingFileHandler(
    #     logfile,
    #     maxBytes=1e6,
    #     backupCount=5,
    # )
    # file_handler.setFormatter(formatter)
    # file_handler.setLevel(logging.DEBUG)
    # stream_handler = logging.StreamHandler()
    # stream_handler.setFormatter(formatter)
    # stream_handler.setLevel(logging.WARNING)
    # logger.addHandler(file_handler)
    # # logger.addHandler(stream_handler)
    logger.remove()  # Remove default stderr sink
    logger.add(
        logfile,
        format="{time:YYYY-MM-DD HH:mm:ss:SSS} | PID:{process} | {name} | {function} | {level} -> {message}",
        rotation="1 MB",
        retention=5,
        enqueue=True,
        serialize=False,
        level="DEBUG",
    )
    logger.add(
        sys.stderr,
        format="{time:YYYY-MM-DD HH:mm:ss:SSS} | PID:{process} | {name} | {function} | {level} -> {message}",
        level="ERROR",
    )
    logger.info(f"picasso-workflow log file: {logfile}")
    DIAGNOSTICS["logging"] = {
        "logfile": logfile,
        "log_dir": str(log_dir),
        "rotation": "1 MB",
        "retention": 5,
        "file_level": "DEBUG",
        "stderr_level": "ERROR",
        "slurm": job_id is not None,
    }


def _deep_merge(base: dict, override: dict) -> dict:
    """Return a new dict with override merged on top of base, recursively."""
    result = base.copy()
    for key, val in override.items():
        if (
            key in result
            and isinstance(result[key], dict)
            and isinstance(val, dict)
        ):
            result[key] = _deep_merge(result[key], val)
        else:
            result[key] = val
    return result


def _site_config_path() -> Path:
    """Return the platform-appropriate site-wide config path."""
    if sys.platform == "win32":
        base = Path(os.environ.get("ProgramData", r"C:\ProgramData"))
    else:
        base = Path("/etc")
    return base / "picasso_workflow" / "config.yaml"


def _user_config_dir() -> Path:
    """Per-user config directory (holds config.yaml, .env, onboarding marker).

    Single source of truth shared by load_config() and the GUI, so they can
    never disagree about where settings live.
    """
    return Path.home() / ".config" / "picasso_workflow"


def _load_yaml(path) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}


def _comment_out_template_keys(text: str, site) -> str:
    """Comment out template blocks already set by the site-wide config.

    Used when seeding the per-user ``config.yaml``: anything the site-wide
    (all-users) config provides is commented out (with an "uncomment to
    override" banner) so the freshly-seeded per-user file -- deep-merged ON TOP
    of the site config -- does not silently clobber the admin's value.

    ``site`` may be either:

    * an iterable of top-level key names -- each such block is commented out
      whole (header + indented body); or
    * the parsed site-wide config mapping -- each top-level key it sets is
      commented out whole, EXCEPT when the site value is a mapping that
      overrides only *some* of that block's own sub-keys: then just those
      sub-key lines are commented, leaving the header and the remaining
      sub-keys active. This lets a group-wide ``Confluence.URL`` be inherited
      from the site config while the per-user ``Space`` / ``Username`` stay
      editable in the seeded file. (If the site value covers *all* of the
      block's sub-keys, or none of them line up -- e.g. a ``SlurmLoginNodes``
      keyed by real hostnames vs. the template's ``clusterXXX`` placeholder --
      the whole block is commented, so no placeholder leaks through.)

    A block (or sub-key) is its key line plus the indented continuation (blank
    lines preserved), up to the next line at the same or lower indent.
    """
    if not site:
        return text
    overrides = site if isinstance(site, dict) else {}
    keyset = set(site)
    banner = (
        "# --- set by the site-wide (all-users) config; "
        "uncomment to override ---"
    )
    key_re = re.compile(r"^([A-Za-z_][\w-]*):")
    sub_re = re.compile(r"^(\s+)([A-Za-z_][\w-]*):")
    lines = text.split("\n")
    out: list[str] = []
    i, n = 0, len(lines)
    while i < n:
        m = key_re.match(lines[i])
        if not (m and m.group(1) in keyset):
            out.append(lines[i])
            i += 1
            continue
        # Collect the whole block: header + indented/blank continuation.
        j = i + 1
        while j < n and (lines[j].strip() == "" or lines[j][:1].isspace()):
            j += 1
        block = lines[i:j]

        # Decide whole-block vs. sub-key commenting.
        site_val = overrides.get(m.group(1))
        child_indent, child_keys = None, []
        for bl in block[1:]:
            sm = sub_re.match(bl)
            if sm:
                ind = len(sm.group(1))
                if child_indent is None:
                    child_indent = ind
                if ind == child_indent:
                    child_keys.append(sm.group(2))
        overlap = (
            set(site_val) & set(child_keys)
            if isinstance(site_val, dict)
            else set()
        )
        sub_mode = bool(overlap) and not set(child_keys).issubset(site_val)

        if not sub_mode:
            out.append(banner)
            out.append("# " + block[0])
            for bl in block[1:]:
                out.append(bl if bl.strip() == "" else "# " + bl)
            i = j
            continue

        # Sub-key mode: keep the header active, comment only the overridden
        # sub-keys (and their deeper-indented continuation).
        out.append(block[0])
        banner_done = False
        k = 1
        while k < len(block):
            sm = sub_re.match(block[k])
            if (
                sm
                and len(sm.group(1)) == child_indent
                and sm.group(2) in overlap
            ):
                if not banner_done:
                    out.append(banner)
                    banner_done = True
                out.append("# " + block[k])
                k += 1
                while k < len(block):  # deeper-indented value continuation
                    nb = block[k]
                    if nb.strip() == "":
                        out.append(nb)
                    elif len(nb) - len(nb.lstrip()) > child_indent:
                        out.append("# " + nb)
                    else:
                        break
                    k += 1
            else:
                out.append(block[k])
                k += 1
        i = j
    return "\n".join(out)


def _site_config_keys() -> set:
    """Top-level keys set by the site-wide config (empty if none/unreadable)."""
    return set(_site_config_data())


def _site_config_data() -> dict:
    """Parsed site-wide config mapping (empty dict if none/unreadable).

    Used when seeding the per-user config so :func:`_comment_out_template_keys`
    can comment at sub-key granularity (e.g. a group-wide ``Confluence.URL``)
    rather than whole top-level blocks.
    """
    path = _site_config_path()
    if not path.exists():
        return {}
    try:
        data = _load_yaml(path)
    except Exception:  # pragma: no cover - defensive against a bad file
        return {}
    return data if isinstance(data, dict) else {}


def allow_local_execution() -> bool:
    """Whether running workflows on the local machine is permitted.

    A **site-wide-only** policy: it is read ONLY from the all-users config
    (``C:\\ProgramData\\picasso_workflow\\config.yaml`` or
    ``/etc/picasso_workflow/config.yaml``), never the per-user config, so an
    admin can set ``AllowLocalExecution: false`` to force cluster-only runs on
    a managed / shared machine and a user cannot re-enable it in their own
    config. Defaults to ``True`` (allowed) when there is no site config or the
    key is unset.

    Returns
    -------
    bool
    """
    val = _site_config_data().get("AllowLocalExecution", True)
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)  # AllowLocalExecution: 0 -> disabled
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("false", "0", "no", "off"):
            return False
        if low in ("true", "1", "yes", "on"):
            return True
    return True  # unset / unrecognized -> default (allowed)


def _bundled_config_path():
    """Path to the bundled ``config.yaml`` (the dev-checkout base config)."""
    return importlib.resources.files("picasso_workflow").joinpath(
        "config.yaml"
    )


def _bundled_template_path():
    """Path to the bundled ``config_template.yaml`` (placeholder fallback)."""
    return importlib.resources.files("picasso_workflow").joinpath(
        "config_template.yaml"
    )


def _load_layer(path):
    """Load one YAML config layer, tolerating problems.

    Returns the parsed mapping, or ``None`` when the file is absent, unparseable
    (a typo in a hand-edited config.yaml), or not a mapping -- so a bad file
    degrades to "skip this layer" with a warning instead of crashing
    ``import picasso_workflow``. A missing file is skipped silently (the caller
    decides whether that is expected).
    """
    try:
        data = _load_yaml(path)
    except FileNotFoundError:
        return None
    except (TypeError, OSError, yaml.YAMLError) as exc:
        logger.warning(f"Ignoring unreadable config at {path}: {exc!r}")
        return None
    if not isinstance(data, dict):
        logger.warning(
            f"Ignoring config at {path}: expected a mapping, got "
            f"{type(data).__name__}."
        )
        return None
    return data


def _mask_value(value: str | None) -> str:
    """Mask a .env value so logs reveal only that (and roughly what) it is.

    The result shows whether the value is set and its first/last few
    characters, with the middle replaced by ``*``. Short values are fully
    starred so nothing meaningful leaks. Values may be secrets (e.g. the
    Confluence token), so the raw text is never logged.

    Parameters
    ----------
    value : str or None
        The value to mask (``None`` for an unset key).

    Returns
    -------
    str
        The masked representation.
    """
    if value is None:
        return "<unset>"
    if value == "":
        return "<empty>"
    n = len(value)
    if n <= 6:
        return "*" * n
    show = min(4, n // 4)
    return f"{value[:show]}{'*' * (n - 2 * show)}{value[-show:]}"


def _log_dotenv():
    """Locate the .env file actually used by load_dotenv() and log it.

    ``load_dotenv()`` (no args) walks up from the caller's ``__file__``
    directory looking for a ``.env``; ``find_dotenv()`` with default
    ``usecwd=False`` reproduces that, since this function is called from
    the same module body. Values are masked (see :func:`_mask_value`) so a
    secret such as the Confluence token never lands in the logs.
    """
    dotenv_path = find_dotenv()
    if dotenv_path:
        logger.info(f"Loading .env from: {dotenv_path}")
        try:
            values = dotenv_values(dotenv_path)
            masked = "\n".join(
                f"{key}={_mask_value(val)}" for key, val in values.items()
            )
            logger.info(f".env content (values masked):\n{masked}")
        except OSError as exc:
            logger.warning(f"Could not read .env at {dotenv_path}: {exc}")
    else:
        logger.info(
            "No .env file found by python-dotenv "
            f"(searched upward from {Path(__file__).parent})."
        )
    # record the source and the keys it defines (never the values) for the
    # Doctor tab
    keys = []
    if dotenv_path:
        try:
            keys = sorted(dotenv_values(dotenv_path).keys())
        except OSError:
            pass
    DIAGNOSTICS["dotenv"] = {"path": dotenv_path or None, "keys": keys}
    return dotenv_path


def load_config():
    """Load the picasso-workflow configuration yaml file.

    Configs are deep-merged in increasing priority order so that
    higher-priority files only need to specify the keys they override:

      1. Bundled package default. config.yaml (the dev-checkout base config,
         real values) is always loaded as the base layer when present.
         config_template.yaml (placeholder/example values) is a FALLBACK ONLY:
         used solely when there is no config.yaml AND neither (2) nor (3)
         exists, so its placeholders can't leak into keys a real config leaves
         unset.
      2. Site-wide admin config  (C:\\ProgramData\\picasso_workflow\\config.yaml
                                  or /etc/picasso_workflow/config.yaml)
      3. Per-user config         (~/.config/picasso_workflow/config.yaml)
    """
    sources = []  # (layer, path, loaded) for the Doctor tab

    # Resolve the two "real" layers up front: the bundled default is only a
    # fallback and whether to load it depends on these existing.
    site_config = _site_config_path()
    site_data = _load_layer(site_config) if site_config.exists() else None
    user_config = _user_config_dir() / "config.yaml"
    user_data = _load_layer(user_config) if user_config.exists() else None

    # 1. Bundled package default. Two distinct files play this role:
    #   * config.yaml -- the conventional dev-checkout base config (gitignored,
    #     NOT shipped in a wheel, holds REAL values: Templates, paths, ...).
    #     When present it is ALWAYS loaded as the base layer; site/per-user
    #     configs deep-merge on top.
    #   * config_template.yaml -- a placeholder/example fallback (a blank
    #     Confluence URL, a "clusterXXX" login node, ...). Merging it UNDER a
    #     real config would let those examples leak into any key the real
    #     config leaves unset, so it is loaded ONLY when there is no config.yaml
    #     AND no site-wide/per-user config -- i.e. as the sole get-started
    #     configuration. When a real config is present, code-level .get(...)
    #     defaults supply anything it omits.
    # A malformed bundled file degrades to {} rather than crashing import.
    config = {}
    pkg_config = _bundled_config_path()
    config_data = _load_layer(pkg_config)
    if config_data is not None:
        logger.info(f"Loaded bundled config.yaml from: {pkg_config}")
        config = config_data
        sources.append(("bundled", str(pkg_config), True))
    elif site_data is None and user_data is None:
        template = _bundled_template_path()
        config = _load_layer(template)
        if config is not None:
            logger.info(
                f"Loaded bundled config_template.yaml from: {template}"
            )
            sources.append(("bundled-template", str(template), True))
        else:
            logger.warning("No usable bundled config.yaml / template.")
            config = {}
            sources.append(("bundled", "<package resource>", False))
    else:
        logger.info(
            "Skipping bundled config_template.yaml: a site-wide or per-user "
            "config.yaml is present (the template is a fallback only)."
        )
        sources.append(
            (
                "bundled-template",
                "<skipped: site/per-user config present>",
                False,
            )
        )

    # 2. Site-wide admin config (optional). A typo in it is skipped, not fatal.
    if site_data is not None:
        logger.info(f"Loaded site-wide config.yaml from: {site_config}")
        config = _deep_merge(config, site_data)
        sources.append(("site-wide", str(site_config), True))
    else:
        logger.debug(f"No usable site-wide config.yaml at {site_config}.")
        sources.append(("site-wide", str(site_config), False))

    # 3. Per-user config (optional). This is the file the GUI's onboarding
    # dialog creates/edits, so a user typo must degrade gracefully, not crash.
    if user_data is not None:
        logger.info(f"Loaded per-user config.yaml from: {user_config}")
        config = _deep_merge(config, user_data)
        sources.append(("per-user", str(user_config), True))
    else:
        logger.debug(f"No usable per-user config.yaml at {user_config}.")
        sources.append(("per-user", str(user_config), False))

    DIAGNOSTICS["config_sources"] = sources
    return config


# Configure logger first so that .env and config.yaml loading get logged.
config_logger()
# logger = logging.getLogger(__name__)


def _inject_os_trust_store():
    """Route TLS verification through the OS trust store (best-effort).

    ``requests`` (and the atlassian Confluence client built on it) verify
    server certificates against the bundled ``certifi`` CA list, NOT the
    operating-system trust store the browser uses. On a machine talking to an
    internal server whose certificate chain the OS trusts -- e.g. an institute
    wiki whose CA is pushed via Windows Update / group policy -- a pinned
    ``certifi`` can reject a chain the browser accepts, surfacing as
    ``SSLError: certificate verify failed``. ``truststore`` delegates
    verification to the OS, matching the browser.

    Injection monkeypatches the stdlib ``ssl`` module, so it must run before
    the first HTTPS connection (here, at import, before any Confluence / update
    / registry call). It is process-global -- it affects every in-process
    HTTPS call, not only Confluence. On a host whose OS trust store is less
    complete than ``certifi`` (e.g. a stripped-down container), set
    ``PW_DISABLE_OS_TRUSTSTORE=1`` to keep the ``certifi`` behaviour. It is
    otherwise best-effort: if ``truststore`` is absent or injection fails,
    verification silently falls back to ``certifi``.
    """
    if os.environ.get("PW_DISABLE_OS_TRUSTSTORE", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    ):
        DIAGNOSTICS["truststore"] = {"active": False, "disabled": True}
        logger.info(
            "OS trust store disabled via PW_DISABLE_OS_TRUSTSTORE; "
            "using the certifi CA bundle."
        )
        return
    try:
        import truststore

        truststore.inject_into_ssl()
        DIAGNOSTICS["truststore"] = {"active": True}
        logger.info("TLS verification routed through the OS trust store.")
    except Exception as exc:  # pragma: no cover - env-dependent best-effort
        DIAGNOSTICS["truststore"] = {"active": False, "error": repr(exc)}
        logger.debug(f"OS trust store not active (using certifi): {exc!r}")


_inject_os_trust_store()

# Load the environment variables from the .env file (logs which file is used).
_log_dotenv()
load_dotenv()

# Per-user .env (e.g. the Confluence token saved via the GUI's onboarding
# dialog). A real, non-empty value already in the environment (e.g.
# CONFLUENCE_TOKEN exported on the cluster) still wins, but a per-user value
# fills an unset *or empty* variable -- plain load_dotenv(override=False) would
# treat an empty `CONFLUENCE_TOKEN=` as "already set" and never apply the saved
# token. Secrets live here -- never in config.yaml or logs.
_user_env = _user_config_dir() / ".env"
_user_env_keys: list[str] = []
if _user_env.exists():
    _user_env_values = dotenv_values(_user_env)
    for _k, _v in _user_env_values.items():
        if _v is not None and not os.environ.get(_k):
            os.environ[_k] = _v
    _user_env_keys = sorted(k for k in _user_env_values if k)
    logger.info(f"Loaded per-user .env from: {_user_env}")
else:
    logger.info(f"No per-user .env found at: {_user_env}")
# Record the per-user .env for the Doctor tab. find_dotenv() (see _log_dotenv)
# only scans upward from the installed package dir, so it never sees this file;
# surface the expected path + whether it exists so the tab reflects the .env the
# package actually loads here (keys only -- never the secret values).
DIAGNOSTICS["user_env"] = {
    "path": str(_user_env),
    "exists": _user_env.exists(),
    "keys": _user_env_keys,
}

if os.getenv("SLURM_JOB_ID") is None:
    # keep ON_CLUSTER in sync; original assignment above also reflects this,
    # but .env may have just been loaded, so re-evaluate.
    ON_CLUSTER = False
else:
    ON_CLUSTER = True

CONFIG = load_config()


def reload_config() -> dict:
    """Re-read the config.yaml layers and update ``CONFIG`` in place.

    The dict is mutated (cleared + updated) rather than rebound, so modules
    that imported ``CONFIG`` by reference see the new values without a restart
    -- e.g. after the GUI writes a per-user ``config.yaml`` from its Getting
    Started dialog. Returns the updated ``CONFIG``.
    """
    new = load_config()
    CONFIG.clear()
    CONFIG.update(new)
    return CONFIG


if __name__ == "__main__":
    # This is just to use the classes and not get PEP errors.
    # This is not expected to do anything meaningful.
    wr = WorkflowRunner()
    logger.debug(wr)
    awr = AggregationWorkflowRunner()
    logger.debug(awr)
    logger.debug(standard_singledataset_workflows.minimal())
    logger.debug(standard_aggregation_workflows)
