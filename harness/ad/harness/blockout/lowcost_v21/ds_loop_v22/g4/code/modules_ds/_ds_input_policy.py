"""Shared DS input policy; preprocessing is allowed, GOLD scene outputs are not.

This is a provenance boundary, not a filesystem sandbox: ordinary non-GOLD
paths remain usable for explicit DS_STAGING overrides, scratch files and Python
runtime dependencies. Approved roots do not authorize symlinks into GOLD data.
"""
import os
from pathlib import Path

PROJECT = os.environ["V2B_PROJ"]
GOLD_ROOT = PROJECT + '/blockout/gold_seqrun_v20'
DS_LOOP = PROJECT + '/blockout/lowcost_v21/ds_loop_v22'
CODE_ROOT = PROJECT + '/code/blockout_gold'
DEFAULT_STAGING = GOLD_ROOT + '/v2far/_staging'
ALLOWED_ROOTS = (
    DEFAULT_STAGING,
    GOLD_ROOT + '/object_tmpl',
    GOLD_ROOT + '/vehicle_tmpl',
    GOLD_ROOT + '/mesh_assets',
    PROJECT + '/labels',
    DS_LOOP,
)


# Explicit scene-output components override even DS-loop/staging roots.
# FAR_LAYERS is label-derived preprocessing and intentionally is not here.
FORBIDDEN_OUTPUT_COMPONENTS = frozenset({
    'gold_new', 'rounds', 'picks', 'gold_v2_bld',
    'gold_layers', 'gold_built_layers', 'layers_gold',
    'final121_v2', 'final121_expertb',
})


def _scene_output_path(path):
    return bool(FORBIDDEN_OUTPUT_COMPONENTS.intersection(
        part.lower() for part in Path(path).parts))


def default_ds_staging():
    return os.environ.get('DS_STAGING', DEFAULT_STAGING)


_ALIAS = os.environ.get('PV_PATH_ALIAS', '').rstrip('/')
_ALIAS_TO = os.environ.get('PV_PATH_ALIAS_TO', '').rstrip('/')


def _public_alias(path):
    # optional path alias PV_PATH_ALIAS == PV_PATH_ALIAS_TO (e.g. a bind-mount name of the work disk); unset = no mapping
    if _ALIAS and (path == _ALIAS or path.startswith(_ALIAS + '/')):
        return _ALIAS_TO + path[len(_ALIAS):]
    return path


def canonical_ds_path(path):
    """Resolve existing links, including the optional PV_PATH_ALIAS alias.

    Map the known alias before resolution too, so the policy works on workers
    which cannot traverse the alias itself. Resolve again if another link targets the alias.
    Do not normalize '..' before following symlinks.
    """
    value = os.fsdecode(os.fspath(path))
    if not value or '\x00' in value:
        raise ValueError('invalid DS path')
    if not os.path.isabs(value):
        value = os.getcwd() + '/' + value
    resolved = str(Path(_public_alias(value)).resolve())
    mapped = _public_alias(resolved)
    if mapped != resolved:
        resolved = str(Path(mapped).resolve())
    return _public_alias(resolved)


def _under(path, root):
    return path == root or path.startswith(root + '/')


def _evaluation_path(path):
    # Includes test40_keys.txt and aliases lexically inside an evaluation tree.
    return any('test40' in part.lower() for part in Path(path).parts)


def is_ds_code_path(path, suffixes=('.py',)):
    """Code-only exception; never grants access to data alongside source files."""
    try:
        raw = os.fsdecode(os.fspath(path))
        resolved = canonical_ds_path(raw)
        return (not _evaluation_path(raw) and not _evaluation_path(resolved)
                and _under(resolved, canonical_ds_path(CODE_ROOT))
                and Path(resolved).suffix in suffixes)
    except (OSError, ValueError, TypeError, RuntimeError):
        return False


def is_allowed_ds_input(path):
    """Return whether a path is permitted by the DS data policy.

    Existence is checked by the caller. Evaluation paths always lose; only
    blockout_gold Python code is exempt from scene-output component checks.
    Explicit output components in either the input or its target precede the
    preprocessing whitelist; remaining GOLD trees are denied.
    """
    try:
        raw = os.fsdecode(os.fspath(path))
        resolved = canonical_ds_path(raw)
        if _evaluation_path(raw) or _evaluation_path(resolved):
            return False
        if is_ds_code_path(raw):
            return True
        if _scene_output_path(raw) or _scene_output_path(resolved):
            return False
        if any(_under(resolved, canonical_ds_path(root)) for root in ALLOWED_ROOTS):
            return True
        forbidden = {'gold_seqrun_v20', 'blockout_gold'}
        return not forbidden.intersection(part.lower() for part in Path(resolved).parts)
    except (OSError, ValueError, TypeError, RuntimeError):
        return False
