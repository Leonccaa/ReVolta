# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from importlib.metadata import PackageNotFoundError, distribution
from os.path import abspath

# The inherited metric lifecycle keeps its original numbering when the public
# distribution starts at 0.1.0. Bump this only when changing metric compatibility.
__compat_version_tuple__ = (1, 5, 0)


def get_distribution_name() -> str:
    """Find the distribution supplying vLLM, including with a source overlay."""
    fallback = None
    for name in ("revolta", "revolta-encoder", "1cat-vllm", "vllm"):
        try:
            dist = distribution(name)
        except PackageNotFoundError:
            continue
        if abspath(str(dist.locate_file("vllm/version.py"))) == __file__:
            return name
        if fallback is None:
            fallback = name

    if fallback is not None:
        return fallback
    raise PackageNotFoundError("revolta")


try:
    from ._version import __version__, __version_tuple__
except Exception as e:
    import warnings

    warnings.warn(f"Failed to read commit hash:\n{e}", RuntimeWarning, stacklevel=2)

    __version__ = "dev"
    __version_tuple__ = (0, 0, __version__)


def _prev_minor_version_was(version_str):
    """Check whether a given version matches the previous minor version.

    Return True if version_str matches the previous minor version.

    For example - return True if the current version if 0.7.4 and the
    supplied version_str is '0.6'.

    Used for --show-hidden-metrics-for-version.
    """
    # Match anything if this is a dev tree
    if __compat_version_tuple__[0:2] == (0, 0):
        return True

    assert isinstance(__compat_version_tuple__[1], int)
    if __compat_version_tuple__[1] == 0:
        return False
    return version_str == (
        f"{__compat_version_tuple__[0]}.{__compat_version_tuple__[1] - 1}"
    )


def _prev_minor_version():
    """For the purpose of testing, return a previous minor version number."""
    # In dev tree, this will return "0.-1", but that will work fine"
    assert isinstance(__compat_version_tuple__[1], int)
    return f"{__compat_version_tuple__[0]}.{__compat_version_tuple__[1] - 1}"
