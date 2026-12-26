"""Helper functions for creating numerical functions from symbolic expressions."""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING

import jax.numpy as jnp

if TYPE_CHECKING:
    from collections.abc import Mapping

    from jax._src.numpy.reductions import Axis
    from tensorwaves import interface as tw
    from tensorwaves.interface import DataSample, ParametrizedFunction

_LOGGER = logging.getLogger(__name__)


def compute_sub_function(
    func: ParametrizedFunction,
    input_data: DataSample,
    non_zero_couplings: list[str],
    parameters: Mapping[str, tw.ParameterType] | None = None,
) -> jnp.ndarray:
    """Evaluate a function with all couplings set to zero except the selected ones.

    The selection is matched against the start of the LaTeX name of each resonance, so
    that ``"K"`` selects all kaon resonances and ``"K(892)"`` only one. Any given
    parameters override the defaults of the function for this evaluation only.
    """
    pattern = _get_coupling_regex(non_zero_couplings)
    parameters = {**func.parameters, **(parameters or {})}
    # Preserve parameter types to avoid a new JAX compilation for each set of couplings
    zeroed_couplings = {
        name: 0 * value for name, value in parameters.items() if re.match(pattern, name)
    }
    if not zeroed_couplings:
        _LOGGER.warning(f"No couplings were set to zero for {non_zero_couplings}")
    return func(input_data, parameters={**parameters, **zeroed_couplings})


def interference_intensity(
    func, data, chain1: list[str], chain2: list[str]
) -> jnp.ndarray:
    I_interference = sub_intensity(func, data, chain1 + chain2)
    I_chain1 = sub_intensity(func, data, chain1)
    I_chain2 = sub_intensity(func, data, chain2)
    return I_interference - I_chain1 - I_chain2


def sub_intensity(
    func: ParametrizedFunction,
    data,
    non_zero_couplings: list[str],
    axis: Axis = None,
    parameters: Mapping[str, tw.ParameterType] | None = None,
) -> jnp.ndarray:
    intensity_array = compute_sub_function(func, data, non_zero_couplings, parameters)
    return integrate_intensity(intensity_array, axis=axis)


def integrate_intensity(intensities, axis: Axis = None) -> jnp.ndarray:
    return jnp.nanmean(intensities, axis=axis)


def _get_coupling_regex(non_zero_couplings: list[str]) -> str:
    r"""Create regex pattern to match all couplings that should not be zero.

    >>> pat = _get_coupling_regex(["D", "K"])
    >>> print(pat)
    ^\\mathcal{H}\^\\mathrm{(LS,)?(decay|production)}\[(?!\\?(D|K)).*$
    >>> couplings = [
    ...     R"\mathcal{H}^\mathrm{decay}[\Delta(1232), -1/2, 0]",
    ...     R"\mathcal{H}^\mathrm{LS,production}[\Delta(1232), 1, 3/2]",
    ...     R"\mathcal{H}^\mathrm{decay}[K(700), 0, 0]",
    ...     R"\mathcal{H}^\mathrm{LS,production}[\Lambda(1405), 0, 1/2]",
    ... ]
    >>> [re.match(pat, coupling) is None for coupling in couplings]
    [True, True, True, False]
    """
    # https://regex101.com/r/BOGYEz
    non_zero_couplings = [re.escape(coupling) for coupling in non_zero_couplings]
    H = r"\\mathcal{H}\^\\mathrm{(LS,)?(decay|production)}"  # ruff: ignore[non-lowercase-variable-in-function]
    group = rf"({'|'.join(non_zero_couplings)})"
    return rf"^{H}\[(?!\\?{group}).*$"
