"""Helper functions for creating numerical functions from symbolic expressions."""

from __future__ import annotations

import logging
import re
from re import Pattern
from typing import TYPE_CHECKING

import jax.numpy as jnp

if TYPE_CHECKING:
    from jax._src.numpy.reductions import Axis
    from tensorwaves.interface import DataSample, ParameterValue, ParametrizedFunction

_LOGGER = logging.getLogger(__name__)


def compute_sub_function(
    func: ParametrizedFunction,
    input_data: DataSample,
    non_zero_couplings: list[str],
):
    pattern = _get_coupling_regex(non_zero_couplings)
    return func(input_data, _get_zeroed_parameters(func, pattern))


def set_parameter_to_zero(
    func: ParametrizedFunction, search_term: str | Pattern[str]
) -> ParametrizedFunction:
    """Create a copy of a function with the matching parameters set to zero."""
    return func.with_parameters(_get_zeroed_parameters(func, search_term))


def _get_zeroed_parameters(
    func: ParametrizedFunction, search_term: str | Pattern[str]
) -> dict[str, ParameterValue]:
    """Set matching parameters to zero while preserving their type.

    JAX compiles a function again for each new combination of argument types, so
    replacing complex values with the integer ``0`` would trigger a compilation for each
    selection of couplings.
    """
    zeroed_parameters = {
        par_name: 0 * value
        for par_name, value in func.parameters.items()
        if re.match(search_term, par_name) is not None
    }
    if not zeroed_parameters:
        _LOGGER.warning(f"All couplings were set to zero for search term {search_term}")
    return zeroed_parameters


def interference_intensity(
    func, data, chain1: list[str], chain2: list[str]
) -> jnp.ndarray:
    I_interference = sub_intensity(func, data, chain1 + chain2)
    I_chain1 = sub_intensity(func, data, chain1)
    I_chain2 = sub_intensity(func, data, chain2)
    return I_interference - I_chain1 - I_chain2


def sub_intensity(
    func: ParametrizedFunction, data, non_zero_couplings: list[str], axis: Axis = None
) -> jnp.ndarray:
    intensity_array = compute_sub_function(func, data, non_zero_couplings)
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
