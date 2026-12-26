from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
import sympy as sp
from ampform_dpd.io import cached
from tensorwaves.function import ParametrizedBackendFunction

from polarimetry import lhcb
from polarimetry.data import create_data_transformer, generate_phasespace_sample
from polarimetry.function import (
    compute_sub_function,
    integrate_intensity,
    interference_intensity,
    sub_intensity,
)
from polarimetry.lhcb import load_model
from polarimetry.lhcb.particle import load_particles

if TYPE_CHECKING:
    from ampform_dpd import AmplitudeModel
    from tensorwaves.interface import DataSample, ParametrizedFunction


@pytest.fixture(scope="session")
def model() -> AmplitudeModel:
    data_dir = Path(lhcb.__file__).parent
    particles = load_particles(data_dir / "particle-definitions.yaml")
    return load_model(data_dir / "model-definitions.yaml", particles, model_id=0)


@pytest.fixture(scope="session")
def intensity_func(model: AmplitudeModel) -> ParametrizedFunction:
    unfolded_intensity_expr = cached.unfold(model)  # ty:ignore[invalid-argument-type]
    free_parameters = {
        symbol: value
        for symbol, value in model.parameter_defaults.items()
        if isinstance(symbol, sp.Indexed)
        if "production" in str(symbol)
    }
    fixed_parameters = {
        symbol: value
        for symbol, value in model.parameter_defaults.items()
        if symbol not in free_parameters
    }
    subs_intensity_expr = cached.xreplace(unfolded_intensity_expr, fixed_parameters)
    return cached.lambdify(
        subs_intensity_expr,
        parameters=free_parameters,  # ty:ignore[invalid-argument-type]
        backend="jax",
    )


@pytest.fixture(scope="session")
def phsp(model: AmplitudeModel) -> DataSample:
    transformer = create_data_transformer(model)
    phsp = generate_phasespace_sample(model.decay, n_events=100_000, seed=0)
    return transformer(phsp)


@pytest.mark.slow
def test_interference_intensity(intensity_func: ParametrizedFunction, phsp: DataSample):
    K = "K(1430)"
    L = R"\Lambda(1405)"

    I_KL = interference_intensity(intensity_func, phsp, [K], [L])
    I_LK = interference_intensity(intensity_func, phsp, [L], [K])
    I_KK = interference_intensity(intensity_func, phsp, [K], [K])
    I_LL = interference_intensity(intensity_func, phsp, [L], [L])
    I_tot = integrate_intensity(intensity_func(phsp))

    assert pytest.approx(I_LK) == I_KL
    decay_rates_array = [
        I_KK / I_tot,
        I_KL / I_tot,
        I_LL / I_tot,
    ]
    decay_rates = [float(v) for v in decay_rates_array]
    expected = [
        -0.14700511274989925,
        +0.04779050812786767,
        -0.07778927301796884,
    ]
    np.testing.assert_allclose(
        decay_rates,
        expected,
        atol=1e-15,
        err_msg=str(decay_rates),
        rtol=1e-15,
    )


@pytest.mark.parametrize("value", [2, 2.5, 1 + 2j, np.array([[1 + 2j], [3 - 1j]])])
def test_compute_sub_function_preserves_type(value):
    K = R"\mathcal{H}^\mathrm{decay}[K(700), 0, 0]"
    L = R"\mathcal{H}^\mathrm{LS,production}[\Lambda(1405), 0, 1/2]"
    func = ParametrizedBackendFunction(
        function=lambda *args: args,  # ty:ignore[invalid-argument-type]
        argument_order=("x", K, L),
        parameters={K: 1.0, L: 3.0},
    )
    _, non_zero, zero = compute_sub_function(
        func,
        input_data={"x": np.ones(1)},
        non_zero_couplings=["K"],
        parameters={K: 2.0, L: value},
    )
    assert type(zero) is type(value)
    assert np.result_type(zero) == np.result_type(value)
    assert np.shape(zero) == np.shape(value)
    assert np.all(zero == 0)
    assert non_zero == 2.0
    assert func.parameters == {K: 1.0, L: 3.0}


@pytest.mark.slow
def test_sub_intensity_all(intensity_func: ParametrizedFunction, phsp: DataSample):
    I_tot = integrate_intensity(intensity_func(phsp))
    np.testing.assert_allclose(
        I_tot,
        sub_intensity(intensity_func, phsp, ["K", "L", "D"]),
    )


@pytest.mark.slow
def test_total_intensity(intensity_func: ParametrizedFunction, phsp: DataSample):
    I_K = sub_intensity(intensity_func, phsp, non_zero_couplings=["K"])
    I_Λ = sub_intensity(intensity_func, phsp, non_zero_couplings=["L"])
    I_Δ = sub_intensity(intensity_func, phsp, non_zero_couplings=["D"])
    I_ΛΔ = interference_intensity(intensity_func, phsp, ["L"], ["D"])
    I_KΔ = interference_intensity(intensity_func, phsp, ["K"], ["D"])
    I_KΛ = interference_intensity(intensity_func, phsp, ["K"], ["L"])
    I_tot = integrate_intensity(intensity_func(phsp))
    np.testing.assert_allclose(I_tot, I_K + I_Λ + I_Δ + I_ΛΔ + I_KΔ + I_KΛ)
