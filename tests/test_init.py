from __future__ import annotations

import os
import subprocess  # ruff: ignore[suspicious-subprocess-import]
import sys
from textwrap import dedent


def test_import_initializes_jax():
    script = dedent("""
        import os

        import jax.numpy as jnp

        import polarimetry

        assert jnp.ones(1).dtype == jnp.float64
        assert "xla_cpu_max_fusion_operands" in os.environ["XLA_FLAGS"]
    """)
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"JAX_ENABLE_X64", "XLA_FLAGS"}
    }
    subprocess.run([sys.executable, "-c", script], check=True, env=env)  # ruff: ignore[subprocess-without-shell-equals-true]
