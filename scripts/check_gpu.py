"""Check that JAX sees the GPU and that Carbox gives the same answer on GPU and CPU.

Run from the repository root after installing an environment from
``requirements/``:

    python scripts/check_gpu.py              # GPU vs CPU check + batch timing
    python scripts/check_gpu.py --batch 256  # larger rate Monte Carlo batch

It does three things:

1. Reports the JAX version, backend, devices (with CUDA compute capability)
   and whether float64 is on. Carbox needs float64.
2. Solves the small UCLCHEM test network once on every available backend and
   compares the final abundances between GPU and CPU.
3. Solves a batch of rate Monte Carlo realisations (every rate scaled by
   10**N(0, sigma)) with ``jax.vmap`` on the default device and reports the
   time per model.

Exit code is 1 if the GPU and CPU answers differ by more than ``--tol`` dex.
"""

import argparse
import sys
import time
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from carbox import SimulationConfig, parse_network  # noqa: E402
from carbox.initial_conditions import initialize_abundances  # noqa: E402
from carbox.solver import solve_network  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NETWORK = ROOT / "data" / "uclchem_small_chemistry.csv"
INITIAL = ROOT / "benchmarks" / "initial_conditions" / "small_chemistry_initial.yaml"


def describe_devices():
    print(f"jax {jax.__version__}, default backend: {jax.default_backend()}")
    print(f"float64 enabled: {jax.config.read('jax_enable_x64')}")
    for dev in jax.devices():
        cc = getattr(dev, "compute_capability", None)
        extra = f", compute capability {cc}" if cc else ""
        print(f"  {dev.platform}:{dev.id} {dev.device_kind}{extra}")


def make_config():
    with open(INITIAL) as f:
        abundances = yaml.safe_load(f)["abundances"]
    return SimulationConfig(
        number_density=1e4,
        temperature=50.0,
        cr_rate=1.3e-17,
        t_end=1e6,
        n_snapshots=50,
        initial_abundances=abundances,
        save_all=False,
    )


def timed(fn):
    t0 = time.perf_counter()
    out = jax.block_until_ready(fn())
    return out, time.perf_counter() - t0


def final_abundances(jnetwork, y0, config, device):
    # The outer jit caches the compiled solver; solve_network on its own
    # recompiles on every call.
    run = jax.jit(lambda y: solve_network(jnetwork, y, config).ys[-1])
    y0 = jax.device_put(y0, device)
    with jax.default_device(device):
        _, t_first = timed(lambda: run(y0))  # includes compilation
        ys, t_second = timed(lambda: run(y0))
    print(f"  {device.platform}: first call {t_first:.2f} s (with compile), second call {t_second:.3f} s")
    return np.asarray(ys)


def compare(a, b, floor=1e-20):
    mask = (a > floor) | (b > floor)
    la = np.log10(np.maximum(a[mask], floor))
    lb = np.log10(np.maximum(b[mask], floor))
    return float(np.max(np.abs(la - lb))), int(mask.sum())


def batch_rate_mc(jnetwork, y0, config, n, sigma, seed=0):
    n_reac = jnetwork.rate_modifier_a.shape[0]
    key = jax.random.PRNGKey(seed)
    factors = 10.0 ** (sigma * jax.random.normal(key, (n, n_reac)))

    @jax.jit
    def run(f):
        def one(a):
            return solve_network(jnetwork.with_rate_modifiers(a), y0, config).ys[-1]

        return jax.vmap(one)(f)

    _, t_first = timed(lambda: run(factors))
    ys, t_second = timed(lambda: run(factors))
    ok = bool(np.all(np.isfinite(np.asarray(ys))))
    print(
        f"  {n} models on {jax.default_backend()}: first call {t_first:.2f} s (with compile), "
        f"second call {t_second:.2f} s = {1e3 * t_second / n:.1f} ms per model, all finite: {ok}"
    )
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--batch", type=int, default=64, help="rate Monte Carlo batch size (0 to skip)")
    parser.add_argument("--sigma", type=float, default=0.1, help="rate scatter in dex for the batch")
    parser.add_argument("--tol", type=float, default=1e-3, help="max allowed GPU-CPU difference in dex")
    args = parser.parse_args()

    describe_devices()
    if not jax.config.read("jax_enable_x64"):
        print("ERROR: float64 is off; Carbox results will be wrong.")
        return 1

    bundle = parse_network(str(NETWORK), format_type="uclchem")
    jnetwork = bundle["jnetwork"]
    config = make_config()
    y0 = initialize_abundances(bundle["network"], config)
    print(f"network: {len(bundle['network'].species)} species, {jnetwork.rate_modifier_a.shape[0]} reactions")

    print("single model:")
    cpu = jax.devices("cpu")[0]
    y_cpu = final_abundances(jnetwork, y0, config, cpu)
    status = 0
    gpus = [d for d in jax.devices() if d.platform == "gpu"]
    if gpus:
        y_gpu = final_abundances(jnetwork, y0, config, gpus[0])
        diff, n_cmp = compare(y_gpu, y_cpu)
        verdict = "OK" if diff <= args.tol else "MISMATCH"
        print(f"  GPU vs CPU: max |dlog10 x| = {diff:.2e} dex over {n_cmp} species -> {verdict}")
        if diff > args.tol:
            status = 1
    else:
        print("  no GPU visible to JAX; skipped the GPU vs CPU comparison")

    if args.batch > 0:
        print("rate Monte Carlo batch:")
        if not batch_rate_mc(jnetwork, jnp.asarray(y0), config, args.batch, args.sigma):
            status = 1

    return status


if __name__ == "__main__":
    sys.exit(main())
