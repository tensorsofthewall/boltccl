# Installing an adapter

The adapters (`torch-boltccl`, `vllm-boltccl`, `exo-boltccl`) are ordinary Python wheels that bundle the BoltCCL runtime. There is no separate installer: use `pip` or `uv`, a wheel from a GitHub Release, or a source build. Each adapter's own installation guide has the exact commands and the validated configuration; this page only lists the routes.

| Route | When | Command shape |
|---|---|---|
| PyPI (primary configuration) | the framework version the wheel targets is what you run | `uv pip install --python .venv/bin/python torch-boltccl` (the wheel requires the PyTorch series it was built for, so the installer refuses a different one) |
| GitHub Release ZIP | a framework series other than the PyPI target | download the ZIP for your platform and the release `SHA256SUMS`, verify the hash, unzip, `pip install --no-deps <wheel>` |
| Source build | any other series, or a development tree | `BOLTCCL_ROOT=<installed BoltCCL prefix> pip install --no-build-isolation --no-deps .` in a checkout of the adapter |
| Exo | always | `uv sync --extra boltccl` in a checkout of the Exo fork (the adapter is not installed by `pip`) |

The framework (PyTorch, vLLM) is always installed by you first and is never replaced by installing an adapter; use `--no-deps` for any route that would otherwise pull a different one. On Linux the PyTorch adapter needs the CUDA build of PyTorch (a GPU is not required), because the extension links against `libtorch_cuda`.

Use uv 0.13.4 or later and pip 26.2.2 or later: older versions trust the emSign root that was revoked in October 2026 (see the [security policy](../project/security-policy.md)). The wheels themselves contain no CA bundle.

After installing, check the result with the adapter's own report: `python -m torch_boltccl.info` or `python -m vllm_boltccl.info`. [`tools/clean_install_smoke.py`](https://github.com/tensorsofthewall/boltccl/blob/main/tools/clean_install_smoke.py) runs a two-process `all_reduce` on one machine.
