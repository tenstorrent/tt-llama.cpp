# Contributing to tt-llama.cpp

tt-llama.cpp is llama.cpp with the Metalium backend for Tenstorrent devices
(`ggml/src/ggml-metalium`). Thank you for helping improve it.

By participating you agree to follow our [Code of Conduct](CODE_OF_CONDUCT.md).

## Reporting bugs

Report bugs through [GitHub Issues](../../issues). Include the device (for example Blackhole p150), the tt-metal
commit, the model file, the exact command, and the full log. Security issues: see [SECURITY.md](SECURITY.md); do not
file them as public issues.

## Pull requests

Bug fixes and new functionality are submitted as pull requests against `main`.

**Test on real hardware before you open a pull request.** Every pull request that changes the backend must have been
built and run on a Tenstorrent device by the author, with the results stated in the pull request (see Testing below).
Code that compiles is not enough: most backend bugs only show up on the device. Pull requests without device results,
including automated or AI-generated pull requests that were not run on hardware, will be closed without review.

- Keep each pull request to one change, with a clear description of what it changes and why.
- Follow the coding style of the surrounding code and of llama.cpp (see the llama.cpp
  [contributing guide](https://github.com/ggml-org/llama.cpp/blob/master/CONTRIBUTING.md) for general conventions).
- New source files carry an SPDX license header (`// SPDX-License-Identifier: MIT`).
- Changes that are not specific to Tenstorrent devices belong in upstream
  [llama.cpp](https://github.com/ggml-org/llama.cpp); please contribute them there.

## Testing

Build with `-DGGML_METALIUM=ON -DLLAMA_BUILD_TESTS=ON` as described in [docs/backend/Metalium.md](docs/backend/Metalium.md),
then run:

- `test-backend-ops test -b METALIUM0 -o <OP>` on a Tenstorrent device for the ops you touched, with no new failures
  compared to `main`;
- a model run (`llama-cli` or `llama-server`) on the device for changes that affect model execution.

State in the pull request which of these you ran, on which device (for example Blackhole p150), and the results.
