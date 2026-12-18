# API stability

This page says what counts as the public API of `sir-agent`, how version numbers change, and how deprecations work. Changes to the public API are always listed in the [changelog](https://github.com/tictacguy/SIRAgent/blob/main/CHANGELOG.md).

## Public API

These are covered by the rules below:

- Names exported from `sir` (listed in `sir.__all__`), with the parameters and attributes that the README documents. This includes `SIR` and its methods `run`, `arun`, `arun_stream`, `compile` and `run_compiled`, the `tool` decorator, `Federation`, `CompiledDAG`, the result models and the exceptions.
- Names exported from `sir.providers` (listed in `sir.providers.__all__`), and the contract of `LLMProvider.generate` for custom providers: the arguments SIR passes and the string it expects back.
- The `sir` command line: commands, options and exit codes.
- File formats: compiled `.sirx` files and the memory file. A newer release can read files written by an older one, unless the changelog says otherwise. An older release refuses a `.sirx` file with a newer format version instead of misreading it.
- The compact graph format the planner asks the model for (`s`, `t`, `a`, `d`, ...), as far as it is documented.

These are not public and can change in any release:

- Modules, functions and attributes that are not exported as above, and every name that starts with an underscore.
- The text of the prompts sent to the model, and log messages.
- The order of internal steps, as long as the documented behaviour holds.

## Versions

Versions follow [Semantic Versioning](https://semver.org/). Until 1.0, the rules for a 0.x project apply as follows:

- **0.0.x** (the current series): early releases. Any release can change the public API. Every change is listed in the changelog, with what to do.
- **From 0.1.0 until 1.0**: a minor release (0.2.0) can change or remove public API. A patch release (0.2.1) contains fixes only and does not break public API, unless that is the only way to fix a security problem, in which case the changelog says so.
- **From 1.0**: Semantic Versioning in full. Breaking changes only in major releases.

Supported Python versions are listed in `pyproject.toml` (`requires-python` and the classifiers), and today they are 3.10 to 3.13. Dropping a Python version counts as a breaking change.

## Deprecations

From 0.1.0, public API is removed in two steps where possible:

1. A release marks it as deprecated. Using it emits a `DeprecationWarning` that names the replacement, and the changelog lists it under **Deprecated**.
2. It is removed no earlier than the next minor release, and the changelog lists it under **Removed**.

Security fixes can skip the deprecation period when keeping the old behaviour would leave users exposed. The changelog then explains the change and how to adapt.

## Changelog format

`CHANGELOG.md` follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Changes collect under **Unreleased** until a release, grouped as Added, Changed, Deprecated, Removed, Fixed and Security. Changes in behaviour that existing code may notice are marked as such under Changed.
