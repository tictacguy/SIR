# Changelog

Notable changes to `sir-agent`. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), versions follow [Semantic Versioning](https://semver.org/) as described in [API stability](docs/api-stability.md), and releases are published on [PyPI](https://pypi.org/project/sir-agent/).

## [Unreleased]

### Added
- Cross-Agent DAG Federation. `Federation` (exported from `sir`) lets a parent SIR instance delegate sub-tasks to child agents. Each child shows up in the parent's plan as a `delegate_<name>` tool, plans and runs its own sub-DAG, and its result flows back through the usual `$sN.result` references. Agents can be added or removed at runtime with `add_agent` and `remove_agent`.
- `GraphResult.federated`, set to `True` when a result comes from a federated run.
- An offline test suite in `tests/` that uses a scripted fake provider, so it needs no network access or API keys. Run it with `pip install -e '.[dev]'` and `pytest`.

### Changed
- The repository moved to [tictacguy/SIRAgent](https://github.com/tictacguy/SIRAgent) and the website to [tictacguy.github.io/SIRAgent](https://tictacguy.github.io/SIRAgent/). The package metadata now points to the new URLs. The old addresses redirect.
- README: documentation for federation, website badge, quoted install commands for shells like zsh, instructions for installing from the repository, and an explicit license section.
- Small wording fixes in docstrings, CLI help, the web dashboard and the website. Failed-step notes in the evolutionary memory now read `auto: failed: <error>`.

## 0.0.3 and earlier

See the [commit history](https://github.com/tictacguy/SIRAgent/commits/main).

[Unreleased]: https://github.com/tictacguy/SIRAgent/commits/main
