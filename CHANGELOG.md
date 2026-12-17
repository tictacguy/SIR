# Changelog

Notable changes to `sir-agent`. Versions follow the releases published on [PyPI](https://pypi.org/project/sir-agent/).

## 0.0.4 (unreleased)

### Added
- Cross-Agent DAG Federation. `Federation` (exported from `sir`) lets a parent SIR instance delegate sub-tasks to child agents. Each child shows up in the parent's plan as a `delegate_<name>` tool, plans and runs its own sub-DAG, and its result flows back through the usual `$sN.result` references. Agents can be added or removed at runtime with `add_agent` and `remove_agent`.
- `GraphResult.federated`, set to `True` when a result comes from a federated run.
- An offline test suite in `tests/` that uses a scripted fake provider, so it needs no network access or API keys. Run it with `pip install -e '.[dev]'` and `pytest`.

### Security
- Tool outputs and tool error messages are treated as untrusted data when they go back into a prompt. In the reasoning pass, the self-healing call and the memory notes of the planning prompt they are wrapped in a block with a random tag, and the model is told not to follow instructions found inside it. In the self-healing call they moved from the system prompt to the user message.
- A self-healing repair graph can no longer replace steps that did not fail. Before, a repair could reuse the id of a step that had succeeded and overwrite its result with a new call. Steps that try this are now dropped.
- Failure notes stored in the evolutionary memory are cut to 100 characters on every path.
- `SECURITY.md` with the private reporting process, and a [threat model](docs/security/threat-model.md).

### Changed
- The repository moved to [tictacguy/SIRAgent](https://github.com/tictacguy/SIRAgent) and the website to [tictacguy.github.io/SIRAgent](https://tictacguy.github.io/SIRAgent/). The package metadata now points to the new URLs. The old addresses redirect.
- README: documentation for federation, website badge, quoted install commands for shells like zsh, instructions for installing from the repository, and an explicit license section.
- Small wording fixes in docstrings, CLI help, the web dashboard and the website. Failed-step notes in the evolutionary memory now read `auto: failed: <error>`.

## 0.0.3 and earlier

See the [commit history](https://github.com/tictacguy/SIRAgent/commits/main).
