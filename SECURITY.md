# Security policy

## Supported versions

SIR-Agent is in early development (0.0.x). Security fixes go into the next release on [PyPI](https://pypi.org/project/sir-agent/). Older versions do not get backports, so upgrade to the latest release.

## Reporting a vulnerability

Please do not open a public issue, pull request or discussion for a security problem.

Report it privately through GitHub instead: open the [Security tab](https://github.com/tictacguy/SIRAgent/security) of this repository and choose **Report a vulnerability**. This opens a private advisory that only you and the maintainers can see.

A useful report includes:

- the affected version or commit;
- what an attacker needs (network access, a crafted tool output, a file on disk, and so on);
- steps to reproduce, ideally a minimal script;
- the impact you expect.

The project is maintained by one person on a best-effort basis. You will get an answer in the advisory thread. Once a fix is released, the advisory is published with credit to the reporter, unless you prefer to stay anonymous.

## Scope

What SIR treats as trusted and untrusted, and the protections in place, are described in the [threat model](docs/security/threat-model.md). Reports about prompt injection are welcome, especially when tool output manages to change the plan, the set of tools, or the result of a step that already succeeded.
