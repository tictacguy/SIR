# Releasing sir-agent

Releases are published to PyPI by the `release` workflow (`.github/workflows/release.yml`) with [Trusted Publishing](https://docs.pypi.org/trusted-publishers/): PyPI accepts a short-lived OIDC token from GitHub Actions, so no PyPI API token is stored in the repository or in GitHub.

Nothing is published automatically. A release happens only when a maintainer publishes a GitHub release and then approves the deployment.

## How the workflow is protected

- It runs only on `release: published`, never on pushes, tags or pull requests.
- The `build` job has read-only access to the repository. It checks that the release tag is `v` followed by the version in `pyproject.toml` and in `sir/__init__.py`, then builds the sdist and the wheel and runs `twine check --strict`.
- The `publish` job runs in the `pypi` environment. The environment requires a maintainer's approval and accepts deployments only from `v*` tags. This job is the only one with `id-token: write`, and it does not check out the code: it uploads the files built by `build`.
- Every action is pinned to a commit SHA.

## One-time setup on PyPI

A project owner on PyPI adds the GitHub publisher, under *sir-agent → Settings → Publishing → Add a new publisher → GitHub*:

| Field | Value |
|---|---|
| Owner | `tictacguy` |
| Repository name | `SIRAgent` |
| Workflow name | `release.yml` |
| Environment name | `pypi` |

Until this is done, the `publish` job fails with an authentication error and nothing is uploaded.

Once a release has been published this way, the API tokens used for earlier manual uploads are no longer needed and can be revoked on PyPI.

## Steps for a release

1. On a branch, set the new version in `pyproject.toml` and in `sir/__init__.py`.
2. In `CHANGELOG.md`, move the entries under Unreleased to a new section for the version, with the date.
3. Open a pull request, wait for CI, merge it.
4. On GitHub, draft a release from `main` with a new tag `vX.Y.Z` (for example `v0.0.4`), paste the changelog section as the notes, and publish it.
5. The `release` workflow starts. When `build` has passed, approve the `publish` job in the `pypi` environment.
6. Check the new version on <https://pypi.org/project/sir-agent/> and install it in a clean environment: `pip install 'sir-agent==X.Y.Z'`.

If `build` fails because the tag and the version differ, nothing has been uploaded: delete the release and its tag, fix the version, and start again from step 1. A version uploaded to PyPI cannot be uploaded again, even after deleting it there.
