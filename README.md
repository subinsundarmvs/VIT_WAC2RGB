# Python

## UV

If you are using Python for your project, please use [uv](https://docs.astral.sh/uv/) to manage your packages and (virtual-)environments. This will make it easier to create an environment with all the needed packages in there. While other options do exist (like poetry), they do not follow the Python PEP standrd and uv is the only tool to do so.

- Initialize a project: `uv init`
- Add packages to `pyproject.toml` and to the environment: `uv add <package-name>`,
  for example `uv add numpy`
- Remove package: `uv remove <package-name>`
- If pulling changes from git and you want your environment to be synchronized (install/remove new/old packages): `uv sync`
  Running files: `uv run <file>.py`, for example `uv run main.py`
- You can also "activate" the environment like it is usually done with `source .venv/bin/activate` or any other activation script found in `.venv/bin`

## Commits

Please follow the [conventional commits](https://www.conventionalcommits.org/en/v1.0.0/) for your messages.
