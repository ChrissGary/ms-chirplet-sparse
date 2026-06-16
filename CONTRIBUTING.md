# Contributing

Thanks for helping improve this reproduction project.

## Development setup

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

## Checks

Run the test suite before opening a pull request:

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check .
```

## Pull requests

- Keep algorithm changes focused and describe the paper section, formula, or experiment they affect.
- Include a test when changing numerical behavior or public APIs.
- Do not commit generated output images unless they are intentionally used as documentation assets.
