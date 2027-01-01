# Contributing

Bug reports, questions, documentation fixes and code are all welcome.

## Set up

You need Python 3.11, 3.12 or 3.13. Docker is not needed.

```bash
git clone https://github.com/aaron-seq/advanced-fraud-detection-system.git
cd advanced-fraud-detection-system

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

pytest
```

`requirements-dev.txt` includes `requirements.txt`. The tests need no database,
Redis, dataset or network.

## Before you open a pull request

These are the checks CI runs:

```bash
ruff check app/ src/ tests/ dashboard/ scripts/
ruff format app/ src/ tests/ dashboard/ scripts/
pytest
```

`pytest tests/performance` is separate, because its timings depend on your
machine.

## How we work

- Branch from `main` and open the pull request against `main`.
- For a larger change, open an issue first, so nobody does the work twice.
- For a bug, add a test that fails without your fix.
- Keep `src/` free of imports from `app/`. Detection code takes what it needs
  as arguments and does no network or database work.
- When scoring can't finish, the answer must be a check by a person, never an
  approval.
- Don't add a speed, accuracy or compliance claim without a way for others to
  reproduce it. Results on generated data must say so.
- Say in the pull request what you ran and what you didn't.

## Good places to start

The [roadmap](README.md#roadmap) and
[known limits](README.md#known-limits) list what's missing. Issues labelled
[good first issue](https://github.com/aaron-seq/advanced-fraud-detection-system/labels/good%20first%20issue)
are small enough for a first pull request.

## Conduct and security

This project follows a [code of conduct](CODE_OF_CONDUCT.md). Report security
problems privately, as [SECURITY.md](SECURITY.md) describes.

Your contributions are licensed under the [MIT License](LICENSE).
