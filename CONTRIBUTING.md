# Contributing

Thanks for helping with KosmischeCovers. Bug reports, fixes, and documentation improvements are welcome.

## Report a bug or suggest a change

Open an [issue](https://github.com/evemcgivern/KosmischeCovers/issues) and say what you expected, what happened, and how to reproduce it.

**Security problems:** do not open an issue. Follow [SECURITY.md](SECURITY.md) and report privately.

## Send a change

1. Open an issue first for anything bigger than a typo, so we can agree on the approach.
2. Fork the repository and create a branch named like `fix/123-short-name`, where `123` is the issue number.
3. Make a small, focused change. Match the style of the surrounding code and follow [PEP 8](https://peps.python.org/pep-0008/).
4. Add or update tests for any new or changed behavior. A bug fix needs a test that fails without the fix.
5. Run the tests (below) and make sure they pass.
6. Open a pull request that references the issue (`Fixes #123`). The secret scan and CodeQL checks must pass.

Use [conventional commit](https://www.conventionalcommits.org/) messages: `type(scope): summary`, at most 50 characters, in the imperative mood (for example `fix(trainer): handle 1-pixel images`).

## Run the tests

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python -m pytest tests
```

The tests include property-based tests (Hypothesis) that feed random images to the augmentation code.

## Rules for contributions

- Never commit tokens, keys, or `.env` files. Copy `.env.example` to `.env` for local use.
- Do not add album cover images or other copyrighted material to the repository.
- By contributing, you agree that your work is released under the [MIT License](LICENSE).
