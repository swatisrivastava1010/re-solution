# Contributing to Re:Solution

Thank you for wanting to help. Re:Solution is made for people who aren't technical, so the most useful contributions are the ones that keep it simple: clear words, sensible defaults, and nothing that surprises anyone.

## Ways to help

- **Tell us what went wrong** with the [bug form](https://github.com/swatisrivastava1010/re-solution/issues/new?template=bug_report.yml), including your computer and what the engine window says.
- **Share an idea** with the [idea form](https://github.com/swatisrivastava1010/re-solution/issues/new?template=feature_request.yml).
- **Try it on a Windows PC with an NVIDIA card.** Nobody has yet, and it's the most valuable test there is. Say how Photo-real and Natural went.
- **Fix something or add something** with a pull request (below).

## Setting up

You need [uv](https://docs.astral.sh/uv/) and Git. Everything else, Python included, comes from the lock file.

```bash
git clone https://github.com/swatisrivastava1010/re-solution.git
cd re-solution
uv sync --extra cpu          # a Mac, or a PC without NVIDIA; use --extra cu130 with an NVIDIA card
uv run --extra cpu python -m upscaler serve
```

The app opens at `http://127.0.0.1:7860`. Pass `--port 7870` to run a second copy beside an installed one, and set `UPSCALER_DATA_DIR` to keep its settings and jobs apart.

## Checking your change

```bash
uv run --frozen --extra cpu pytest -q
```

- The default run skips tests marked `gpu`, `slow` and `network`. Add `-m gpu` on a Mac or an NVIDIA PC with the models downloaded to run the real AI tests.
- `tests/test_docs.py` keeps the README, the design notes and the licences true to the code. If it fails after a change, the documents usually need the same change.
- The page's own tests use Node when it's installed; without Node they're skipped.

## The README's pictures

The README's artwork is generated, so numbers in charts can't drift from the app:

```bash
.venv/bin/python scripts/generate_readme_art.py            # rebuild docs/readme/*.svg
.venv/bin/python scripts/generate_readme_art.py --check    # what the tests run
.venv/bin/python scripts/make_showcase.py                  # the before-and-after pictures (needs Natural and a GPU)
```

Screenshots in `docs/images/` are checked too: when you retake one, describe what it shows in its alt text and update its fingerprint in `tests/test_docs.py`.

## How we write

- **Words for people, not engineers.** "Couldn't save the picture: the disk is full" rather than "ENOSPC". Every message a person can see should say what happened and what to do.
- **Keep their pictures true.** Colours and tones are locked to the original; anything that invents detail says so.
- **Nothing leaves the computer** unless the person chooses a cloud service, and the app says which.
- **Measure before claiming.** Speeds and quality numbers in the docs come from real runs; `docs/RESEARCH.md` says how.
- Code follows the style around it: small functions with docstrings that explain why, type hints, and no new dependencies without a good reason and a licence check (add them to `THIRD_PARTY_LICENSES.md`).

## Pull requests

Keep each one to one change, fill in the template, and include before-and-after screenshots when the page or a result looks different. By contributing you agree that your work is released under the [MIT licence](LICENSE).
