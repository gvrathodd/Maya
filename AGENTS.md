# Maya — Agent Rules

Follow these rules strictly in every session:

1. **One phase at a time:** Build one phase at a time from `docs/Maya_Plan_v2.docx` and stop for human review after each phase.
2. **Use `uv` only:** Manage dependencies, virtual environments, and test/app execution exclusively with `uv` (`uv sync`, `uv add`, `uv run`). Never write API keys, secrets, or credentials into code.
3. **Test every tool safely:** Add a mocked test with every tool. Tests must never lock the screen, delete files, send messages/emails, launch real apps, play real audio, or call live APIs.
4. **Honest verification reporting:** Always report clearly what was tested on the real laptop hardware vs. what was only faked/mocked.
