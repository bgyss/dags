# dags: project instructions

Reimplementation of the DAGS paper (arXiv:2610.02567). See `docs/paper-notes.md` and
`docs/reimplementation-plan.md`.

## Version control: jj
- The repo is a colocated jj + git repo. **Use `jj`, not `git`, for commits.**
- **Commit automatically after completing each work segment**, such as a plan phase, a component, a doc
  update, or a fix that passes its tests. Don't wait to be asked:
  ```
  jj describe -m "<summary>" && jj new
  jj bookmark set main -r @-
  ```
  End messages with the session's attribution trailer lines.
- Don't push unless asked.
- Files over 1 MiB are refused by jj's snapshot limit. Don't commit large data or checkpoints; put them in
  `.gitignore`. If one must be committed, use `jj --config snapshot.max-new-file-size=<bytes> ...` for that
  command only.

## Languages and tooling
- **Python** implements the paper: models, training, inference, metrics glue, Blender scripts. It runs in a
  uv-managed `.venv` (`.venv/bin/python -m pytest`).
- **Rust** handles performance work (PyO3 + maturin crate in `rust/dags-rs/`). Write a Python reference
  first; port only after profiling shows a bottleneck, and keep the Python version as the test oracle.
- **nix** (`flake.nix`) provides the toolchain. `.envrc` contains only `use flake`.
- **mise** (`mise.toml`) holds `[env]` variables and tasks. Never use mise's direnv integration.
