# Project conventions

- **Public repo.** Never commit secrets, credentials or personal information. Keep `.gitignore` current, and add `*.example` templates for any local config instead of committing the real file.
- **Run gitleaks before any commit or push.** The pre-commit hook (`scripts/hooks`) does this; also run `gitleaks dir .` and `gitleaks git .` with `.gitleaks.local.toml` (if present) before pushing.
- **No machine specifics in tracked files.** That covers usernames, home/profile paths, hostnames, hardware models and driver versions. Use placeholders (`<you>`, `%USERPROFILE%`) and requirements ("16 GB VRAM budget"). Machine notes go in `local/` (git-ignored).
- **Describe the project generically** as a local video semantic search / embedding project in all comments, docs, plans and the README. Do not describe the personal content of the library.
- Docs: `README.md` (short overview), `docs/setup.md` (install, Windows start, contributing), `spec/architecture.md` (current design), `spec/deferred.md` (open work), `spec/archive/build-plan.md` (history).
