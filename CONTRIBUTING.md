# Contributing

Thank you for improving Health Trajectory AI.

## Development Setup

1. Create a Python virtual environment.
2. Install backend dependencies with `pip install -r backend/requirements.txt`.
3. Install frontend dependencies with `cd frontend && npm ci`.
4. Copy `.env.example` to `.env` and fill only local values.

## Quality Checks

Run these before opening a pull request:

```bash
python -m pytest backend/tests
cd frontend
npm run typecheck
npm run build
```

## Guidelines

- Never commit `.env`, API keys, uploaded health data, model binaries, virtual environments, or generated output folders.
- Keep health data de-identified.
- Add tests for backend service changes and type-check frontend changes.
- Prefer small pull requests with clear descriptions.
- Document model or data changes in the README or audit report.

## Commit Style

Use short, imperative commit messages, for example:

```text
Add upload validation tests
Fix production CORS configuration
Document model artifact workflow
```
