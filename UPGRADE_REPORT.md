# ResearchPilot upgrade report

## Summary

This upgrade preserves the existing FastAPI, SQLite-compatible SQLAlchemy, vanilla JavaScript, and single-server architecture. Existing paper, user, submission, and availability data remain compatible. Database changes are additive and Alembic-managed.

## Security and backend

- Production startup requires `SECRET_KEY`; development generates a secure ephemeral key.
- JWT access tokens are short-lived and validate issuer, audience, subject, expiry, issue time, and required claims.
- Refresh tokens are rotated and stored only as SHA-256 digests; revocation and logout are supported.
- Login IP/account failure tracking and temporary throttling are implemented.
- Password reset request/confirm endpoints use single-use, 30-minute, hashed reset tokens.
- PDF/DOCX uploads stream to disk with size limits and DOCX archive structure, entry count, entry size, expansion, compression-ratio, and traversal checks.
- Submission status URL retrieval validates schemes and public address ranges, follows redirects with revalidation, streams a bounded response, and applies timeouts.
- Security headers include CSP, no-sniff, frame denial, referrer policy, and permissions policy.
- The frontend validates external HTTP URLs and retains bearer compatibility with refresh-token rotation.

## Scientific and scope features

- Existing rule-based and optional LLM readiness evaluation remains unchanged and transparent.
- Scope Improvement Guidance compares manuscript section evidence with venue topic metadata and stores assessment history per manuscript version.
- The feature exposes matching/missing areas, section recommendations, evidence, confidence, verification status, and limitations.
- Official venue URLs are marked verified only when a homepage is available; absent or incomplete scope text remains unverified.

## Database migrations

Back up the existing database before upgrading:

```powershell
Copy-Item data\app.db data\app.db.backup
python -m alembic upgrade head
```

PostgreSQL is also supported through `DATABASE_URL`; migration operations are additive and do not recreate existing tables.

## Provider and LLM

`ANTHROPIC_MODEL` defaults to `claude-sonnet-5-5`, verified against Anthropic's current public model documentation. Provider credentials remain server-only. LLM calls use timeout, retry, transient-error filtering, and jitter.

## Verification
The expanded automated suite passes 37 tests at 77.18% measured app coverage on 2026-12-19.
Migration is tested from both a fresh database and a legacy three-table SQLite database through revision `20261219_03`.
The coverage gate is configured at 50%; a controlled temporary 90% gate with the Phase 11 security module removed produced the expected failure at 72.55%.

## Remaining limitations

- Password reset delivery still requires an external email/SMS provider.
- Venue aims-and-scope text may remain OpenAlex metadata-level and unverified until an official-page parser is added.
- Scope guidance is not an acceptance prediction.
- LocalStorage refresh tokens are more secure when paired with CSP and refresh rotation, but HttpOnly/Secure cookie migration is required for maximum browser-token isolation.
