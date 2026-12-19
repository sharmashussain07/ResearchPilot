# ResearchPilot

AI-assisted research paper evaluation, semantic literature discovery, and publication assistant built on FastAPI and vanilla JavaScript.

## Run (Python 3.10+)

    ./run.sh          # macOS/Linux      (Windows: run.bat)

Open http://localhost:8000, create an account, upload a PDF/DOCX.
Needs internet for related-paper search, venue search and status checks (OpenAlex + venue websites).
Set `OPENALEX_MAILTO` (see `.env.example`) for OpenAlex's faster polite pool. Run tests: `pytest -q tests`.

## Security configuration

- Set `ENVIRONMENT=production` and a strong `SECRET_KEY` (at least 32 characters) in production.
- Configure `TRUSTED_PROXIES` with exact proxy IP addresses or CIDR ranges. Never use wildcard trusted-proxy entries.
- Authentication and password-reset counters are stored in database tables and survive restarts and multi-worker deployments.
- Configure `SMTP_HOST`, `SMTP_PORT`, `SMTP_FROM`, and optional SMTP credentials to deliver password reset email. Without SMTP in development, the reset link is logged only by the server development logger.
- Database setup is migration-only:
  - `python -m alembic upgrade head`
  - Back up `data/app.db` before upgrading an existing database.
  - Start-up refuses to run against an unmigrated database.
- Password reset links contain cryptographically random tokens; only SHA-256 token digests are persisted.

## What is implemented (PRD priorities)

| PRD | Status |
|---|---|
| P0 Auth, profile, delete account | Done (JWT, PBKDF2) |
| P0 Upload/parsing, status, correct metadata, versions | Done (pypdf, python-docx) |
| P0 Readiness report with evidence + missing-evidence notes | Done, **rule-based** (see below) |
| P0 Similar papers (OpenAlex) with queries shown | Done |
| P0 Venue finder, suitability ranking, credibility checklist | Done (OpenAlex sources) |
| P0 Submission status: Open/Upcoming/Closed/Continuous/Unverified | Done, conservative page reader |
| P1 Research gaps, reviewer questions, tracker + reminders | Done |
| P1 Writing tools (abstract/cover letter) | **Not built** (needs an LLM) |
| P2 Team workspace, acceptance prediction | Not built (prediction is excluded by PRD) |
| Scope Improvement Guidance | Evidence-based, venue-topic alignment with section recommendations |

## Known limits (read these)

1. **The evaluation is keyword/pattern based, not an LLM.** It checks whether a paper *reports* baselines, metrics, variance, limitations, etc., and quotes the sentence. A paper that mentions the right words scores well even if the science is weak. To get PRD-style qualitative feedback, add an LLM call inside `app/analysis.py` (keep the check/evidence/advice structure and validate JSON output).
2. **Suitability** only scores scope (35%), readiness (20%) and availability (15%). Contribution fit and formatting need venue guidelines, so they are shown as *unchecked* and the score is renormalised over what was assessed (the "% assessed" figure).
3. **Status checker** reads the venue's OpenAlex homepage only. Many sites list no dates, or use JavaScript, so expect many `Unverified`. It respects robots.txt and refuses private network addresses. Always confirm at the source.
4. Analysis runs synchronously (fast for text rules). Move it to Celery/Redis when you add LLM calls.
5. Stack differs from the PRD for a one-command start: FastAPI + vanilla JS + SQLite. Set `DATABASE_URL` for PostgreSQL. No pgvector/embeddings yet; similarity is lexical.
6. Before public deployment: set `ENVIRONMENT=production` and a strong `SECRET_KEY`; serve over HTTPS. Password-reset tokens are generated without an email delivery provider and require a configured delivery integration for production.

## Layout

    app/analysis.py         rules, weights in config.py
    app/scholarly.py        OpenAlex client
    app/availability.py     status classifier (unit tested)
    app/matching.py         suitability + credibility
    web/
      index.html            editorial shell & semantic header/footer
      css/
        tokens.css          design tokens (palette, typography, spacing, radii)
        components.css      reusable UI components (badges, tables, evidence panels, modals)
        style.css           layout, page styles, responsive breakpoints & print CSS
      js/
        api.js              API client, XHR upload progress, shared state & formatters
        components.js       reusable UI helpers (dialog, modal, toast, badges, states)
        views-public.js     landing page (with illustrative sample report) & auth views
        views-workspace.js  dashboard, upload paper (stepper + metadata confirmation), library
        views-paper.js      analysis report, literature, gaps, venues, reviewer, versions
        views-venues.js     publication finder, side-by-side comparison, availability checker
        views-account.js    submission tracker (timeline + modal) & researcher profile
        app.js              hash router, responsive navigation & initialization
