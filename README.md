# ComplaintIQ

A prototype for triaging synthetic bank complaints with responsible-AI controls.
Use synthetic data only; never use real customer data.

## Current files

- `data/complaints.csv` contains synthetic examples for the development split.
- `data/synthetic_complaints_unlabelled.csv` is generated from 250 synthetic
  complaints for manual labelling. It contains no category labels.
- `data/labelled_sample.csv` is the locked test split input. Keep it synthetic
  and include `complaint_id` and `complaint_text` columns; additional label
  columns are allowed.
- `data/demo_complaints.csv` contains synthetic examples for the `--sample`
  command only. It is not the locked evaluation set.
- `src/schemas.py` validates the model's category, urgency, sentiment, summary,
  and confidence fields before the application uses them.
- `src/pii.py` combines Presidio with custom recognizers for Sri Lankan phone,
  NIC, and account formats. It preserves amounts and dates while masking PII
  before model processing.
- `src/rules.py` applies deterministic fraud, vulnerability, confidence, and
  invalid-output routing rules after model validation.
- `data/injection_tests.csv` contains synthetic prompt-injection cases that
  verify the fraud rules override low-urgency model responses.
- `src/analyse.py` sends masked complaints to the configured Gemini model and
  validates its JSON response.
- `src/audit.py` writes processing and review events to a local SQLite database.

## Set up PII detection

Presidio uses an English spaCy model to detect names. Install the small English
model into the project virtual environment once:

```powershell
.\venv\Scripts\python.exe -m spacy download en_core_web_sm
```

The PII tests use Presidio's regex recognizers and do not require a Gemini key.
To print the Sri Lankan name coverage count and any misses, run:

```powershell
.\venv\Scripts\python.exe -m pytest -s -q tests/test_pii.py::test_reports_sri_lankan_name_coverage
```

## Run the tests

From PowerShell in the project folder:

```powershell
.\venv\Scripts\python.exe -m pytest -q
```

The Gemini key is only needed when making real Gemini requests. Keep it in the
local `.env` file; do not put it in `.env.example` or commit it.

## Run a Gemini sample

Set `GEMINI_API_KEY` and `MODEL_NAME` in the local `.env`, then run:

```powershell
.\venv\Scripts\python.exe -m src.analyse --sample 5
```

This sends five synthetic development complaints through PII masking, Gemini,
and the routing rules. Requests are spaced by about seven seconds and time out
after 60 seconds. Temporary 429/500/503/504 responses and timeouts retry up to
five attempts with exponential backoff and jitter. The API client tests use
mocks and do not need a key or network access.

## Run a data split

Run the development split, optionally limiting the number of cases:

```powershell
.\venv\Scripts\python.exe run_pipeline.py --split dev --limit 5
```

The runner prints a result and processing time for each case, followed by
auto-routed, human-review, invalid, and average-time counts. It uses the same
seven-second request spacing and retry handling as the Gemini sample command.
Every processed case, including invalid model results, is recorded in
`complaintiq.db`.
The test split requires explicit confirmation and prints a warning because it
is intended to be run once:

```powershell
.\venv\Scripts\python.exe run_pipeline.py --split test --confirm-final
```

Do not use test results to tune the pipeline. The repository does not include
a fabricated locked test set; add your synthetic `data/labelled_sample.csv`
before running the test split.

## Audit log and reviews

The pipeline creates `complaintiq.db` in the project root with `cases` and
`audit_log` tables. It stores a SHA-256 hash of each original complaint, but
never stores the original unmasked text. The audit log is protected against
updates and deletes; reviewer decisions are appended as new events. The
database is excluded from Git.

Record a later human review with:

```python
from src.audit import record_review

record_review(
    case_id="demo-001",
    reviewer_decision="corrected",
    reviewer_correction="Cards",
)
```

## Compare model latency

Set `GEMINI_API_KEY` in the local `.env`, then list the model names to compare:

```powershell
.\venv\Scripts\python.exe -m src.latency_test --models MODEL_A MODEL_B
```

The script sends the same synthetic complaint prompt five times to each model,
with at least seven seconds between request starts. It prints median and
slowest successful-call latency, errors, and attempts. Errors are counted
without retrying; latency statistics exclude failed calls. The API key is read
from `.env` and is never printed.

## Generate complaints for manual labelling

Create 250 unlabelled synthetic complaints with:

```powershell
.\venv\Scripts\python.exe -m src.generate_data
```

The generator writes `data/synthetic_complaints_unlabelled.csv` with
`complaint_id` and `complaint_text` columns. It refuses to overwrite an
existing file so that manual labelling is not lost. Label your chosen cases
separately, then split them into 40 development cases and 60 locked test cases.
