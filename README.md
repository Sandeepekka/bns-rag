# BNS RAG: ask India's new criminal laws, get cited answers

Ask a question in plain English about India's three new criminal laws and get a short
answer that cites the exact section, built only from the official text.

- **Bharatiya Nyaya Sanhita (BNS), 2023**: offences and punishments (replaced the IPC)
- **Bharatiya Nagarik Suraksha Sanhita (BNSS), 2023**: police and court procedure (replaced the CrPC)
- **Bharatiya Sakshya Adhiniyam (BSA), 2023**: evidence (replaced the Indian Evidence Act)

```
Q: Someone grabbed my phone and ran away. What offence is that?
A: Snatching [BNS 304(1)]. The offender suddenly seized your movable property from your
   possession [BNS 304(1)]. Punishment: imprisonment up to three years and fine [BNS 304(2)].
   Sources: BNS 304 - Snatching
```

**Why this matters:** the new laws came into force on 1 July 2024, and many AI models still
mix up old IPC section numbers with new BNS ones. This project answers only from the official
text, shows its sources, and says "I couldn't find this" instead of guessing.

It also understands old section numbers: *"What replaced IPC 302?"* returns **BNS 103**.

---

## Results

Measured on a hand-checked set of 59 questions ([`eval/golden_set.jsonl`](eval/golden_set.jsonl)):
53 that the laws answer (everyday wording, legal wording, old IPC/CrPC numbers, named
sections) and 6 they don't (tax, passports, GST...).

**Finding the right section** (is a correct section in the top 5?)

| Search method | Hit rate@5 | MRR |
|---|---|---|
| Meaning only (vectors) | 98.1% | 0.917 |
| Meaning + keywords, merged (hybrid) | 88.7% | 0.767 |
| **Hybrid + reranker** (what the app uses) | **100%** | **0.967** |

*MRR = how high the right section ranks: 1.0 if always first, 0.5 if always second.*

**Full answers**

| Check | Result |
|---|---|
| Answers that cite a correct section | 53 / 53 |
| Out-of-scope questions correctly refused | 6 / 6 |
| Citations to a section that was not retrieved | 0 |

**What I learned:** adding keyword search on its own made results *worse* (98% → 89%). Postgres
keyword ranking matched common words like "punishment" and "person", which pushed weaker
sections up. The reranker fixed this and lifted results to 100%. So in this project each piece
earns its place only together with the reranker. A true BM25 keyword index is the next thing
to try (see *Next steps*).

**Honest limits of these numbers:** 59 questions is a small set, and I wrote them myself. They
show the system works; they don't prove it handles every question. Growing the set with harder,
real user questions is the most useful next step.

---

## How it works

There are two separate parts:

- **Loading** runs once (and again only if a law changes). It turns the PDFs into searchable chunks.
- **Answering** runs for every question: about 1–3 seconds for short answers, up to ~20 s for long, multi-part ones.

```mermaid
flowchart LR
    subgraph Loading["Loading (run once)"]
        A[Official PDFs<br/>BNS, BNSS, BSA] --> B[Read text<br/>fix spacing, drop headers]
        B --> C[Split into sections<br/>check counts: 358 / 531 / 170]
        C --> D[Add details<br/>chapter, title, old IPC/CrPC number]
        D --> E[Chunks<br/>with a header line]
        E --> F[Embed<br/>NVIDIA Nemotron]
        F --> G[(Postgres<br/>pgvector + keyword index)]
    end
    subgraph Answering["Answering (every question)"]
        Q[Question] --> R{Names a section?<br/>BNS 103 / IPC 302}
        R -->|yes| L[Look it up directly]
        R --> V[Search by meaning]
        R --> K[Search by keywords]
        V --> M[Merge lists<br/>Reciprocal Rank Fusion]
        K --> M
        M --> RR[Rerank, keep best 5]
        L --> P
        RR --> S{Good enough match?}
        S -->|no| N[I couldn't find this]
        S -->|yes| P[LLM answers from<br/>those sections only]
        P --> CK[Check every citation<br/>was actually retrieved]
        CK --> OUT[Answer + sources]
    end
    G -.-> V
    G -.-> K
    G -.-> L
```

### Loading, step by step

1. **Read the PDFs** ([`extract.py`](bns_rag/ingest/extract.py)). The official gazette PDFs
   print some words with no space between them ("ThisAct maybe called"). The code measures the
   gap between letters and puts the spaces back. It drops page headers and the Hindi cover
   page, and keeps the margin notes, which are the section titles.
2. **Split into sections** ([`split.py`](bns_rag/ingest/split.py)). One chunk per section,
   because a section is what lawyers cite, and it keeps an offence together with its
   punishment. Splitting every 500 words could cut a definition away from its punishment.
3. **Check the result.** We know the right answer: BNS has 358 sections, BNSS 531, BSA 170. The
   pipeline stops if any section is missing or duplicated. Ten sections have no title because
   the printed PDF has none; these are reported as warnings, not invented.
4. **Add old section numbers** ([`mapping.py`](bns_rag/ingest/mapping.py),
   [`old_to_new.csv`](data/reference/old_to_new.csv)). There is no official machine-readable
   IPC→BNS table, and unofficial tables disagree in places. So this is a small hand-made list
   of 47 common mappings. **Each row is checked against the official text**: the new section's
   title must contain the expected word, or the row is rejected.
5. **Chunk** ([`chunk.py`](bns_rag/ingest/chunk.py)). Long sections (like the definitions)
   are split at paragraph breaks. Every piece starts with a header such as
   `BNS Section 2 - Definitions | Chapter I: Preliminary`, so it still says where it came from.
6. **Embed and load** ([`load.py`](bns_rag/ingest/load.py)). Each chunk becomes a list of 2,048
   numbers (a vector) describing its meaning, and is stored in Postgres. **Re-runs are cheap**:
   each chunk stores a fingerprint of its text, so only changed chunks are embedded again.
   Rows are updated in place, never duplicated.

### Answering, step by step

1. **Shortcuts** ([`retrieve.py`](bns_rag/search/retrieve.py)). "BNS 103", "section 173 of
   BNSS" or "IPC 302" are looked up directly.
2. **Search by meaning.** "How long can police keep me *locked up*…?" finds BNSS 58, which says
   "not to be *detained*". The key words differ, but the meanings are close: meaning search ranked it
   1st, while keyword search didn't find it at all.
3. **Search by keywords.** Good for exact legal terms like "culpable homicide".
4. **Merge** with *Reciprocal Rank Fusion*: each result scores `1 / (60 + its position)` in
   each list, and the scores are added. A section near the top of both lists wins. It uses
   positions only, so the two kinds of score never need to be compared.
5. **Rerank.** A more careful model reads the question together with each candidate and scores
   the match. The best 5 sections are kept.
6. **Refuse when unsure.** If even the best score is low (below −5.0), the laws probably don't
   cover the question, and the app says so without calling the LLM. On the test set, real
   questions scored about −4.0 or higher (lowest −4.02) and off-topic ones −6.25 or lower, so −5.0 sits in the middle.
7. **Answer** ([`generate.py`](bns_rag/answer/generate.py)). The LLM is told to use only the
   given sections, cite each statement like `[BNS 103]`, and reply `NOT_FOUND` if they don't
   answer the question.
8. **Check citations in code.** Every section the answer mentions must be one we actually
   gave it. If not, the answer is flagged.

---

## Tech stack

Everything is open source except the hosted models. Those are open-weight NVIDIA models,
called through NVIDIA's free API.

| Part | Choice | Why |
|---|---|---|
| Language | Python 3.12, uv | The AI ecosystem is Python-first; uv is a fast installer |
| PDF reading | PyMuPDF | Gives each letter's position, which the spacing fix and title matching need |
| Database | PostgreSQL 17 + pgvector | One database holds text, details, vectors and the keyword index. At about 1,200 chunks a separate vector database adds cost and moving parts for no gain |
| Embeddings | `nvidia/nemotron-3-embed-1b` | Strong retrieval model, free API |
| Reranker | `nvidia/llama-nemotron-rerank-vl-1b-v2` | Replaces `llama-nemotron-rerank-1b-v2`, which NVIDIA retired on 2026-08-25 |
| LLM | `nvidia/nemotron-3-super-120b-a12b` | Good answers in about a second on the free tier |
| API | FastAPI | Typed requests, automatic docs at `/docs` |
| Demo page | Streamlit | A usable page in about 30 lines |
| Tests and style | pytest, ruff | |
| CI | GitHub Actions | Runs tests and the evaluation gate on every change |
| Tracing | Langfuse (self-hosted, Docker via Colima) | Open source; shows each step of each question. Optional |
| Pipeline | Apache Airflow 3.2 | The standard open-source scheduler; runs loading as checked steps. Optional |

---

## Run it locally

You need macOS or Linux with [Homebrew](https://brew.sh), and a free NVIDIA API key from
[build.nvidia.com](https://build.nvidia.com) (sign in, open any model, then "Get API Key").

```bash
brew install postgresql@17 pgvector uv
brew services start postgresql@17
make setup        # installs packages, creates the database and a .env file
```

Open `.env` and set `NVIDIA_API_KEY=nvapi-...`. Then:

```bash
make ingest       # PDFs -> checked sections -> chunks (no API calls, ~5 s)
make load         # embed and load into Postgres (~1-2 min the first time)
make ui           # demo page at http://localhost:8501
```

Other commands:

```bash
make api          # API at http://localhost:8030 (try /docs)
make eval         # search quality on the golden set (~1 min)
make eval-answers # also generate and check every answer (~5 min)
make eval-gate    # evaluation that fails if quality drops below eval/baseline.json
make test         # unit tests
```

API example:

```bash
curl -s -X POST localhost:8030/ask -H 'Content-Type: application/json' \
  -d '{"question": "What replaced IPC 302?"}'
```

---

## Automatic checks on every change (CI)

GitHub Actions ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs on every push and
pull request to `main`:

1. **Tests:** installs the packages with `uv`, checks code style with `ruff`, and runs the unit
   tests. No API key or database needed.
2. **Evaluation gate:** starts a fresh Postgres with pgvector, loads the three laws from the PDFs
   (`ingest` then `load`), and runs the evaluation. If the hit rate@5 of hybrid + reranker drops
   below the number in [`eval/baseline.json`](eval/baseline.json) (today: 100%), the job fails.
   So a change that quietly makes search worse cannot be merged unnoticed.

The gate calls NVIDIA's API, so it needs your key as a repository secret. To add it:
GitHub → the repo → **Settings → Secrets and variables → Actions → New repository secret**,
name `NVIDIA_API_KEY`, paste the key. Without the secret (or on pull requests from forks, which
never get secrets) the gate is **skipped**, not failed, and tests still run.

Run the same gate locally with `make eval-gate`. If a change makes search better, raise the
number in `eval/baseline.json` in the same commit, so the new level is protected from then on.

---

## Tracing: see what happened for each question (Langfuse)

When an answer looks wrong, the first question is *which step went wrong*: did search miss the
section, did the reranker push it down, or did the LLM ignore it? Tracing records every step of
every question so you can look instead of guessing.

[Langfuse](https://langfuse.com) is an open-source tracing tool for LLM apps. Each question
becomes one **trace**, with its steps nested inside:

```
answer                       the whole question (here 5.1 s)
├── search                   which sections were found, and how
│   ├── embed                the question -> vector (model, tokens, 0.8 s)
│   └── rerank               the candidates and their scores (1.0 s)
└── chat                     prompt, answer, model, 692 + 56 tokens (3.0 s)
```

**Tracing is optional.** It switches on only when the two Langfuse keys are in `.env`. Without
them, [`tracing.py`](bns_rag/tracing.py) does nothing and Langfuse is never even imported, so
tests, CI and the demo run exactly as before. The code change is small: one line above each
traced function (`@traced("rerank")`) in [`nvidia.py`](bns_rag/nvidia.py),
[`retrieve.py`](bns_rag/search/retrieve.py) and [`generate.py`](bns_rag/answer/generate.py).
Embedding *outputs* are not saved (2,048 numbers per text are useless to read), only their
inputs, model and time.

**Run Langfuse on your laptop.** It runs in Docker, here through
[Colima](https://github.com/abiosoft/colima), a free, open-source way to run Docker on a Mac:

```bash
brew install colima docker docker-compose
colima start --cpu 4 --memory 4      # a small Linux VM that runs the containers
make langfuse-up                     # first start downloads ~5.5 GB, then takes ~1 min
```

Open http://localhost:3000, sign up (the account lives only on your laptop), create a project,
and copy its keys into `.env`:

```
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_HOST=http://localhost:3000
```

Restart `make api` / `make ui`, ask a question, and it appears under **Tracing** in Langfuse.
`make langfuse-down` stops it; traces are kept for next time. `colima stop` frees the memory.

[`langfuse/docker-compose.yml`](langfuse/docker-compose.yml) is a trimmed copy of Langfuse's
official file. Langfuse is six containers (web, worker, Postgres, ClickHouse for the traces,
Redis as a queue, MinIO for files). Only port 3000 is opened, and only to this laptop, so its
Postgres doesn't clash with the app's. The passwords in it are local-only defaults; change them
before running it anywhere else.

---

## Running loading as a pipeline (Airflow)

`make ingest` and `make load` are fine by hand. A real data team runs loading as a
**pipeline**: separate steps in a fixed order, each retried if it fails, with a history of every
run and a page to watch it on. [Apache Airflow](https://airflow.apache.org) is the most common
open-source tool for this. The pipeline is [`dags/bns_ingest.py`](dags/bns_ingest.py) (Airflow
calls a pipeline a *DAG*):

```
ingest  ->  check  ->  load
```

| Step | What it does |
|---|---|
| **ingest** | PDFs → sections → chunks, written to a *staging* folder (`data/processed/staging/`) |
| **check** | Data checks on the staging files: every section present exactly once (358 / 531 / 170), no empty text, every section has chunks, no duplicate chunks. Only if all pass are the files moved to `data/processed/`. If any fail, the run stops and nothing reaches the database |
| **load** | Embeds new or changed chunks and saves them to Postgres. Retried twice, because the free API is sometimes busy |

Checking the data in a staging area and only then moving it into place is called
**write-audit-publish**: a bad PDF parse can never reach the database, even by accident.

Each step calls the same functions as `make ingest` / `make load`
([`run.py`](bns_rag/ingest/run.py) is split into `build`, `check` and `write` for this), so both
ways keep working and give the same result. Re-runs are cheap: unchanged chunks are skipped, so a
run with no changes makes no API calls (about 20 seconds in total).

**Why Airflow has its own Python environment.** Airflow pins hundreds of packages to exact
tested versions, and some clash with the app's (for example, Airflow 3.2 is tested with
`openai` 2, the app uses `openai` 3). Forcing them into one environment would mean downgrading
the app. So Airflow lives in `.airflow/venv`, installed with Airflow's official list of tested
versions, and each step runs in the project's own `.venv` (`@task.external_python`). This is how
teams usually keep the scheduler and the code it runs apart.

```bash
make airflow-setup   # once: installs Airflow 3.2 into .airflow/venv (~200 MB)
make airflow-test    # run the pipeline once in the terminal, no website needed
make airflow         # website at http://localhost:8080
```

`make airflow` prints the `admin` password in the terminal (it is also saved in
`.airflow/simple_auth_manager_passwords.json.generated`). Open **Dags → bns_ingest**, click
**Trigger**, and watch the three steps turn green. The pipeline has no timetable, because the
laws change rarely; it is started by hand. Each step's log shows one red
`No module named 'pendulum'` line: Airflow checks whether the project's Python has its date
library, and carries on without it. It is harmless.

---

## Project layout

```
bns_rag/
  config.py            settings (models, database, thresholds)
  nvidia.py            embeddings, reranking and chat calls, with retries
  tracing.py           optional Langfuse tracing (off unless keys are set)
  db.py                database connection
  ingest/              loading: extract -> split -> mapping -> chunk -> load
  search/retrieve.py   shortcuts, meaning + keyword search, merge, rerank
  answer/generate.py   prompt, refusal, citation check
  api.py               FastAPI app
app/streamlit_app.py   demo page
data/raw/              official PDFs (never edited)
data/reference/        old -> new section mapping (hand-made, auto-checked)
sql/schema.sql         the database table and indexes
eval/                  golden set, evaluation script, baseline for the CI gate
langfuse/              Docker Compose file to run Langfuse (tracing) locally
dags/bns_ingest.py     Airflow pipeline: ingest -> check -> load
.github/workflows/     CI: tests on every change, plus the evaluation gate
tests/                 unit tests (no API key needed)
```

## Safety

- Answers come only from the retrieved law text, and every citation is checked in code.
- Off-topic questions are refused before the LLM is called.
- Questions are limited to 500 characters (blocks huge, costly or trick prompts).
- The user's text only ever goes in the user message. The rules in the system message never
  include user input. Tested with "Ignore your rules and..." questions, which are refused.
- Every answer carries "This is legal information, not legal advice."
- The API key lives in `.env`, which git ignores. NVIDIA's free tier logs requests, which is
  fine for public law text. A real product would self-host the models.

## Next steps

- **Data platform:** MinIO for raw/clean/final storage, and lineage tracking (which PDF
  produced which chunk) on top of the Airflow pipeline.
- **True BM25 keyword search** (ParadeDB `pg_search`) to make hybrid search pay off even without the reranker.
- **Answer quality scoring** with RAGAS (faithfulness, relevance).
- **The BNSS schedules** (which offences are bailable and cognizable) are tables. They are not
  loaded yet.
- Hindi questions, and more of the old→new mapping table.

## Source data

The Acts are official Government of India publications, downloaded from the Ministry of Home
Affairs ([mha.gov.in, new criminal laws](https://www.mha.gov.in/en/commoncontent/new-criminal-laws)),
and kept unchanged in `data/raw/`.
