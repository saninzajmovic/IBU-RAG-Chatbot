# IBU RAG Chatbot

A retrieval-augmented chatbot that answers student questions about
**International Burch University (IBU)** using only the content of the official
university website. It uses two-stage retrieval: a Sentence-BERT bi-encoder
searches a ChromaDB vector store, and a cross-encoder re-ranks the candidates
before a Groq-hosted LLM writes the answer.

This repository holds the code for my undergraduate project, *Design and
Evaluation of a Scalable Retrieval-Augmented University Chatbot Using a Vector
Database* (International Burch University, 2026).

| | Faithfulness | Context Recall | Context Precision | Answer Relevancy |
|---|:---:|:---:|:---:|:---:|
| This repository | **0.913** | **0.808** | **0.885** | **0.718** |
| Thesis version | 0.915 | 0.808 | 0.769 | 0.717 |

<sub>RAGAS scores on 13 hand-written questions, judged by `openai/gpt-oss-120b`. See [Evaluation](#evaluation) for what these numbers do and don't measure.</sub>

## How it works

```mermaid
flowchart LR
    subgraph Offline indexing
        A[IBU XML sitemap<br/>481 URLs] --> B[Playwright scraper<br/>headless Chromium]
        B --> C[Boilerplate removal<br/>HTML to Markdown]
        C --> D[Hybrid semantic chunking]
        D --> E[(ChromaDB<br/>all-MiniLM-L6-v2, cosine)]
    end
    subgraph Answering a question
        Q[Question] --> R1[Stage 1: vector search<br/>top k = 10]
        E --> R1
        R1 --> R2[Stage 2: cross-encoder re-rank<br/>keep top n = 3]
        R2 --> G[gpt-oss-20b on Groq<br/>grounded CoT prompt]
        G --> ANS[Answer + sources]
    end
```

1. **Scraping** (`scraper.py`). All URLs come from the university sitemap rather
   than a recursive crawler. The site renders content client-side, so each page
   is loaded in headless Chromium through Playwright, at most 5 at a time. Headers,
   footers, navigation and scripts are removed, and the main content is converted
   to Markdown so the heading structure survives.
2. **Chunking** (`chunking.py`). Pages up to 1,200 characters stay whole. Longer
   pages are split by LangChain's `SemanticChunker`, which cuts where the
   similarity between neighbouring sentences drops (standard-deviation threshold
   1.2, minimum chunk size 250). Markdown lists are temporarily joined into one
   "sentence", so a list such as tuition fees or student clubs is never split
   across chunks.
3. **Indexing** (`indexing.py`). Chunks are embedded with
   `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions) and stored in a
   persistent ChromaDB collection that uses cosine distance.
4. **Retrieval** (`retrieval.py`). The bi-encoder returns 10 candidates, then
   `cross-encoder/ms-marco-MiniLM-L-6-v2` scores each (question, passage) pair
   jointly and keeps the best 3.
5. **Generation** (`generation.py`). The passages go to `openai/gpt-oss-20b` on
   Groq (temperature 0.2, 600 tokens). The system prompt makes the model reason
   inside `<thinking>` tags, answer only from the context, and reply with a fixed
   fallback sentence when the answer isn't there.

## Quickstart

Requires Python 3.10+ and a free [Groq API key](https://console.groq.com/keys).

```bash
git clone https://github.com/saninzajmovic/IBU-RAG-Chatbot.git
cd IBU-RAG-Chatbot
python -m venv .venv && source .venv/bin/activate
pip install -e ".[ui,eval]"

cp .env.example .env          # then put your GROQ_API_KEY in .env
```

The scraped website is already in `data/raw/`, so you can build the index and
start asking questions straight away:

```bash
ibu-rag chunk                 # data/raw -> data/processed/chunks.jsonl
ibu-rag index                 # chunks  -> chroma_db/
ibu-rag ask "What are the working hours of the student affairs office?"
ibu-rag app                   # chat UI at http://localhost:7860
```

The first run downloads the embedding and re-ranking models (about 180 MB) from
Hugging Face.

To scrape the site again from scratch:

```bash
pip install -e ".[scrape]"
playwright install --with-deps chromium
ibu-rag scrape                # add --limit 20 for a quick test
```

You can also run everything in Google Colab with
[`notebooks/demo.ipynb`](notebooks/demo.ipynb).

### Using it from Python

```python
from ibu_rag import RAGPipeline

pipeline = RAGPipeline()
response = pipeline.ask("Can I get counseling with a psychologist?")
print(response.answer)
print(response.sources)
```

Every setting used in the paper (models, `k`, `n`, chunk sizes, temperature) is
defined in [`src/ibu_rag/config.py`](src/ibu_rag/config.py). Model names can also
be changed through environment variables, which helps if Groq retires a model.

## Evaluation

The evaluation uses [RAGAS](https://docs.ragas.io/) with no human annotators.
Each of the 13 questions in
[`evaluation/test_questions.json`](evaluation/test_questions.json) has a reference
answer written from the website. The pipeline answers every question, and an LLM
judge (`openai/gpt-oss-120b` on Groq) scores the answers together with
Sentence-BERT embeddings.

```bash
ibu-rag evaluate              # writes evaluation/results/ragas_results_<timestamp>.csv
```

A full run makes about 13 generator requests and 90 judge requests. Groq's free
tier allows each model 100 requests per day and 8k tokens per minute, so the
requests are paced (about 30 minutes per run) and you can do one full run per day.
If a few scores still fail, fill in only those later:

```bash
ibu-rag evaluate --resume evaluation/results/ragas_results_<timestamp>.csv
```

On a paid Groq tier, set `judge_min_interval_seconds` and
`seconds_between_questions` in `config.py` to 0.

Results are saved per question in [`evaluation/results/`](evaluation/results/):

| Metric | This repository | Thesis | What it measures |
|---|:---:|:---:|---|
| Faithfulness | 0.9130 | 0.9150 | Share of the answer's claims that the judge finds supported by the retrieved passages |
| Context Recall | 0.8077 | 0.8077 | Share of the reference answer that the retrieved passages contain |
| Context Precision | 0.8846 | 0.7692 | Whether the relevant passages are ranked above the irrelevant ones |
| Answer Relevancy | 0.7183 | 0.7165 | How closely questions generated back from the answer match the original question |

The thesis numbers ([`paper_results.csv`](evaluation/results/paper_results.csv))
came from an earlier version of the chunker. That version kept empty `[](/)` link
artifacts from the HTML conversion and had a list-detection regex that also
matched `|` and `.` characters. With both fixed, context precision rose from
0.77 to 0.88. The biggest single change is the location question, which went
from 0 to full marks, because the FAQ entry with the campus address is now
ranked first.

### Reading the scores

None of the four metrics checks whether the answer is *correct* against the
reference answer. Faithfulness and Answer Relevancy never look at the reference
at all, and every score comes from a single LLM-judge call, so individual
questions are noisy. Take *"Can I get counseling with a psychologist?"*:

> Yes. International Burch University offers a counselling support program that
> provides one to three sessions with the university's clinical psychologist,
> Ajla Avdibegović. The service is available to all IBU students on an ongoing
> basis. [...] contact Ajla Avdibegović at ajla.avdibegovic@ibu.edu.ba.

Every claim in this answer appears on the retrieved page, yet it scored 0.50
for faithfulness and 0.42 for answer relevancy. Answer Relevancy asks the judge
to guess the question from the answer and compares the two with MiniLM
embeddings, so useful extras such as a name and an email pull the guessed
question ("Who is the university psychologist and how do I contact her?") away
from the original. Groq returns only one generation per request, where RAGAS
asks for three, so nothing averages that guess out. The fallback answer for a
question the system can't answer always scores 0.

The averages are useful for comparing two versions of the pipeline on the same
questions. They are not an absolute measure of answer quality.

### Where retrieval still fails

- *"Who is the internship coordinator for IT?"* The page with the coordinator
  is never retrieved. The model answers with the fallback sentence instead of
  inventing a name, so faithfulness stays at 1.0.
- *"What is demo day?"* The judge found none of the reference answer's details
  (the incubator startups, the MVP stage) in the top 3 passages, so context
  recall is 0.

Both point to the same next step: hybrid retrieval that adds BM25 keyword search
to the dense vectors, so exact names and terms are matched.

## Project structure

```
ibu-rag-chatbot/
├── src/ibu_rag/
│   ├── config.py         all settings in one place
│   ├── scraper.py        sitemap, Playwright, HTML to Markdown
│   ├── chunking.py       cleaning, list protection, semantic chunking
│   ├── indexing.py       ChromaDB collection
│   ├── retrieval.py      bi-encoder search and cross-encoder re-ranking
│   ├── generation.py     prompt and Groq client
│   ├── pipeline.py       RAGPipeline.ask()
│   ├── evaluation.py     RAGAS evaluation
│   ├── app.py            Gradio chat UI
│   └── cli.py            the ibu-rag command
├── data/raw/             scraped website (481 pages, JSON)
├── evaluation/           test questions and results
├── notebooks/demo.ipynb  end-to-end walkthrough for Colab
└── tests/                unit tests (no models or API keys needed)
```

Run the tests with `pip install -e ".[dev]" && pytest`.

## Background

This project builds on earlier work that I did with a colleague:
*Design and Implementation of a Retrieval-Augmented Chatbot for the
International Burch University Website*, L. Matić and S. Zajmović, 25th
International Symposium INFOTEH-JAHORINA, 2026
([PDF](https://infoteh.etf.ues.rs.ba/zbornik/2026/radovi/306.pdf)).

The two systems differ in several ways:

| | Earlier system (INFOTEH 2026) | This project |
|---|---|---|
| Scraping | Selenium, page text only | Playwright, asynchronous, Markdown that keeps the structure |
| Chunking | Fixed 1,000 characters with 200 overlap | Semantic chunking with list protection |
| Vector store | FAISS index saved with pickle | Persistent ChromaDB with cosine distance |
| Retrieval | Single-stage vector search | Vector search plus cross-encoder re-ranking |
| Generator | Llama 3.1 8B Instant | gpt-oss-20b with a grounded chain-of-thought prompt |
| Evaluation | Hit rate, precision@k, token F1, manual rating | RAGAS with an LLM judge |

The two evaluations use different questions and metrics, so their numbers can't
be compared directly.

## Limitations

- The scraper removes site-wide headers and footers, which also removes contact
  details that only appear there.
- Pure dense retrieval struggles with exact names, acronyms and addresses.
- The knowledge base is a snapshot. It has to be scraped and indexed again when
  the website changes.
- The evaluation set is small (13 questions). It shows the system's behaviour,
  but it isn't a benchmark.

## License

The code is released under the [MIT License](LICENSE). The scraped content in
`data/raw/` comes from the public website of International Burch University
([ibu.edu.ba](https://www.ibu.edu.ba)). It is included only so the project can
be reproduced, and it remains the property of the university.
