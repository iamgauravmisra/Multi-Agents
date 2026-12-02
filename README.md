# ResearchMind — Multi-Agent AI Research System

An automated multi-agent research assistant built with **LangChain**, **Google Gemini (`gemini-2.5-flash`)**, **Tavily Search**, **BeautifulSoup**, and **Streamlit**. Given any topic, four specialized agents/chains collaborate to search the web, scrape primary sources, draft a structured Markdown research report, and critique the final output.

---

## Architecture & Pipeline

```mermaid
flowchart LR
    T["Research Topic"] --> S["01 · Search Agent\n(Tavily web_search)"]
    S --> R["02 · Reader Agent\n(Requests + BS4 scrape_url)"]
    R --> W["03 · Writer Chain\n(Structured Report)"]
    W --> C["04 · Critic Chain\n(Score & Review)"]
```

1. **Search Agent (`build_search_agent`)** — Uses `web_search` (Tavily) to gather recent, relevant sources and snippets.
2. **Reader Agent (`build_reader_agent`)** — Selects the most relevant URL from search results and extracts clean page text via `scrape_url`.
3. **Writer Chain (`writer_chain`)** — Synthesizes gathered findings into a structured report (**Introduction**, **Key Findings**, **Conclusion**, **Sources**).
4. **Critic Chain (`critic_chain`)** — Reviews the generated report and returns a `X/10` score, strengths, areas to improve, and a one-line verdict.

---

## Project Structure

```text
Multi-Agent-System/
├── .streamlit/
│   └── config.toml      # Streamlit light theme configuration
├── agents.py            # Gemini LLM setup, agents, and LCEL chains
├── app.py               # Streamlit web application UI
├── pipeline.py          # Interactive CLI pipeline runner
├── tools.py             # LangChain tools (web_search, scrape_url)
├── requirements.txt     # Python dependencies
└── .gitignore
```

---

## Prerequisites

- Python 3.10+ (tested with Python 3.11 / `uv`)
- A **Google Gemini API key** ([Google AI Studio](https://aistudio.google.com/))
- A **Tavily API key** ([Tavily](https://tavily.com/))

---

## Local Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/iamgauravmisra/Multi-Agents.git
   cd Multi-Agents
   ```

2. **Create a virtual environment and install dependencies**

   Using [`uv`](https://docs.astral.sh/uv/) (recommended):
   ```bash
   uv venv
   source .venv/bin/activate
   uv pip install -r requirements.txt streamlit
   ```

   Or using standard `pip`:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt streamlit
   ```

3. **Configure environment variables**

   Create a `.env` file in the project root:
   ```env
   GEMINI_API_KEY="your-gemini-api-key"
   TAVILY_API_KEY="your-tavily-api-key"
   ```
   *(Note: `GOOGLE_API_KEY` is also accepted in place of `GEMINI_API_KEY`.)*

---

## Usage

### Streamlit Web UI
```bash
uv run streamlit run app.py
```
*(Or `streamlit run app.py` if your `.venv` is activated.)*

Features in the UI:
- Quick example topic chips (`LLM agents 2025`, `CRISPR gene editing`, `Fusion energy progress`)
- Live pipeline step progress (`Search Agent` → `Reader Agent` → `Writer Chain` → `Critic Chain`)
- Collapsible raw outputs from Search & Reader agents
- Rendered **Final Research Report** with one-click `.md` download and **Critic Feedback**

### Command-Line Interface (CLI)
```bash
uv run python pipeline.py
```
Enter a research topic when prompted (`Enter a research topic : `) to print each stage's output in the terminal.

---

## Deploying to Streamlit Community Cloud

1. Push your repository to GitHub.
2. Open [share.streamlit.io](https://share.streamlit.io/) and create a new app pointing to `app.py` on the `main` branch.
3. Under **Manage app → Settings → Secrets**, add your API keys:
   ```toml
   GEMINI_API_KEY = "your-gemini-api-key"
   TAVILY_API_KEY = "your-tavily-api-key"
   ```
4. Save and deploy. `app.py` automatically loads keys from `st.secrets` in the cloud and from `.env` locally.
