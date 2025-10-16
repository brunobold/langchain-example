import os
import re
import uuid
from typing import List, Dict, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from dotenv import load_dotenv

# LLM (OpenRouter via LangChain)
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

# LangChain SQL bits
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import SQLDatabaseToolkit
from langchain_community.agent_toolkits.sql.base import create_sql_agent
from langchain_community.agent_toolkits.sql.prompt import SQL_PREFIX, SQL_SUFFIX

# -----------------------------------------------------------------------------
# Env / Config
# -----------------------------------------------------------------------------
load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
if not OPENROUTER_API_KEY:
    raise RuntimeError("Set OPENROUTER_API_KEY in .env")

PG_USER = os.getenv("PG_USER", "readonly")
PG_PASSWORD = os.getenv("PG_PASSWORD", "")
PG_HOST = os.getenv("PG_HOST", "127.0.0.1")
PG_PORT = os.getenv("PG_PORT", "5432")
PG_DB = os.getenv("PG_DB", "langchain_test")

MODEL = os.getenv("MODEL", "meta-llama/llama-3.1-70b-instruct")
DB_URI = f"postgresql+psycopg2://{PG_USER}:{PG_PASSWORD}@{PG_HOST}:{PG_PORT}/{PG_DB}"

# -----------------------------------------------------------------------------
# LLM
# -----------------------------------------------------------------------------
llm = ChatOpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=OPENROUTER_API_KEY,
    model=MODEL,
    temperature=0,
    timeout=60,
    max_retries=2,
)

# -----------------------------------------------------------------------------
# Load external table docs
# -----------------------------------------------------------------------------
DOCS_PATH = os.path.join(os.path.dirname(__file__), "docs", "table_docs.md")
try:
    with open(DOCS_PATH, "r", encoding="utf-8") as f:
        TABLE_DOCS = f.read()
except FileNotFoundError:
    TABLE_DOCS = "Table docs not found at /docs/table_docs.md. Proceed with defaults."

custom_prefix = f"""{SQL_PREFIX}

### Additional database documentation (READ CAREFULLY)
{TABLE_DOCS}

### Obey these rules:
- Use only whitelisted tables.
- Use EXACT column names.
- Use COALESCE/NULLIF to avoid divide-by-zero for ratios.
"""

# shitty heuristic to detect if a question is about metrics
# (I don't like this - an ideal scenario is to use an agent to deteremine message intent)
_METRIC_WORDS = {
    "impressions", "spend", "revenue", "roas", "cpc", "ctr", "conversion",
    "conversions", "top", "sum", "average", "avg", "count", "by day",
    "by campaign", "between", "where", "group by"
}
_PLATFORMS = {"google", "meta", "tiktok", "facebook", "bing", "microsoft ads"}

def is_metrics_question(text: str) -> bool:
    t = text.lower()
    if any(w in t for w in _METRIC_WORDS): return True
    if any(p in t for p in _PLATFORMS): return True
    return bool(re.search(r"\b20\d{2}-\d{2}-\d{2}\b", t))  # simple date sniff

# -----------------------------------------------------------------------------
# Database + Agent
# -----------------------------------------------------------------------------
engine_args = {"connect_args": {"options": "-csearch_path=public -cstatement_timeout=5000"}}

db = SQLDatabase.from_uri(
    DB_URI,
    include_tables=["campaigns"],          # whitelist
    sample_rows_in_table_info=2,
    engine_args=engine_args,
)

toolkit = SQLDatabaseToolkit(db=db, llm=llm)

sql_agent = create_sql_agent(
    llm=llm,
    toolkit=toolkit,
    prefix=custom_prefix,
    suffix=SQL_SUFFIX,
    agent_type="zero-shot-react-description",
    verbose=True,
    max_iterations=8,
    early_stopping_method="generate",
)

# -----------------------------------------------------------------------------
# FastAPI app
# -----------------------------------------------------------------------------
app = FastAPI(title="AdBot API", version="0.3")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory="static"), name="static")

# Chat memory (in-memory for PoC)
SESSIONS: Dict[str, List] = {}

# -----------------------------------------------------------------------------
# Models
# -----------------------------------------------------------------------------
class ChatRequest(BaseModel):
    message: str

class ChatResponse(BaseModel):
    session_id: str
    reply: str
    messages: List[Dict[str, str]]
    sql: Optional[str] = None

class MetricsRequest(BaseModel):
    question: str

class MetricsResponse(BaseModel):
    answer: str
    sql: Optional[str] = None

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def extract_sql(intermediate_steps) -> Optional[str]:
    sql_text = None
    for action, _obs in intermediate_steps:
        ti = getattr(action, "tool_input", None)
        if isinstance(ti, dict) and "query" in ti and str(ti["query"]).strip().upper().startswith("SELECT"):
            sql_text = ti["query"]
        elif isinstance(ti, str) and ti.strip().upper().startswith("SELECT"):
            sql_text = ti
    return sql_text

def transcript(history) -> List[Dict[str, str]]:
    out = []
    for m in history:
        role = "system" if isinstance(m, SystemMessage) else "user" if isinstance(m, HumanMessage) else "other"
        out.append({"role": role, "content": m.content})
    return out

# -----------------------------------------------------------------------------
# Routes
# -----------------------------------------------------------------------------
@app.get("/")
def root():
    return FileResponse("static/index.html")

@app.post("/session", response_model=dict)
def create_session():
    sid = str(uuid.uuid4())
    SESSIONS[sid] = [SystemMessage(content=(
        "You are AdBot. Answer with precise campaign/product insights. "
        "If a metric is requested, be explicit about assumptions and units."
    ))]
    return {"session_id": sid}

@app.post("/chat/{session_id}", response_model=ChatResponse)
def chat(session_id: str, req: ChatRequest):
    if session_id not in SESSIONS:
        raise HTTPException(status_code=404, detail="Unknown session_id")

    history = SESSIONS[session_id]
    user_msg = req.message.strip()
    history.append(HumanMessage(content=user_msg))

    sql_used: Optional[str] = None

    if is_metrics_question(user_msg):
        try:
            result = sql_agent.invoke({"input": user_msg})
            answer = (result.get("output") or "").strip()
            sql_used = extract_sql(result.get("intermediate_steps", []))
            if answer:
                history.append(AIMessage(content=answer))
                return ChatResponse(session_id=session_id, reply=answer, messages=transcript(history), sql=sql_used)
        except Exception as e:
            history.append(AIMessage(content=f"(SQL route failed: {e}) Falling back to chat…)"))

    # Plain chat fallback
    ai = llm.invoke(history)
    history.append(AIMessage(content=ai.content))
    return ChatResponse(session_id=session_id, reply=ai.content, messages=transcript(history), sql=sql_used)

@app.post("/metrics", response_model=MetricsResponse)
def metrics(req: MetricsRequest):
    result = sql_agent.invoke({"input": req.question})
    sql_text = extract_sql(result.get("intermediate_steps", []))
    return MetricsResponse(answer=result.get("output", ""), sql=sql_text)
