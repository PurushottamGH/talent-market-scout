import uuid

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from langgraph.types import Command
from pydantic import BaseModel

app = FastAPI(title="Talent Market Scout")
_graph = None
_runs: dict[str, dict] = {}


def get_graph():
    global _graph
    if _graph is None:
        from scout.config import get_llm, get_settings
        from scout.graph import build_graph

        settings = get_settings()
        _graph = build_graph(llm=get_llm(settings), settings=settings)
    return _graph


class RunRequest(BaseModel):
    query: str
    location: str = ""


class ResumeRequest(BaseModel):
    answer: str


def _payload(run_id: str, result: dict) -> dict:
    if "__interrupt__" in result:
        interrupt = result["__interrupt__"][0]
        return {
            "run_id": run_id,
            "status": "interrupted",
            "question": getattr(interrupt, "value", str(interrupt)),
            "brief": None,
        }
    return {
        "run_id": run_id,
        "status": "complete",
        "question": "",
        "brief": result.get("brief"),
    }


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/api/runs")
def start_run(body: RunRequest):
    if not body.query.strip():
        raise HTTPException(status_code=422, detail="query is required")
    run_id = uuid.uuid4().hex[:12]
    config = {"configurable": {"thread_id": f"web-{run_id}"}}
    _runs[run_id] = {"config": config}
    result = get_graph().invoke(
        {"messages": [], "raw_query": body.query, "location": body.location}, config
    )
    return _payload(run_id, result)


@app.post("/api/runs/{run_id}/resume")
def resume_run(run_id: str, body: ResumeRequest):
    run = _runs.get(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="unknown run_id")
    result = get_graph().invoke(Command(resume=body.answer), run["config"])
    return _payload(run_id, result)


@app.get("/", response_class=HTMLResponse)
def index():
    return HTML_PAGE


HTML_PAGE = """<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>Talent Market Scout</title>
<style>body{font-family:system-ui;margin:2rem auto;max-width:56rem;padding:0 1rem}
input{padding:.5rem;width:24rem}button{padding:.5rem 1rem}pre{white-space:pre-wrap;background:#f6f6f6;padding:1rem}</style>
</head>
<body>
<h1>Talent Market Scout</h1>
<p>Ask about a job market. If the question is ambiguous you will be asked to clarify before results are shown.</p>
<label>Query <input id="query" placeholder="Senior Data Analyst"></label>
<label>Location <input id="location" placeholder="New York (optional)"></label>
<button id="start">Scout</button>
<div id="clarify" hidden>
  <p id="question"></p>
  <input id="answer" placeholder="Your clarification"> <button id="resume">Resume</button>
</div>
<pre id="out"></pre>
<script>
let runId = null;
async function show(res) {
  const data = await res.json();
  if (data.status === 'interrupted') {
    runId = data.run_id;
    document.getElementById('question').textContent = data.question;
    document.getElementById('clarify').hidden = false;
    document.getElementById('out').textContent = 'Waiting for clarification...';
  } else {
    document.getElementById('clarify').hidden = true;
    document.getElementById('out').textContent = JSON.stringify(data.brief, null, 2);
  }
}
document.getElementById('start').onclick = async () => {
  const res = await fetch('/api/runs', {method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({query: document.getElementById('query').value, location: document.getElementById('location').value})});
  show(res);
};
document.getElementById('resume').onclick = async () => {
  if (!runId) return;
  const res = await fetch('/api/runs/' + runId + '/resume', {method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({answer: document.getElementById('answer').value})});
  show(res);
};
</script>
</body>
</html>
"""
