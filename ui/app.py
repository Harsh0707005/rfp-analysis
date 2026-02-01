"""
Simple UI for the competitor cross-reference pipeline.
Calls pipeline functions directly - no logic duplication.
"""

import json
import os
import sys
from queue import Empty, Queue
from threading import Thread

# Add project root so "from pipeline.orchestrator import run_pipeline" works
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from flask import Flask, render_template_string, request, Response

# Load .env from project root
from dotenv import load_dotenv
load_dotenv(os.path.join(project_root, ".env"))

app = Flask(__name__)


class QueueWriter:
    """Writes to both original stdout and a queue for streaming to UI."""

    def __init__(self, queue: Queue, original):
        self.queue = queue
        self.original = original

    def write(self, s: str):
        if s.strip():
            self.queue.put(("log", s.rstrip()))
        self.original.write(s)

    def flush(self):
        self.original.flush()


def run_pipeline_with_logs(model_number: str, description: str, competitor_name: str, queue: Queue):
    """Run pipeline with stdout captured to queue."""
    from pipeline.orchestrator import run_pipeline

    old_stdout = sys.stdout
    sys.stdout = QueueWriter(queue, old_stdout)
    try:
        result = run_pipeline(model_number, description, competitor_name, verbose=True)
        queue.put(("result", result))
        output_file = f"result_{model_number.replace(' ', '_')}.json"
        with open(output_file, "w") as f:
            json.dump(result, f, indent=2)
    except Exception as e:
        queue.put(("result", {"error": str(e), "competitor": None, "matches": []}))
    finally:
        sys.stdout = old_stdout
        queue.put(("done", None))


INDEX_HTML = """
<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>Competitor Cross-Reference</title>
    <style>
        body { font-family: system-ui, sans-serif; max-width: 900px; margin: 20px auto; padding: 0 20px; }
        h1 { font-size: 1.2em; }
        label { display: block; margin-top: 10px; }
        input, textarea { width: 100%; padding: 6px; margin-top: 4px; box-sizing: border-box; }
        textarea { height: 60px; }
        button { margin-top: 15px; padding: 8px 20px; cursor: pointer; }
        button:disabled { opacity: 0.5; cursor: not-allowed; }
        #logs { background: #f5f5f5; border: 1px solid #ddd; padding: 10px; height: 300px; overflow-y: auto; font-family: monospace; font-size: 12px; white-space: pre-wrap; margin-top: 15px; }
        #results { margin-top: 20px; border-top: 1px solid #ddd; padding-top: 20px; }
        .match { border: 1px solid #ccc; padding: 12px; margin-bottom: 10px; }
        .match.best { border-width: 2px; }
        .match h3 { margin: 0 0 8px 0; font-size: 1em; }
        .match .meta { font-size: 0.9em; color: #555; margin-bottom: 6px; }
        .match a { color: #06c; }
        .competitor-info { background: #f9f9f9; padding: 12px; margin-bottom: 15px; }
        .error { color: #c00; }
    </style>
</head>
<body>
    <h1>Competitor Cross-Reference Pipeline</h1>
    <form id="form">
        <label>Model Number <input type="text" name="model_number" required placeholder="e.g. LK-80"></label>
        <label>Description <textarea name="description" required placeholder="e.g. Chain link, steel, 80K"></textarea></label>
        <label>Competitor Name <input type="text" name="competitor_name" required placeholder="e.g. Anderson"></label>
        <button type="submit" id="runBtn">Run</button>
    </form>

    <div id="logs"></div>
    <div id="results"></div>

    <script>
        const form = document.getElementById('form');
        const runBtn = document.getElementById('runBtn');
        const logsDiv = document.getElementById('logs');
        const resultsDiv = document.getElementById('results');

        form.addEventListener('submit', async (e) => {
            e.preventDefault();
            runBtn.disabled = true;
            logsDiv.textContent = '';
            resultsDiv.innerHTML = '';

            const formData = new FormData(form);
            const params = new URLSearchParams({
                model_number: formData.get('model_number'),
                description: formData.get('description'),
                competitor_name: formData.get('competitor_name')
            });

            const resp = await fetch('/run?' + params);
            const reader = resp.body.getReader();
            const decoder = new TextDecoder();
            let buffer = '';

            while (true) {
                const { done, value } = await reader.read();
                if (done) break;
                buffer += decoder.decode(value, { stream: true });
                const lines = buffer.split('\\n');
                buffer = lines.pop() || '';
                for (const line of lines) {
                    if (line.startsWith('data: ')) {
                        const data = JSON.parse(line.slice(6));
                        if (data.type === 'log') {
                            logsDiv.textContent += data.text + '\\n';
                            logsDiv.scrollTop = logsDiv.scrollHeight;
                        } else if (data.type === 'result') {
                            renderResults(data.data);
                        }
                    }
                }
            }
            runBtn.disabled = false;
        });

        function renderResults(data) {
            if (data.error && !data.competitor) {
                resultsDiv.innerHTML = '<p class="error">' + data.error + '</p>';
                return;
            }

            let html = '';
            if (data.competitor) {
                html += '<div class="competitor-info"><h3>Competitor Product</h3>';
                html += '<p><strong>' + escapeHtml(data.competitor.name) + '</strong></p>';
                if (data.competitor.company) html += '<p>Company: ' + escapeHtml(data.competitor.company) + '</p>';
                if (data.competitor.model_number) html += '<p>Model: ' + escapeHtml(data.competitor.model_number) + '</p>';
                html += '<p><a href="' + escapeHtml(data.competitor.url) + '" target="_blank">' + escapeHtml(data.competitor.url) + '</a></p>';
                html += '<p>Family: ' + escapeHtml(data.competitor.family) + (data.competitor.subtype ? ' | Subtype: ' + escapeHtml(data.competitor.subtype) : '') + '</p>';
                if (data.competitor.description) html += '<p><small>' + escapeHtml(data.competitor.description) + '</small></p>';
                if (data.competitor.constraints && Object.keys(data.competitor.constraints).length) {
                    const fmt = (v) => (v && typeof v === 'object' && 'value' in v) ? (v.value + (v.unit ? ' ' + v.unit : '')) : (v && v.min !== undefined ? (v.min + '-' + v.max + (v.unit ? ' ' + v.unit : '')) : JSON.stringify(v));
                    html += '<p>Constraints: ' + Object.entries(data.competitor.constraints).map(([k,v]) => k + ': ' + fmt(v)).join(', ') + '</p>';
                }
                html += '</div>';
            }

            const matches = data.matches || [];
            if (matches.length === 0) {
                html += '<p>No matches found.</p>';
            } else {
                html += '<h3>PLP Matches (best first)</h3>';
                matches.forEach((m, i) => {
                    const isBest = i === 0;
                    html += '<div class="match' + (isBest ? ' best' : '') + '">';
                    if (isBest) html += '<strong>BEST MATCH</strong> ';
                    html += '<h3>' + escapeHtml(m.plp_product.name) + '</h3>';
                    html += '<p class="meta">Match: ' + escapeHtml(m.match_type) + ' | Confidence: ' + escapeHtml(m.confidence) + '</p>';
                    if (m.plp_catalog_number || m.plp_product.matching_catalog_number) {
                        html += '<p><strong>PLP Catalog #: </strong>' + escapeHtml(m.plp_catalog_number || m.plp_product.matching_catalog_number) + '</p>';
                    }
                    html += '<p><a href="' + escapeHtml(m.plp_product.url) + '" target="_blank">' + escapeHtml(m.plp_product.url) + '</a></p>';
                    if (m.plp_product.subtype) html += '<p>Subtype: ' + escapeHtml(m.plp_product.subtype) + '</p>';
                    if (m.plp_product.description) html += '<p><small>' + escapeHtml(m.plp_product.description) + '</small></p>';
                    if (m.plp_product.constraints && Object.keys(m.plp_product.constraints).length) {
                        const fmt = (v) => (v && typeof v === 'object' && 'value' in v) ? (v.value + (v.unit ? ' ' + v.unit : '')) : (v && v.min !== undefined ? (v.min + '-' + v.max + (v.unit ? ' ' + v.unit : '')) : JSON.stringify(v));
                        const cstr = Object.entries(m.plp_product.constraints).map(([k,v]) => {
                            const matched = m.constraint_matches && m.constraint_matches[k] ? ' ✓' : '';
                            return k + ': ' + fmt(v) + matched;
                        }).join(', ');
                        html += '<p>Constraints: ' + cstr + '</p>';
                    }
                    if (m.explanation) html += '<p><small>' + escapeHtml(m.explanation) + '</small></p>';
                    html += '</div>';
                });
            }
            resultsDiv.innerHTML = html;
        }

        function escapeHtml(s) {
            if (!s) return '';
            const div = document.createElement('div');
            div.textContent = s;
            return div.innerHTML;
        }
    </script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(INDEX_HTML)


@app.route("/run")
def run():
    model_number = request.args.get("model_number", "").strip()
    description = request.args.get("description", "").strip()
    competitor_name = request.args.get("competitor_name", "").strip()

    if not all([model_number, description, competitor_name]):
        return "Missing parameters", 400

    queue = Queue()

    def generate():
        thread = Thread(
            target=run_pipeline_with_logs,
            args=(model_number, description, competitor_name, queue),
        )
        thread.start()

        while True:
            try:
                msg_type, payload = queue.get(timeout=0.5)
                if msg_type == "log":
                    yield f"data: {json.dumps({'type': 'log', 'text': payload})}\n\n"
                elif msg_type == "result":
                    yield f"data: {json.dumps({'type': 'result', 'data': payload})}\n\n"
                    break
                elif msg_type == "done":
                    break
            except Empty:
                yield ""
                continue

    return Response(
        generate(),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if __name__ == "__main__":
    app.run(debug=True, port=5001)
