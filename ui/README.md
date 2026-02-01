# Competitor Cross-Reference UI

Simple web UI for the pipeline. **Uses the same pipeline code** - no logic duplication.

## Run

```bash
# From project root
cd /path/to/plp
python -m ui.app

# Or
python ui/app.py
```

Then open http://127.0.0.1:5000

## Features

- Form: Model number, Description, Competitor name
- Live logs: All CLI output streams in real-time
- Results: Best match first, then descending by match type and confidence
