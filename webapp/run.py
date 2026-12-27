"""Start the web app:  .venv\\Scripts\\python webapp\\run.py"""
import argparse
import sys
from pathlib import Path

import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parent))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Helmet Safety Inspector")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    print(f"\nOpen http://127.0.0.1:{args.port} in your browser. Press Ctrl+C to stop.\n")
    uvicorn.run("backend.app:app", host="127.0.0.1", port=args.port, log_level="warning")
