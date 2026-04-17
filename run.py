"""
Startup script for Smart Career Navigator.
Runs without --reload to prevent WatchFiles from watching
the venv folder (transformers has thousands of files that
trigger constant reloads).

To run with auto-reload (dev only):
    uvicorn app.main:app --reload-dir app
"""
import os
import sys

# ------------------------------------------------------------------ #
# Force UTF-8 I/O so Windows cp1252 never causes UnicodeEncodeError  #
# ------------------------------------------------------------------ #
os.environ["PYTHONUTF8"] = "1"
os.environ["PYTHONIOENCODING"] = "utf-8"
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=False,   # Disabled: transformers in venv triggers infinite reloads
    )
