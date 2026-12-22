"""
Startup script to run FastAPI backend with Uvicorn.
"""
import uvicorn
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

if __name__ == "__main__":
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8000"))
    print(f"Starting Voice-Enabled RAG Server on http://{host}:{port}")
    uvicorn.run("backend.app.main:app", host=host, port=port, reload=False)
