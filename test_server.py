from fastapi import FastAPI
import traceback
import uvicorn

app = FastAPI()

@app.get("/")
def read_root():
    try:
        return {"Hello": "World"}
    except Exception as e:
        return {"error": str(e), "traceback": traceback.format_exc()}

@app.get("/health")
def health():
    try:
        return {"status": "ok"}
    except Exception as e:
        return {"error": str(e), "traceback": traceback.format_exc()}

if __name__ == "__main__":
    print("Starting test server...")
    try:
        uvicorn.run(app, host="127.0.0.1", port=8001, log_level="info")
    except Exception as e:
        print(f"Server failed to start: {e}")
        import traceback
        traceback.print_exc()