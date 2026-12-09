"""A tiny OpenAI-compatible mock endpoint for testing 'Bring your own key' mode with no real provider.

It records every request it receives (so you can prove what left the sandbox) and replies with a canned,
grounded-looking answer that cites source [1]. Run standalone:  python scripts/mock_llm_server.py 8765
"""
import json
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer


def make_server(port=0):
    received = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            received.append({"path": self.path, "headers": dict(self.headers), "body": body})
            user = body["messages"][-1]["content"]
            m = re.search(r"\[1\] \(.*?\)\n(.*?)(?:\n\n|\Z)", user, re.S)
            first = (m.group(1).strip().split("\n")[0] if m else "")[:240]
            text = f"Per the documents: {first} [1]" if first else "I could not find that in the provided documents."
            out = json.dumps({"choices": [{"message": {"role": "assistant", "content": text}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    srv = HTTPServer(("127.0.0.1", port), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, received


if __name__ == "__main__":
    srv, rec = make_server(int(sys.argv[1]) if len(sys.argv) > 1 else 8765)
    print("mock LLM on http://127.0.0.1:%d/v1  (any key, any model)" % srv.server_port)
    n = 0
    import time
    while True:
        time.sleep(1)
        while n < len(rec):
            print(json.dumps(rec[n]["body"]["messages"][-1]["content"][:400]))
            n += 1
