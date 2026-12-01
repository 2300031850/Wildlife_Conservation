import http.server
import socketserver
import os
import webbrowser

PORT = 8080
DIRECTORY = os.path.join(os.path.dirname(__file__), "web_dashboard")

class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=DIRECTORY, **kwargs)

def start_server():
    print("=" * 65)
    print(f"  Camera-Trap Wildlife Detection Interactive Dashboard  ")
    print("=" * 65)
    print(f"[Server] Serving dashboard at: http://localhost:{PORT}")
    print(f"[Server] Root directory:       {DIRECTORY}")
    print("[Server] Press Ctrl+C to stop.\n")
    
    with socketserver.TCPServer(("", PORT), Handler) as httpd:
        httpd.serve_forever()

if __name__ == "__main__":
    start_server()
