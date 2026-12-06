#!/usr/bin/env python3
"""Serve the Pleiades Interactive Touchscreen Kiosk at http://127.0.0.1:8765/app/index.html"""
import functools, http.server, pathlib
root = pathlib.Path(__file__).resolve().parent.parent
handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(root))
print("Serving Pleiades Touchscreen Kiosk at http://127.0.0.1:8765/app/index.html")
http.server.ThreadingHTTPServer(("127.0.0.1", 8765), handler).serve_forever()
