"""Local Part A/Part B viewer with an optional Lucas–Kanade computation API."""

from __future__ import annotations

import argparse
from functools import lru_cache
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from experiments import ROOT, WEB, DATASETS, flow_payload, load_pair
from optical_flow import full_result


def make_handler(data_dir):
    @lru_cache(maxsize=3)
    def pair(dataset):
        return load_pair(dataset,data_dir)[0]

    @lru_cache(maxsize=64)
    def compute(dataset,window,threshold):
        first,second=pair(dataset)
        result=full_result(first,second,(window,window),threshold,sigma=1.0)
        return flow_payload(dataset,(window,window),threshold,result,first,second)

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,directory=str(WEB),**kwargs)

        def json_response(self,payload,status=200):
            body=json.dumps(payload,allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type","application/json; charset=utf-8")
            self.send_header("Content-Length",str(len(body)))
            self.send_header("Cache-Control","no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            url=urlsplit(self.path)
            if url.path=="/api/health":
                return self.json_response({"status":"ok","algorithm":"single-scale-lk"})
            if url.path=="/api/flow":
                try:
                    params=parse_qs(url.query)
                    dataset=params.get("dataset",["synth"])[0]
                    window=int(params.get("window",["9"])[0])
                    threshold=float(params.get("threshold",["0.01"])[0])
                    if dataset not in DATASETS:
                        raise ValueError("Unknown dataset")
                    if window<3 or window>61 or window%2==0:
                        raise ValueError("Window must be an odd integer from 3 to 61")
                    if not math.isfinite(threshold) or threshold<0 or threshold>100:
                        raise ValueError("Threshold must be finite and between 0 and 100")
                    return self.json_response(compute(dataset,window,threshold))
                except (ValueError,OverflowError) as error:
                    return self.json_response({"error":str(error)},400)
                except (OSError,KeyError) as error:
                    return self.json_response({"error":f"Cannot load experiment data: {error}"},500)
            if url.path.startswith("/api/"):
                return self.json_response({"error":"Unknown API endpoint"},404)
            return super().do_GET()

        def end_headers(self):
            self.send_header("X-Content-Type-Options","nosniff")
            super().end_headers()

    return Handler


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port",type=int,default=8765)
    parser.add_argument("--data-dir",type=Path,default=ROOT.parent)
    args=parser.parse_args()
    if not (WEB/"assets/manifest.json").exists():
        from experiments import generate
        generate(args.data_dir)
    server=ThreadingHTTPServer(("127.0.0.1",args.port),make_handler(args.data_dir))
    print(f"Track the World: http://127.0.0.1:{args.port}",flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__=="__main__":
    main()
