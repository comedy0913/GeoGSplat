from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import re
import shutil
from threading import Lock
import traceback
from urllib.parse import urlsplit
from uuid import uuid4

import numpy as np

from geogsplat import Predictor, load_example


ARTIFACTS = {'gaussians.ply', 'points.ply', 'centers.ply', 'prediction.npz'}
RUN_FILE = re.compile(r'/runs/([0-9a-f]{32})/([a-z0-9_.]+)')


class Demo:
    def __init__(self, args):
        self.predictor = Predictor(args.config, args.checkpoint, args.device, args.precision)
        self.examples = {}
        self.catalog = []
        self.output = args.output.resolve()
        self.lock = Lock()
        web = Path(__file__).resolve().parent / 'web'
        self.assets = {'/' + file.relative_to(web).as_posix(): file for file in web.rglob('*') if file.is_file()}
        self.assets['/'] = self.assets['/index.html']
        for case in json.loads((args.examples / 'catalog.json').read_text()):
            identifier = case['id']
            if not re.fullmatch(r'[a-z0-9_]+', identifier) or identifier in self.examples:
                raise ValueError(f'Invalid example ID: {identifier}')
            directory = args.examples / case['directory']
            self.examples[identifier] = directory
            images = []
            for index in range(case['input_views']):
                route = f'/inputs/{identifier}/{index:02}.png'
                image = directory / 'images' / f'{index:02}.png'
                if not image.is_file():
                    raise FileNotFoundError(image)
                self.assets[route] = image
                images.append(route)
            self.catalog.append({**case, 'images': images})

    def run(self, identifier):
        example = load_example(self.examples[identifier])
        prediction = self.predictor.predict(example.images, example.intrinsics, example.camera_to_world)
        run_id = uuid4().hex
        self.predictor.export(prediction, example, self.output / run_id)
        xyz = prediction['gaussians'][0, :, :3].float().cpu().numpy()
        lower, upper = np.quantile(xyz, [0.01, 0.99], axis=0)
        target = (lower + upper) * 0.5
        radius = max(float(np.linalg.norm(upper - lower)) * 0.5, 0.05)
        forward = example.camera_to_world[0, :3, 2].numpy()
        position = target - forward * (1.15 * radius / np.sin(np.deg2rad(25)))
        run = f'/runs/{run_id}/'
        return {
            'view': {'target': target.tolist(), 'position': position.tolist()},
            'stats': prediction['stats'],
            'files': {name: run + name for name in sorted(ARTIFACTS)},
            'renders': [run + f'render_{index:02}.png' for index in range(len(example.render_camera_to_world))],
        }


class RequestHandler(BaseHTTPRequestHandler):
    def send_json(self, status, value):
        body = json.dumps(value).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlsplit(self.path).path
        demo = self.server.demo
        if path == '/api/examples':
            self.send_json(HTTPStatus.OK, demo.catalog)
            return
        file = demo.assets.get(path)
        match = RUN_FILE.fullmatch(path)
        if match:
            run, name = match.groups()
            if name in ARTIFACTS or re.fullmatch(r'render_\d{2}\.png', name):
                file = demo.output / run / name
        if file is None or not file.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        self.send_response(HTTPStatus.OK)
        self.send_header('Content-Type', mimetypes.guess_type(file)[0] or 'application/octet-stream')
        self.send_header('Content-Length', str(file.stat().st_size))
        self.end_headers()
        with file.open('rb') as handle:
            shutil.copyfileobj(handle, self.wfile)

    def do_POST(self):
        if urlsplit(self.path).path != '/api/infer':
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        demo = self.server.demo
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if self.headers.get_content_type() != 'application/json' or not 0 < length <= 1024:
                raise ValueError
            request = json.loads(self.rfile.read(length))
            identifier = request['example']
            if identifier not in demo.examples:
                raise ValueError
        except (ValueError, KeyError, TypeError):
            self.send_json(HTTPStatus.BAD_REQUEST, {'error': 'Select a valid example.'})
            return
        if not demo.lock.acquire(blocking=False):
            self.send_json(HTTPStatus.CONFLICT, {'error': 'Another inference is running. Please try again.'})
            return
        try:
            result = demo.run(identifier)
        except Exception:
            traceback.print_exc()
            self.send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {'error': 'Inference failed. See the server log.'})
        else:
            self.send_json(HTTPStatus.OK, result)
        finally:
            demo.lock.release()


def main():
    parser = argparse.ArgumentParser(description='GeoGSplat interactive inference demo')
    parser.add_argument('--config', type=Path, default=Path('configs/geogsplat.json'))
    parser.add_argument('--checkpoint', type=Path, default=Path('checkpoints/geogsplat.safetensors'))
    parser.add_argument('--examples', type=Path, default=Path('examples'))
    parser.add_argument('--output', type=Path, default=Path('outputs/demo'))
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--precision', choices=['bf16', 'fp32'], default='bf16')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8080)
    args = parser.parse_args()
    demo = Demo(args)
    with ThreadingHTTPServer((args.host, args.port), RequestHandler) as server:
        server.demo = demo
        print(f'GeoGSplat demo: http://{args.host}:{server.server_port}', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
