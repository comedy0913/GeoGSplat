from __future__ import annotations

import argparse
import json
from pathlib import Path

from geogsplat import Predictor, load_example


def main():
    parser = argparse.ArgumentParser(description='GeoGSplat inference on pre-normalized Object-level / Scene-level examples')
    parser.add_argument('--example', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=Path('configs/geogsplat.json'))
    parser.add_argument('--checkpoint', type=Path, default=Path('checkpoints/geogsplat.safetensors'))
    parser.add_argument('--output', type=Path, default=Path('outputs/example'))
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--precision', choices=['bf16', 'fp32'], default='bf16')
    args = parser.parse_args()
    example = load_example(args.example)
    predictor = Predictor(args.config, args.checkpoint, args.device, args.precision)
    prediction = predictor.predict(example.images, example.intrinsics, example.camera_to_world)
    predictor.export(prediction, example, args.output)
    print(json.dumps(prediction['stats'], indent=2))
    print(f'Results saved to {args.output}')


if __name__ == '__main__':
    main()
