# GeoGSplat: Geometry-Grounded Non-Pixel-Aligned Gaussian Splatting

Jiale Wang, Chen Zhao, Haoyang Zhang, Yanhao Wu, Fei He, Yanhu Shan, Rui Wu, Wei Ke, Tong Zhang

**ICLR 2027**

[![Model on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Model-Hugging%20Face-yellow)](https://huggingface.co/Comedy/GeoGSplat) [![Project Page](https://img.shields.io/badge/Project-Page-blue)](https://comedy0913.github.io/projects/geogsplat) [![arXiv](https://img.shields.io/badge/arXiv-2610.36760-b31b1b)](https://arxiv.org/abs/2610.36760)

GeoGSplat uses Anchors and Triplane features to reconstruct dense points and 65,536 Gaussians from posed images in a single forward pass.

## Installation

Tested on Linux with Python 3.11, PyTorch 2.8.0, and CUDA 12.8. Building the CUDA extensions requires a CUDA 12.8 toolkit (`nvcc`), a compatible C++ compiler, and an NVIDIA GPU with a compatible driver. Adjust `CUDA_HOME` to match your toolkit path.

```bash
conda create -n geogsplat python=3.11 pip -y
conda activate geogsplat
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
MAX_JOBS=4 python -m pip install --no-build-isolation "git+https://github.com/facebookresearch/pytorch3d.git@v0.7.9"
python -m pip install -e . --no-deps
```

The first render may take longer while `gsplat` builds its CUDA extension.

## Demo

Download the checkpoint from [Hugging Face](https://huggingface.co/Comedy/GeoGSplat) and place it at `checkpoints/geogsplat.safetensors`:

```bash
pip install huggingface_hub
hf download Comedy/GeoGSplat geogsplat.safetensors --local-dir checkpoints
```

The configuration and example inputs are also mirrored on Hugging Face. Then run:

```bash
python demo.py --port 8080
```

Open `http://127.0.0.1:8080`, select a four-view example, and click **Run inference**. Spark displays the newly reconstructed Gaussians in your browser. You can also view the dense points and Gaussian centers, inspect rendered views, or download the PLY files. Camera normalization is already included in the examples.

For command-line inference:

```bash
python infer.py --example examples/laughing_buddha --output outputs/laughing_buddha
```

Code is released under Apache-2.0.

## Citation

```bibtex
@misc{wang2026geogsplat,
  title         = {{GeoGSplat}: Geometry-Grounded Non-Pixel-Aligned Gaussian Splatting},
  author        = {Wang, Jiale and Zhao, Chen and Zhang, Haoyang and Wu, Yanhao and He, Fei
                   and Shan, Yanhu and Wu, Rui and Ke, Wei and Zhang, Tong},
  year          = {2026},
  eprint        = {2610.36760},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2610.36760}
}
```
