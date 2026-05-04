# OpenDriveVLA: Towards End-to-end Autonomous Driving with  Large Vision Language Action Model

<h3 align="center">
  <a href="https://drivevla.github.io/">Project Page</a> |
  <a href="https://arxiv.org/abs/2503.23463">arXiv</a>
</h3>

![](assets/drivevla-ModelArc.jpg)

## Overview ✨

- [News](#news-)
- [Getting Started](#getting-started-)
- [Citation](#citation-)



## News 📢

- **`2025/11/14`** Released the OpenDriveVLA 0.5B checkpoint on [Hugging Face](https://huggingface.co/OpenDriveVLA/OpenDriveVLA-0.5B). 
- **`2025/11/08`** OpenDriveVLA paper accepted by AAAI 2026. 
- **`2025/08/10`** OpenDriveVLA model & inference code released. 
- **`2025/04/01`** OpenDriveVLA [paper](https://arxiv.org/abs/2503.23463) is available on arXiv.
- **`2025/03/28`** We release the environment setup of OpenDriveVLA.
  - To make the dependencies of our OpenDriveVLA model [[mmcv](https://github.com/open-mmlab/mmcv) & [mmdet3d](https://github.com/open-mmlab/mmdetection3d)] compatible with [PyTorch 2.1.2](https://pytorch.org/) and support [Transformers](https://github.com/huggingface/transformers) and [Deepspeed](https://github.com/deepspeedai/DeepSpeed), we selected specific versions and enhanced the source code accordingly. The resulting customized libraries are available in the `third_party` folder.

## Getting Started (official github repo method )

1. [Environment Installation](docs/1_INSTALL.md)
2. [Data Preparation](docs/2_DATA_PREP.md)
3. [Inference & Evaluatation](docs/3_EVAL.md)

## My Method of running and installing 

Hi there, I am sharing the steps I took to install the repo and to be able to evaluate DriveVLA.
follow the [Data Preparation](docs/2_DATA_PREP.md) as it is before running evaluation(evaluation is done on nuscenes dataset)
# Installation Process and Evaluation

I am running on a cluster running azure vm nvidia t4 GPU .

After cloning the repo, I first edited the train packages in `pyproject.toml` as follows:
```
train = [
    "llava[standalone]",
    #"numpy==1.26.1",
    "open_clip_torch",
    "fastapi",
    "gradio==3.35.2",
    "markdown2[all]",
    #"numpy",
    "requests",
    "sentencepiece",
    #"torch==2.1.2",
    #"torchvision==0.16.2",
    "uvicorn",
    "wandb",
    "deepspeed==0.14.2",
    "peft==0.4.0",
    "accelerate==0.29.3",
    "tokenizers~=0.15.2",
    "transformers@git+https://github.com/huggingface/transformers.git@1c39974a4c4036fd641bc1191cc32799f85715a4",
    "flash-attn==2.5.7",
    "bitsandbytes==0.41.0",
    #"scikit-learn==1.2.2",
    "sentencepiece~=0.1.99",
    "einops==0.6.1",
    "einops-exts==0.0.4",
    "gradio_client==0.2.9",
    "urllib3<=2.0.0",
    "datasets==2.16.1",
    "pydantic==1.10.8",
    "timm",
    "hf_transfer",
    "opencv-python",
    "av",
    "decord",
    "tyro",
    #"scipy",
    "pytorch-lightning==1.2.5",
    "torchmetrics==0.11.4",
]
```

Then I was able to install the repo as follows:
```
conda create -n drivevla python=3.10
conda activate drivevla
pip install torch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 --index-url https://download.pytorch.org/whl/cu121
pip install numpy==1.26.4
cd third_party/mmcv_1_7_2/
pip install -r requirements/optional.txt
MMCV_WITH_OPS=1 MMCV_WITH_CUDA=1 pip install -v -e . --no-build-isolation
pip install mmdet==2.26.0 mmsegmentation==0.29.1 mmengine==0.9.0 motmetrics==1.4.0 casadi==3.6.0
cd ../mmdetection3d_1_0_0rc6/
pip install scipy==1.10.1 scikit-image==0.19.3 fsspec
pip install -v -e . --no-build-isolation
cd ../..
pip install -e ".[train]" --no-build-isolation --no-cache-dir
pip install "numpy<2"
```

Before evaluating the model, I had to reduce the `num-workers` value in `scripts/eval_drivevla.sh` to `0`, or else I ran into a multiprocessing spawn error in the dataloader.

Then I could evaluate the model with:
`bash scripts/eval_drivevla.sh checkpoints/DriveVLA-Qwen2.5-0.5B-Instruct/ 1`

This evaluation took about 5 hours on one A40 GPU and resulted in the following values on the `v1.0-trainval` split (numbers are similar to those in the paper):
```
-------------------------------------------------------------------
Processed total 6019 samples
gt collision: 36

-------------------------------------------------------------------
UniAD evaluation:
Method                  L2 (m)                 Collision (%)       
                1s    2s    3s    Avg.     1s    2s    3s    Avg. 
DriveAgent      0.21  0.60  1.23  0.68     0.00  0.18  0.68  0.29 

-------------------------------------------------------------------
STP-3 evaluation:
Method                  L2 (m)                 Collision (%)       
                1s    2s    3s    Avg.     1s    2s    3s    Avg. 
DriveAgent      0.15  0.32  0.57  0.35     0.01  0.07  0.23  0.10 

```


## Citation 📝

If you find our project useful for your research, please consider citing our paper and codebase with the following BibTeX:

```bibtex
@misc{zhou2025opendrivevlaendtoendautonomousdriving,
      title={OpenDriveVLA: Towards End-to-end Autonomous Driving with Large Vision Language Action Model}, 
      author={Xingcheng Zhou and Xuyuan Han and Feng Yang and Yunpu Ma and Volker Tresp and Alois Knoll},
      year={2025},
      eprint={2503.23463},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2503.23463}, 
}
```

## Acknowledgement 🤝

- [Transformers](https://github.com/huggingface/transformers)
- [LLaVA-NeXT](https://github.com/LLaVA-VL/LLaVA-NeXT)
- [Qwen2.5](https://github.com/QwenLM/Qwen2.5)
- [UniAD](https://github.com/OpenDriveLab/UniAD)
- [mmcv](https://github.com/open-mmlab/mmcv)
- [mmdet3d](https://github.com/open-mmlab/mmdetection3d)
- [GPT-Driver](https://github.com/PointsCoder/GPT-Driver)
- [Hint-AD](https://github.com/Robot-K/Hint-AD)
- [TOD3Cap](https://github.com/jxbbb/TOD3Cap)
