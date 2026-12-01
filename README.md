# dlc
<img src="assets/logo.png" alt="1337c0d3" width="10%" >

Deep learning configuration.

## Table of Contents
* [Windows](#windows)
* [Linux](#linux)
* [SSH](#ssh)
* [MobaXterm](#mobaxterm)
* [VSCode](#vscode)
* [Git](#git)
* [Conda](#conda)
* [Pip](#pip)
* [Uv](#uv)
* [Vim](#vim)
* [Tmux](#tmux)
* [Makefile](#makefile)
* [Python](#python)
* [PyTorch](#pytorch)
* [Seed](#seed)
* [Args](#args)
* [Configs](#configs)
* [Debug](#debug)
* [WandB](#wandb)
* [TensorBoard](#tensorboard)
* [HuggingFace](#huggingface)
* [Gradio](#gradio)
* [AI](#ai)
* [LaTex](#latex)

## Windows
* Know common shortcuts.

  ```md
  `Ctr` + `C`/`V`/`X`: copy/paste/cut
  `Ctr` + `Z`/`Y`/`S`: undo/redo/save
  `Alt` + `Tab`: change between windows
  ```

## Linux
* Choose `Ubuntu 22.04 LTS`.
* Know common commands.
  
  ```bash
  ls <path> # list directory
  ll <path> # list long directory
  tree <path> -a -L <layers> # list directory tree, install by `sudo apt install tree`
  cd <path> # change directory
  pwd # print working directory
  clear # clear command line
  touch <path> # make file
  mkdir <path> # make directory
  cp -r <src_path> <dst_path> # copy
  mv <src_path> <dst_path> # move
  rm -rf <src_path> # remove
  ln -s <src_path> <dst_path> # soft link
  unlink <path> # unlink
  du -h <path> --max-depth <depthscp> # show disk usage
  df -h <path> # show disk free
  sudo apt install <pkg_name> # install package
  wget <url> -O <dst_path> # web get
  aria2c -x 16 -s 16 <url> -o <dst_path> # multi-thread download, install by `sudo apt-get install aria2`
  rsync -avz --progress -e "ssh -p <port>" <src_path> <username>@<ip>:<dst_path> # remote sync, local and remote both need install by `sudo apt install rsync`
  zip -r <dst_path>.zip <src_path> # zip
  unzip <src_path>.zip -d <dst_path> # unzip
  tar -czf <dst_path>.tar.gz <src_path> # tar
  tar -xzf <src_path>.tar.gz -C <dst_path> # untar
  ... | grep <str> # find in output
  which ... # find bin path
  [up]/[down] # use command in history
  history # command history
  ps # process status
  htop # show table of processes
  kill -9 <pid> # kill process
  [ctrl]+[c] # cancel process
  [ctrl]+[z] # pause process
  ```
  
* `~/.bashrc`: Set environment variables, renew by `source ~/.bashrc`.
  
  ```bash
  export LD_LIBRARY_PATH=/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH
  ```
  
* `run.sh`: Run batch commands by `bash run.sh`.
  
  ```bash
  #!/bin/bash
  seqs=(seq1 seq2)
  for seq in "${seqs[@]}"; do
      if [ -e "$seq" ]; then
          python train.py --path "$seq"
      else
          echo "no $seq"
      fi
  done
  ```
  
* Store `data`, `model`, `software` in big disk, store `code` in small disk, use soft link to connect.

## SSH
* Local: Generate keys by `ssh-keygen -t ed25519 -C "your_email"`, saved at `~/.ssh/id_ed25519`. You can generate many, just save differently.
* Server: Generate keys by `ssh-keygen -t ed25519 -C "your_email"`, saved at `~/.ssh/id_ed25519`. You can generate many, just save differently.
* Server: Authorize local keys by `touch ~/.ssh/authorized_keys` and `echo "your_local_pub_key" >> ~/.ssh/authorized_keys`. You can authorize many, just append new lines.
* Local: Edit config in `~/.ssh/config` as
  
  ```
  Host <abbr>
    HostName <ip>
    Port <port>
    User <username>
    PreferredAuthentications publickey
    IdentityFile "<your_local_priv_key_path>"
  ```
  
* Tunneling: Achieved by MobaXterm.
* X11 forwarding: Achieved by MobaXterm.

## MobaXterm
1. Download [MobaXterm](https://mobaxterm.mobatek.net).
2. Set `hostname`, `port`, `username`, `password`.
3. Set private key.

## VSCode
1. Download [VSCode](https://code.visualstudio.com).
2. Install `Remote` extension.
3. Remote config by `~/.ssh/config`.

## Git
* Know common commands.
  
  ```bash
  git init -b main # initialize
  git clone <url> # clone
  git status # status
  git config user.name "your_name" # config name
  git config user.email "your_email" # config email
  git add <path> # add
  git commit -m "your_message" # commit
  git log --all --graph --decorate # history
  git branch # list branches
  git checkout -b <br_name> # create branch
  git remote -vv # list remotes
  git remote add <name> <url> # add remote
  git remote set-url <name> <url> # edit remote
  git pull # pull
  git push -u <name> <local_br_name>:<remote_br_name> # push
  # to different branch
  git stash list
  git stash push -u -m "your_message" # stash local modification
  git stash pop # pop stash
  # with different branches or different users
  git worktree add ../<repo_name>.<feat_name> <br_name> # create worktree
  git worktree remove ../<repo_name>.<feat_name> # remove worktree
  ```
  
* `.gitignore` and `.gitkeep` for ignoring files.
* GitHub authentication: Add public key on GitHub, check by `ssh -T git@github.com`.
* Multiple users: Edit ssh config in `~/.ssh/config` as
  
  ```
  Host github-<your_name>
    HostName ssh.github.com
    Port 443
    User git
    PreferredAuthentications publickey
    IdentityFile "<your_priv_key_path>"
  ```

* `git-filter-repo` as

  ```bash
  git install git-filter-repo # install
  git filter-repo --path <file_or_dir> --invert-paths --force # remove files
  git filter-repo --replace-text replacements.txt --force # replace codes
  ```

  with `replacements.txt` as

  ```txt
  foo==>bar
  regex:foo(?:\r?\n)?==>
  ```

## Conda
* Choose [Miniforge3](https://github.com/conda-forge/miniforge#install).
* Know common commands.
  
  ```bash
  mamba create -n <env_name> python=3.10 # create
  mamba env create -f environment.yml/env.lock # create from file
  conda create -n <env_name> --clone <old_env_name> # clone environment
  conda activate <env_name> # activate
  conda deactivate # deactivate
  mamba remove -n <env_name> --all # remove environment
  conda env list # list environments
  mamba install <pkg_name>=2.0.0 -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main/ # install package with tsinghua source
  mamba remove <pkg_name> # remove package
  conda list # list packages
  conda env export > environment.yml # export package list
  conda list --explicit > env.lock # export package lock
  ```
  
* `environment.yml` as
  
  ```yml
  name: your_env_name
  channels:
    - pytorch
    - nvidia
    - conda-forge
    - defaults
    - https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main/
    - https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/free/
    - https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/msys2/
  dependencies:
    - python=3.10
    - pip
    - pytorch::pytorch=2.0.0
    - pytorch::torchvision=0.15.0
    - pip:
      # no real-time info
      - numpy>2.0.0,<=2.1.0
      - scipy==1.15.0
      - tqdm
      - -i https://pypi.tuna.tsinghua.edu.cn/simple
  ```
  
* Know common environment variables.
  
  ```bash
  CONDA_PREFIX=/path/to/miniconda3/envs/env_name # /path/to/miniconda3 for base
  CONDA_DEFAULT_ENV=env_name
  CONDA_PYTHON_EXE=/path/to/miniconda3/envs/env_name/bin/python # /path/to/miniconda3/bin/python for base
  CONDA_EXE=/path/to/miniconda3/bin/conda
  ```
  
* Customize environment activation hook by `$CONDA_PREFIX/etc/conda/activate.d/*.sh` and `$CONDA_PREFIX/etc/conda/deactivate.d/*.sh`.
  
  ```bash
  # $CONDA_PREFIX/etc/conda/activate.d/env_vars.sh
  export OLD_LD_LIBRARY_PATH="$LD_LIBRARY_PATH"
  export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:}$LD_LIBRARY_PATH"
  ```
  
  ```bash
  # $CONDA_PREFIX/etc/conda/deactivate.d/env_vars.sh
  export LD_LIBRARY_PATH="$OLD_LD_LIBRARY_PATH"
  ```

## Pip
* Know common commands.
  
  ```bash
  pip install <pkg_name>==2.0.0 -i https://pypi.tuna.tsinghua.edu.cn/simple # install with tsinghua source
  pip install -r requirements.txt # install from file
  pip install -e <pkg_path>[<extra_name>] # install editable locally
  pip uninstall <pkg_name> # uninstall
  pip list # list packages
  ```
  
* `requirements.txt` as
  
  ```
  numpy>2.0.0,<=2.1.0
  scipy==1.15.0
  tqdm
  ```
  
  ```bash
  # generate requirements.txt
  pip install pipreqs
  pipreqs /path/to/project
  ```
  
* `setup.py` as
  
  ```python
  from setuptools import setup, find_packages
  
  basics = [
      'numpy>2.0.0,<=2.1.0', 
      'tqdm', 
  ]
  extras = {
      'dev': [
          'scipy==1.15.0', 
      ], 
      'other': [
          'pynput', 
      ], 
  }
  extras['all'] = list(set({pkg for pkgs in extras.values() for pkg in pkgs}))
  
  setup(
      name = 'your_pkg_name', 
      version = '0.0.1', 
      license = 'MIT', 
      description = 'your_pkg_description', 
      author = "your_name", 
      author_email = "your_email", 
      maintainer = "your_name", 
      maintainer_email = "your_email", 
      url = "your_pkg_url", 
      packages = find_packages(), 
      include_package_data = True, 
      install_requires = basics, 
      extras_require = extras, 
      zip_safe = False
  )
  ```
  
* `pyproject.toml` as
  
  ```toml
  [build-system]
  requires = ["setuptools>=61.0", "wheel"]
  build-backend = "setuptools.build_meta"
  
  [project]
  name = "your_pkg_name"
  version = "0.0.1"
  description = "your_pkg_description"
  license = { text = "MIT" }
  authors = [
    { name = "your_name", email = "your_email" }
  ]
  maintainers = [
    { name = "your_name", email = "your_email" }
  ]
  dependencies = [
    "numpy>2.0.0,<=2.1.0", 
    "tqdm", 
  ]
  requires-python = ">=3.7"
  urls = {
    "Homepage" = "your_pkg_url"
  }
  
  [project.optional-dependencies]
  dev = [
    "scipy==1.15.0",
  ]
  other = [
    "pynput",
  ]
  all = [
    "scipy==1.15.0",
    "pynput",
  ]
  
  [tool.setuptools]
  include-package-data = true
  
  [tool.setuptools.packages.find]
  where = ["."]
  ```
  
* Set cache path in `~/.bashrc` by `export PIP_CACHE_DIR=/data/.cache/pip`, default as `~/.cache/pip`.
* Install shared commands/apps by `pipx`, which can be installed by `sudo apt install pipx && pipx ensurepath`.

## Uv
* [Install](https://docs.astral.sh/uv/getting-started/installation/).
* Know common commands.

  ```bash
  uv venv --python 3.10 # create virtual environment
  source .venv/bin/activate # activate virtual environment, seldom needed
  uv pip install/uninstall <pkg_name> # install/uninstall libraries
  uv run run.py # run python
  uv init # initialize project, new `pyproject.toml`
  uv add <pkg_name>==2.0.0 # install, add, lock
  uv remove <pkg_name> # uninstsall, remove, delock
  uv sync # syncronize environment
  ```

## Vim
* Know common commands.
  
  ```bash
  [i] # insert
  [a] # append
  [o] # open a new line below
  [esc] # return
  [dd] # delete line
  [j] # down
  [k] # up
  [h] # left
  [l] # right
  [w] # next word
  [e] # word end
  [b] # back word
  [0] # beginning line
  [$] # end line
  [I] # insert beginning line
  [A] # append end line
  [ctrl]+[u] # scroll up
  [ctrl]+[d] # scroll down
  [gg] # beginning file
  [G] # end file
  [:wq] # save and quit
  [:q!] # quit without save
  ```

## Tmux
* Install by `sudo apt install tmux`.
* Know common commands.
  
  ```bash
  tmux new -s <name> # create session
  tmux ls # list sessions
  tmux a -t <name> # attach session
  [ctrl]+[b] [d] # detach session
  [ctrl]+[d] # destory pane, window, session
  [ctrl]+[b] [[] # scrollback
  [ctrl]+[b] [c] # create window
  [ctrl]+[b] [p] # change to previous window
  [ctrl]+[b] [n] # change to next window
  [ctrl]+[b] [,] # rename window
  [ctrl]+[b] ["] # horizonally split pane
  [ctrl]+[b] [%] # vertically split pane
  [ctrl]+[b] [up]/[down]/[left]/[right] # change to other pane
  ```

## Makefile
```make
CXX = c++
CXXFLAGS = -Wall -Wextra -std=c++17

hello: hello.cpp
	$(CXX) $(CXXFLAGS) hello.cpp -o hello

.PHONY: world
world: build/world
build/world: world.cpp world.h
	mkdir -p build
	$(CXX) $(CXXFLAGS) world.cpp -o build/world

.PHONY: proto
proto: hello.pb.cc hello.pb.h
hello.pb.cc hello.pb.h &: hello.proto
	protoc --cpp_out=. hello.proto

.PHONY: run clean
run: hello
	./hello
clean:
	rm -f hello
```

## Python
* Choose `Python 3.10`.
* Add temporary library finding path by `PYTHONPATH=/path/to/lib python train.py`.
* Cell run by `# %% cell_name` for vscode/pycharm.

## PyTorch
* Check CUDA driver version and GPU status by `nvidia-smi`.
* Install [PyTorch](https://pytorch.org/get-started/locally/) according to the CUDA driver version.
* `nvcc` CUDA toolkit is needed only to compile cuda programs, check CUDA toolkit version by `nvcc --version`.
* Install [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads), under `/usr/local/cuda` by default. You can also install by `conda install -c "nvidia/label/cuda-12.4.0" cuda-toolkit` for user only.
* Set environment variables in `~/.bashrc` by `export CUDA_HOME=/usr/local/cuda`, `export PATH=$CUDA_HOME/bin:$PATH` and `export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH`.
* Check GPU available by `torch.cuda.is_available()`.
* Choose GPU by `CUDA_VISIBLE_DEVICES=0,1 python train.py`.
* Set cache path in `~/.bashrc` by `export TORCH_HOME=/data/.cache/torch`, default as `~/.cache/torch`.

## Seed
```python
import os
import random
import numpy as np
import torch
def setup_seed(seed:int=42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
```

## Args
* `argparse`.
  
  ```python
  import argparse
  def arg_parse() -> argparse.Namespace:
      parser = argparse.ArgumentParser()
      parser.add_argument("--verbose", action="store_true", default=False, help="whether verbose")
      parser.add_argument("--batch_size", type=int, required=True, help="batch size")
      parser.add_argument("--devices", type=str, nargs="+", default=[], help="pytorch device")
      args = parser.parse_args()
      return args
  args = arg_parse()
  print(args.verbose)
  ```
  
* `tyro`.
  
  ```bash
  pip install tyro
  ```
  
  ```python
  from typing import Tuple
  import tyro
  
  def train(verbose: bool, batch_size: int = 16, devices: Tuple[str, ...] = ()) -> None:
      print(verbose)
  
  if __name__ == "__main__":
      tyro.cli(train)
  ```
  
  ```python
  from typing import Tuple
  from dataclasses import dataclass
  import tyro
  
  @dataclass
  class Config:
      verbose: bool
      batch_size: int = 16
      devices: Tuple[str, ...] = ()
  
  if __name__ == "__main__":
      config = tyro.cli(Config)
      print(config.verbose)
  ```

* `tap`

  ```bash
  pip install typed-argument-parser
  ```

  ```python
  from typing import Tuple
  from tap import Tap

  class SimpleArgumentParser(Tap):
      verbose: bool # whether verbose
      batch_size: int = 16 # batch size
      devices: Tuple[str, ...] = () # pytorch device

  if __name__ == "__main__":
      args = SimpleArgumentParser().parse_args()
      print(args.verbose)
  ```

## Configs
* `configargparse`.
  
  ```bash
  pip install ConfigArgParse
  ```
  
  ```python
  import configargparse
  def config_parse() -> configargparse.Namespace:
      parser = configargparse.ArgumentParser()
      parser.add_argument('--config', is_config_file=True, help='config file path')
      parser.add_argument("--verbose", action="store_true", default=False, help="whether verbose")
      parser.add_argument("--batch_size", type=int, required=True, help="batch size")
      parser.add_argument("--devices", type=str, nargs="+", default=[], help="pytorch device")
      args = parser.parse_args()
      return args
  ```
  
  ```python
  # config.txt
  verbose = False
  batch_size = 8
  devices = [cuda:0, cuda:1]
  ```
  
* `json`.
  
  ```python
  import json
  def load_config(path:str) -> dict:
      with open(path, 'r', encoding='utf-8') as f:
          config = json.load(f)
      return config
  def save_config(path:str, config:dict) -> None:
      with open(path, 'w', encoding='utf-8') as f:
          json.dump(config, f, ensure_ascii=False, indent=4)
  ```
  
  ```json
  {
      "verbose": false,
      "batch_size": 8,
      "devices": ["cuda:0", "cuda:1"]
  }
  ```
  
* `yaml`.
  
  ```bash
  pip install PyYAML
  ```
  
  ```python
  import yaml
  def load_config(path:str) -> dict:
      with open(path, 'r', encoding='utf-8') as f:
          config = yaml.load(f, Loader=yaml.FullLoader)
      return config
  def save_config(path:str, config:dict) -> None:
      with open(path, 'w', encoding='utf-8') as f:
          yaml.dump(config, f, allow_unicode=True, sort_keys=False)
  ```
  
  ```yaml
  # config.yaml
  verbose: false
  batch_size: 8
  devices:
    - cuda:0
    - cuda:1
  ```

* `hydra`.
  
  ```bash
  pip install hydra-core
  ```
  
  ```python
  import hydra
  from omegaconf import DictConfig

  @hydra.main(config_path='./configs', config_name='config', version_base='1.2')
  def train(cfg:DictConfig) -> None:
      hydra_cfg = hydra.core.hydra_config.HydraConfig.get()
      output_dir = hydra_cfg['runtime']['output_dir']
      pass

  if __name__ == '__main__':
      train()
  ```
  
  ```yaml
  # configs/config.yaml
  defaults:
    - training: config # configs/training/config.yaml
    - _self_
  
  abbr: 'exp0'
  verbose: False
  
  hydra:
    run:
      dir: "./outputs/train/${abbr}_${now:%Y_%m_%d_%H_%M_%S}"
  ```

## Debug
* `import pdb; pdb.set_trace()`.
  
  ```
  n: next
  s: step
  c: continue
  l: list
  p: print
  ```

* `debugpy`.

  ```bash
  pip install debugpy
  ```

  ```python
  import debugpy
  debugpy.listen(("0.0.0.0", 5678))
  print("Waiting for debugger attach...")
  debugpy.wait_for_client() # vscode remote debug
  print("Debugger attached!!!")
  ```
  
* `rich`.

  ```bash
  pip install rich
  ```

  ```python
  import torch
  from rich import print # pretty print
  from rich import inspect # inspect types, values, properties and methods
  from rich.traceback import install as install_traceback # pretty traceback
  install_traceback(show_locals=True, suppress=[torch])

  my_dict = {
      'verbose': True,
      'batch_size': 16,
      'devices': ['cuda:0', 'cuda:1']
  }
  print("[i]Hello[/i], [bold red]World[/bold red]!", ":thumbs_up:", my_dict)
  inspect(my_dict, methods=True)
  ```

## WandB
```bash
pip install wandb
wandb login
```

```python
import wandb
wandb.init(project="your_proj_name", name="your_exp_name")
for epoch in range(num_epochs):
    wandb.log({
        'Loss/train': train_loss,
        'Loss/val': val_loss,
        'Accuracy/val': val_acc,
        'Input/Image': wandb.Image(image)
    }, step=epoch)
wandb.finish()
```

## TensorBoard
```bash
pip install tensorboard
```

```python
from torch.utils.tensorboard import SummaryWriter
tb_writer = SummaryWriter(log_dir="your_log_dir")
for epoch in range(num_epochs):
    tb_writer.add_scalars('Loss', {'train': train_loss, 'val': val_loss}, epoch)
    tb_writer.add_scalar('Accuracy/val', val_acc, epoch)
    tb_writer.add_image('Input/Image', image, epoch)
tb_writer.close()
```

```bash
tensorboard --logdir=<your_log_dir> --port=6006 # http://localhost:6006
```

## HuggingFace
* Set cache hub path in `~/.bashrc` by `export HF_HOME=/data/.cache/huggingface`, default as `~/.cache/huggingface`.
* Set mirror endpoint in `~/.bashrc` by `export HF_ENDPOINT=https://hf-mirror.com`.

## Gradio
```bash
pip install gradio
```

```python
import gradio as gr
with gr.Blocks(title="your_title") as demo:
    gr.Markdown("# Your_Title")
    with gr.Column():
        input_images = gr.File(label="Images", file_count="multiple")
        with gr.Row():
            schedule = gr.Dropdown(["linear", "cosine"], value="linear", label="Schedule", info="For aligment")
            niter = gr.Number(value=50, precision=0, minimum=0, maximum=100, label="Iterations", info="For denoising")
            name = gr.Textbox(label="Name", placeholder="NULL", info="Experiment name")
            thr = gr.Slider(label="Threshold", value=5, minimum=1, maximum=10, step=1)
            flag = gr.Checkbox(value=True, label="Mask")

        run_btn = gr.Button("Run")

        output_model = gr.Model3D(label="3D Result")
        output_gallery = gr.Gallery(label="2D Results", columns=4)

        flag.change(set_flag_fn, inputs=[input_images, flag], outputs=niter)
        run_btn.click(run_fn, inputs=[input_images, schedule, niter, name, thr, flag], outputs=[output_model, output_gallery])
demo.launch()
```

## AI
* Use [ChatGPT](https://chatgpt.com/).
* Instructions as 

  ```md
  # Guide

  我是一名[TODO]，研究的主要方向是[TODO]，现在我主要需要[TODO]。

  ## 当我要你介绍/总结某一篇论文时
  - 中文告诉我：
    1. 论文研究的问题属于什么领域/类别/方向/任务，解决的问题具体是什么？为什么这个问题重要？解决这个问题能够带来哪些具体价值？（结合记忆，如果是我已经比较熟悉的就可以省略一些）
    2. 已有研究采用了哪些方法？为什么之前的方法解决不了或者存在不足？
    3. 作者真正的新idea只有哪几个？其核心intuition是什么？请用易懂、清晰、简洁的语言，解释idea的本质。
    4. 哪个实验最关键，哪个结果最关键？
    5. 具体方法是什么？请结合一个真实、具体的例子，完整讲解从输入、中间处理到输出的整个pipeline。
    6. 如果我是审稿人，会质疑什么？
    7. 如果我是作者，下一篇工作可以改进什么？
    8. 如果我回到这篇论文的研究的那个时候，我可以如何想到这个idea？
    9. 参考我当前做的研究项目或者我整体的研究方向，我可以借鉴什么？
  - 英文输出总结 (参考[之前总结](https://dadadadawjb.github.io/honors/))：
    1. Project Name and Abbreviation (作者称呼的方法名字全称和缩写，如果作者没有自己取名你可以按照理解取一个)
    2. Problem and Position (解决了什么问题，在这个领域发展历史上的位置是什么)
    3. Method Overview (一句话总结最核心的解决方法/研究洞见)
    4. Results (一句话总结最核心的实验结果)
    5. Method Details (有逻辑/结构/层次地分点介绍解决方法)

  ## 当我要你调研某一领域/类别/方向/任务时
  - 中文告诉我：把这些论文分为不同技术路线，分别介绍这些技术路线，介绍这些技术路线的区别，介绍每一技术路线代表论文
  - 英文输出总结：可进入论文的Related Work段落

  ## 当我要你审稿某一论文时
  1. 先按照[当我要你介绍/总结某一篇论文时](#当我要你介绍/总结某一篇论文时)那里中文告诉我介绍一下论文。
  2. 然后对文章进行(1,2,3,4,5)打分：Overall Recommendation, Paper Contribution, Technical Quality, Originality, Thoroughness of Results, Clarity of Presentation, Adequacy of Citations, Relevance to the Field。
  3. 然后用英文输出一段Summary: The main contribution of this work is to propose xxx(领域/类别/方向/任务) method called xxx(作者称呼的方法名字), which xxx(解决了什么具体问题/相比之前方法有什么新的优点). It consists three components: xxx(一小句话介绍每一模块做法和功能). Extensive evaluations across xxx(实验描述) demonstrate that xxx(实验结果).
  4. 然后用英文分点输出Strengths和Weaknesses，并针对模糊的地方分点提出Questions。

  ## 补充要求
  - 讲解风格：参考Andrej Karpathy和Kaiming He的技术讲解风格，语言自然，有真人研究者讲解的语感。
  - 信息密度：使用具体、详细且准确的claim，确保每句话都有实际信息量，避免空泛表述和泛泛而谈。
  - 语言表达：使用流畅、连贯的文本，避免滥用破折号、引号等标点，保持内容简洁、清晰、易读。
  - 逻辑表达：遵循自然的研究者思考逻辑，避免频繁使用“不是……而是……”等低信息量的AI式表达。
  - 事实严谨性：严格区分四类信息：论文原文明确声称的内容、相关文献中的已有结论、基于证据的合理推断，以及仍然不确定的猜测。不要将推断或猜测表述为已证实的事实。
  - 数学公式：每当出现公式时，都要清楚解释其中每一个字母、上标、下标及其他数学符号的具体含义，并说明公式表达的数学直觉，避免只罗列公式而不解释。
  - 可视化：在讲解抽象概念、具体方法时，多使用直接嵌入对话中的原生可视化，例如带坐标轴的曲线图、散点图、分布图、算法流程图和交互式示意图。通过图形与数学公式相结合的方式，帮助我从直觉、几何和数学层面理解概念的本质。请将可视化自然穿插在讲解过程中，并结合图形解释关键机制，而不是把所有图集中放在一起。
  ```
  
* Use [Claude Code](https://claude.com/product/claude-code), [Codex](https://chatgpt.com/codex/), [Cursor](https://cursor.com/).
* `AGENTS.md` as 

  ```md
  # Agent Guide

  ## General Guidelines
  
  ### Think Before Coding
  
  **Don't assume. Don't hide confusion. Surface tradeoffs.**
  
  Before implementing:
  - State your assumptions explicitly. If uncertain, ask.
  - If multiple interpretations exist, present them - don't pick silently.
  - If a simpler approach exists, say so. Push back when warranted.
  - If something is unclear, stop. Name what's confusing. Ask.
  
  ### Simplicity First
  
  **Minimum code that solves the problem. Nothing speculative.**
  
  - No features beyond what was asked.
  - No abstractions for single-use code.
  - No "flexibility" or "configurability" that wasn't requested.
  - No error handling for impossible scenarios. No fallback that wasn't requested. Just "throw" instead of "try catch".
  - If you write 200 lines and it could be 50, rewrite it.

  Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

  ### Surgical Changes

  **Touch only what you must. Clean up only your own mess.**

  When editing existing code:
  - Don't "improve" adjacent code, comments, or formatting.
  - Don't refactor things that aren't broken.
  - Match existing style, even if you'd do it differently.
  - If you notice unrelated dead code, mention it - don't delete it.

  When your changes create orphans:
  - Remove imports/variables/functions that YOUR changes made unused.
  - Don't remove pre-existing dead code unless asked.

  The test: Every changed line should trace directly to the user's request.

  ### Goal-Driven Execution

  **Define success criteria. Loop until verified.**

  Transform tasks into verifiable goals:
  - "Add validation" → "Write tests for invalid inputs, then make them pass"
  - "Fix the bug" → "Write a test that reproduces it, then make it pass"
  - "Refactor X" → "Ensure tests pass before and after"

  For multi-step tasks, state a brief plan:
  1. [Step] → verify: [check]
  2. [Step] → verify: [check]
  3. [Step] → verify: [check]

  Strong success criteria let you loop independently. Weak criteria ("make it work") require constant clarification.

  ## Project Overview
  What does this project do? TODO
  Which languages and libraries does this repo use? TODO

  ## Maintenance Rules
  - Whenever the code structure is changed, added to, or deleted from, update the "Code Structure" and "Important Files" sections in this file at the same time.
  - Whenever the codes are modified, check whether README.md needs updates for user-facing setup.

  ## Code Structure
  TODO

  ## Important Files
  TODO

  ## Running
  TODO
  ```

## LaTex
* Use [OverLeaf](https://www.overleaf.com/).
* Know useful commands.

  ```tex
  % clever reference
  \usepackage{hyperref}
  \usepackage{cleveref}
  \crefname{figure}{figure}{figures}
  \Crefname{figure}{Fig.}{Figs.}
  \crefname{table}{table}{tables}
  \Crefname{table}{Tab.}{Tabs.}
  \crefname{section}{section}{sections}
  \Crefname{section}{Sec.}{Secs.}
  \crefname{subsection}{section}{sections}
  \Crefname{subsection}{Sec.}{Secs.}
  \crefname{subsubsection}{section}{sections}
  \Crefname{subsubsection}{Sec.}{Secs.}
  \crefname{equation}{equation}{equations}
  \Crefname{equation}{Eq.}{Eqs.}

  \cref{sec:label}
  \Cref{sec:label}
  ```

  ```tex
  % unify term
  \usepackage{xspace}
  \newcommand{\algoname}{ResNet\xspace}

  \algoname
  ```

  ```tex
  % comment
  \newcommand{\junbo}[1]{\textcolor{red}{[Junbo: #1]}}

  \junbo{Good job!}
  ```

  ```tex
  % custom color
  \usepackage{xcolor}
  \definecolor{myblue}{RGB}{66,133,244}
  \definecolor{myred}{RGB}{234,67,53}
  \definecolor{myyellow}{RGB}{251,188,4}
  \definecolor{mygreen}{RGB}{52,168,83}
  ```
