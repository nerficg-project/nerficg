# AGENTS.md - Working with NeRFICG

Guide for LLM coding agents (Claude Code, Codex, Cursor, Copilot, ...) working in this repository.
It collects durable knowledge about the framework architecture, the per-method CUDA backends, the
maintainer's conventions, verification methodology, and known pitfalls.
Read the relevant section before touching code; verify file/line-level claims against the current tree.

---

## 0. Ground rules (read first)

1. **Do not run `git commit` or `git push` unless the user explicitly asks**, and even then ask for
   explicit confirmation of what will be committed or pushed before running it. Manual commits by the
   user are encouraged: changes are committed one topic at a time, and urgency is not a reason to commit.
   Make the edit, verify it, then list the changed files. Do not stage or stash either - other work may
   be in progress in the same working tree (`git stash push -- <path>` still captures the whole index).
2. **New scripts go in `scripts/custom/agent_<name>.py`**, never directly in `scripts/` (curated,
   committed tooling). `scripts/custom/` is gitignored; the `agent_` prefix marks agent-written files.
   Editing existing committed scripts in `scripts/` is fine. Because these files are one level deeper:
   ```python
   ROOT = Path(__file__).resolve().parents[2]
   sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # for `import utils` (scripts/utils.py)
   import utils
   with utils.DiscoverSourcePath():
       import Framework
   ```
   Scratch scripts that call `train.main` need an `if __name__ == "__main__":` guard (spawned dataloader
   workers re-import the module).
3. **American English everywhere** - code, comments, docstrings, LaTeX, commit messages, prose
   (color, center, behavior, gray, canceled, normalize, analyze, labeled). Before handing over:
   `grep -rinE 'behaviour|colour|centre|centred|normalis|optimis|analys|labelled|grey|cancelled|defence'`
4. **Metric precision (paper convention), always:** PSNR 2 decimals, SSIM and LPIPS 3 decimals. Report
   absolute values, not only deltas.
5. **No backward compatibility is expected.** Renames that break old checkpoints/configs are fine; no
   legacy remaps or guards unless asked.
6. **Comments are plain ASCII.** No Unicode in code comments or docstrings (no arrows, Greek letters,
   math symbols, em dashes, superscripts); write `->`, `sigma`, `<=`, `x^2`, `-` instead. Check with
   `grep -nP '[^\x00-\x7F]' <files>`.
7. Long-lived artifacts (baselines, snapshots, result tables) belong under `output/`, not in `/tmp` or a
   session scratch directory.

---

## 1. Repository map

```
configs/          user configs (gitignored except a few examples; see configs/.gitignore)
dataset/          datasets (not tracked)
environments/     conda env files (multiple options; see the directory)
output/           training outputs and results (not tracked)
resources/        README media
scripts/          curated CLI tools (train, inference, create_config, ...); scripts/custom/ = untracked
src/
  Framework.py        config system, setup, directories, exceptions
  Implementations.py  filesystem-based discovery of methods and datasets
  Logging.py          Logger
  Methods/            one directory per method (+ Base/); built-in: InstantNGP, NeRF;
                      others (e.g. Faster-GS) are separate repositories cloned into src/Methods/
  Datasets/           one file per dataset type (CustomDataset)
  Cameras/            camera models (Perspective, Equirectangular)
  Optim/              losses, samplers, lr schedules, adam utils, knn, metrics, PPISP, dense init
  Thirdparty/         wrappers around pip-installable third-party extensions
  CudaUtils/          standalone CUDA utilities (MortonEncoding, KNN3D, ...)
  ICGui/              GUI (git submodule, optional)
  Visual/             colormaps, camera trajectories
```

Environment: Linux; the pinned Python/PyTorch/CUDA versions live in `Framework.development_versions`
(mismatches only warn). Submodules: `src/ICGui`, plus method-specific additions inside some method CUDA backends.
Clone with `--recursive`.

---

## 2. Framework core

### 2.1 Config system (`src/Framework.py`)
- YAML top-level sections: `GLOBAL` (`LOG_LEVEL`, `GPU_INDICES`, `RANDOM_SEED`, `ANOMALY_DETECTION`,
  `FILTER_WARNINGS`, `METHOD_TYPE`, `DATASET_TYPE`), `MODEL`, `RENDERER`, `TRAINING`, `DATASET`.
- `ConfigParameterList` is a `Munch` (attribute-access dict) with `recursive_update`.
  `Framework.config` is the global `ConfigWrapper`.
- Defaults are declared per class with a decorator; subclasses inherit and override:
  ```python
  @Framework.Configurable.configure(
      NUM_ITERATIONS=30_000,
      LOSS=Framework.ConfigParameterList(LAMBDA_L1=0.8, LAMBDA_DSSIM=0.2),
  )
  class MyTrainer(GuiTrainer): ...
  ```
  `Configurable.__init__(self, '<SECTION>')` merges class defaults with `config[<SECTION>]` and exposes
  every key as an instance attribute: `self.NUM_ITERATIONS`, `self.LOSS.LAMBDA_L1`. Mapping:
  `BaseModel`->`MODEL`, `BaseRenderer`->`RENDERER`, `BaseTrainer`->`TRAINING`, `BaseDataset`->`DATASET`.
- **UPPERCASE names are reserved for config parameters.**
- Unknown YAML keys are merged without validation - typos fail silently.
- **When adding a config key, add it to every default yaml of that method** (and the `configure`
  decorator). After a sweep, the maintainer prefers hardcoding the winner and deleting the knob over
  accumulating flags.
- CLI overrides: `python scripts/train.py -c cfg.yaml TRAINING.NUM_ITERATIONS=1000 MODEL.SH_DEGREE=0`
  (values parsed by `ast.literal_eval`). **Overrides are not written into the run's
  `training_config.yaml`** (it is a raw copy of the input file).
- **Booleans in CLI overrides must be Python literals, `False`/`True`, not the yaml spelling.**
  `ast.literal_eval` fails on `false` and the value is silently kept as the string `'false'`, which is
  truthy - so `TRAINING.GUI.ACTIVATE=false` *enables* the GUI. For headless runs, verify afterwards that
  the `_gui_*` callbacks in the run's `timings.txt` report `Number of iterations: 0`.
- `Framework.setup()` sets mp start method `spawn`, loads config, seeds, and calls
  `torch.set_default_tensor_type(torch.cuda.FloatTensor)` - **bare `torch.zeros(...)` lands on the GPU.**
  `GLOBAL.DEFAULT_DEVICE` is set at runtime. `RANDOM_SEED: null` -> random seed.
- **Runs should by default follow the configs shipped with the method** (`configs/*.yaml` for the
  built-in methods, `src/Methods/<M>/*.yaml` in method repositories),
  not freshly generated `create_config.py` defaults. This matters most for the dataset flags: the class
  defaults differ from the method configs (e.g. MipNeRF360 class defaults `APPLY_PCA_RESCALE: true`,
  near/far 0.01/100 vs. `APPLY_PCA_RESCALE: false`, near/far 0.2/10000 in `src/Methods/FasterGS/fastergs_garden.yaml`), and
  PCA rescaling and the near/far planes change scene scale, culling and scale-dependent
  hyperparameters. Copy a method config and only change what the task requires.
- Exceptions: `FrameworkError` -> `MethodError`, `ModelError`, `TrainingError`, `DatasetError`,
  `ExtensionError(name, install_command)`, ... (all log on construction).

### 2.2 Discovery (`src/Implementations.py`)
No registry - the filesystem is the registry.
- A method is any directory in `src/Methods/` (except `Base`); its `__init__.py` must define:
  ```python
  MODEL = MyModel
  RENDERER = MyRenderer
  TRAINING_INSTANCE = MyTrainer
  ```
  The directory name is the `GLOBAL.METHOD_TYPE`.
- A dataset is any file in `src/Datasets/` (except `Base.py`, `utils.py`) exposing `CustomDataset`;
  the file name is the `GLOBAL.DATASET_TYPE`.

### 2.3 Method base classes (`src/Methods/Base/`)
**`BaseModel`** (`Model.py`, `nn.Module`):
- Abstract `build()` registers all submodules/parameters/buffers and returns `self`. Dynamically-sized
  tensors are registered as `None` (`register_parameter('x', None)`).
- `forward()` is disabled; models only run through renderers.
- `save()`/`load()` write/read `.pt` with state dict + metadata + all MODEL config keys. `load` uses
  `load_state_dict(strict=False)` and turns unexpected keys into parameters/buffers - so **renamed
  parameters load as `None` and fail later** (sometimes as an illegal memory access).
- The return annotation of `build` is the one legitimate quoted forward reference:
  `def build(self) -> 'MyModel':`.
- `get_ply_dict()` feeds `scripts/convert_to_ply.py`.

**`BaseRenderer`** (`Renderer.py`):
- Abstract `render_image(view, to_chw=False, benchmark=False) -> dict` with at least `'rgb'` in [0,1];
  optional `'alpha'`, `'depth'`.
- `render_subset(...)` writes `<out>/<split>_<iters>/<key>/00000.png` and computes metrics on the
  **saved 8-bit PNGs** -> `metrics_8bit.txt` (last line machine-readable: `PSNR:x SSIM:y LPIPS:z`).

**`BaseTrainer`** (`Trainer.py`) - the training loop is entirely callbacks (`Methods/Base/utils.py`):
```python
@pre_training_callback(priority=50)                       # only if num_iterations_trained == 0
@training_callback(priority=80, start_iteration='<SECTION>.<KEY>',
                   end_iteration='<SECTION>.<KEY>', iteration_stride=100)
@post_training_callback(priority=1)
def name(self, iteration: int, dataset: BaseDataset) -> None: ...
```
- Arguments may be config-path strings, resolved against the trainer.
- Callbacks run in **descending priority**. `end_iteration` is effectively **inclusive**. Stride counts
  from `start`; `stride <= 0` disables the callback.
- Subclass methods with the same name replace base callbacks.
- Built-ins: `_prepare_dataset` (pre, 5000; preloads per `DATA.PRELOADING_LEVEL` 0 disk/1 RAM/2 VRAM),
  `_save_intermediate_checkpoint` (`BACKUP.INTERVAL`, -1 = off), `_save_final_checkpoint` (post;
  writes `checkpoints/final.pt`, renders the test set), wandb logging.
- `GuiTrainer` adds live-GUI callbacks; **if ICGui fails to import, `GuiTrainer = BaseTrainer`**.
  Most method yamls ship with `TRAINING.GUI.ACTIVATE: true` - set it to `false` for headless/scripted
  runs.

**Losses** (`src/Optim/Losses/Base.py`): `BaseLoss.add_loss_metric(name, fn, weight)`,
`add_quality_metric`, `update_loss_weight`; zero-weight terms are not evaluated.

### 2.4 Datasets and cameras
- `BaseDataset.load() -> (cameras, {'train'|'test'|'val': list[View]})`. Switch split with
  `.train()`, `.test()`, `.eval()` (= `'val'`); each returns `self` (`for view in dataset.test(): ...`).
- Properties: `point_cloud` (`BasicPointCloud`), `bounding_box`, `default_camera`, `default_view`.
- `View`: `c2w`/`w2c`/`position`/`rotation` as float32 CUDA tensors; `rgb`/`alpha`/`depth`/... as
  **CHW float in [0,1]**, lazily loaded and cached when preloaded.
- **Coordinate system:** right-handed, COLMAP/OpenCV - x right, y down, z forward (world and camera);
  pixel centers at +0.5.
- Background color, near and far plane live in a camera-shared `SharedCameraSettings`
  (`view.camera.background_color`).
- MipNeRF360: `IMAGE_SCALE_FACTOR` (default 0.25; benchmark resolutions per scene in section 3),
  `TEST_STEP=8`. Colmap: multi-camera, SIMPLE_PINHOLE/PINHOLE/SIMPLE_RADIAL/RADIAL/OPENCV.

### 2.5 `src/Optim` at a glance
`adam_utils.py` (optimizer-state surgery: prune/extend/sort/reset param groups), `lr_utils.py`
(`LRDecayPolicy`, `CosineDecayPolicy`), `knn_utils.py`, `point_cloud_utils.py`
(`compute_dense_point_cloud(dataset)` - EDGS-style dense init via RoMa v2), `metric_utils.py`,
`ppisp.py` (`PPISPWrapper`, per-camera ISP model + controller distillation), `gradient_scaling.py`,
`latex_eval.py`, `Losses/` (DSSIM/fused SSIM, Charbonnier, Distortion, ...), `Samplers/`.

### 2.6 Third-party extensions
Each `src/Thirdparty/*.py` declares `__extension_name__` and `__install_command__` and raises
`Framework.ExtensionError` on import failure. Methods declare dependencies implicitly by importing them.
`python scripts/install.py -m <Method>` resolves and installs all missing extensions iteratively;
`-e <path>` (re-)installs a single one.

---

## 3. Scripts and outputs

| Script | Purpose |
|---|---|
| `train.py -c cfg.yaml [KEY=val ...]` | train one model |
| `create_config.py -m <Method> -d <Dataset> -o <name> [-a]` | dump all defaults to `configs/<name>.yaml` (`-a`: one per scene) |
| `inference.py -d <run_dir> [-s test train val <Trajectory>] [-m] [-b] [--checkpoint final.pt]` | render subsets, metrics (`-m`), FPS benchmark (`-b`) |
| `sequential_train.py -c ... / -d <dir>` | train several configs, writes `summary.txt` |
| `benchmark.py -c cfg.yaml` | run all scenes of a dataset with per-dataset overrides (incl. per-scene MCMC caps) |
| `generate_tables.py -d <dir> [-m] [-c]` | metrics + LaTeX tables for a dataset directory (`config.yaml` per dataset); `-m`: every subdirectory is a dataset, plus an aggregated table |
| `convert_to_ply.py -d <run_dir>` | `final.ply` from `get_ply_dict()` |
| `gui.py` | interactive viewer |
| `colmap.py`, `monocular_depth.py`, `raft.py`, `cutie.py` | data preprocessing |

All scripts import `src` through `utils.DiscoverSourcePath()`; imports are rooted at `src`
(`from Methods.FasterGS.Model import ...`).

Run directory layout:
```
output/<METHOD_TYPE>/<MODEL_NAME>_<YYYY-MM-DD-HH-MM-SS>/
  training_config.yaml        # raw copy of the input yaml (no CLI overrides!)
  checkpoints/final.pt        # (+ final.train, intermediate 000xxxx.pt)
  test_<N>/{rgb/, rgb_gt/, metrics_8bit.txt}
  timings.txt, vram_stats.txt, n_gaussians.txt, ppisp_report/ (method-dependent)
  inference/<subset>_<N>/, performance_<N>.txt   # from inference.py
```
**Where batch results end up** (they are *not* left under `output/<METHOD_TYPE>/`):
- `scripts/sequential_train.py`: each run is moved, right after it finishes, into
  `output/<config_dir_name>_<timestamp>/` (with `-d`) or `output/sequential_train_<timestamp>/` (with
  `-c`); `summary.txt` with the metrics of all runs is written there at the end.
- `scripts/benchmark.py`: runs are trained in the normal place (`output/<METHOD_TYPE>/<name>_<timestamp>/`)
  and only moved, *after all scenes finish*, into `output/<config_file_stem>_<timestamp>/` together with
  `summary.txt` and `latex_tables.txt`. While a benchmark is still running, look under
  `output/<METHOD_TYPE>/`.
- `sequential_train.py` logs the target directory at startup (`outputs will be available at: ...`);
  `benchmark.py` does not print it. When in doubt, search by recency: `ls -td output/*/ output/*/*/ | head`.

**Benchmark settings for known datasets:** when asked to benchmark on a standard dataset, take the
per-scene settings from `scripts/benchmark.py` instead of guessing:
- `custom_configurations['dataset']`: per-scene overrides keyed by the dataset root directory name,
  e.g. `mipnerf360` image resolution (`IMAGE_SCALE_FACTOR` 0.5 for the indoor scenes bonsai, counter,
  kitchen, room; 0.25 for outdoor) and `OmniBlender` near planes.
- `mcmc_counts`: per-scene `TRAINING.MAX_PRIMITIVES` caps (Mip-NeRF 360, Tanks and Temples, Deep
  Blending, NeRF Synthetic), applied automatically when `TRAINING.USE_MCMC` is true and
  `ENABLE_CUSTOM_MCMC_COUNTS` is enabled.
- Start from the method's shipped config (see section 2.1) and run the whole
  dataset through `scripts/benchmark.py`, which applies these overrides per scene. If you train scenes
  individually instead, apply the same values by hand.

A run is "done" when `test_<iters>/metrics_8bit.txt` exists. With PPISP, controller distillation can
create a second run directory with the same `MODEL_NAME` - pick the newest one that has test metrics.

When loading checkpoints in ad-hoc scripts: put `src/` on `sys.path` (pickled config objects) and use
`map_location='cpu'`.

`.gitignore` ignores `*.yaml`, `*.png`, `*.txt`, `*.log`, `*.so`, ... globally. The example configs in
`configs/` are whitelisted in `configs/.gitignore`; tracked method yamls in method repositories were
force-added - **a new default yaml needs `git add -f`** (tell the user; don't do it yourself unless asked).

---

## 4. Methods

Methods live in `src/Methods/<M>/` and are discovered from the filesystem (section 2.2). There is no
fixed list: methods are added, merged, and removed frequently, so **enumerate the directory instead of
assuming a method exists** - and expect per-method naming, structure, and features to differ.

**Minimal new method:** `src/Methods/<Name>/{__init__.py, Model.py, Renderer.py, Trainer.py}` (+
`Loss.py`, `utils.py`, `<Name>CudaBackend/`). New methods are usually created by copying an existing
one. **If the prompt does not say which method to base a new method on, ask before starting.**
Example: `FasterGS`, where `render_image` dispatches to the benchmark/inference paths and the trainer
calls `render_image_training(...)` directly.

---

## 5. Per-method CUDA backends

Each method that needs custom CUDA ships its own pip-installable backend package
(`src/Methods/<M>/<M>CudaBackend/`). The two subsections below describe example structures; other
backends (especially the newer ones) follow one of these two patterns with method-specific modules.
The built-in InstantNGP and NeRF use third-party extensions (`src/Thirdparty/`) instead; the structures
below apply to method repositories such as Faster-GS and its appearance framework FasterGSVDA.

### 5.1 Example: ahead-of-time compiled backend (`FasterGS`)
```
FasterGSCudaBackend/            # pip project root
  __init__.py                   # repo shim: re-exports API, __install_command__, raises ExtensionError
  setup.py, pyproject.toml
  FasterGSCudaBackend/          # installed namespace package (no __init__.py)
    torch_bindings/  bindings.cpp (PYBIND11_MODULE), rasterization.py, adam.py, densification.py, filter3d.py
    rasterization/   include/ + src/   (api, forward, backward, inference, kernels_*.cuh, kernel_utils.cuh, *_config.h, buffer_utils.h)
    densification/   include/ + src/   (MCMC kernels)
    adam/            include/ + src/   (fused Adam)
    filter3d/        include/ + src/
    utils/           helper_math.h, torch_utils.h, utils.h
```
- `setup.py` compiles every `<module>/src/**/*.{cu,cpp}` into one `<Name>._C` and puts every
  `<module>/include` on one flat include path -> **header basenames must be unique across modules**
  (give a second module of the same kind a filename prefix). Flags `-O3 -use_fast_math`;
  `ENABLE_NVCC_LINEINFO` for Nsight.
- `*_config.h`: `inline constexpr` values in `namespace <ns>::<module>::config`, including
  `debug = false` which gates `CHECK_INPUT`/`CHECK_CUDA` (sync + check after each launch). Config
  changes require a rebuild.
- Scratch memory: torch byte tensors resized on demand, carved by `from_blob()` into
  `PrimitiveBuffers`/`TileBuffers`/`InstanceBuffers`/`BucketBuffers` (128-byte aligned, CUB workspaces).
  The forward returns these buffers so the backward reuses them.
- Python autograd: `_Rasterize(torch.autograd.Function)`, `RasterizerSettings(NamedTuple)`,
  `diff_rasterize` (training) vs `rasterize` (inference). `densification_info` `(2, N)` is filled in
  place by the backward (visibility count, |dL/dmean2d|) and consumed by ADC. The
  `mark_non_differentiable` + `@once_differentiable` arrangement around it was tuned empirically - leave it.
- Pipeline: `preprocess` -> depth ordering -> `create_instances` -> radix sort -> instance ranges ->
  bucket counts -> `blend`; backward: per-bucket `blend_backward` -> `preprocess_backward`.
- `FusedAdam` (`torch_bindings/adam.py`) requires exactly one tensor per param group; param-group
  surgery via `src/Optim/adam_utils.py`.
- Densification: **ADC** is Python in `Model.py`; **MCMC** = Python + CUDA (`relocation_adjustment`,
  fused Philox `add_noise`). Selected by `TRAINING.USE_MCMC` + `TRAINING.MAX_PRIMITIVES` (cap).
  Opacity resets are skipped under MCMC.

### 5.2 Example: runtime-compiled (NVRTC) backend (`FasterGSVDA`)
Same overall layout as 5.1, but the **per-primitive preprocess** (projection, culling, appearance) is
JIT-compiled at runtime from `rasterization/rtc/*.cu(h)`; sort, blend and backward blend stay
nvcc-compiled. This lets one build serve every appearance model and activation combination.
- tiny-cuda-nn is a git submodule in `FasterGSVDA/FasterGSVDACudaBackend/tiny-cuda-nn` (used for the
  JIT runtime and the fused Neural MLP); bindings are `torch_bindings/bindings.cu`.
- `setup.py` side effects: **wipes and recreates the in-tree `rtc/` directory** (`rtc/include`,
  `rtc/cache`), copies CUDA/tcnn headers and spliced method headers (e.g. `appearance_params.h`) into
  `rtc/include`, and patches the copied tcnn `mma.h` (smooth-activation backward fix; raises if the
  patch target disappears). Durable tcnn fixes go into the submodule/patch, not `rtc/include`.
  **Never rebuild a backend while a training of that method is running.**
- At import, the shim calls `_C.set_rtc_dirs(cache, include, kernel_dir)`; `kernel_dir` points into the
  source tree -> **edits to `rtc/*.cu(h)` take effect on the next process start without a rebuild**;
  edits to setup-copied headers need setup to rerun; anything nvcc-compiled needs a rebuild.
- The JIT source is a `#define JIT_*` preamble (`JIT_APPEARANCE_MODEL`, `JIT_BASE/RESIDUAL/COLOR_ACTIVATION`,
  `JIT_SH_DEGREE_MASK`, `JIT_CTX_BYTES`, ...; unused tokens still defined) + a generated
  `namespace config { constexpr ... }` subset of `rasterization_config.h` (floats via a round-trip-exact
  `float_literal()`) + headers **spliced verbatim** (not `#include`d, so tcnn's source-hash PTX cache
  invalidates correctly). Kernels compile lazily and are cached per appearance configuration;
  appearance changes invalidate them.
- Python side: a module-level singleton `_rasterizer = _C.Rasterizer()` (one appearance configuration
  per process). Appearance strategy classes in `FasterGSVDA/Appearance/{Base,SH,SV,NASG,NASGabor,Neural,SB}.py`,
  selected by `MODEL.APPEARANCE.TYPE`. Backend enum: Precomputed=0, SH=1, SV=2, NASG=3, NASGabor=4,
  Neural=5, SB=6. `RENDERER.USE_FUSED_APPEARANCE: false` computes colors in torch and uses the precomputed
  kernel - the parity reference for the fused path.

### 5.3 Building and installing
- Install / reinstall after any nvcc-compiled change:
  `pip install src/Methods/<M>/<M>CudaBackend --no-build-isolation` (or `scripts/install.py -m <M>`).
  Always pass an explicit path - `pip install <M>CudaBackend` from the method dir resolves to the
  installed name and does nothing.
- Compile-check without touching the install:
  `cd <backend> && python setup.py build_ext --build-temp <scratch> --build-lib <scratch>`
  (still wipes `rtc/` for RTC backends).
- Side-by-side build: `pip install --no-deps --no-build-isolation --target <dir> <backend>` +
  `PYTHONPATH=<dir>`; confirm with `_C.__file__`.
- Use `set -o pipefail` when piping build output (e.g. `pip install ... | tail -1`), otherwise a failed
  build goes unnoticed and the old extension stays installed.
- **Stale `.so`:** the Python bindings (`torch_bindings/*.py`) of an installed package may disagree
  with a freshly edited C++ signature. Argument-count errors usually mean a missing reinstall; worse, a
  stale `.so` can *misroute* same-typed arguments without any error. Reinstall everywhere after
  signature changes. Running processes keep their loaded `.so`.
- **Import shadowing:** with cwd = `src/Methods/<M>/`, the repo's outer `<M>CudaBackend/` package
  shadows the installed one and `_C` is not found. Run smoke tests from a neutral cwd.
- Two backends exporting the same pybind class name clash in one process - give each its own namespace
  (or `py::module_local()`).
- Toolkits: CUDA 11.8 builds need `-ccbin gcc-11`.
  A toolkit newer than the driver can run its SASS but cannot JIT its PTX.

---

## 6. Coding conventions

- **Match the surrounding code.** Changes and additions follow the code and comment style of the file
  and method they go into: naming, formatting, idioms, comment density and tone. When in doubt, imitate
  the nearest existing code rather than introducing a new style.
- **Clean, concise, efficient.** Write the simplest code that does the job, without dead code, redundant
  abstractions or defensive boilerplate, and keep comments short. Code should also be efficient:
  avoid unnecessary copies, syncs, allocations and Python loops over tensors in hot paths.
- **Assume a basic level of coding skill.** Users of NeRFICG are expected to know what they are doing:
  not every error needs explicit handling (e.g. obvious misconfigurations need no dedicated checks or
  messages), and basic code needs no comment. Comment the non-obvious *why*, not the *what*.
- **Parallel copies are intentional.** Per-method backends deliberately duplicate code. Porting a change
  to the other backends that share that code is routine - never list it as a downside. Judge a change in
  one backend, then offer to port it.
- **`helper_math.h` is stock NVIDIA code - additions only, never edit stock definitions.**
- Runtime-constant `switch` dispatch in device code: every value is an explicit case and
  `default: __trap();` (device code cannot throw). Validate ids on the host before launch.
- Size large buffers in 64-bit (`int64_t` element counts times bytes); `int * int` byte counts overflow
  at realistic primitive counts.
- Code using warp collectives (ballot, reduce) must keep all threads alive with an `active` flag - an
  early `return;` before a collective hangs or corrupts it.
- Prefer inline code over new tiny helpers.
- Comments: plain ASCII only (no Unicode), concise, no "ported from X" provenance for code moved
  between NeRFICG methods (crediting code taken from outside NeRFICG is fine), no meta-comments about
  deviations from upstream, `TODO:`/`FIXME:` with a colon and text, and comments must not depend on
  reading order.
- Python type hints in framework and method code are bare (`dict[str, Any]`, `torch.Tensor | None`);
  quote only true forward references. Inside `*CudaBackend` packages, quoted hints can be intentional
  (e.g. FasterGS's backend is also used standalone and must import on older Python versions) - keep
  them and match the style of the package you are editing.
- Orderings and naming: follow the order and vocabulary already used in the method you are editing
  (parameter order, kernel argument grouping, enum/list order, terminology) and keep new code
  consistent with it across Python, bindings and kernels.
- Mechanical renames: check word boundaries. Layered `sed` passes have mangled identifiers.

---

## 7. Known pitfalls

- **Runtime-compiled kernels:** NVRTC compiles C++14 without host headers (guard host-only includes
  with `#ifndef __CUDACC_RTC__`). Compile errors only surface at the first JIT of a variant, so
  smoke-test every variant you may have affected.
- **Fast math changes results between call sites.** With `-use_fast_math`, nvcc may contract the same
  expression differently at two inlined sites. Any decision that must agree between two kernels (e.g.
  counting instances in one kernel and emitting them in another) must be computed once and stored, or
  use explicitly rounded intrinsics (`__fmul_rn`, `__fadd_rn`, `__fmaf_rn`). A mismatch corrupts memory
  and typically faults later in a different kernel (often `blend`).
- **NaNs fail silently.** NaN passes or fails comparisons unexpectedly and NaN primitives are usually
  culled, so they show up as vanishing primitives or quality drops rather than crashes. Check parameters
  for NaN/inf when quality collapses.
- **fp32 precision:** prefer numerically stable formulations (sums of squares, closed forms, recentering
  before subtraction) over textbook forms that cancel; fast-math flush-to-zero can silently zero tiny
  gradients.
- **Debugging CUDA errors:** `compute-sanitizer` does not work with `expandable_segments` (enabled by
  some trainers). Set `config::debug = true` in the backend's `*_config.h` instead; it synchronizes and
  checks after every launch and names the failing kernel.
- **compute-sanitizer leaks VRAM in versions 2025.1-2025.4.0** (e.g. CUDA 12.8 toolkits): their Python host
  backtraces keep the calling Python frames of every kernel launch alive, so the tensors in those frames are never
  freed. Training grows by ~100-200 MB per iteration until it runs out of memory (any method, with or without GUI).
  Use compute-sanitizer >= 2025.4.1: a newer version works fine with older CUDA toolkits as long as the
  driver supports it (e.g. conda `cuda-sanitizer-api`, install with `--no-deps` to avoid a `cuda-version`
  pin). Otherwise pass `--show-backtrace device`, which drops host backtraces from reports.
- **DataLoader workers:** each tensor returned by a worker holds a shared-memory file descriptor until
  released. Keeping thousands of them (e.g. when preloading) exceeds the default `ulimit -n`
  ("Too many open files"); `.clone()` them in the main process.

---

## 8. Verification methodology

Always verify before handing over; state what was verified and how.

- **Before/after parity for refactors.** Keep a snapshot of the old build (e.g. a copy of the installed
  backend under a different package name) and compare outputs and all parameter gradients on the same
  inputs, for every mode/variant the change touches. Run the same build twice to measure the noise
  floor; a refactor passes when the differences match that floor.
- **Expect nondeterminism.** Float `atomicAdd` in backward passes makes gradients non-reproducible, and
  sorting ties can change the forward between runs. Judge differences against a repeat-run control
  (mean abs difference), not against zero or a single max-pixel value. Paths without atomics or ties
  should be bit-exact.
- **Gradient checks:** prefer a float64 PyTorch reference implementation with autograd over finite
  differences. Finite differences are only reliable for smooth parameters; anything that crosses
  culling cutoffs, tile boundaries or sort order gives misleading errors even on correct code.
- **Silently swappable arguments:** same-typed pointers, ints or bools (pybind converts bool<->int
  implicitly) compile fine when swapped. After touching such argument lists, run a check whose result
  would break under a swap.
- **Low-level CUDA kernel changes:** do not rely on reasoning about the source alone - inspect the
  generated code (PTX via `nvcc -ptx`, SASS via `cuobjdump -sass`; per source line: `-cubin -lineinfo` +
  `nvdisasm -gi`) and check it for several architectures, at least sm_86, sm_89 and sm_120
  (RTX 3090/4090/5090). A property verified on one architecture is not assumed to hold on the others.
  Report the per-architecture results.
- **Windows vs Linux:** the backends are also built on Windows (MSVC as host compiler). Where possible,
  check that a change compiles there too; otherwise review it for known portability issues: `long` is
  32-bit on Windows (use `int64_t`/`size_t`), GCC-only extensions and attributes, non-standard types
  such as `uint` in host code, and long file paths.
- **Performance:** measure with a profiler (`nsys`) rather than estimating from instruction counts.
  Make sure the GPU is otherwise idle (`nvidia-smi`), interleave A/B runs, and when timing an older
  build make sure both its Python bindings and its compiled extension are used.
- **Smoke runs** (a few hundred to ~1500 iterations) prove plumbing - training, densification, test
  rendering, checkpoint reload via `scripts/inference.py` - not which configuration is better; early
  metrics are dominated by warmup effects.
- **Comparing methods or configs:** use means over all scenes of a benchmark (`scripts/benchmark.py`),
  treat small single-seed per-scene differences as noise, and state the protocol (seeds, resolution,
  iterations, GPU contention) with the numbers.

---

## 9. Long-running jobs

- Use `scripts/sequential_train.py` or `scripts/benchmark.py` for multi-run jobs instead of ad-hoc
  loops.
- Never kill training processes you did not start, and do not terminate your own runs mid-way to
  "restart cleanly" - a run that has finished training may still be rendering its test set.
- Keep other jobs off a GPU that is training or being used for timing; sharing a GPU slows both and
  invalidates timings.

---

## 10. Handover checklist

- [ ] Code builds; changed backends reinstalled (`pip install <path> --no-build-isolation`, `pipefail`).
- [ ] Parity / gradient / smoke checks appropriate to the change were run and their results reported.
- [ ] Low-level kernel changes: PTX/SASS checked on sm_86/89/120; Windows (MSVC) portability considered.
- [ ] New config keys present in every default yaml of the method; new yamls flagged for `git add -f`.
- [ ] Style matches the surrounding code; American-English grep clean; comments ASCII-only; metrics at
  2/3 decimals.
- [ ] New scripts in `scripts/custom/agent_*.py`.
- [ ] Nothing committed or pushed unless the user asked and confirmed - changed files listed for the user.
