# Isaac Sim 统一接入模块

通过一个入口导出 Blender 场景、回放不同 USD 任务，或执行动作轨迹驱动的物理仿真。场景导入和回放按文件路径工作，不依赖案例白名单、模型名称或项目数据集目录。

```bash
python -m isaac_sim --help
```

| 命令 | 输入 | 行为 | Python 环境 |
| --- | --- | --- | --- |
| `export` | 任意 `.blend` 场景 | 导出动画 USD、材质资产及元数据 | Blender / `bpy` |
| `replay` | `.usd` / `.usda` / `.usdc` 或场景目录 | 按 USD 时间码采样并录制，不重新计算物理 | Isaac Sim |
| `simulate` | 单任务 `trace.json` | 通过现有衣物适配器执行 PhysX 仿真 | Isaac Sim |
| `simulate-all` | 任务注册表和一组轨迹 | 为每个任务启动独立仿真进程 | Isaac Sim |

## 环境

物理和渲染代码沿用项目的 Isaac Sim 5.1 接口。使用已安装 Isaac Sim 的 Python，在仓库根目录安装视频依赖：

```bash
python -m pip install -r isaac_sim/requirements.txt
```

`export` 在单独的 Blender/`bpy` 环境中执行，`replay` 和 `simulate` 在 Isaac Sim 环境中执行。两种运行时不在同一个进程启动。查看帮助和加载输入元数据不需要安装模拟器。

## 接入一个新场景

在包含 `bpy` 的 Python 环境中，将场景导出到一个新目录：

```bash
python -m isaac_sim export --blend /path/to/my_task.blend --output data/usd/my_task
```

也可以直接用 Blender 的命令行执行同一导出实现：

```bash
blender --background --python isaac_sim/export_scene.py -- --blend /path/to/my_task.blend --output data/usd/my_task
```

导出目录包含 `scene.usdc`、`manifest.json` 和导出器生成的纹理。保留这些文件的相对路径。导出读取已有动画，包括烘焙结果和求值后的形状变化，并记录源文件哈希；不会保存源 `.blend`。可用 `--name` 指定任务名，用 `--source-model` 记录可选来源。

切换到 Isaac Sim Python 环境回放：

```bash
python -m isaac_sim replay --scene data/usd/my_task --output isaac_sim_results/my_task
```

已有 USD 时，可以跳过 Blender 导出，直接传入文件：

```bash
python -m isaac_sim replay --scene /path/to/scene.usda --output isaac_sim_results/my_task --camera /World/Camera --start 0 --end 120
```

输入场景需要有相机；默认使用第一个 USD 相机，`--camera` 可指定 prim 路径。`--lighting studio` 添加公共补光，`--lighting source` 保留源场景灯光。`--width`、`--height` 设置输出分辨率，需为正偶数。

旁边有 `manifest.json` 时，优先使用其中的 `fps`、`frame_start`、`frame_end`；缺省时读取 USD stage 元数据。`--fps`、`--start`、`--end` 可覆盖这些值。帧范围包含首尾，按整数 USD 时间码逐帧采样，使用 `timeCodesPerSecond` 换算时间；`--fps` 设置视频播放速率。

每次使用新输出目录。输出为 `isaac_imported_replay.mp4` 和 `render_manifest.json`，后者记录源场景、采样范围、相机和渲染适配。失败时写入 `failure.json`，未完成的视频不会发布为最终 MP4。

## 批量接入任务

把不同任务放在同一输入目录下：

```text
data/usd/
  task_a/
    scene.usdc
    manifest.json
  task_b/
    scene.usda
```

```bash
python -m isaac_sim replay --input data/usd --output isaac_sim_results/batch
python -m isaac_sim replay --input data/usd --case task_a --case task_b --output isaac_sim_results/selected
```

不指定 `--case` 时自动发现任务目录。指定时直接访问所选目录，也适用于不能枚举目录的挂载。任务目录默认包含唯一的 `scene.usdc`、`scene.usda` 或 `scene.usd`；文件名不同时，用可选的 `manifest.json` 指定相对路径：

```json
{
  "case": "my_task",
  "scene": "assets/animation.usda",
  "fps": 30,
  "frame_start": 0,
  "frame_end": 120
}
```

批量输出位于 `<output>/<任务目录名>/`。

## 动作轨迹与物理仿真

当前内置物理适配器支持桌面衣物任务：读取 Y-up、米制轨迹，将双手腕动作转换到 Z-up 场景，并驱动 PhysX 可变形衣物。

```bash
python -m isaac_sim simulate --task fold_left_sleeve --trace physical_results/gpt6_astra_final/fold_left_sleeve/trace.json --out isaac_results/single
python -m isaac_sim simulate-all --method gpt6_astra_final --out isaac_results/batch
```

这条流程还需要 `tasks/atomic/fold_cloth_atomic.json` 和所选 `trace.json`。批量输入默认在 `physical_results/<method>/`，可用 `--results-root` 改变根目录。衣物物理参数、抓取策略与历史输出格式保持兼容。

新增有场景动画的任务直接使用 `export` / `replay`。新增需要重新计算物理的任务，需要实现 `runner.py` 中的 `ReplayBackend` 接口，并提供对应的输入加载和场景/动作适配器；现有 `contract.py` 的衣物轨迹校验及 `backend.py` 的衣物场景不会自动适用于其他对象。`runner.replay` 负责执行和记录，适配器负责解释动作和提供物理观测。

## 代码结构

| 层次 | 文件 | 职责 |
| --- | --- | --- |
| 统一入口 | `__main__.py` | 分发四种命令，延迟加载运行时 |
| 场景输入 | `scene.py` | USD 输入发现、元数据和播放时间 |
| 导出 | `export_scene.py` | 通用 Blender → USD |
| 场景回放 | `replay_scene.py` | USD 加载、相机选择、动画采样和记录 |
| 公共运行能力 | `runtime.py`、`video.py` | Kit 启动、RGB 捕获、灯光及 MP4 写入 |
| 动作执行 | `runner.py` | 后端接口、动作循环和结果保存 |
| 衣物适配 | `contract.py`、`backend.py`、`geometry.py`、`garment.py` | 衣物输入校验、场景、网格和 PhysX 抓取 |
| 衣物命令 | `run.py`、`run_all.py` | 单任务和任务注册表批量执行 |

历史入口 `python -m isaac_sim.run`、`python -m isaac_sim.run_all` 继续可用。`tools/isaac_sim/import_4d_astra.py` 和 `render_imported_cases.py` 保留原数据集目录与默认案例选择，内部调用这里的公共实现。

## GitHub 源码范围与验证

通用场景导出和回放只需要整个 `isaac_sim/` 目录，不依赖 `physical/`、`physical_results/` 或 `tools/`。运行时仍需提供场景资产并安装相应软件。

独立发布的本目录包含通用接入框架。衣物演示额外需要任务注册表和一套示例轨迹；完整开发项目中的辅助分析工具位于 `tools/isaac_sim/`，可选服务器启动脚本为 `scripts/isaac_sim/server_run.sh`。这些外部目录不包含在本目录的独立发布中。生成视频、运行日志和场景资产单独存放。

```bash
python -m unittest discover -s isaac_sim/tests -v
```

`test_scene_pipeline.py` 使用临时场景和模拟运行时覆盖输入发现、任意任务名、导出/回放契约、时间采样、旧输入格式与失败清理。完整历史衣物测试还会读取项目轨迹及 `physical/backend/garment.py`；仅测试独立场景接入可运行：

```bash
python -m unittest discover -s isaac_sim/tests -p test_scene_pipeline.py -v
```

离线测试不启动 RTX 或 PhysX。真实画面和物理行为需在目标 Isaac Sim 环境验证。完整开发项目中的 `docs/isaac_sim/` 保存历史服务器记录与衣物诊断说明。
