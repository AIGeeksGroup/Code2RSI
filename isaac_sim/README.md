# Isaac Sim

将 Blender 场景导出为 USD，在 Isaac Sim 中回放并录制视频。也支持通过动作轨迹运行衣物物理仿真。

## 安装依赖

在 Isaac Sim 的 Python 环境中安装视频依赖：

```bash
python -m pip install -r isaac_sim/requirements.txt
```

Blender 场景导出使用 Blender 自带的 Python 或安装了 `bpy` 的环境；回放和仿真使用 Isaac Sim 的 Python。

## 导出和回放

在仓库根目录执行。先导出 Blender 场景：

```bash
python -m isaac_sim export --blend /path/to/my_task.blend --output data/usd/my_task
```

也可以使用 Blender 命令行：

```bash
blender --background --python isaac_sim/export_scene.py -- --blend /path/to/my_task.blend --output data/usd/my_task
```

输出包含 `scene.usdc`、`manifest.json` 和纹理文件。移动时保持目录结构。导出使用场景已有的动画和烘焙结果，源 `.blend` 文件不变。

在 Isaac Sim 环境中回放：

```bash
python -m isaac_sim replay --scene data/usd/my_task --output isaac_sim_results/my_task
```

已有 USD 文件可以直接加载：

```bash
python -m isaac_sim replay --scene /path/to/scene.usda --output isaac_sim_results/my_task
```

回放按 USD 时间码读取已有动画，不重新计算物理。输出视频为 `isaac_imported_replay.mp4`，渲染设置记录在 `render_manifest.json`。每次运行使用新的输出目录。

常用参数：

| 参数 | 说明 |
| --- | --- |
| `--camera /World/Camera` | 指定相机路径，默认使用场景中的第一个相机 |
| `--start 0 --end 120` | 指定首尾 USD 时间码，包含两端 |
| `--fps 30` | 设置视频播放速率 |
| `--width 1280 --height 720` | 输出分辨率，宽高需为正偶数 |
| `--lighting source` | 使用原场景灯光，默认 `studio` 会添加补光 |
| `--gui` | 显示窗口 |

场景需要包含相机。帧范围和帧率优先读取 `manifest.json`，没有时读取 USD 元数据，也可以通过参数指定。

## 批量回放

每个任务放在一个子目录中：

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
```

默认加载所有任务。用 `--case` 选择任务，可以重复指定：

```bash
python -m isaac_sim replay --input data/usd --case task_a --case task_b --output isaac_sim_results/selected
```

结果保存在 `<output>/<任务目录名>/`。场景默认命名为 `scene.usdc`、`scene.usda` 或 `scene.usd`。使用其他名称时，在 `manifest.json` 中写明相对路径：

```json
{
  "case": "my_task",
  "scene": "assets/animation.usda",
  "fps": 30,
  "frame_start": 0,
  "frame_end": 120
}
```

## 物理仿真

内置的衣物任务读取双手腕动作轨迹，在 PhysX 中驱动可变形衣物。输入轨迹使用米制、Y-up 坐标，仿真场景使用 Z-up。

```bash
python -m isaac_sim simulate --task fold_left_sleeve --trace physical_results/gpt6_astra_final/fold_left_sleeve/trace.json --out isaac_results/single
python -m isaac_sim simulate-all --method gpt6_astra_final --out isaac_results/batch
```

运行需要额外提供 `tasks/atomic/fold_cloth_atomic.json` 和任务的 `trace.json`。批量轨迹默认位于 `physical_results/<method>/`，可通过 `--results-root` 指定其他目录。这些任务数据不包含在本文件夹中。

其他物理任务需要实现 `runner.py` 中的 `ReplayBackend` 接口，并编写对应的输入加载、场景和动作处理代码。已有场景动画可以直接使用 `export` 和 `replay`。

## 文件

| 文件 | 用途 |
| --- | --- |
| `__main__.py` | 命令入口 |
| `export_scene.py` | Blender 转 USD |
| `scene.py` | 场景文件、元数据和播放时间 |
| `replay_scene.py` | USD 回放与录制 |
| `runtime.py` | 启动 Isaac Sim |
| `video.py` | 相机捕获、灯光和视频编码 |
| `runner.py` | 动作执行和结果记录 |
| `contract.py` | 衣物任务轨迹格式与坐标转换 |
| `backend.py`、`geometry.py`、`garment.py` | 衣物场景、网格和抓取 |
| `run.py`、`run_all.py` | 单任务和批量物理仿真 |

各命令的完整参数可通过 `python -m isaac_sim <命令> --help` 查看。

## 测试

场景导出和回放的离线测试：

```bash
python -m unittest discover -s isaac_sim/tests -p test_scene_pipeline.py -v
```

其余衣物测试依赖完整开发项目中的轨迹、辅助工具和 PyBullet 网格代码。离线测试不启动渲染器或物理引擎，实际运行效果需在 Isaac Sim 中检查。
