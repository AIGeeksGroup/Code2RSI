# Code2RSI: Towards Recursive Self-Improvement for Real-to-Sim Code World Models

This is the official repository for the paper:

> Code2RSI: Towards Recursive Self-Improvement for Real-to-Sim Code World Models
>
> [Jingyu Hu](https://scholar.google.com/citations?user=XLtLn9wAAAAJ)<sup>1*</sup>, [Haoxuan Cao](https://github.com/chieruuu)<sup>2*</sup>, [Zeyu Zhang](https://steve-zeyu-zhang.github.io/)<sup>2*†</sup>, [Mingju Gao](https://scholar.google.com/citations?user=PMuXXWQAAAAJ)<sup>2</sup>, and [Hao Tang](https://ha0tang.github.io/)<sup>2‡</sup>
>
> <sup>1</sup>University of Bristol &nbsp; <sup>2</sup>School of Computer Science, Peking University
>
> <sup>*</sup>Equal contribution. <sup>†</sup>Project lead. <sup>‡</sup>Corresponding author.
>
> ### [Paper](https://arxiv.org/abs/2611.40749) | [Website](https://aigeeksgroup.github.io/Code2RSI/)

## 🎥 Code2RSI

[![Watch the Code2RSI promotional video](assets/code2rsi/code2rsi-promo-poster.jpg)](https://aigeeksgroup.github.io/Code2RSI/#abstract)

[▶ Watch video](https://aigeeksgroup.github.io/Code2RSI/#abstract) · [Download MP4](https://raw.githubusercontent.com/AIGeeksGroup/Code2RSI/main/assets/code2rsi/code2rsi-promo.mp4)

## ✏️ Citation

If you find our code or paper helpful, please consider starring ⭐ us and citing:

```bibtex
@article{hu2026code2rsi,
  title   = {Code2RSI: Towards Recursive Self-Improvement for Real-to-Sim Code World Models},
  author  = {Hu, Jingyu and Cao, Haoxuan and Zhang, Zeyu and Gao, Mingju and Tang, Hao},
  journal = {arXiv preprint arXiv:2611.40749},
  year    = {2026}
}
```

---

## 🥳Introduction

Code2RSI is a recursive self-improvement framework for Real-to-Sim code world models. A coding agent constructs executable world programs from reference observations or task descriptions. An inner loop repairs each program using execution feedback, while an outer loop improves reusable modeling guidance and harness skills from construction records. The model weights remain fixed throughout this process.

The paper evaluates dynamic scene reconstruction, deformable object reconstruction, and robotic interaction, with extensions to text-conditioned scene generation and task-driven Minecraft construction. Evaluation covers visual reconstruction, task completion, and physical reliability.

![Code2RSI examples of scene reconstruction, deformable objects, robotic interaction, and world generation](assets/code2rsi/teaser.webp)

## 📦Code and resources

| Resource | Location | Use |
| --- | --- | --- |
| Isaac Sim framework | [`isaac_sim/`](isaac_sim/) | Scene export, replay, and physical simulation |

## 🧩Method

![Code2RSI framework: task-specific harnesses, world program revision, and reusable skill updates](assets/code2rsi/framework.png)

The task-specific harness connects the coding agent to an execution backend, observations, and verification feedback. The agent first revises a world program through an inner loop of execution and repair. The outer loop then diagnoses the construction records and proposes updates to reusable modeling guidance and skills, including physical checks. Each candidate harness is evaluated on the same tasks with the same inner-loop budget and retained when its mean score improves. The backbone model, execution backend, and verification procedure remain fixed.

## ⚙️Environment setup



## 📊Evaluation

Selected results with **GPT-6-Astra** are shown below. Higher is better for all reported metrics:

| Method | Dynamic scene IoU | Trajectory DTW score | Deformable object SS | Robotic task completion | Robotic progress score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Harness (w/o RSI) | 0.355 | 0.734 | 2.4 | 0.714 | 0.814 |
| Code2RSI (r = 1) | 0.459 | **0.908** | 4.3 | **0.857** | **0.857** |
| Code2RSI (r = 2) | **0.584** | 0.901 | **4.7** | 0.714 | 0.856 |

Harness (w/o RSI) retains inner-loop program repair while keeping the harness fixed. Comparisons use the same backbone and inner-loop budget. The trajectory score is one minus the normalized DTW distance; SS is a vision-language verifier score for visual and physical consistency. Separate physical diagnostics are reported in the paper.

<!-- TODO: Add evaluation instructions. -->

## 🤖Visualization

**Dynamic scene reconstruction.** Reference frames, the fixed harness, and two rounds of Code2RSI. Green boxes highlight fallen blocks.

![Dynamic scene reconstruction: reference, fixed harness, and Code2RSI across two RSI rounds](assets/code2rsi/dynamic_scene_comparison.png)

**Deformable object reconstruction.** Reference and reconstructed keyframes of a plush toy being lifted.

![Deformable object reconstruction: reference and Code2RSI keyframes](assets/code2rsi/deformable_object_comparison.png)

**Robotic interaction.** A generated control program picks up a cube, places it at the target marker, and releases it.

![Robot manipulation keyframes showing cube pickup, placement, and release](assets/code2rsi/robotic_manipulation.png)

**Visual generation and appearance control.** Balloon puncture sequences from the fixed harness and Code2RSI. The last two rows change the balloon colour in the reference image while keeping the world program fixed.

![Balloon puncture comparison and appearance control with purple and green reference variants](assets/code2rsi/appearance_control.png)

**Minecraft world construction.** Worlds constructed for navigation and chopping tasks. Blue lines show player trajectories; green boxes mark task targets.

![Minecraft navigation and chopping tasks comparing the fixed harness with Code2RSI](assets/code2rsi/minecraft_scene_comparison.png)




## 🫶Acknowledgements

We thank the developers of Blender, OpenUSD, Isaac Sim, and PyBullet for the simulation and rendering tools used in this project. Our experiments also draw on 4DCodeBench, PhysTwin, PhyGenBench, and MineDojo. This project is licensed under the Apache License 2.0. See [LICENCE](LICENCE) for details.
