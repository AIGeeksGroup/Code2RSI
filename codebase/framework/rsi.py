from framework.cli import dispatch


def optimizer_prompt(base, task, enabled=True):
    if type(enabled) is not bool:
        raise ValueError("physical_check must be boolean")
    if not enabled:
        return base
    focus = {
        "text_scene": "Focus on the generated scene executing in Blender, passing the construction checks, and showing the described motion, contact and deformation visibly on camera.",
        "deformable_object": "Focus on the rendered motion, contact and deformation matching the reference frames over time.",
        "robot": "Focus on collisions during manipulation or navigation, and stability after release.",
        "game_scene": "Focus on the world-state change caused by each action and on motion following the game's rules.",
        "task_driven_game": "Focus on block support and usable spawn space under Minecraft's rules.",
    }
    return base + "\n\n" + focus[task] + "\n" + (
        "Review the supplied code and execution feedback. Add a physical_reflection string "
        "to your proposal: in a few sentences, describe the main issue, its evidence and "
        "a reusable improvement. Distinguish observed behavior from inferences based on "
        "code. If the evidence is inconclusive, say what remains unclear. Use this review "
        "to guide your proposed changes to the retained guidance. Work from the existing "
        "evidence within this session."
    )


def main():
    return dispatch('rsi')

if __name__ == '__main__':
    raise SystemExit(main())
