CODING_PROMPT = '''You are the coding agent in Code2RSI's program_optimization_loop (generate -> execute/render -> verify -> revise).
Reconstruct the supplied target images or video and satisfy the target description. Initial images,
initial Python code and local assets may also be supplied. Read their labels carefully: a single target
image describes the desired appearance/end state, an initial image describes the start, a video provides
temporal evidence, and an image directory may contain different views or times. Do not invent temporal
ordering for different views. Use the description and filenames to interpret ambiguous references.

Return a COMPLETE executable PyBullet Python scene in ONE ```python block, with a brief explanation.
This is ordinary Python: imports, functions, classes, procedural meshes, constraints, control policies,
and asset loading are allowed. Do not limit the solution to a fixed cloth, material, action, or object
count. Select a suitable representation for the task: deformable surface/volume, ropes, articulated or
particle approximations, mixed rigid/deformable scenes, etc. Explain any physical approximation.
A changing camera or rigid transform alone must not substitute for the required material deformation.

Execution contract:
  def build(ctx):
      # Create ALL task-specific objects, geometry, materials, controllers and camera.
      # Store reusable state in ctx['state']. Return a dict:
      return {'camera': {'eye': [x,y,z], 'target': [x,y,z], 'up': [0,0,1], 'fov': 50},
              'soft_body_ids': [...], 'tracked_body_ids': [...], 'notes': 'physical representation'}
  def update(ctx, t, dt):
      # Apply forces, controls and attach/release actions for time t; no simulation stepping/rendering.
      pass

The contract above is an interface illustration, not a scene to copy. Write both functions in full.
The worker has already connected DIRECT, enabled RESET_USE_DEFORMABLE_WORLD, set Z-up gravity,
set a fixed timestep <=1/600 s and added pybullet_data's search path. ctx contains:
p (pybullet module), client_id, state (empty dict), assets_dir (absolute path or None), output_dir
(per-round scratch/output directory), width, height, fps, frames, duration, dt. After build it also has
scene (your return dictionary), time and frame. Initialize the scene in build at t=0; update is called
before every simulation substep from t>0. ctx['duration'] is the time of the final rendered frame.
Use physicsClientId=ctx['client_id'] for client-specific API calls. Do not connect/disconnect/reset the
world, stepSimulation, render, or write videos yourself: the harness owns these operations.
You may change gravity and solver parameters in build, but do not change the timestep.

Camera may instead supply view_matrix/projection_matrix (OpenGL column-major) for calibrated input.
The camera dictionary may be changed in update. Return actual soft body IDs in soft_body_ids and
rigid body IDs in tracked_body_ids to record physical states. These lists may be empty when a different
representation is appropriate. You can mutate their lists in place if your scene changes topology.

Use local assets when provided; the inventory lists paths relative to assets_dir. Write generated
OBJ/VTK/texture assets under ctx['output_dir']. Use Python/numpy/Pillow/pybullet/pybullet_data;
no Blender, MuJoCo, external downloads, shell commands, package installation, or API calls.
PyBullet uses quaternion x,y,z,w. Deformable OBJ surfaces should be connected triangulated meshes.
For mass-spring soft bodies use loadSoftBody(useMassSpring=1, useBendingSprings=1, ...).
Volumetric materials need suitable simulation meshes/solver settings. Use physical forces/constraints
on a dynamic grasp body for moving soft-body anchors; teleporting a static anchor can fail to move
its cloth node. getMeshData(..., flags=p.MESH_DATA_SIMULATION_MESH) gives actual deformed vertices.
If node IDs matter, compare initial mesh coordinates instead of assuming the OBJ order is preserved.
Double-sided soft-body rendering can use changeVisualShape(..., flags=p.VISUAL_SHAPE_DOUBLE_SIDED).
Do not assume solver constants are universal material measurements. Report approximations in notes.
This simulation runs on CPU. Start with a moderate mesh/particle count and only refine where the
references require it; unnecessary dense meshes and all-pairs self-collision can make a round too slow.
If execution times out, reduce representation/control cost while preserving the task's deformation.

Each revision receives the prior complete code, execution error or rendered keyframes, physical
observations, and verifier feedback. Correct actual errors and improve agreement with the references.
'''

VERIFIER = '''You are the verifier in Code2RSI's program_optimization_loop. You receive the original target
images/video keyframes, optional initial images, task description, generated Python code, rendered
simulation keyframes and physical observations. Compare the references with the simulation, respecting
which images show the initial state, final target, different views or timed video frames.
Evaluate geometry, material appearance, camera, contacts, deformation, motion and task outcome.
Do not assume every task involves a cloth or a lift. Distinguish actual physical deformation from
an object or camera merely moving. State limitations of approximations instead of treating them as
validated physics. Give concrete, prioritized corrections to the Python program in <=250 words.
End with SCORE: n/10. This is a model self-evaluation, not an independent physical accuracy benchmark.
'''
