window.MODEL_COMPARISON = [
  {
    "id": "pick_and_place",
    "title": "Case: Pick and place",
    "description": "Pick up the cube, place it at the target marker, and release it.",
    "cards": [
      {
        "model": "Reference",
        "reference": true,
        "success": true,
        "path": "./demo/model-comparison/pick_and_place/reference"
      },
      {
        "model": "GPT-6-Astra",
        "reference": false,
        "success": true,
        "path": "./demo/model-comparison/pick_and_place/astra"
      },
      {
        "model": "GPT-6-Luna",
        "reference": false,
        "success": true,
        "path": "./demo/model-comparison/pick_and_place/luna"
      },
      {
        "model": "DeepSeek-V4-Flash",
        "reference": false,
        "success": false,
        "path": "./demo/model-comparison/pick_and_place/deepseek"
      },
      {
        "model": "GLM-5.3-Flash",
        "reference": false,
        "success": false,
        "path": "./demo/model-comparison/pick_and_place/glm"
      },
      {
        "model": "Qwen3.8-27B",
        "reference": false,
        "success": true,
        "path": "./demo/model-comparison/pick_and_place/qwen"
      }
    ]
  }
];
