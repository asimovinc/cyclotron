# OpenHorizon Asimov 1 get-up policy

This directory preserves the public simulation-only Asimov 1 get-up controller from:

- Model repository: https://huggingface.co/openhorizon-labs/asimov1-getup-safefall
- Immutable model revision: `e9f3510d9c6d2f7dde6e4ba194a86a7c926f9679`
- Training source: https://github.com/openhorizon-labs/asimov-v1-policies
- Training source revision recorded by the policy spec: `695ceba93f6a2fb99be03a5854d94bc55f3df1be`
- License: Apache-2.0 (see `LICENSE`)

Preserved file hashes:

- `getup.onnx`: `aa43dfcbae7bdee333c97202b6159642c4c6ad0612ba85b853a7952d6ef6c717`
- `getup_policy_spec.json`: `d14a63107d900b9cfa0bceac6d0e8d0e28fedaa6234fca29c9ef63a03b06137c`
- `run_policy_mujoco.py`: `a9743c6e99eefe26bf667bc305ee9b21a6fa45211d28357c2da5b7527e09bc19`

The policy is not hardware-validated. Cyclotron treats its exact ONNX/spec pair as a simulation reference and requires
independent acceptance evaluation. Do not change controller rate, observation history, default pose, PD gains, motor
model, or collision overlay without producing a new provenance record and evaluation artifact.
