---
name: gazebo-sim
description: Work on the AquaLens simulation - PX4 SITL + Gazebo Harmonic + BlueROV2 Heavy - adding the forward RGB camera and ground-truth bounding boxes, debris and fog scenarios, grabbing frames with Gazebo Transport in Python, sending them to the ESP32 (contract C3), the SEARCH→DETECT→MARK mission over MAVLink/offboard, the palier-1 replay and the turbidity sweep. Use for anything under simulation/.
---

# Simulation (member C)

The base environment already works in the team (PX4 SITL + Gazebo Harmonic, BlueROV2 Heavy, Portuguese Ledge seabed, underwater fog and light). **Don't rebuild it.** Extend it. First write the one-command launch into `simulation/README.md` (C-04).

## Order (protect the +10)
1. **Palier 1 first** (`replay_mission.py`): test images or video as a lawnmower survey with a kinematic model, using any `Detector` spec → mission CSV + annotated video + coverage map. This alone already earns the bonus.
2. Then palier 2: the live BlueROV2 driven by detections from the real ESP32.

## Camera + ground truth
- Add a `camera` sensor on the BlueROV2 model, pointing forward: 640×640, ~10 Hz, publishing on a Gazebo topic.
- Ground truth: a `boundingbox_camera` sensor with the same pose and intrinsics, and labels on the debris models. Check it exists in your gz-sim version: `gz topic -l` while running. Fallback: project the known 3D debris poses with the camera intrinsics.
- Python grab (Harmonic): `from gz.transport13 import Node` and `from gz.msgs10.image_pb2 import Image`. Subscribe and **keep only the latest frame** (the ESP32 only does 2–5 Hz, so never queue frames).

## Bridge to the detector
`simulation/bridge/mission.py` uses `common.detector.get_detector(spec)`:
- develop with `tflite:artifacts/pico/...` or `esp32:127.0.0.1:3333` (B's mock)
- switch to `esp32:<board#3 ip>:3333` once `fw-final` exists

Encode the frame to JPEG 640×640 at quality 85 (same as the bench). The model is switched with C3 `CMD set_model`.

## Mission over MAVLink (PX4 offboard)
- MAVSDK-Python: `System()`, `await drone.connect(system_address="udpin://0.0.0.0:14540")` (older MAVSDK versions use `udp://:14540`). Arm, set an initial setpoint, then `offboard.start()`. Send `PositionNedYaw` / `VelocityBodyYawspeed` setpoints at ≥ 2 Hz or PX4 drops out of offboard.
- State machine:
  - **SEARCH:** lawnmower waypoints at ≈ 0.2–0.3 m/s.
  - **DETECT:** a detection above the threshold for 2 consecutive frames → slow down, hold position.
  - **MARK:** log the NED position + class + score + frame to the mission CSV, then resume SEARCH.
- Telemetry for the dashboard (pymavlink or MAVSDK): position, attitude, depth, mode, armed state.

## Scenarios and turbidity sweep
- `simulation/scenarios/*.yaml`: fog density, light, debris list and seed, ROV speed. Loading one must be reproducible.
- Sweep: 6 fog levels × the same route × {pico_A, pico_E} → recall per level against the GT boxes (IoU ≥ 0.5) → `experiments/figures/recall_vs_turbidity.png`, with results logged via `common.results`.

## Honesty
Sim renders don't look like the dataset. Report only **relative** results (A vs E, fog trend) and mission success. Never mix them with test-set metrics or present them as real footage.

## Performance on the demo PC
Camera at ~10 Hz, shadows off, and run Gazebo headless (`-s`) with the dashboard showing the stream if the GUI is too heavy. Training runs elsewhere.
