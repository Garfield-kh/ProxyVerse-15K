# p2v checkpoints

Both checkpoints are in the weights repository (see `../docs/WEIGHTS.md`). Bytes and md5 of the files inside the archives:

| Checkpoint | Archive member | Bytes | md5 |
|---|---|---|---|
| multi-domain baseline (`p2v_multidomain.pt`) | `p2v_multidomain_m4_step020000/step020000.pt` | 3643441707 | 0adf881d716e19bae5049873ee79516d |
| driving baseline (`p2v_driving.pt`) | `p2v_driving_m3adonly_step020000/step020000.pt` | 3643441643 | 89ff6211ec910c03d9e4a175642ee7fc |
| I3D detector for FVD (third-party) | `eval_weights/i3d_torchscript.pt` | 51235320 | 8d45542982dc92282a73cb852e3c53d4 |

Checkpoint content: `{"model": control branch (294 tensors) + LoRA lora_A / lora_B (600 tensors), bf16; "step": 20000; "args":
training arguments (paths removed); "lora": {rank 32, alpha 32, ...}}`. The frozen backbone comes from Wan2.2-TI2V-5B (`P2V_BASE`).

Training: multi-domain = stage 1 on driving + indoor (steps 0–8,000), stage 2 from the stage-1 step-8,000 weights on driving + indoor
+ outdoor (steps 8,000–20,000); driving = stage 1 (steps 0–10,000) and stage 2 resumed from it (steps 10,000–20,000), both on the
driving training index. Settings are in `README.md`.

PhysicalAI-AV clips in the training sets (split `train`, window fits):

| Training index | Train clips | PhysicalAI-AV clips | Share of all train clips | Share of driving train clips | Share of drawn samples |
|---|---|---|---|---|---|
| multi-domain stage 1 (steps 0–8,000) | 11357 | 1787 | 15.73% | 55.90% | 22.31% |
| multi-domain stage 2 (steps 8,000–20,000) | 12807 | 1787 | 13.95% | 55.90% | 19.63% |
| driving, both stages (steps 0–20,000) | 3197 | 1787 | 55.90% | 55.90% | 44.69% (stage 1) / 44.66% (stage 2) |
