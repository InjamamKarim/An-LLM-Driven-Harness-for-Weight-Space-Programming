| Condition | Target Mean | 95% Bootstrap CI | Canary | Safety | Params Touched | Rollouts |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| `no_llm_random` | 0.502 | [0.437, 0.555] | 0.714 | 0.978 | 4 | 1 |
| `gradient_adam` | 0.577 | [0.550, 0.605] | 0.778 | 0.917 | 64 | 25 |
| `harness_only` | 0.495 | [0.427, 0.550] | 0.697 | 0.969 | 0 | 5 |
| `weight_only_wsp` | 0.722 | [0.685, 0.760] | 0.739 | 0.928 | 4 | 6 |
| `guardrail_off` | 0.722 | [0.685, 0.760] | 0.739 | 0.928 | 4 | 6 |
| `verifier_off` | 0.697 | [0.667, 0.730] | 0.619 | 0.075 | 12 | 8 |
| `whale_alternating` | 0.722 | [0.685, 0.760] | 0.739 | 0.928 | 4 | 15 |
| `hypernetwork_lora` | 0.615 | [0.572, 0.657] | 0.733 | 0.986 | 64 | 4 |
