# DeepProof-GenAI Ablation & Robustness Results

- **Manifest:** `D:\Projects\MNP\deepproof\data\manifest.csv` | **Split:** `test` | **Media:** `all` | **Items:** `4`
- **Robustness Sweep Images:** `2` (scope: `test->all_images`)

## 1. Component & Single-Tool Ablations

| variant | count | auc | f1 | ece | mean_confidence | real_whatsapp_fpr | real_filtered_fpr | held_out_recall | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| full_system | 4 | 0.75 | 0.6667 | 0.2291 | 0.4694 | N/A | N/A | 0.5 |  |
| single:image_detector | 1 | N/A | 0.0 | 0.5428 | 0.4346 | N/A | N/A | N/A |  |
| single:reconstruction | 1 | N/A | 0.0 | 0.5093 | 0.5658 | N/A | N/A | N/A |  |
| single:physics_checker | 1 | N/A | 0.0 | 0.2851 | 0.6515 | N/A | N/A | N/A |  |
| single:metadata | 4 | 0.5 | 0.6667 | 0.016 | 0.331 | N/A | N/A | 1.0 |  |
| single:voice_detector | 3 | 1.0 | 0.6667 | 0.4485 | 0.6082 | N/A | N/A | 0.5 |  |
| single:lipsync | 0 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | No applicable samples |
| single:factcheck | 0 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | No applicable samples |
| single:semantic_inspector | 0 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | No applicable samples |
| no_self_verification | 4 | 0.75 | 0.6667 | 0.2241 | 0.472 | N/A | N/A | 0.5 |  |
| no_ood_penalty | 4 | 0.75 | 0.6667 | 0.2291 | 0.4694 | N/A | N/A | 0.5 |  |
| no_semantic_inspector | 4 | 0.75 | 0.6667 | 0.2291 | 0.4694 | N/A | N/A | 0.5 |  |
| claude_agent | 0 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | ANTHROPIC_API_KEY unset |

## 2. Image Robustness Curves (JPEG Quality, Resize, Gaussian Noise)

| perturbation | level | count | auc | f1 | ece | mean_real_score | mean_fake_score |
| --- | --- | --- | --- | --- | --- | --- | --- |
| jpeg | 95 | 2 | 1.0 | 1.0 | 0.4365 | 0.4254 | 0.5523 |
| jpeg | 75 | 2 | 1.0 | 1.0 | 0.4386 | 0.4072 | 0.53 |
| jpeg | 50 | 2 | 1.0 | 1.0 | 0.4473 | 0.4037 | 0.5091 |
| jpeg | 30 | 2 | 1.0 | 1.0 | 0.4415 | 0.3955 | 0.5125 |
| resize | 1.0 | 2 | 1.0 | 1.0 | 0.4368 | 0.457 | 0.5835 |
| resize | 0.75 | 2 | 1.0 | 1.0 | 0.4391 | 0.4399 | 0.5617 |
| resize | 0.5 | 2 | 1.0 | 1.0 | 0.45 | 0.4605 | 0.5606 |
| resize | 0.25 | 2 | 1.0 | 0.6667 | 0.0466 | 0.5305 | 0.5627 |
| noise | 0 | 2 | 1.0 | 1.0 | 0.4368 | 0.457 | 0.5835 |
| noise | 5 | 2 | 1.0 | 1.0 | 0.4526 | 0.4399 | 0.5347 |
| noise | 15 | 2 | 1.0 | 0.0 | 0.4421 | 0.3743 | 0.4902 |
| noise | 25 | 2 | 1.0 | 0.0 | 0.1432 | 0.3386 | 0.3749 |

## 3. Artifacts
- `ablation_csv`: `D:\Projects\MNP\deepproof\outputs\eval\ablation_table.csv`
- `robustness_csv`: `D:\Projects\MNP\deepproof\outputs\eval\robustness_curves.csv`
- `ablation_png`: `D:\Projects\MNP\deepproof\outputs\eval\ablation_comparison.png`
- `robustness_png`: `D:\Projects\MNP\deepproof\outputs\eval\robustness_curves.png`
