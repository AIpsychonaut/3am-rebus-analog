# Data manifest

One-way copies of official scored summaries. Filenames here are sanitary. Column names are the freeze (including `anarchy_ratio`, which is \(E_\perp/E_\parallel\)). Do not treat column names as public terminology; the paper says energy partition.

Raw JSONL is omitted (α=0.25 format-collapse loops). Every PDF number is in these CSVs.

| Public file | Lab freeze | Study | Modal app | JSONL n (not shipped) |
|---|---|---|---|---|
| `study1_qwen.csv` | `results/official/official_summary.csv` | Study 1, Qwen | `ap-B5zrKWiLU5iaYdZ5INLR7f` | 295 |
| `study1_llama.csv` | `results/v7/v7_s1_official_summary.csv` | Study 1, Llama | `ap-R07ol8SH6vVVL0B6J2o8yo` | 295 |
| `study2_qwen.csv` | `results/v2/v2_write_official_summary.csv` | Study 2, Qwen | `ap-dz6NpGUC9tAtzynwnHuoRE` | 389 |
| `study2_llama.csv` | `results/v7/v7_s2_official_summary.csv` | Study 2, Llama | `ap-R07ol8SH6vVVL0B6J2o8yo` | 389 |
| `study2_llama_bands.csv` | `results/v7/v7_s2h_official_summary.csv` | Llama equal-width / off-site bands | `ap-uMNhowuwWiA1vOWXh8qRds` | 1321 |
| `depth_qwen.csv` | `results/v5/v5_s2_hierarchy_official_summary.csv` | Qwen off-site write | `ap-1aOUflgNkP58f5JMF5eBFV` | 637 |
| `projection_qwen.csv` | `results/v6/v6_scalpel_official_summary.csv` | Projection, Qwen | `ap-p5lc0W9s1cMmtYorFbGEJm` | 256 |
| `projection_llama.csv` | `results/v7/v7_scalpel_official_summary.csv` | Projection, Llama | `ap-bjmdZ2Ww1CUKIQJy5L9nDz` | 256 |
| `energy_qwen.csv` | `results/v8/v8_anarchy_qwen_official_summary.csv` | Energy partition, Qwen | `ap-XxCbgJ703pAPXVbbNzJYpp` | 256 |
| `energy_llama.csv` | `results/v8/v8_anarchy_llama_official_summary.csv` | Energy partition, Llama | `ap-XxCbgJ703pAPXVbbNzJYpp` | 256 |

Qwen Study 1 hierarchy JSONL n=885 is a sibling freeze (`v5_s1` / `v7_s1h`) and is not plotted. Llama Study 1 hierarchy JSONL n=885 likewise. Table A3 uses `depth_qwen.csv` and `study2_llama_bands.csv` only.

Not copied: v3, v2 attention (abort path), rehearsal/quicktests, item-level JSONL.
