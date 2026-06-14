# Zero-Shot Label Likelihood Results

## next_status

| method | examples | accuracy | macro-F1 | weighted-F1 | failure AUROC | ECE | Brier | AURC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| zero_shot_label_likelihood_ablation_prefix_k8_command | 3064 | 0.7644 | 0.2649 | 0.7846 | 0.5765 | 0.1593 | 0.4107 | 0.2347 |
| zero_shot_label_likelihood_primary_command_only | 3064 | 0.6808 | 0.2166 | 0.7440 | 0.6469 | 0.2187 | 0.5462 | 0.2115 |
| zero_shot_label_likelihood_primary_prefix_k4_command | 3064 | 0.3920 | 0.1695 | 0.5296 | 0.6347 | 0.4881 | 1.0635 | 0.5341 |
| zero_shot_label_likelihood_primary_prefix_k8_command | 3064 | 0.4207 | 0.1714 | 0.5551 | 0.6217 | 0.4631 | 1.0109 | 0.5176 |
| zero_shot_label_likelihood_primary_task_command | 3064 | 0.3081 | 0.1338 | 0.4414 | 0.5979 | 0.5168 | 1.1651 | 0.7303 |

## tool_success

| method | examples | accuracy | macro-F1 | weighted-F1 | failure AUROC | ECE | Brier | AURC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| zero_shot_label_likelihood_ablation_prefix_k8_command | 3064 | 0.7467 | 0.5199 | 0.7741 | n/a | 0.1471 | 0.3892 | 0.1647 |
| zero_shot_label_likelihood_primary_command_only | 3064 | 0.7693 | 0.5507 | 0.7921 | n/a | 0.1902 | 0.3987 | 0.1136 |
| zero_shot_label_likelihood_primary_prefix_k4_command | 3064 | 0.4873 | 0.4255 | 0.5706 | n/a | 0.4360 | 0.9020 | 0.4397 |
| zero_shot_label_likelihood_primary_prefix_k8_command | 3064 | 0.5026 | 0.4353 | 0.5855 | n/a | 0.4233 | 0.8820 | 0.4133 |
| zero_shot_label_likelihood_primary_task_command | 3064 | 0.4240 | 0.3796 | 0.5074 | n/a | 0.4850 | 1.0045 | 0.6006 |

## intervention

| method | examples | accuracy | macro-F1 | weighted-F1 | failure AUROC | ECE | Brier | AURC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| zero_shot_label_likelihood_ablation_prefix_k8 | 3061 | 0.8928 | 0.4493 | 0.9055 | n/a | 0.0313 | 0.1449 | 0.0160 |
| zero_shot_label_likelihood_primary_prefix_k8 | 3061 | 0.5129 | 0.2214 | 0.6429 | n/a | 0.3457 | 0.7655 | 0.2436 |
| zero_shot_label_likelihood_primary_status_only | 3061 | 0.8968 | 0.3009 | 0.8877 | n/a | 0.0955 | 0.1962 | 0.0066 |
