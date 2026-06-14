# Baseline Results

## next_status

| method | accuracy | macro-F1 | weighted-F1 | failure AUROC | ECE | Brier | AURC |
|---|---:|---:|---:|---:|---:|---:|---:|
| majority | 0.8851 | 0.1878 | 0.8312 | 0.5000 | 0.1149 | 0.2298 | 0.1156 |
| regex_heuristic | 0.0199 | 0.0583 | 0.0124 | 0.4978 | 0.9801 | 1.9602 | 0.9709 |
| tfidf_command_only | 0.8489 | 0.5006 | 0.8698 | 0.9148 | 0.0863 | 0.2344 | 0.0515 |
| tfidf_prefix_k8_command | 0.8352 | 0.4830 | 0.8542 | 0.8694 | 0.1091 | 0.2661 | 0.0722 |

## tool_success

| method | accuracy | macro-F1 | weighted-F1 | failure AUROC | ECE | Brier | AURC |
|---|---:|---:|---:|---:|---:|---:|---:|
| majority | 0.8851 | 0.4695 | 0.8312 | n/a | 0.1149 | 0.2298 | 0.1156 |
| regex_heuristic | 0.3544 | 0.3289 | 0.4298 | n/a | 0.6456 | 1.2911 | 0.5018 |
| tfidf_command_only | 0.8763 | 0.7539 | 0.8876 | n/a | 0.0528 | 0.1852 | 0.0372 |
| tfidf_prefix_k8_command | 0.8561 | 0.7099 | 0.8685 | n/a | 0.0681 | 0.2203 | 0.0554 |

## intervention

| method | accuracy | macro-F1 | weighted-F1 | failure AUROC | ECE | Brier | AURC |
|---|---:|---:|---:|---:|---:|---:|---:|
| majority | 0.8857 | 0.2348 | 0.8320 | n/a | 0.1143 | 0.2287 | 0.1179 |
| regex_heuristic | 0.3270 | 0.3080 | 0.3876 | n/a | 0.6730 | 1.3460 | 0.5656 |
| tfidf_status_only | 0.9987 | 0.9867 | 0.9987 | n/a | 0.0028 | 0.0019 | 0.0000 |
| tfidf_prefix_k8 | 0.8406 | 0.6435 | 0.8652 | n/a | 0.0385 | 0.2194 | 0.0771 |
