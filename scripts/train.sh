#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "Обучение классификатора на скрытых состояниях и фичах — в ноутбуках:"
echo "  - notebooks/baseline.ipynb (референс по модели и фичам)"
echo "  - notebooks/pipeline_final.ipynb (основной пайплайн: Optuna, MLP, приватный скоринг)"
echo "Данные для обучения: data/datasets/dataset_gigachat_*.csv"
