# sber-guard

Детектор **фактологических галлюцинаций** в ответах LLM: внутренние сигналы и неопределённость на базе **GigaChat3** + линейный блок из **PCA / StandardScaler** и **MLP-классификатор**. 

---

## Кратко о подходе

| Компонент | Роль |
|-----------|------|
| **Базовая LLM** | `ai-sage/GigaChat3-10B-A1.8B-bf16` — один forward по `prompt + answer` для снятия скрытых состояний и логитов |
| **Фичи** | Статистики по ответу: uncertainty (log-prob, энтропии, …), нормы hidden states, logit lens, кросс-слойные косинусы, residual dynamics, probe delta → PCA |
| **Классификатор** | `StandardScaler` + **двухклассовый MLP** (логиты → sigmoid → вероятность «галлюцинация»), порог по умолчанию `0.5` |
| **Подбор гиперпараметров** | **Optuna**: PR-AUC на hold-out части train (в т.ч. размерность PCA проб и гиперпараметры MLP) |

Реализация: **`notebooks/pipeline_final.ipynb`** (основной пайплайн). **`notebooks/baseline.ipynb`** — дополнительный референс по работе с GigaChat3 и фичами. **`notebooks/generate_dataset.ipynb`** — сбор синтетических/вики-датасетов под обучение.

---

## Результаты на публичном бенчмарке

Метрики на **`data/bench/knowledge_bench_public.csv`** (скоринг предсказанной вероятностью галлюцинации, `sklearn`: `average_precision_score`, `roc_auc_score`), по последнему прогону ячейки с тестом в **`notebooks/pipeline_final.ipynb`**:

| Метрика | Значение |
|---------|----------|
| **PR-AUC** | **0.8443** |
| **ROC-AUC** | **0.8188** |

При смене данных, весов GigaChat3 или гиперпараметров MLP значения нужно пересчитать в ноутбуке.

---

## Данные для обучения

Используются **собственные CSV** в `data/datasets/` (обучение **не** на публичном бенчмарке, в духе правил задачи):

- `dataset_gigachat_1.csv` … `dataset_gigachat_4.csv` — пары вопрос/ответ с меткой `is_hallucination`.
- Перед объединением по файлам в ноутбуке делается **частичный даунсэмплинг** мажоритарного класса (числа срезов заданы по блокам для `train_1` … `train_4`), затем **`pd.concat`** в единый `df_train`.
- Колонки для пайплайна: как минимум `prompt`, `model_answer` (или эквивалент текста ответа), `is_hallucination`.

**Оценка качества:** `data/bench/knowledge_bench_public.csv` (публичный превью-бенчмарк).

**Приватная выдача:** `data/bench/knowledge_bench_private.csv` → скоринг → `knowledge_bench_private_scores.csv`.

---

## Как собираются признаки

Для каждого примера выполняется **один** `forward` GigaChat3 с **forward hooks** на слоях **`PROBE_LAYERS = [11, 15, 19]`**. Вектор для «проб» строится по **`PROBE_VEC_LAYERS = [11]`**: конкатенация агрегатов hidden states в зоне ответа и токена перед ответом.

Дальше в **`FeatureAccumulator.compute_features`** формируется словарь признаков, из которого собирается матрица обучения:

1. **Uncertainty (на логитах ответа)**  
   Log-probability выбранных токенов, энтропии, top-k, окна по энтропии, градиент энтропии по позициям, косинусная согласованность соседних hidden states в ответе и др. (фиксированный вектор скаляров).

2. **Internal scalars (по слоям 11, 15, 19)**  
   Нормы hidden state на границе prompt/answer и статистики норм по токенам ответа; **logit lens**: LM head на нормализованных скрытых состояниях в зоне ответа → средняя/макс энтропия по позициям.

3. **Cross-layer** (опционально, `USE_CROSS_LAYER`)  
   Косинус между hidden states **последнего токена** на соседних измеряемых слоях (11↔15, 15↔19).

4. **Residual stream dynamics** (`USE_RESIDUAL_DYNAMICS`)  
   Дополнительный вектор из динамики представлений между слоями (в духе анализа остаточного потока).

5. **Logit lens KL** (`USE_LOGIT_LENS_KL`)  
   Признаки на основе расхождения распределений между ранними и поздними слоями (KL).

6. **Probe delta** (`USE_PROBE_DELTA`)  
   Разность hidden states (например, между дальними слоями), затем отдельная **PCA** на этом блоке (размерность согласуется с размером train).

**На уровне классификатора `HallucinationClassifier`:**

- Блок проб после конкатенации проходит **PCA** (`USE_PCA`, число компонент подбирается Optuna как `n_pca`).
- Все блоки склеиваются в одну матрицу → **`StandardScaler.fit_transform`** на train.
- Обучается **MLP** с `BCEWithLogitsLoss` и **весом положительного класса** по балансу меток в батче train.

Кэш признаков в ноутбуке может сохраняться в **`CACHE_PATH`** (`.npz`), чтобы не пересчитывать дорогой forward.

---

## Архитектура классификатора (MLP)

- Вход: вектор размерности **`input_dim`** (после PCA проб + internal + опциональные блоки + uncertainty), см. `meta.json` после сохранения.
- Сеть: **`_BinaryMLP`** — последовательность `Linear → (LayerNorm?) → активация → Dropout` по `hidden_dims`, в конце **`Linear → 1`** логит.
- Активация, dropout, optimizer (AdamW/Adam), gradient clipping, cosine LR — задаются константами / Optuna в начале `pipeline_final.ipynb`.
- Инференс: **`sigmoid(logit)`** → вероятность класса «галлюцинация»; бинарное решение: **`prob >= threshold`** (по умолчанию `0.5`).

**Optuna:** максимизация **PR-AUC** на валидационном сплите train; лучшие гиперпараметры затем используются для **`clf.fit` на полном train** (или согласованном сплите — см. ячейки после study в ноутбуке).

---

## Сохранение модели

После **`clf.fit(X_y_train)`** выполняется ячейка сохранения:

- **`model/versions/vNNNN_UTC_дата/`** — версионированный снимок: `sklearn.pkl` (PCA проб, `StandardScaler`, PCA probe delta), `mlp_state.pt`, `meta.json`.
- **`model/`** в корне — **последняя** копия тех же файлов + **`LATEST_VERSION.txt`**.

Формат метаданных совместим с полями вроде `version`, `feature_names_`, `mlp.hidden_dims`, флаги `use_pca`, `use_cross_layer`, …

---

## Инференс в ноутбуке

Класс **`GuardianOfTruth`**: батчевый forward GigaChat3 → для каждого примера **`compute_features`** → **`HallucinationClassifier.predict`** → вероятность и бинарная метка. Отдельно замеряется время forward и накладных расчётов (в духе требований по latency).

---

## Структура репозитория

```
├── README.md
├── pyproject.toml
├── uv.lock / requirements.txt
├── configs/default.yaml          # пути и HF model_id (справочно)
├── data/
│   ├── bench/                    # публичный / приватный бенчмарк
│   └── datasets/                 # train CSV для детектора
├── model/                        # артефакты классификатора + versions/
├── src/sber_guard/               # CLI проверки путей (score_private)
├── scripts/                      # install.sh, train.sh, score_private.sh
├── notebooks/
│   ├── pipeline_final.ipynb      # основной пайплайн
│   └── generate_dataset.ipynb
└── docs/                         # формулировка задачи
```

---

## Запуск

```bash
./scripts/install.sh              # uv sync
```

- **Обучение и скоринг:** открыть **`notebooks/pipeline_final.ipynb`**, по порядку: конфиг → данные → загрузка GigaChat3 → кэш/фичи → Optuna → `fit` → **сохранение в `model/`** → инференс на public/private.
- **Проверка путей приватного CSV:**

```bash
./scripts/score_private.sh
```

(полный скоринг с LLM выполняется в ноутбуке, см. `PRIVATE_IN` / `PRIVATE_OUT`.)

**Зависимости:** Python ≥ 3.12, `torch`, `transformers`, `pandas`, `scikit-learn`, `optuna`, `tqdm`, и др. — см. `pyproject.toml`.

**Окружение:** GPU рекомендуется для GigaChat3 и MLP; для загрузки весов с Hugging Face может понадобиться `huggingface-cli login` и доступ к gated-модели.


