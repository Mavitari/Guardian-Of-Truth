# Guardian Of Truth

Проект создан в рамках хакатона **IT Purple Hack** для кейса Сбера.
Решение заняло **2-ое место и принесло победу**.

Детектор **фактологических галлюцинаций** в ответах LLM: внутренние сигналы и неопределённость на базе **GigaChat3** + линейный блок из **PCA / StandardScaler** и **MLP-классификатор**.

---

## Кратко о подходе

| Компонент | Роль |
|-----------|------|
| **Базовая LLM** | `ai-sage/GigaChat3-10B-A1.8B-bf16` — один forward по `prompt + answer` для снятия скрытых состояний и логитов |
| **Фичи** | Статистики по ответу: uncertainty (log-prob, энтропии, …), нормы hidden states, logit lens, кросс-слойные косинусы, residual dynamics, probe delta → PCA |
| **Классификатор** | `StandardScaler` + **двухклассовый MLP** (логиты → sigmoid → вероятность «галлюцинация»), порог по умолчанию `0.5` |
| **Подбор гиперпараметров** | **Optuna**: PR-AUC на hold-out части train (в т.ч. размерность PCA проб и гиперпараметры MLP) |

Реализация обучения и экспериментов: **`notebooks/pipeline_final.ipynb`**. **`notebooks/generate_dataset.ipynb`** — сбор синтетических/вики-датасетов под обучение.

Инференс в коде (вне ноутбука): **`src/guardian_of_truth/guard_core.py`** — `LoadedClassifier` (загрузка `model/`), `GuardianEngine` (генерация + скоринг), флаги блоков фич читаются из **`meta.json`**, как в сохранённом классификаторе.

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

Дальше в **`FeatureAccumulator.compute_features`** (ноутбук и **`src/guardian_of_truth/guard_core.py`**) формируется словарь признаков, из которого собирается матрица обучения:

1. **Uncertainty (на логитах ответа)**  
   Log-probability выбранных токенов, энтропии, top-k, окна по энтропии, градиент энтропии по позициям, косинусная согласованность соседних hidden states в ответе и др. (фиксированный вектор скаляров).

2. **Internal scalars (по слоям 11, 15, 19)**  
   Нормы hidden state на границе prompt/answer и статистики норм по токенам ответа; **logit lens**: LM head на нормализованных скрытых состояниях в зоне ответа → средняя/макс энтропия по позициям.

3. **Cross-layer** (опционально, `use_cross_layer` в `meta.json`)  
   Косинус между hidden states **последнего токена** на соседних измеряемых слоях (11↔15, 15↔19).

4. **Residual stream dynamics** (`use_res_dyn`)  
   Дополнительный вектор из динамики представлений между слоями (в духе анализа остаточного потока).

5. **Logit lens KL** (`use_llkl`)  
   Признаки на основе расхождения распределений между ранними и поздними слоями (KL).

6. **Probe delta** (`use_probe_delta`)  
   Разность hidden states (например, между дальними слоями), затем отдельная **PCA** на этом блоке (размерность согласуется с размером train).

**На уровне классификатора `HallucinationClassifier` (ноутбук) / `LoadedClassifier` (код):**

- Блок проб после конкатенации проходит **PCA** (`use_pca`, число компонент подбирается Optuna как `n_pca`).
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

## Инференс

**В ноутбуке:** класс **`GuardianOfTruth`** — батчевый forward GigaChat3 → для каждого примера **`compute_features`** → **`HallucinationClassifier.predict`** → вероятность и бинарная метка. Отдельно замеряется время forward и накладных расчётов.

**В Python:** **`src/guardian_of_truth/guard_core.py`** — `LoadedClassifier.load(model_dir)`, `GuardianEngine` (`generate_answer`, `score_batch`, `reply`).

---

## Chainlit (чат: генерация + детектор)

Ответ на сообщение пользователя генерирует **GigaChat3** (`model.generate` + chat template), затем тот же пайплайн фич и MLP оценивают **`prompt + ответ`**. Если вероятность галлюцинации **≥ порога** из `meta.json`, в чат выводится предупреждение и текст ответа.

```bash
uv sync   # или ./scripts/install.sh
uv run chainlit run chainlit_app.py
```

Команда `chainlit` ставится в **`.venv`**; без активации окружения используйте **`uv run`**, либо `source .venv/bin/activate` и затем `chainlit run …`.

Переменные окружения (опционально): **`GUARDIAN_OF_TRUTH_MODEL_ID`**, **`GUARDIAN_OF_TRUTH_LOCAL_LLM`** (локальный каталог весов LLM), **`GUARDIAN_OF_TRUTH_CLASSIFIER_DIR`** (по умолчанию **`./model`** — только артефакты MLP/PCA, не веса GigaChat), **`GUARDIAN_OF_TRUTH_MAX_NEW_TOKENS`**, **`GUARDIAN_OF_TRUTH_TEMPERATURE`**, **`GUARDIAN_OF_TRUTH_GREEDY=1`** для greedy-декода. Для Hugging Face при необходимости задайте **`HF_TOKEN`**.

Интерфейс Chainlit может быть на **en-US**, если для локали системы нет файла перевода (предупреждение в логе можно игнорировать).

---

## Веса GigaChat и кэш Hugging Face

- **Классификатор** (несколько мегабайт) лежит в репозитории в **`model/`** — это `sklearn.pkl`, `mlp_state.pt`, `meta.json`.
- **Веса GigaChat3** при первом запуске ноутбука или Chainlit подтягиваются с Hugging Face в кэш (часто **`~/.cache/huggingface/hub/`**, см. также **`HF_HOME`** / **`TRANSFORMERS_CACHE`**). Объём порядка **десятков гигабайт**; при удалении каталога модели в кэше они скачаются снова.

Справочно **`configs/default.yaml`**: поле **`hf.model_id`** и опционально **`hf.local_model_dir`** для офлайн-пути к снапшоту модели.

---

## Структура репозитория

```
├── README.md
├── pyproject.toml
├── chainlit_app.py               # UI: GigaChat + детектор
├── uv.lock / requirements.txt
├── configs/default.yaml          # hf.model_id, пути к данным и бенчмаркам
├── data/
│   ├── bench/                    # публичный / приватный бенчмарк
│   └── datasets/                 # train CSV для детектора
├── model/                        # артефакты классификатора + versions/
├── src/guardian_of_truth/
│   ├── guard_core.py             # инференс: фичи, LoadedClassifier, GuardianEngine
│   ├── paths.py
│   ├── score_private.py          # проверка путей приватного CSV
│   └── cli.py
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
- **Чат с детектором:** см. раздел **Chainlit** выше (`uv run chainlit run chainlit_app.py`).
- **Проверка путей приватного CSV:**

```bash
./scripts/score_private.sh
```

(полный скоринг с LLM выполняется в ноутбуке, см. `PRIVATE_IN` / `PRIVATE_OUT`.)

**Зависимости:** Python ≥ 3.12 — см. **`pyproject.toml`** (`torch`, `transformers` 4.x, `chainlit`, `scikit-learn`, `optuna`, …).

**Окружение:** GPU рекомендуется для GigaChat3 и MLP; для загрузки весов с Hugging Face может понадобиться `huggingface-cli login` и доступ к модели.

**Если ломается `.venv`** (странные ошибки Pyright/импортов, дубликаты файлов в `site-packages`): удалите каталог **`.venv`** и снова выполните **`uv sync`**. Не синхронизируйте **`.venv`** через iCloud/Dropbox вместе с проектом на Desktop — это может повредить `site-packages`.
