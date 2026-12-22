# ДЗ 3. Вызов инструментов с Qwen3.5-0.8B

**Кравацкий Алексей Юрьевич, М05-602а**

[Условие](https://github.com/Dustin-RS/LLM_MIPT/tree/mipt_26f/homeworks/hw03_lora_tools) · [Отчёт](report.md) · [Сравнение моделей](experiments.csv) · [Прогоны на dev](runs/) · [Скачать адаптер LoRA](https://github.com/alexlegeartis/llm-homework/releases/download/hw3-v1/hw3-adapter.zip)

**На dev итоговая LoRA получила 80,67% точных совпадений (242/300)** при 32,67% у базовой модели без примеров. Ранг 8, α=16, все линейные проекции блоков, 5 411 328 обучаемых параметров. На T4 одна эпоха заняла 25,60 минуты при пике 8,99 ГиБ.

Модель получает запрос и описания доступных функций. В ответе — список вызовов с типизированными аргументами или `[]`, если подходящего инструмента нет. Сохранены [ответы базовой модели](test_answers_base.jsonl) и [ответы с адаптером](test_answers.jsonl).

Все команды ниже выполняются из каталога с этим README. В общей рабочей копии курса сначала выполните `cd hw3`. В Colab запускайте команды из каталога с распакованными файлами задания.

## Окружение и данные

Проверено на Google Colab, Tesla T4 15 ГиБ, Python 3.13.18, PyTorch 2.14.1+cu130. Нужен доступ к GitHub и Hugging Face для загрузки данных, модели и вычислительных ядер. Для запуска в новой сессии Colab соберите архив исходников командой `python pack.py` из папки `hw3/` и загрузите `hw3-colab.zip` на T4. Команды ниже скачают готовый адаптер из релиза.

### Первая ячейка Colab при работе с архивами

```python
!python -m zipfile -e hw3-colab.zip .
!curl -fsSL -o hw3-adapter.zip https://github.com/alexlegeartis/llm-homework/releases/download/hw3-v1/hw3-adapter.zip
!python -m zipfile -e hw3-adapter.zip adapter
!python -m pip install -q -r requirements.txt
!python prepare_data.py
```

### Подготовка в терминале Linux

```bash
python -m pip install -r requirements.txt
python prepare_data.py
curl -fsSL -o hw3-adapter.zip https://github.com/alexlegeartis/llm-homework/releases/download/hw3-v1/hw3-adapter.zip
python -m zipfile -e hw3-adapter.zip adapter
```

В папке `adapter/` должны появиться `adapter_config.json` и `adapter_model.safetensors`. SHA-256 файла `adapter_model.safetensors` равен `c29e14fc25c714ab78a5d08a29e6fbee9bed8826ab800d0415f892fcee6fd016`. При обучении с нуля архив адаптера не нужен. В ячейках Colab добавляйте `!` перед каждой командой терминала. Первый запуск занимает больше времени из-за компиляции ядер Triton.

[`prepare_data.py`](prepare_data.py) загружает три исходных JSONL и официальный `score.py` из [закреплённой версии курса](https://github.com/Dustin-RS/LLM_MIPT/tree/6bd8165e1b533c07225363bdc9271e70e660ed25/homeworks/hw03_lora_tools) и проверяет идентификаторы Git-объектов. Источник данных курса — [Salesforce/xlam-function-calling-60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k), CC BY 4.0. В Git исключены исходные данные, скачанный скрипт оценки, ZIP-архивы и веса.

## Предсказание

```bash
python predict.py --adapter adapter --input data/test_inputs.jsonl --output test_answers.jsonl
python predict.py --adapter none --input data/test_inputs.jsonl --output test_answers_base.jsonl
python predict.py --adapter adapter --input data/dev.jsonl --output runs/final/dev.jsonl
python score.py --pred runs/final/dev.jsonl --ref data/dev.jsonl --errors runs/final/errors.jsonl
```

`--adapter` принимает папку PEFT, идентификатор на Hugging Face Hub или `none`. [Версия модели и формат промпта](tools_data.py) общие для обучения и предсказания. Используется `AutoModelForCausalLM`, адаптер объединяется с весами в оперативной памяти GPU только на время предсказания. Генерация жадная, максимум 192 новых токена. При ошибке разбора сохраняется `"calls":null`. Программа возвращает строки в исходном порядке.

## Обучение и эксперименты

### Обучение итогового адаптера и проверка на dev

```bash
python train.py --output runs/final/adapter
python predict.py --adapter runs/final/adapter --input data/dev.jsonl --output runs/final/dev.jsonl
python score.py --pred runs/final/dev.jsonl --ref data/dev.jsonl
python pack.py --adapter runs/final/adapter
```

### Полный протокол с повторным обучением и генерацией обоих тестовых файлов

```bash
python experiments.py base three
python experiments.py lora8 lora16 attention16 qlora16
python experiments.py final summary
```

Каждое имя можно запустить отдельно. `base` и `three` измеряют zero-shot и three-shot. Четыре коротких обучения используют одинаковые 512 примеров из train и 128 производных примеров без подходящей функции. `final` запускает отдельное обучение на полной выборке. `summary` пересчитывает таблицу по сохранённым предсказаниям без GPU.

В [`runs/`](runs/) для каждого варианта сохранены ответы `dev.jsonl` и метрики `metrics.json`. Для адаптеров `training.json` содержит версии, гиперпараметры, время прогрева, время обучения, пик памяти и историю шагов. В `experiments.csv` время указано в минутах, память в ГиБ. У базовых моделей обучение отсутствует, поэтому у них нулевое время обучения и пустая графа пика памяти обучения.

## Проверки без GPU

В рабочей копии с сохранёнными результатами сначала выполните `python prepare_data.py`.

```bash
python -m unittest discover -s tests -v
python verify.py --replay runs/final/replay.jsonl
```

[`verify.py`](verify.py) проверяет ID, формат ответов, порог 95% для итогового файла и совпадение сводной таблицы с исходными измерениями. С ключом `--replay` он также сравнивает повторный прогон с исходным файлом по ID. В сохранённом прогоне совпали 64 из 64 ответов.

## Повторная генерация на подвыборке с GPU

Для воспроизведения проверки с другим размером батча в терминале Linux выполните следующие команды.

```bash
python - <<'PY'
from pathlib import Path
from random import Random
lines = Path("data/test_inputs.jsonl").read_text(encoding="utf-8").splitlines()
subset = Random(2026).sample(lines, 64)
Path("data/replay.jsonl").write_text("\n".join(subset) + "\n", encoding="utf-8")
PY
python predict.py --adapter adapter --input data/replay.jsonl --output data/replay_answers.jsonl --batch-size 8
python verify.py --replay data/replay_answers.jsonl
```
