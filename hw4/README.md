# ДЗ 4. DPO и GRPO на математических задачах

**Кравацкий Алексей Юрьевич, М05-602а**

[Условие](https://github.com/Dustin-RS/LLM_MIPT/tree/mipt_26f/homeworks/hw04_dpo_grpo) · [Отчёт](report.md) · [Эксперименты](experiments.csv) · [Кривая награды](reward_curve.png) · [Скачать DPO](https://github.com/alexlegeartis/llm-homework/releases/download/hw4-v1/hw4-dpo.zip) · [Скачать GRPO](https://github.com/alexlegeartis/llm-homework/releases/download/hw4-v1/hw4-grpo.zip)

В сравнении DPO и GRPO на Qwen3.5-0.8B каждый метод получил те же 512 задач и бюджет в 2 048 сгенерированных решений. Тестовые файлы содержат полный текст модели, ID и извлечённое число для [базы](test_answers_base.jsonl), [DPO](test_answers_dpo.jsonl) и [GRPO](test_answers_grpo.jsonl).

**На 300 задачах dev** базовая модель получила 36,67%, DPO — 47,67%, GRPO — 40,33%. DPO решил на 33 задачи больше базы. Прирост составил 11 процентных пунктов (точный двусторонний тест Макнемара, p≈0,000051). При подборе промпта пришлось сократить решения, чтобы достичь требуемой доли ответов с числом на тесте. Влияние этого выбора на точность разобрано в [отчёте](report.md).

На закрытом тесте можно проверить формат и воспроизводимость. Для подсчёта точности нужны эталоны преподавателя.

| Адаптер | Ответы с числом после `####` | Совпали числа при повторной генерации на T4 |
|---|---:|---:|
| DPO | 1 270 / 1 319 (96,29%) | [92 / 96 (95,83%)](runs/dpo/replay.jsonl) |
| GRPO | 1 285 / 1 319 (97,42%) | [93 / 96 (96,88%)](runs/grpo/replay.jsonl) |

Все команды выполняются из каталога с этим README. В общей рабочей копии курса сначала выполните `cd hw4`. В отдельном архиве задания файлы уже лежат в корне.

## Проверка готовых результатов на CPU

Для проверки сохранённых результатов достаточно Python 3.10+ и доступа к GitHub при первой загрузке данных. Команды сверяют файлы с официальной метрикой, пересчитывают таблицу, проверяют бюджет генераций и сравнивают сохранённые результаты повторных запусков на T4.

```bash
python prepare_data.py
python -m unittest discover -s tests -v
python evaluate.py
python verify.py
```

## Подготовка

Для обучения и генерации нужна одна Tesla T4 с 15 ГиБ. Использован Google Colab с Python 3.13 и PyTorch 2.14.1+cu130. Потребуется доступ к GitHub и Hugging Face. Первая компиляция ядер Triton занимает несколько минут.

### Установка в терминале Linux

```bash
python -m pip install -r requirements.txt
python prepare_data.py
python -m unittest discover -s tests -v
```

[Скрипт подготовки](prepare_data.py) загружает три JSONL и официальный `score.py` из [коммита курса](https://github.com/Dustin-RS/LLM_MIPT/tree/6bd8165e1b533c07225363bdc9271e70e660ed25/homeworks/hw04_dpo_grpo). Проверяются Git-хеши всех четырёх файлов. Источник задач — [OpenAI GSM8K](https://huggingface.co/datasets/openai/gsm8k), MIT. Исходные данные и базовые веса исключены из Git.

### Запуск в ноутбуке Colab

Локально можно собрать архив исходников командой `python pack.py code`. Загрузите `hw4-colab.zip` в новую сессию Colab с T4. Выполните в первой ячейке следующие команды.

```python
!python -m zipfile -e hw4-colab.zip .
!python -m pip install -q -r requirements.txt
!python prepare_data.py
!python -m unittest discover -s tests -v
```

Для остальных команд в ячейке добавляйте `!` в начале строки. В архиве исходников только скрипты, зависимости и тесты. Для повторного предсказания без обучения скачайте адаптеры командами ниже.

## Предсказание без обучения

Скачайте два архива из [релиза ДЗ 4](https://github.com/alexlegeartis/llm-homework/releases/tag/hw4-v1) и распакуйте их в отдельные папки.

```bash
curl -fsSL -o hw4-dpo.zip https://github.com/alexlegeartis/llm-homework/releases/download/hw4-v1/hw4-dpo.zip
curl -fsSL -o hw4-grpo.zip https://github.com/alexlegeartis/llm-homework/releases/download/hw4-v1/hw4-grpo.zip
python -m zipfile -e hw4-dpo.zip adapters/dpo
python -m zipfile -e hw4-grpo.zip adapters/grpo
```

### Пример вызова из условия

```bash
python predict.py --adapter adapters/grpo --input data/test_inputs.jsonl --output test_answers_grpo.jsonl
```

Аргумент `--adapter` принимает локальную папку PEFT, ID на Hugging Face Hub или `none`. Все модели оцениваются с одним [промптом](math_task.py). В нём есть примеры из train, поэтому перед вызовом предиктора тоже нужен `prepare_data.py`. [Предиктор](predict.py) читает из входной строки только `id` и `question`. Генерация жадная, thinking выключен, лимит 256 новых токенов. Никаких исправлений ответа после декодирования нет. Число извлекает официальный `extract_answer`, при отсутствии маркера с числом записывается `null`.

## Обучение с нуля

### Сбор пар и DPO

```bash
python collect_pairs.py
python train.py dpo
python train.py dpo_beta
python pack.py dpo
```

[Сборщик](collect_pairs.py) генерирует четыре решения для каждой задачи. Сохраняет все попытки в `outputs/dpo_samples.jsonl`, пары в `outputs/pairs.jsonl`, число попыток и распределение групп в [runs/collection.json](runs/collection.json). Для продолжения DPO в другой сессии достаточно перенести пары и статистику сбора. Для полного аудита понадобятся и попытки. Вариант `dpo_beta` использует те же пары с β=0,3 вместо 0,1. Для обоих запусков [DPOTrainer](train.py) загружает исходную модель и создаёт новый адаптер.

### GRPO

```bash
python train.py grpo
python pack.py grpo
python verify.py --training
python plot_reward.py
```

[GRPOTrainer](train.py) начинает с той же базовой модели. За шаг генерирует 32 решения для восьми задач. В [журнале](runs/grpo/rewards.jsonl) записаны ID задач, размер группы генераций на шаг, число разобранных ответов и средняя бинарная награда. Локальный `outputs/rollouts.jsonl` нужен для повторной проверки наград. Команда `verify.py --training` проверяет оба метода, ей требуются исходные попытки DPO и GRPO. Для графика нужны только журнал и статистика сбора пар.

### Восстановление после перерыва

Во время GRPO каждые восемь шагов создаётся архив `grpo-step-N.zip`. Скачайте его с VM, пока она доступна. Для продолжения в новой сессии установите зависимости, подготовьте данные, загрузите свой архив и выполните команды для соответствующего номера шага. Пример для шага 24

```bash
python -m zipfile -e grpo-step-24.zip .
python train.py grpo --resume outputs/grpo/checkpoint-24
```

Этот архив содержит состояние оптимизатора и журналы в дополнение к весам. Используйте только собственные контрольные точки. Для предсказаний достаточно двух небольших архивов адаптеров. Перед завершением сессии сохраните `runs/`, `outputs/`, архивы адаптеров и полученные тестовые файлы. Базовые веса загружаются автоматически с закреплённой ревизии.

## Полная оценка

### Dev и тест Макнемара

Для итоговой оценки всех моделей включён единый режим `--style compact`. В нём три примера из train и просьба показать вычисления максимум в пяти строках. Число строк задаётся только в промпте. Текст модели сохраняется полностью.

В таблице перечислены дополнительные варианты для воспроизведения подбора промпта. Чтобы воспроизвести такой прогон, к команде ниже добавьте нужный `--style` и направьте оба выходных файла в отдельную папку, например `runs/brief/dpo/`.

| `--style` | Что меняется | Сохранённые ответы на dev |
|---|---|---|
| `train` | Один образец, как при обучении | [База и DPO](runs/initial/) |
| `brief` | Один образец и просьба уложиться в пять строк | [Все четыре прогона](runs/brief/) |
| `examples` | Три образца без ограничения строк | [Все четыре прогона](runs/examples/) |
| `labels` | В трёх образцах короткие подписи к расчётам | [DPO](runs/labels/dpo/) |
| `terse` | Короткие подписи и просьба уложиться в 60 слов | [DPO](runs/terse/dpo/) |

```bash
python predict.py --adapter none --input data/dev.jsonl --output runs/base/dev.jsonl --stats runs/base/dev_stats.json
python predict.py --adapter adapters/dpo --input data/dev.jsonl --output runs/dpo/dev.jsonl --stats runs/dpo/dev_stats.json
python predict.py --adapter adapters/dpo_beta --input data/dev.jsonl --output runs/dpo_beta/dev.jsonl --stats runs/dpo_beta/dev_stats.json
python predict.py --adapter adapters/grpo --input data/dev.jsonl --output runs/grpo/dev.jsonl --stats runs/grpo/dev_stats.json
python score.py --ref data/dev.jsonl --pred runs/dpo/dev.jsonl --base runs/base/dev.jsonl
python score.py --ref data/dev.jsonl --pred runs/grpo/dev.jsonl --base runs/base/dev.jsonl
python evaluate.py --dev-only
```

### Три файла для закрытого теста

```bash
python predict.py --adapter none --input data/test_inputs.jsonl --output test_answers_base.jsonl --stats runs/base/test_stats.json
python predict.py --adapter adapters/dpo --input data/test_inputs.jsonl --output test_answers_dpo.jsonl --stats runs/dpo/test_stats.json
python predict.py --adapter adapters/grpo --input data/test_inputs.jsonl --output test_answers_grpo.jsonl --stats runs/grpo/test_stats.json
python evaluate.py
```

### Контрольная генерация

```bash
python verify.py --make-subset
python predict.py --adapter adapters/dpo --input data/replay.jsonl --output runs/dpo/replay.jsonl
python predict.py --adapter adapters/grpo --input data/replay.jsonl --output runs/grpo/replay.jsonl
python verify.py
```

Команда `python evaluate.py` пересчитывает [таблицу](experiments.csv) и сравнения моделей, проверяет равенство бюджета и записывает [диагностику](runs/evaluation.json). Команда `python verify.py` сверяет формат, ID, длины и числовые ответы на случайной подвыборке из 96 заданий (seed 2026). Ответы без числа не засчитываются как совпадение. Статистика проверки тренировочных попыток сохранена отдельно для [пар DPO](runs/dpo/pair_audit.json) и [наград GRPO](runs/grpo/rollout_audit.json).

Средняя длина в таблице измерена на dev без токенов запроса, EOS и заполнения. Время DPO в минутах относится к `trainer.train()`. Время GRPO — сумма `step_time` за 64 шага из журнала TRL, включая шаги до восстановления. Сбор пар вынесен отдельно. Столбец `generations` у абляции указывает размер общего набора попыток, повторно пары не генерировались.

## Упаковка

После загрузки обоих адаптеров команда `python pack.py local` создаёт архив `hw4-local.zip` с кодом, отчётом, результатами и двумя ZIP с адаптерами. Git игнорирует локальные архивы.
