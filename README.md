# RussianAI

Самостоятельная русскоязычная языковая модель на PyTorch. Все веса создаются случайно: проект не загружает и не использует веса GPT, Llama, Qwen или других готовых моделей.

## Текущий статус

- [x] Архитектура собственного decoder-only Transformer.
- [x] BPE-токенизатор, обучаемый на собственных русскоязычных текстах.
- [x] Подготовка текстового корпуса и диалогов в бинарные потоки токенов.
- [x] Два этапа обучения: предобучение и диалоговое дообучение.
- [x] Чекпоинты с возобновлением и SHA-256-проверкой.
- [x] Интерактивный chat.py и генерация ответов на 30 контрольных вопросов.
- [x] Автоматическая проверка кода в GitHub Actions.
- [ ] Подготовить и проверить полный корпус на 500 млн+ токенов.
- [ ] Провести длительное обучение и оценить ответы модели.

Пока в репозитории нет обученных весов. Рабочий код и тесты не означают, что модель уже прошла предобучение.

## Модель

Профиль base по умолчанию: 8 слоёв, 8 голов внимания, размер скрытого состояния 512, контекст 512 токенов, словарь 16 000 токенов. Ожидаемый размер — около 34 млн параметров (точное число выводится командой system_check.py). Профиль tiny предназначен только для проверки конвейера.

## Быстрый запуск

Python 3.10+ и PyTorch 2.2+:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe system_check.py
```

В базовых зависимостях намеренно нет пакета Hugging Face `datasets` и его зависимости `xxhash`. Диалоговый CSV загружается стандартной библиотекой Python, чтобы установка проекта не требовала этого тяжёлого набора зависимостей.

## Разговорные данные

Загрузи и отфильтруй 50 000 пар:

```powershell
.\.venv\Scripts\python.exe data/download_dialogues.py --max-dialogues 50000 --min-dialogues 20000
```

Скрипт скачивает CSV размером около 23 МБ из Hugging Face, проверяет столбцы q/a, фильтрует нерусские и дублирующиеся пары, затем сохраняет JSONL в `data/raw/dialogues.jsonl`. CSV и его SHA-256 сохраняются в `data/downloads/`. Если SSL-проверка Windows не позволяет скачать файл, скачай CSV по ссылке из [data/SOURCES.md](data/SOURCES.md) и положи его в `data/downloads/Tiny-Russian-Dialogs.csv`, затем повтори команду. Не отключай проверку TLS-сертификатов.

Набор синтетический и состоит из коротких пар «вопрос → ответ». Он полезен для тестирования и начального дообучения, но не заменяет разнообразные естественные диалоги.

## Предобучение

Помести разрешённые русские тексты в `data/raw/pretrain/`, по возможности сохраняя их раздельно по источникам:

```text
data/raw/pretrain/
├── wikipedia/
├── books/
└── forums/
```

Для подготовки Википедии есть необязательный загрузчик. Сначала проверь свободное место: полный XML dump большой:

```powershell
.\.venv\Scripts\python.exe data/download_wikipedia.py --confirm-download
```

Обучи токенизатор и подготовь потоки:

```powershell
.\.venv\Scripts\python.exe tokenizer/train_tokenizer.py --input-dir data/raw/pretrain --vocab-size 16000
.\.venv\Scripts\python.exe data/prepare_data.py --tokenizer artifacts/tokenizer.json
```

Сначала обязательно запусти короткую проверку:

```powershell
.\.venv\Scripts\python.exe train.py --stage pretrain --profile tiny --data data/processed/pretrain.bin --steps 10 --batch-size 2 --seq-len 64 --out checkpoints/smoke
```

Полный профиль запускается только после проверки оборудования, объёма данных и оценки длительности:

```powershell
.\.venv\Scripts\python.exe train.py --stage pretrain --profile base --data data/processed/pretrain.bin --steps 1000 --out checkpoints/pretrain
.\.venv\Scripts\python.exe train.py --stage dialogue --profile base --data data/processed/dialogues.bin --steps 1000 --out checkpoints/dialogue --resume checkpoints/pretrain/last.pt
.\.venv\Scripts\python.exe chat.py --checkpoint checkpoints/dialogue/last.pt
.\.venv\Scripts\python.exe evaluation/evaluate.py --checkpoint checkpoints/dialogue/last.pt
```

Число шагов выше — пример конфигурации, а не утверждение, что этих шагов достаточно для качественной модели. Для продолжения обучения укажи `--resume путь/к/last.pt`. При сохранении рядом появляется SHA-256 sidecar-файл.

## Данные и лицензии

Смотри [data/SOURCES.md](data/SOURCES.md). Не добавляй в GitHub сырые корпуса, приватные переписки или датасеты без проверенной лицензии. Русская Википедия распространяется на условиях CC BY-SA; при использовании сохраняй требуемую атрибуцию и сведения о лицензии.

## GitHub Actions

Workflow запускает только тесты и крошечный smoke-test. Он не загружает гигабайты данных и не запускает длительное обучение автоматически. Стандартные GitHub Actions подходят для проверки кода, но не являются постоянным GPU-сервером.

Длительное обучение сохраняет checkpoint локально на машине, где работает процесс. После остановки перенеси checkpoint обратно и передай его через `--resume`. Не храни большие корпуса и веса непосредственно в Git-коммитах.

## SHA-256

Для проверки целостности:

```powershell
.\.venv\Scripts\python.exe scripts/write_checksums.py
```

Проверка контрольных сумм — это обнаружение случайного повреждения/подмены файлов, а не шифрование или цифровая подпись.

## Аппаратная диагностика

```powershell
.\.venv\Scripts\python.exe system_check.py
```

Скрипт показывает CPU, RAM, свободное место, доступность CUDA/MPS и память GPU, если драйвер и PyTorch её предоставляют. До получения этих сведений нельзя честно выбрать режим длительного обучения или оценить его время.
