# russian-stt-diarization

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![ONNX Runtime](https://img.shields.io/badge/runtime-ONNX-lightgrey)
![CPU only](https://img.shields.io/badge/inference-CPU%20only-orange)

**STT (speech-to-text) с разметкой спикеров** («кто что сказал») для русскоязычных записей
**любой длины**, целиком на CPU. Без PyTorch: все модели работают через ONNX Runtime в
[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx).

> **English:** a CPU-only speech-to-text (STT) pipeline with speaker diarization for Russian
> audio of arbitrary length (hours of recordings). Silero VAD + pyannote segmentation +
> CAM++ speaker embeddings + GigaAM v3 ASR, all via ONNX Runtime (no PyTorch). Long files are
> diarized in overlapping chunks and speakers are stitched globally with voice centroids and
> the Hungarian algorithm. Output: TXT / JSON / SRT. The Python package and CLI are named
> `speech-pipeline`.

Пример формата вывода:

```
[00:00:00] Speaker 1: Добрый день, давайте начнём обсуждение.
[00:00:03] Speaker 2: Я подготовил короткий отчёт по прошлой неделе. Сроки по первому этапу мы выдерживаем.
[00:00:09] Speaker 3: У меня есть вопрос по поводу бюджета.
```

## Как это работает

```
audio ──ffmpeg──> 16 kHz mono (memmap)
        │
        ├─ Silero VAD ───────────> участки речи
        │                              │
        │                     нарезка на чанки по паузам
        │                              │
        │          ┌───────────────────┴───────────────────┐
        │      чанк 1 (+нахлёст)     чанк 2 (+нахлёст)   ...   ← диаризация каждого чанка
        │          └──── глобальное сопоставление спикеров ─┘     (pyannote + CAM++)
        │
        └─ ASR по участкам речи (GigaAM) ─> слова с таймкодами ─> слово → спикер ─> реплики
```

1. **Декодирование.** ffmpeg переводит любой файл в 16 кГц моно float32 и пишет во временный
   файл, который открывается как `np.memmap`. Сутки звука — около 5,5 ГБ, целиком в память
   они не грузятся.
2. **VAD.** Silero VAD находит участки речи. Они нужны и для ASR, и для выбора мест разреза.
3. **Нарезка** (`chunking.py`). Время кластеризации растёт быстрее длины записи, поэтому
   длинный файл диаризуется чанками (по умолчанию по 10 мин). Разрез ставится в середину
   **самой длинной паузы** перед плановой границей, поэтому слова не рвутся. Соседние чанки
   перекрываются, чтобы у диаризатора был контекст на краях. Каждый момент итогового текста
   берётся ровно из одного чанка, поэтому дублей нет.
4. **Сшивка спикеров** (`stitching.py`). «Спикер 0» в одном чанке никак не связан со
   «спикером 0» в другом. Поэтому для каждого спикера хранится **центроид голоса** на всю
   запись, и спикеры нового чанка сопоставляются с центроидами венгерским алгоритмом
   по косинусной близости:
   - два разных локальных спикера одного чанка никогда не сливаются в одного глобального;
   - спикер, молчавший несколько чанков, получает свой прежний номер;
   - если похожего голоса нет (близость ниже порога), заводится новый спикер;
   - центроид обновляется скользящим средним: чем больше речи, тем больше её вес.
5. **ASR.** GigaAM v3 (RNN-T с пунктуацией) распознаёт каждый участок речи и отдаёт
   таймкоды токенов, из них собираются слова.
6. **Выравнивание** (`alignment.py`). Слово получает того спикера, с чьим отрезком оно
   пересекается сильнее всего. Но границы диаризации часто сдвинуты на слово-два и режут
   фразу между спикерами («Нет, не | хочу»). Поэтому спикер решается **голосованием по
   фразе**: фразы режутся по точкам (их ставит ASR) и паузам, голос слова весит по его
   длительности. В конце слова одного спикера склеиваются в реплики.

Конвейер зависит только от интерфейсов (`interfaces.py`), а не от sherpa-onnx. Поэтому
логика покрыта тестами на заглушках моделей: синтетический «разговор» проходит через
несколько чанков, а тесты проверяют, что номера спикеров согласованы и слова на стыках
не теряются и не дублируются.

## Качество

Синтетический диалог трёх голосов, 25 минут: WER 0,75 %, ошибка спикера 7,6 %, RTF 0,16
(примерно 4 минуты на CPU). Нарезка со сшивкой не хуже обработки целиком. Цифры получены
при `--cluster-threshold 0.75`: по умолчанию стоит 1.0, подобранный под живую речь,
а на синтетических голосах он сливает всех в одного спикера.

Начало настоящего результата на этом диалоге (`--chunk-minutes 5 --cluster-threshold 0.75`),
без правок:

```
[00:00:00] Speaker 1: Предлагаю разбить задачу на несколько частей. В следующий раз начнём на полчаса раньше.
[00:00:05] Speaker 2: У меня есть вопрос по поводу бюджета. Давайте назначим ответственного за Релис. Кто возьмёт на себя эту задачу?
[00:00:12] Speaker 1: Есть ли ещё вопросы по повестке? У меня есть вопрос по поводу бюджета. Предлагаю провести эксперимент на небольшой группе.
[00:00:20] Speaker 3: Результаты будут готовы к понедельнику. В следующий раз начнём на полчаса раньше. У меня есть вопрос по поводу бюджета. Я пришлю ссылку на презентацию. Предлагаю разбить задачу на несколько частей.
[00:00:34] Speaker 1: Результаты будут готовы к понедельнику.
```

Спикеры совпадают с эталоном, две подряд идущие реплики третьего голоса склеены в одну.
Единственная ошибка распознавания здесь — «Релис» с заглавной буквы.

> Диалог сгенерирован синтезатором речи (Piper), поэтому цифры показывают корректность
> конвейера и сравнение моделей между собой. На живой речи с шумом, перебиваниями и
> разными микрофонами WER и ошибка спикера будут выше.

Методика, сравнение 8 ASR-моделей, 5 моделей эмбеддингов и 2 VAD на синтетике и на двух
живых записях, команды для воспроизведения: [docs/benchmarks.md](docs/benchmarks.md).

## Установка

Нужны Python 3.10+ и ffmpeg в `PATH`.

```bash
git clone https://github.com/Runoi/russian-stt-diarization && cd russian-stt-diarization
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python scripts/download_models.py                 # ~280 МБ в models/
python scripts/download_models.py --list          # все модели каталога
```

## Использование

Репозиторий называется `russian-stt-diarization`, а Python-пакет и команда CLI —
`speech-pipeline` (так же в импортах `speech_pipeline`).

```bash
speech-pipeline meeting.m4a -o output              # output/meeting.{txt,json,srt}
speech-pipeline day.mp3 --chunk-minutes 15 --threads 8 -f json
speech-pipeline --help
```

Основные параметры:

| Параметр | По умолчанию | Что делает |
|---|---|---|
| `--chunk-minutes` | 10 | длина чанка для диаризации |
| `--overlap-seconds` | 20 | нахлёст соседних чанков |
| `--cluster-threshold` | 1.0 | порог кластеризации внутри чанка (больше значит меньше спикеров) |
| `--match-threshold` | 0.5 | минимальная косинусная близость, чтобы признать спикера знакомым |
| `-n`, `--num-speakers` | нет | известное число спикеров: точное для записи из одного чанка, верхняя граница для длинных |
| `--no-phrase-smoothing` | выкл. | решать спикера по каждому слову, а не по фразе |
| `--asr` | giga-am-v3 | папка модели в `models/asr/` (`giga-am-v4`, `zipformer-ru`, ...) |
| `--vad` | silero_vad.onnx | файл в `models/vad/` (`ten-vad.onnx`) |
| `--embedding` | campplus_voxceleb.onnx | файл в `models/embedding/` |

Как загружать ASR-модель (тип: NeMo transducer, icefall transducer, NeMo CTC, SenseVoice,
Whisper, Qwen3-ASR), загрузчик записывает рядом с ней в `model.json`.

Как библиотека:

```python
from pathlib import Path
from speech_pipeline.audio import DecodedAudio
from speech_pipeline.backends.sherpa import ModelPaths, load_models
from speech_pipeline.pipeline import TranscriptionPipeline

m = load_models(ModelPaths.discover(Path("models"), "giga-am-v3"))
pipeline = TranscriptionPipeline(m.vad, m.diarizer, m.embedder, m.recognizer)
with DecodedAudio(Path("meeting.m4a")) as audio:
    transcript = pipeline.run(audio.samples, audio.sample_rate)
for u in transcript.utterances:
    print(u.speaker, round(u.start, 1), u.text)
```

## Структура

```
src/speech_pipeline/
  domain.py          типы данных (Span, SpeakerTurn, Word, Utterance, ...)
  interfaces.py      интерфейсы VAD / Diarizer / SpeakerEmbedder / SpeechRecognizer
  audio.py           ffmpeg -> memmap
  chunking.py        нарезка по паузам с нахлёстом
  stitching.py       глобальное сопоставление спикеров
  alignment.py       токены -> слова -> спикеры -> реплики
  pipeline.py        сборка этапов
  metrics.py         WER и доля времени с неверным спикером
  output.py          txt / json / srt
  backends/sherpa.py реализации на sherpa-onnx
  cli.py
scripts/             загрузка моделей, генерация демо, оценка, сравнение моделей
docs/benchmarks.md   замеры и сравнение моделей
tests/
```

## Модели

| Этап | Модель | Лицензия |
|---|---|---|
| VAD | [Silero VAD](https://github.com/snakers4/silero-vad) | MIT |
| Сегментация | [pyannote segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0) | MIT |
| Эмбеддинги | [3D-Speaker CAM++ (VoxCeleb)](https://github.com/modelscope/3D-Speaker) | Apache-2.0 |
| ASR | [GigaAM v4 / v3](https://github.com/salute-developers/GigaAM) | MIT |
| ASR (опция) | [Zipformer ru](https://github.com/k2-fsa/icefall) | Apache-2.0 |
| ASR (опция) | [NeMo FastConformer multilingual](https://huggingface.co/nvidia) | CC-BY-4.0 |
| ASR (опция) | [NVIDIA Parakeet TDT 0.6B v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) | CC-BY-4.0 |
| ASR (опция) | [Whisper large-v3](https://github.com/openai/whisper) | MIT |
| ASR (опция) | [Qwen3-ASR 0.6B](https://github.com/QwenLM/Qwen3-ASR) | Apache-2.0 |
| ASR (опция) | [SenseVoice](https://github.com/FunAudioLLM/SenseVoice) (zh/en/ja/ko/yue) | FunASR Model License |
| VAD (опция) | [TEN VAD](https://github.com/TEN-framework/ten-vad) | Apache-2.0 с доп. условиями |
| Эмбеддинги (опция) | CAM++ zh/en, ERes2Net (3D-Speaker), ResNet34 (WeSpeaker), TitaNet-S (NeMo) | Apache-2.0 / CC-BY-4.0 |
| TTS (демо) | [Piper ru_RU](https://github.com/rhasspy/piper) | MIT |

ONNX-версии взяты из релизов sherpa-onnx, точные ссылки покажет
`scripts/download_models.py --list`.

Про sherpa-onnx:

- репозиторий: [k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx),
  документация: [k2-fsa.github.io/sherpa/onnx](https://k2-fsa.github.io/sherpa/onnx/index.html);
- каталог готовых моделей с описаниями:
  [pretrained models](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/index.html),
  [VAD](https://k2-fsa.github.io/sherpa/onnx/vad/index.html),
  [диаризация](https://k2-fsa.github.io/sherpa/onnx/speaker-diarization/index.html),
  [эмбеддинги спикеров](https://k2-fsa.github.io/sherpa/onnx/speaker-identification/index.html);
- файлы моделей в релизах GitHub:
  [ASR и VAD](https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models),
  [сегментация](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-segmentation-models),
  [эмбеддинги](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models).

## Ограничения

- Если говорят одновременно, слово достаётся одному спикеру — тому, с кем оно пересекается сильнее.
- Голосование по фразе может отдать короткую реплику («Да.») соседу, если ASR не поставил
  между ними точку и паузы нет. Отключается через `--no-phrase-smoothing`.
- GigaAM v3 (по умолчанию) обучена только на русском, английские слова в речи она
  распознаёт плохо. Для речи с английскими вставками есть `--asr giga-am-v4`, но она
  на смехе и вздохах иногда вставляет «Yeah», «Okay»
  ([проверка на живых записях](docs/benchmarks.md#проверка-на-живых-записях)).
- Сшивка опирается на эмбеддинги из чанков. Если человек в разных чанках звучит очень
  по-разному (другой микрофон), он может получить два номера. Помогает `--match-threshold`.
- Нет потокового режима: файл обрабатывается целиком.

## Лицензия

MIT
