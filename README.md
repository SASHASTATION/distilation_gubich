# Traffic Distillation

> **Код и выбранные обученные модели.** В Git включены `selected_teacher.zip`,
> его JSON и `best.pt` student. Встроенные float32-веса C++ сохранены в прошивке.
> Полные результаты экспериментов, промежуточные checkpoint, видео и `.venv`
> доступны в исходном проекте и отдельном архиве сдачи.
> Команды просмотра готовых результатов требуют восстановления `results/`.
> Работа с Git-репозиторием: [UPLOAD.md](UPLOAD.md).

Управление двумя связанными перекрёстками SUMO: обучение PPO-teacher с нуля,
дистилляция в компактный student и выполнение student на ESP32-WROOM-32.
Проект работает без `sumo-gui`; графики и видео создаются средствами Python.

**Итоговый teacher — собственный PPO + MLP.** UniTSA и TransSimHub сохранены
как внешние зависимости предварительного этапа; финальный pipeline их не использует.

## Результат

- Teacher actor: **73 986 параметров**, student: **1 522**, сокращение **48,6×**.
- Student: **29 → 32 → 16 → 2**, ReLU, float32; обучение по KL/CE и один раунд DAgger.
- Изменение Cost student относительно teacher: **−0,84%** на balanced и **+0,40%** на tidal_peak.
- ESP: **500** аппаратных сравнений, **100%** совпадений выбранных фаз, максимальная ошибка logits **9,54 × 10⁻⁷**.
- Смешанное управление: **20 сценариев, 40 прогонов, 2 400 запросов к ESP**; фазы и дорожные метрики совпали с Mac/Mac.
- Медиана inference на ESP — **53 мкс**. Это время вычисления модели; USB round-trip составляет около **28,7 мс**.

На финальном тестовом наборе, среднее десяти сценариев каждого профиля:

| Контроллер | Balanced: Cost ↓ | Tidal peak: Cost ↓ |
|---|---:|---:|
| Teacher PPO | 5.452 | 26.806 |
| Student | 5.406 | 26.913 |
| Always SWITCH | 5.653 | 38.203 |
| Queue greedy | 5.128 | 27.269 |

Cost — составной индекс заторов, усреднённый по времени, а не секунды ожидания.
RL не превосходит queue greedy во всех случаях. Основной результат — сохранение
качества после сжатия и корректный перенос на микроконтроллер.

**Начать проверку:** [инструкция для сдачи](docs/SUBMISSION.md).
**Подробные результаты и материал для презентации:**
[полное описание](docs/project_results_for_presentation.md).

## Быстрая демонстрация без ESP

В текущем checkout с настроенным окружением:

```bash
source .venv/bin/activate
python scripts/compare_student.py --open
python scripts/visualize_student.py --open
```

Первая команда строит диаграммы из сохранённых результатов; повторного обучения нет.
Вторая запускает student и Always SWITCH на одном тестовом потоке, записывает
сравнительное MP4 и открывает HTML-плеер. Оба перекрёстка работают на Mac.
600 секунд симуляции показываются примерно за минуту. Для MP4 нужен `ffmpeg`.
Варианты: `--profile balanced`, `--baseline queue_greedy`, `--seed 1202`.

Готовое видео: `results/student_videos/presentation-tidal-1201/comparison.mp4`.
Оно включено в архив сдачи; видео и полные результаты не хранятся в Git.

## Установка на другом компьютере

Проверенное окружение: macOS, Python **3.13.0**, CPU; версии пакетов сохранены
в `requirements.txt`. Полный снимок включает зависимости исторической UniTSA-ветки.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-hardware.txt
python -m pip install --no-deps --no-build-isolation -e .
python -m pip check
```

Для финального pipeline без исторической UniTSA-ветки можно установить прямые
зависимости через `python -m pip install -e '.[hardware]'`; это установка с
диапазонами версий, а не восстановление точного снимка окружения.
`ffmpeg` устанавливается отдельно, например `brew install ffmpeg` на macOS.
Работа на других ОС отдельно не проверялась; механизм блокировки обучения использует `fcntl`.

Выбранные teacher и student уже включены в Git по путям из раздела «Структура».
Для просмотра готовых диаграмм и видеопрогонов нужны также `results/` из архива
сдачи: там находятся метрики, manifest и сгенерированные test-сценарии.
Промежуточные веса и полные прогоны исключены из Git намеренно.
Для исторических UniTSA-команд также нужны submodule:

```bash
git submodule update --init --recursive
```

Архив сдачи уже содержит файлы обоих внешних репозиториев и их лицензии.
Установка tshub из полного снимка требует доступа к GitHub.

## Основные команды

Все команды выполняются из корня проекта в активированном окружении.

| Команда | Назначение |
|---|---|
| `python scripts/compare_student.py --open` | Диаграммы финальных сохранённых результатов |
| `python scripts/visualize_student.py --open` | Новое сравнительное видео без ESP |
| `python scripts/verify_student_cpp.py` | Сравнение C++ и PyTorch на Mac; нужен C++ compiler |
| `python scripts/train_scratch_study.py` | Большая серия teacher: 5 seed × примерно 1 млн переходов |
| `python scripts/train_student.py` | KD + DAgger, validation, ранняя остановка и test student |
| `python scripts/export_student_cpp.py` | Экспорт весов best.pt в C++ |
| `python scripts/verify_esp_student.py --port <PORT> --samples 500` | Проверка прошитой ESP против PyTorch |
| `python scripts/run_hybrid_student.py --port <PORT> --open` | Парное сравнение Mac/Mac и ESP/Mac |
| `python scripts/package_submission.py` | Архив сдачи с результатами, весами и SHA-256 manifest |
| `python -m unittest discover -s tests -v` | Автоматические проверки, без физической ESP |

На Mac длительный запуск можно предварить `caffeinate -i`.
Обучение для демонстрации не требуется. Новые независимые серии следует писать
в новые `--run-dir`; продолжение исходного обучения рассчитано на исходный checkout
и проверяет сохранённые конфигурации и SHA исходников.

Протоколы: [teacher](experiments/teacher_scratch/LARGE_RUN.md),
[student](experiments/distillation/README.md),
[прошивка](firmware/student_inference/README.md),
[смешанный запуск](firmware/student_inference/HYBRID_RUN.md).

## Структура

```text
src/traffic_distillation/
  simulation/       Генерация дорожных сетей и потоков, SUMO/TraCI
  teacher/          Scratch PPO, общая среда двух узлов; исторические UniTSA-адаптеры
  student/          Компактная MLP, KD loss и загрузка checkpoint
  distillation/     Сбор примеров, KD + DAgger, validation и test
  evaluation/       Исторические сравнительные прогоны
  visualization/    Графики, видео и сравнительные диаграммы
  deployment/       Float32 C++ export, Serial parity и hardware-in-the-loop
scripts/            Точки входа и упаковка сдачи
experiments/        Конфигурации и исходные дорожные сценарии
firmware/           Arduino-скетчи Serial и student для ESP32-WROOM-32
checkpoints/        Все сохранённые веса, включая выбранные teacher/student
results/            Сохранённые прогоны, данные, метрики, графики и видео
third_party/        Закреплённые версии Universal-Light и TransSimHub
tests/              Автоматические проверки
docs/               Протоколы, инструкция сдачи и описание результатов
```

Выбранные модели: `checkpoints/teacher_scratch/large-study/selected_teacher.zip`
и `checkpoints/student/student-mlp/best.pt`.
Список финальных результатов: [results/README.md](results/README.md).

## Ограничения

Сеть состоит из двух перекрёстков с фиксированной геометрией и двумя профилями
спроса. Student обучался с одним seed. Универсальность на других сетях,
энергопотребление и ускорение относительно teacher на одном устройстве не измерялись.
Используется float32 без квантизации. Реальные датчики и исполнительные цепи светофора
не подключены. В смешанном запуске SUMO ждёт ответа ESP: подтверждена корректность
переноса в виртуальном времени, жёсткие real-time гарантии не заявляются.

## Лицензия и внешние работы

[MIT](LICENSE) для собственного кода. Лицензии внешних репозиториев сохранены
в `third_party/`; их версии и происхождение описаны [здесь](third_party/README.md).
История работы с UniTSA: [первый прогон](docs/teacher_baseline.md),
[дообучение](experiments/teacher_finetune/README.md).
Метаданные цитирования — [CITATION.cff](CITATION.cff).
