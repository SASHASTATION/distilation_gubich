# Проверка и сдача проекта

## Что сдаётся

Самодостаточный архив `traffic-distillation-submission.zip` содержит исходники,
конфигурации, оба внешних репозитория с лицензиями, все сохранённые результаты
и checkpoint. `.venv`, Git metadata, Python cache и системные `.DS_Store`
исключаются. Исходная рабочая папка и результаты при упаковке не изменяются.

Выбранные `selected_teacher.zip`, его JSON и `best.pt` включены в Git.
Полные `results/` и промежуточные checkpoint исключены из Git: для сдачи нужно
передать архив, а при сдаче ссылкой на Git — приложить к ней этот архив.
Файл `traffic-distillation-submission.zip.sha256` рядом с архивом позволяет
проверить его целостность. Публикация или отправка файлов автоматически не выполняется.

## Что посмотреть сначала — без установки

1. [README](../README.md): цель, итоговые модели и основные результаты.
2. [Полный отчёт](project_results_for_presentation.md): метод, протоколы,
   таблицы, ограничения и материал для презентации.
3. `results/distillation/runs/student-mlp/figures/comparison.html`: teacher,
   student и baseline на общих тестовых сценариях.
4. `results/student_videos/presentation-tidal-1201/index.html` или
   `comparison.mp4` в той же папке: наглядное сравнение student и Always SWITCH.
5. `results/hardware/runs/hybrid-study/index.html` и `report.md`: итоговая
   физическая серия ESP/Mac против Mac/Mac.

HTML открывается локально, соседние изображения и видео нужно оставлять рядом.
Зафиксированные результаты доступны без подключения ESP.

## Проверка с Python — без обучения и без ESP

Распаковать архив, перейти в папку `traffic-distillation`.
Установить Python 3.13 и зависимости по [README](../README.md).
Существующую `.venv` с другого компьютера копировать не нужно.

```bash
source .venv/bin/activate
python -m pip check
python scripts/compare_student.py --open
python scripts/visualize_student.py --preview-only --open
python scripts/verify_student_cpp.py --output /tmp/student-cpp-verification.json
```

Сравнение читает сохранённые метрики. Preview действительно заново запускает
600 секунд SUMO для student и baseline, затем сохраняет PNG; `ffmpeg` не нужен.
C++-проверке нужен компилятор `clang++` или `g++`.

Для MP4:

```bash
python scripts/visualize_student.py --open
```

Нужен `ffmpeg` в PATH. Новые записи получают отдельные каталоги
`results/student_videos/`; готовый презентационный ролик не перезаписывается.

Исторические JSON содержат абсолютные пути исходного Mac. Запуск видео и
выбор тестовых сценариев HIL разрешают их относительно текущего checkout,
если соответствующие файлы присутствуют в распакованном архиве.
Исторические отчёты и их SHA при этом не редактируются.

## Автоматические проверки

```bash
python -m unittest discover -s tests -v
```

Тесты запускают короткие SUMO/PPO/KD-проверки во временных папках и используют
mock Serial для протокола ESP. Они не требуют платы и не заменяют физический
эксперимент. Большое обучение пяти teacher повторно не запускается.
Сводка проверки перед упаковкой: [SUBMISSION_CHECKS.md](SUBMISSION_CHECKS.md).

## Где подтверждения результатов

| Этап | Артефакты |
|---|---|
| Teacher: 5 seed | `results/teacher_scratch/runs/large-study/report.md`, `aggregate.json`, `selection_frozen.json` |
| Выбранный teacher | `checkpoints/teacher_scratch/large-study/selected_teacher.zip` и JSON sidecar |
| KD + DAgger | `results/distillation/runs/student-mlp/history.csv`, `report.md`, `offline_test.json`, `compression.json` |
| Выбранный student | `checkpoints/student/student-mlp/best.pt` |
| Финальный test | `results/distillation/runs/student-mlp/test_results.json`, `test_per_seed.csv` |
| Проверка C++ | `firmware/student_inference/verification.json` |
| Ресурсы прошивки | `firmware/student_inference/esp32_build.json` |
| Физическая parity | `results/hardware/runs/esp-parity-c7mw5tsh/report.json` |
| Физический HIL | `results/hardware/runs/hybrid-study/summary.json`, `test_results.json`, `report.md` |
| Новое видео | `results/student_videos/presentation-tidal-1201/`: MP4, PNG, HTML и `recording.json` |

Для каждого этапа следует использовать его собственный тестовый набор.
Сравнивать числа ранней UniTSA-ветки с финальной серией напрямую нельзя:
различаются спрос, горизонты и правила контроллера.

## Если есть ESP32-WROOM-32

Прошить `firmware/student_inference/student_inference.ino` вместе с соседними
заголовками, закрыть Serial Monitor, определить текущий USB-порт.

```bash
python scripts/verify_esp_student.py --port <PORT> --samples 500
python scripts/run_hybrid_student.py --port <PORT> --run-dir results/hardware/runs/submission-check --open
```

Новый `--run-dir` запускает независимую аппаратную проверку, не меняя сохранённый
`hybrid-study`. A0 получает действие от ESP, B0 — от Mac. SUMO ждёт ответа ESP.
Подробности: [прошивка](../firmware/student_inference/README.md),
[HIL](../firmware/student_inference/HYBRID_RUN.md).

## Повторное обучение

Для сдачи повторное обучение не требуется. Конфигурации находятся в
`experiments/teacher_scratch/large.toml` и `experiments/distillation/config.toml`.
Команды и возобновление описаны в инструкциях экспериментов.
Продолжать исходное обучение следует в исходном checkout: оно защищено
проверкой SHA исходников и сохранённых настроек. При переносе использовать
новую независимую серию с новым `--run-dir` и соответствующим каталогом моделей.

## Как заново собрать архив после изменений

Из корня проекта:

```bash
python scripts/package_submission.py
```

Архив и checksum появятся рядом с папкой проекта. Готовый архив не
перезаписывается. Для новой версии задать другое имя:

```bash
python scripts/package_submission.py --output ../traffic-distillation-submission-v2.zip
python scripts/package_submission.py --verify ../traffic-distillation-submission-v2.zip
```

Упаковка автоматически проверяет SHA-256 каждого файла после записи.
Внутри архива `SUBMISSION_MANIFEST.json` содержит список файлов, их размеры,
SHA-256, дату упаковки и базовый Git commit. Включаются также текущие
незакоммиченные исходники; manifest явно указывает `includes_working_tree=true`.

Перед упаковкой не следует одновременно запускать обучение или запись видео:
файлы должны находиться в завершённом состоянии.

## Границы выполненной работы

Реализован учебный исследовательский прототип: обучение политики, её сжатие
и физический inference в контуре SUMO. Не заявляются универсальное превосходство
RL, измеренный выигрыш в энергии, int8-квантизация, управление настоящими
светофорами или жёсткие real-time гарантии. Формальные требования конкретного
учебного задания проверяются отдельно; ФИО, группа и дисциплина добавляются
в презентацию автором.
