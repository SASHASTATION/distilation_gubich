# Команды запуска

## Финальный pipeline

| Команда | Назначение |
|---|---|
| `train_scratch_study.py` | PPO-teacher с нуля, пять training seed, validation и test |
| `train_student.py` | KD + DAgger, ранняя остановка, best checkpoint и test |
| `compare_student.py --open` | Диаграммы готового сравнения teacher/student/baseline |
| `visualize_student.py --open` | Новое MP4 student против baseline; оба узла на Mac, ESP не нужна |
| `export_student_cpp.py` | Экспорт float32-весов student |
| `verify_student_cpp.py` | Native C++ против PyTorch |
| `verify_esp_student.py --port <PORT>` | Физическая проверка ESP/Python |
| `run_hybrid_student.py --port <PORT> --open` | A0 на ESP, B0 на Mac; сравнение с Mac/Mac |
| `package_submission.py` | ZIP с исходниками, всеми результатами и весами, без `.venv` |

Запуск: `python scripts/<команда>`. Аргументы доступны через `--help`.
Для нового видео доступны `--profile balanced|tidal_peak`, `--seed 1201` (до 1210),
`--baseline always_switch|queue_greedy`, `--fps 10`, `--preview-only`.
Инструкция сдачи: [docs/SUBMISSION.md](../docs/SUBMISSION.md).

## Исторические команды и исходный SUMO-пример

Скрипты здесь — короткие точки входа. Логика находится в `src/traffic_distillation/`.
`_bootstrap.py` позволяет запускать их из checkout без установки пакета.
Каждая команда поддерживает `--help`. Команды запуска и обычных графиков
принимают `--experiment <путь к TOML>`, replay teacher — каталог готового прогона,
генератор сценария — `--output-dir`.

| Команда | Назначение |
| --- | --- |
| `inspect_network.py` | Прочитать сеть и показать светофоры |
| `run_simulation.py` | Выполнить SUMO-прогон и сохранить XML в отдельный каталог |
| `run_teacher.py` | Выполнить один прогон готового UniTSA на авторском сценарии |
| `visualize_teacher.py` | Создать видео, превью и HTML-плеер последнего прогона teacher |
| `prepare_two_intersections.py` | Сгенерировать сеть, спрос, маршруты и детекторы для UniTSA |
| `validate_unitsa_scenario.py` | Проверить наблюдения A0 и B0 и совместимость с checkpoint |
| `run_two_teachers.py` | Два отдельных процесса UniTSA: по одному на A0 и B0 |
| `visualize_two_teachers.py` | Replay двух моделей с сигналами и локальными решениями |
| `compare_controllers.py` | Парное сравнение fixed-time, Always SWITCH и двух UniTSA |
| `plot_network.py` | Сохранить рисунок сети |
| `plot_traffic.py` | Сохранить график количества машин |
| `animate_traffic.py` | Сохранить видео движения машин |

У `plot_traffic.py` и `animate_traffic.py` параметр `--input-dir` выбирает каталог результатов прогона;
по умолчанию используются сохранённые результаты `reference/`.

У `run_teacher.py` отдельная конфигурация `experiments/unitsa_teacher/experiment.toml`
и параметр `--seconds` для изменения длительности. Это прогон авторского сценария;
`run_two_teachers.py` использует собственную сеть `two_intersections_unitsa`.
Разбор: `docs/teacher_baseline.md`.

`visualize_teacher.py` автоматически выбирает последний завершённый прогон
с `tls_states.xml`. Можно указать `--input-dir results/unitsa_teacher/runs/run-...`.
`--preview-only` сохраняет только PNG; `--fps 10` задаёт 10 кадров в секунду,
что для текущей записи SUMO означает ускорение воспроизведения в 10 раз.
Для MP4 нужен ffmpeg. Визуализация читает записанные данные и не запускает
модель повторно.

Генерация своего совместимого сценария и проверка:

```bash
python scripts/prepare_two_intersections.py
python scripts/validate_unitsa_scenario.py
```

Генератор поддерживает `--profile balanced|tidal_peak`, `--seed`, `--vehicles`, `--period`, `--detector-length`
и `--output-dir`. Проверка выполняет 60 секунд с scripted KEEP и сохраняет
пример наблюдений; это не teacher rollout и не обучающие метки.

Запуск двух моделей и просмотр:

```bash
python scripts/run_two_teachers.py --visualize --open
```

Каждая модель загружается в собственном процессе и получает только состояние
своего перекрёстка. По умолчанию используется `two_intersections_unitsa`,
600 секунд. Доступны `--seconds` и `--experiment`. Для запуска без рендера
достаточно `python scripts/run_two_teachers.py`.
После завершения процессов видео строится из записанных данных.

Для просмотра уже сохранённого прогона без повторного запуска моделей:

```bash
python scripts/visualize_two_teachers.py --open
```

Можно указать `--input-dir`, `--fps` и `--preview-only`. Для MP4 нужен ffmpeg;
HTML и MP4 хранятся рядом и открываются локально.

Сравнение трёх контроллеров:

```bash
python scripts/compare_controllers.py
```

По умолчанию — 15 прогонов на seed 42–46, по 600 секунд. Доступны
`--experiment`, `--seeds` и `--seconds`. Команда сохраняет итоговую таблицу,
CSV, PNG/PDF-графики, протокол и исходные данные в `comparisons/` внутри
каталога результатов сценария. Полный протокол — в
`src/traffic_distillation/evaluation/README.md`.

Динамический спрос на той же сети:

```bash
python scripts/prepare_two_intersections.py --profile tidal_peak --vehicles 1200 --period 0.8
python scripts/compare_controllers.py --experiment experiments/two_intersections_tidal/experiment.toml --seeds 101 102 103 104 105
```

По умолчанию tidal_peak записывается в отдельный каталог. Четыре режима
занимают равные четверти номинального горизонта `vehicles × period`;
после него добавляются 120 секунд без новых отправлений.
