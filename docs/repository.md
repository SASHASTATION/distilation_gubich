# Устройство репозитория

## Исходники и команды

`src/traffic_distillation/` — один Python-пакет, чтобы имена `simulation`,
`teacher` и `evaluation` не конфликтовали с чужими пакетами. Модули можно
импортировать без запуска симуляций, построения графиков или обучения.

`scripts/` — короткие точки входа с аргументами командной строки. Логика
живёт в пакете, поэтому позже её смогут переиспользовать тесты и ноутбуки.
`pyproject.toml` описывает установку пакета и его прямые зависимости.
`requirements.txt` сохраняет точные версии всего подготовленного окружения,
включая библиотеки teacher и student. Сам проект устанавливается отдельно
через `pip install --no-deps --no-build-isolation -e .`.

## Границы компонентов

| Компонент | Ответственность | Состояние |
| --- | --- | --- |
| `simulation/` | SUMO, TraCI, генерация совместимого сценария и детекторов | Работает |
| `visualization/` | Графики, видео student/baseline и исторический replay UniTSA | Работает |
| `teacher/` | Scratch PPO и общая среда двух узлов; исторические UniTSA-адаптеры | Завершена серия пяти seed |
| `student/` | MLP 29–32–16–2, KL/CE и загрузка checkpoint | Обучен и проверен |
| `distillation/` | KD + DAgger, validation, early stopping, test | Завершено |
| `evaluation/` | Исторические сравнительные прогоны | Сохранены; финальные оценки также реализованы в teacher/distillation |
| `deployment/` | Float32 C++ export, Serial parity и HIL | Проверено на Mac и ESP; квантизация не выполняется |
| `firmware/` | C/C++ inference на ESP32-WROOM-32 | Проверен физический HIL |

Финальная ветка не использует UniTSA: teacher обучен с нуля с PPO.
Обучение, дистилляция и аппаратная проверка описаны в [полном отчёте](project_results_for_presentation.md).

## Где хранить данные

| Что | Где |
| --- | --- |
| Сеть, маршруты и настройки собственного сценария | `experiments/<сценарий>/` |
| Вариант собственной сети для UniTSA, без U-turn и с E2-детекторами | `experiments/two_intersections_unitsa/` |
| Выбор авторского сценария для первого teacher-прогона | `experiments/unitsa_teacher/experiment.toml` |
| Сценарии и исходный checkpoint авторов UniTSA | `third_party/Universal-Light/` |
| Собственные веса и экспортированные модели | `checkpoints/` |
| XML и настройки отдельного прогона | `results/<сценарий>/runs/run-*/` |
| Проверка входов UniTSA и примеры наблюдений без обучающих меток | `results/two_intersections_unitsa/runs/validation-*/` |
| Два независимых teacher-процесса и их локальные решения | `results/two_intersections_unitsa/runs/teacher-*/` |
| Графики и видео | `results/<сценарий>/figures/` и `videos/` |
| Сравнительные таблицы, протокол и исходные данные парных прогонов | `results/<сценарий>/comparisons/comparison-*/` |
| Итоговые материалы для статьи | `docs/paper/` |
| Набор наблюдений и ответов teacher | `results/distillation/runs/student-mlp/samples/` |
| Финальный test student и диаграммы | `results/distillation/runs/student-mlp/` |
| Физическая серия ESP/Mac | `results/hardware/runs/hybrid-study/` |

`results/two_intersections/reference/` сохраняет прежний пример, а новые
прогоны получают отдельные каталоги. Seed старого примера неизвестен;
seed новых запусков задаётся в TOML. Три исходных XML reference отслеживаются
Git, новые результаты и собственные веса игнорируются.
Игнорирование не удаляет файлы: они сохраняются локально и полностью
включаются в [архив сдачи](SUBMISSION.md).

Путь по умолчанию определяется относительно исходников checkout. Пути внутри
TOML — относительно этого TOML, независимо от рабочей директории терминала.
Это исследовательский репозиторий: для запуска нужны checkout и папка
`experiments/`; перенос одного wheel без сценариев пока не предусмотрен.

## Внешний код

`third_party/` содержит submodule с закреплёнными commit. Перемещение папок
не меняет версии teacher или tshub. Правки для внешнего кода хранятся как
патчи в `patches/`; адаптеры проекта пишутся в `src/`.
