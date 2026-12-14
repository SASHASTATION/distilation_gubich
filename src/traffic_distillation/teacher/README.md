# Адаптер teacher

`rollout.py` связывает checkpoint UniTSA со средой авторов и выполняет один
эпизод без обучения. Команда: `python scripts/run_teacher.py`.
Оригинальный код хранится в `third_party/Universal-Light/` и не изменён.
Разбор цикла и формата данных: `docs/teacher_baseline.md`.

`observations.py` кодирует один кадр состояния светофора по правилам UniTSA.
`validate_scenario.py` проверяет оба светофора своей подготовленной сети:
признаки совпадают с оригинальным encoder, наблюдения принимаются checkpoint.
Команда: `python scripts/validate_unitsa_scenario.py`.
Она использует scripted KEEP; тестовые предсказания teacher не применяются.

`two_intersections.py` запускает отдельный процесс с собственной моделью для
каждого перекрёстка. Координатор ведёт общую симуляцию, хранит отдельные
истории и вызывает нужную модель только при готовности её светофора.
Команда: `python scripts/run_two_teachers.py --visualize --open`.
Проверены 600 секунд реального управления A0/B0 и replay обоих сигналов.

UniTSA — историческая ветка. В финальном pipeline используется собственный
scratch teacher; сбор данных и дистилляция реализованы в `distillation/train.py`.

`scratch_env.py` — отдельная среда собственного teacher: прямое управление
через libsumo, 29 локальных признаков, запрос двух фаз через каждые 5 секунд,
границы зелёного 10–50 с и жёлтый 3 с. `SharedWorldVecEnv` передаёт PPO два
связанных потока опыта из одной симуляции. `scratch.py` создаёт PPO + MLP
со случайными весами, выбирает checkpoint по validation и проверяет test.
Команда: `python scripts/train_scratch_teacher.py`.
[Полный протокол](../../../experiments/teacher_scratch/README.md).

`study.py` запускает большую серию с отдельными training seed, атомарными
автосохранениями, возобновлением, CSV/PNG и HTML-страницей графиков.
Подготовка: `python scripts/train_scratch_study.py --prepare-only`;
обучение или продолжение: `python scripts/train_scratch_study.py`.
[Инструкция большой серии](../../../experiments/teacher_scratch/LARGE_RUN.md).
