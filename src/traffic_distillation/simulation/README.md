# Симуляция

`network.py` читает дорожную сеть; `run.py` запускает SUMO и TraCI без GUI.
Конфигурация берётся из `experiments/<сценарий>/experiment.toml`.
Вызовы собраны в `scripts/inspect_network.py` и `scripts/run_simulation.py`.
Сейчас используется штатная программа светофоров из сети SUMO.

`prepare_unitsa.py` генерирует отдельный сценарий `two_intersections_unitsa`
без U-turn: сеть, 1,800 маршрутов, E2-детекторы, SUMO/TOML-конфигурации
и manifest. Seed и остальные параметры доступны через
`scripts/prepare_two_intersections.py --help`.
`run.py` поддерживает optional `additional` в TOML и сохраняет вывод
E2-детекторов внутри папки прогона.
