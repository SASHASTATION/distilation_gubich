# Внешние зависимости

| Submodule | Зафиксированный commit | Содержимое | Лицензия |
| --- | --- | --- | --- |
| [Universal-Light](https://github.com/wmn7/Universal-Light) | `1299cecab9ed7752b9d84787b6de8a51c5f1bec1` | UniTSA, исходные сценарии и teacher checkpoint | MIT |
| [TransSimHub](https://github.com/Traffic-Alpha/TransSimHub) | `cdb87ce307cc988ff10063ae25d25e16b603f7f6` | Библиотека tshub для симуляции | Apache-2.0 |

Проверка версий: `git submodule status`. После клонирования:
`git submodule update --init --recursive`.

Собственные адаптеры находятся в `src/traffic_distillation/`.
Локальные правки внешнего кода сохраняются в `patches/`.
Submodule фиксирует исходники, но сам по себе не устанавливает Python-пакет.
Сейчас tshub установлен из GitHub на том же commit; установка не editable.
При необходимости разработки самой библиотеки можно подключить её локально:

```bash
python -m pip install --no-deps -e ./third_party/TransSimHub
```

Лицензии внешних репозиториев и уведомления об авторстве сохранены внутри
submodule. Корневая MIT-лицензия относится к собственному коду проекта.
