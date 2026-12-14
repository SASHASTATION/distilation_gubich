# Работа с репозиторием

Код проекта расположен в корне `SASHASTATION/distilation_gubich`.
Вложенный репозиторий `traffic-distillation-code` больше не используется.

## Клонирование

```bash
git clone --recurse-submodules https://github.com/SASHASTATION/distilation_gubich.git
cd distilation_gubich
```

UniTSA/TransSimHub закреплены как настоящие submodule с адресами в `.gitmodules`.
Финальный PPO/KD/student pipeline не использует их; они нужны историческим экспериментам.

## Отправка дальнейших изменений

Из корня `distilation_gubich`:

```bash
git status
git add .
git commit -m "Describe changes"
git push
```

Внутри проекта не нужно создавать ещё один Git-репозиторий.

## Артефакты

В этой публикации находятся код, небольшие входные сценарии, документация и
прошивка со встроенными float32-весами. Полные `results/`, Python-checkpoint,
видео и `.venv` не включены. Они сохранены в исходном проекте и архиве сдачи.
Для повторного просмотра сохранённых результатов скопировать `results/` и
`checkpoints/` из архива; Git их игнорирует. Описание экспериментов и чисел
сохранено в Markdown. Установка и команды — в README.
