# Собственные веса

В Git включены только выбранные модели:

- `teacher_scratch/large-study/selected_teacher.zip` — PPO teacher, seed 31, шаг 752640;
- `teacher_scratch/large-study/selected_teacher.json` — метаданные выбора и SHA-256 teacher;
- `student/student-mlp/best.pt` — student, epoch 100, MLP 29–32–16–2.

Файлы скопированы без изменения из исходного проекта. Абсолютный путь в JSON
teacher фиксирует историческое место обучения; для загрузки использовать путь
`checkpoints/teacher_scratch/large-study/selected_teacher.zip` текущего checkout.
Промежуточные веса остаются исключены из Git. Далее описано содержимое полного
архива экспериментов, которое не целиком включено в Git.

`student/student-mlp/` — начальные, лучшие, финальные и контрольные веса
компактного student; здесь же фиксированная копия teacher и float32 exports.
`last.pt` содержит Adam и состояние обучения для продолжения.
[Дистилляция](../experiments/distillation/README.md).

Здесь сохранены checkpoint student и собственных обученных моделей.
Промежуточные веса и экспортированные бинарные файлы исключены из Git; рядом с каждым
экспериментом нужно сохранять конфигурацию, seed и ссылку на исходный commit.
Исходный teacher уже находится в
`third_party/Universal-Light/save_models/last_rl_model.zip`.

`teacher_reference/` содержит проверяемую по SHA-256 копию исходного teacher
с запретом записи. `teacher_finetune/<run-id>/` содержит PPO checkpoints:
`step-N.zip`, `best.zip` (выбор только по validation) и `last.zip` (конец обучения).
Соседние JSON фиксируют версию признаков и число шагов. Для первого запуска
validation выбрала 0 шагов: `best.zip` не следует называть улучшенной моделью.
Протокол и команды: [teacher_finetune](../experiments/teacher_finetune/README.md).

`teacher_scratch/<run-id>/` — собственный PPO + MLP с нуля. Здесь другой
формат наблюдений (29 признаков) и действий (запрос двух фаз). Он несовместим
с UniTSA runner. [Первый эксперимент](../experiments/teacher_scratch/README.md).

`teacher_scratch/large-study/` — завершённая большая серия с пятью seed.
Сохраняются initial/best/last, все validation-checkpoint и два последних
recovery-checkpoint с Adam/RNG на каждый seed. Итоговый `selected_teacher.zip`
выбирается только по validation. [Запуск и возобновление](../experiments/teacher_scratch/LARGE_RUN.md).
