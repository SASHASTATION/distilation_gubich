# Визуализация

`student_comparison.py`: итоговые столбчатые диаграммы teacher/student/baseline
на общих test-сценариях. Запуск: `python scripts/compare_student.py --open`.
`student_video.py`: запись финального student против Always SWITCH или queue
greedy на одном SUMO-сценарии, оба узла на Mac. Запуск:
`python scripts/visualize_student.py --open`; для одного PNG — `--preview-only`.
Ниже описаны визуализации исторических этапов.

`network.py` рисует карту, `traffic.py` — график из summary.xml,
`animation.py` — видео из trajectories.xml. Команды находятся в `scripts/`.
По умолчанию графики сохраняются без открытия окна; `--show` открывает окно.
Для анимации нужен внешний ffmpeg.

`teacher.py` создаёт отдельный replay авторского сценария UniTSA:
машины, реальные сигналы, решения teacher, счётчики и временная шкала.
Команда `python scripts/visualize_teacher.py` использует последний готовый
прогон teacher с записью сигналов и сохраняет MP4, PNG и HTML-плеер.

`two_teachers.py` показывает свою сеть с двумя независимыми процессами UniTSA:
общую карту, крупный план каждого светофора, реальные сигналы и временные
шкалы решений. Команда: `python scripts/visualize_two_teachers.py --open`.
Для неё нужен завершённый `scripts/run_two_teachers.py`.
