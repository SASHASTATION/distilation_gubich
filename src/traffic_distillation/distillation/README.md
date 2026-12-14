# Дистилляция

`train.py` реализует сбор мягких меток зафиксированного teacher,
обучение student с KL/CE, DAgger, раннюю остановку, выбор по SUMO validation,
возобновление и парное сравнение в замкнутой симуляции на новых test-сценариях.
Teacher и входные файлы проверяются по SHA-256; test не участвует в обучении.

Запуск или продолжение: `python scripts/train_student.py`.
Только подготовка: `python scripts/train_student.py --prepare-only`.
[State, loss, разделение данных и результаты](../../../experiments/distillation/README.md).
