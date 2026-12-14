# Компактная модель

`model.py`: StudentMLP `29 → 32 → 16 → 2`, ReLU, 1 522 параметра.
Входы и действия совпадают со scratch teacher; critic отсутствует.
`kd_loss` сочетает мягкий KL с температурой и cross-entropy по действию teacher.
`load_student` загружает initial/best/last checkpoint; `predict` возвращает
запрос фазы для существующего SUMO evaluator.

Обучение: `python scripts/train_student.py`.
[Протокол и артефакты](../../../experiments/distillation/README.md).
