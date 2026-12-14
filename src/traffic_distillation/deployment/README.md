# Экспорт и квантизация

`export_cpp.py` экспортирует выбранный float32 student в C++ массивы,
фиксирует SHA checkpoint и добавляет эталонные векторы для SELFTEST.
Поддерживается архитектура 29 → 32 → 16 → 2 с ReLU и scratch_lane_v1.

`verify_cpp.py` компилирует native C++ actor, сверяет биты всех параметров,
выходы и действия с PyTorch на синтетических и сохранённых test-входах.
Аппаратная проверка ESP не выдаётся за проверку на Mac.

```bash
python scripts/export_student_cpp.py
python scripts/verify_student_cpp.py
```

Скетч и инструкция: [student_inference](../../../firmware/student_inference/README.md).
Квантизация не выполняется; исходные float32-веса сохраняются.

`serial_student.py` — ограниченный по времени протокол INFO/SELFTEST/INFER,
проверка SHA и номеров запросов. `verify_esp.py` сравнивает настоящий ESP с
PyTorch на сохранённых test-наблюдениях и пишет CSV/JSON с ошибками и временами.

```bash
python -m pip install -r requirements-hardware.txt
python scripts/verify_esp_student.py --port /dev/cu.usbserial-110 --samples 500
```

Перед запуском нужно закрыть Serial Monitor. Unit-тесты протокола используют
mock-транспорт с `hardware_tested=False`, не открывают порт и не заменяют
физическую проверку, которую пользователь запускает отдельно.

`hybrid.py` — hardware-in-the-loop: A0 управляется ESP, B0 — локальным student.
Одна команда сравнивает это с Mac/Mac на одних test-сценариях, сохраняет
решения, входы, метрики, времена, sampled trace SHA и графики. Есть кэш
готовых сценариев и продолжение после прерывания; fallback на Mac отсутствует.

```bash
python scripts/run_hybrid_student.py --port /dev/cu.usbserial-110 --open
```

[Инструкция и smoke-запуск](../../../firmware/student_inference/HYBRID_RUN.md).
