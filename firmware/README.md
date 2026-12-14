# ESP32

Текущая плата — ESP32-WROOM-32. Первый шаг реализован в
[serial_ping](serial_ping/README.md): Arduino-скетч PING/PONG и Python-проверка
USB/UART на 115200 baud. Прошивку нужно загрузить через Arduino IDE.

Следующий скетч — [student_inference](student_inference/README.md):
float32 student 29 → 32 → 16 → 2, встроенные веса, SELFTEST и Serial inference.
Экспорт проверен на Mac и на физической ESP32: 500 parity-входов без
расхождений фаз. Завершена полная смешанная серия A0 на ESP, B0 на Mac:
20 сценариев, 40 прогонов, 2 400 запросов к ESP, результат PASS.
Отчёт: `results/hardware/runs/hybrid-study/`.
[Повторный запуск](student_inference/HYBRID_RUN.md).
