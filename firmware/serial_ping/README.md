# Проверка Mac ↔ ESP32-WROOM-32

Скетч `serial_ping.ino` принимает строки на 115200 baud: `PING` → `PONG`,
`PING 1` → `PONG 1`. Строка должна завершаться переводом строки. GPIO и
нейросеть не используются. Этот шаг предполагает отладочную плату с USB-UART.

1. Открыть `serial_ping.ino` в Arduino IDE.
2. Выбрать точную ESP32-плату, либо `ESP32 Dev Module` для подходящей обычной
   ESP32-платы. Не выбирать S3. Выбрать порт платы в Tools → Port.
3. Нажать Upload. Если подключение застряло на Connecting, удерживать BOOT
   до начала записи и отпустить; это зависит от автосброса конкретной платы.
4. Открыть Serial Monitor, выбрать **115200** и **Newline** или **Both NL & CR**.
   Отправить `PING` заглавными буквами. Ожидается `PONG`.
5. Закрыть Serial Monitor перед запуском Python.

Из корня проекта:

```bash
.venv/bin/python -m pip install -r requirements-hardware.txt
.venv/bin/python scripts/check_esp_serial.py --list
.venv/bin/python scripts/check_esp_serial.py --port /dev/cu.usbserial-110
```

Заменить порт на фактический. Скрипт отправляет пять разных номеров и
проверяет ответы; загрузочные сообщения игнорируются. При неответе завершается
с ошибкой. `--boot-wait 4` увеличивает ожидание запуска после открытия порта.
Скрипт не прошивает плату. Round-trip включает USB/UART и ожидание ответа,
это не время inference. Успешная проверка не означает, что модель уже на ESP.
