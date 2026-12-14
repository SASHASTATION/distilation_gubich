"""Verify the serial_ping sketch; no flashing or model inference is performed."""

import argparse
import sys
import time


def ping(connection, number, timeout):
    connection.reset_input_buffer()
    message = f'PING {number}'
    expected = f'PONG {number}'
    start = time.perf_counter()
    connection.write((message + '\n').encode('ascii'))
    connection.flush()
    received = []
    while time.perf_counter() - start < timeout:
        line = connection.readline().decode('ascii', errors='replace').strip()
        if line == expected:
            return (time.perf_counter() - start) * 1000
        if line:
            received.append(line)
    raise TimeoutError(f'Нет ответа {expected!r}. Получено: {received[-5:]}. '
                       'Проверь скетч, скорость 115200 и закрытие Serial Monitor.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', help='For example /dev/cu.usbserial-110')
    parser.add_argument('--list', action='store_true', help='List serial ports without opening them')
    parser.add_argument('--count', type=int, default=5)
    parser.add_argument('--timeout', type=float, default=3)
    parser.add_argument('--boot-wait', type=float, default=2)
    args = parser.parse_args()
    if args.count < 1 or args.timeout <= 0 or args.boot_wait < 0:
        parser.error('count/timeout должны быть положительными; boot-wait ≥ 0')
    try:
        import serial
        from serial.tools import list_ports
    except ImportError:
        parser.exit(1, 'Установи зависимость: .venv/bin/python -m pip install -r requirements-hardware.txt\n')
    if args.list:
        for port in list_ports.comports():
            print(f'{port.device}: {port.description}')
        return
    if not args.port:
        parser.error('Укажи --port или используй --list')
    try:
        with serial.Serial(port=None, baudrate=115200, timeout=0.1, write_timeout=1, exclusive=True) as connection:
            # Set control lines before opening: do not intentionally reset or
            # flash the board. Some USB bridges can still pulse them on open.
            connection.dtr = False
            connection.rts = False
            connection.port = args.port
            connection.open()
            time.sleep(args.boot_wait)
            for number in range(1, args.count + 1):
                elapsed = ping(connection, number, args.timeout)
                print(f'PING {number} -> PONG {number} | round-trip {elapsed:.1f} ms', flush=True)
                time.sleep(0.1)
        print(f'OK: {args.count}/{args.count} ответов. Mac ↔ ESP работает.')
    except (serial.SerialException, OSError, TimeoutError) as exc:
        parser.exit(1, f'Ошибка Serial: {exc}\n')


if __name__ == '__main__':
    main()
