"""Bounded ASCII protocol for the ESP32 float32 student sketch."""

from contextlib import contextmanager
import time

import numpy as np


@contextmanager
def open_serial(port, boot_wait=2.0):
    try:
        import serial
    except ImportError as exc:
        raise RuntimeError('Установи зависимость: .venv/bin/python -m pip install -r requirements-hardware.txt') from exc
    connection = serial.Serial(port=None, baudrate=115200, timeout=0.1, write_timeout=1, exclusive=True)
    try:
        connection.dtr = False
        connection.rts = False
        connection.port = port
        connection.open()
        time.sleep(boot_wait)
        connection.reset_input_buffer()
        yield connection
    finally:
        connection.close()


class SerialStudent:
    def __init__(self, connection, timeout=3.0):
        self.connection = connection
        self.timeout = timeout

    def request(self, message, prefix):
        start = time.perf_counter()
        self.connection.write((message + '\n').encode('ascii'))
        self.connection.flush()
        pending = bytearray()
        received = []
        while time.perf_counter() - start < self.timeout:
            chunk = self.connection.readline()
            if not chunk:
                continue
            pending.extend(chunk)
            if len(pending) > 1024:
                raise ValueError('Ответ ESP длиннее 1024 байт')
            if not pending.endswith(b'\n'):
                continue
            line = pending.decode('ascii', errors='replace').strip()
            pending.clear()
            if line.startswith('ERR '):
                raise ValueError(f'ESP: {line}')
            if line.startswith(prefix):
                return line, (time.perf_counter() - start) * 1000
            received.append(line)
            received = received[-5:]
        raise TimeoutError(f'ESP не ответила на {message.split()[0]} за {self.timeout:g} с. '
                           f'Последние строки: {received}. Закрой Serial Monitor и проверь порт/прошивку.')

    def handshake(self, expected_sha):
        line, _ = self.request('INFO', 'INFO ')
        fields = line.split()
        if len(fields) != 8 or fields[:7] != ['INFO', 'student_mlp', 'float32', '29', '32', '16', '2']:
            raise ValueError(f'Неподходящий формат модели ESP: {line}')
        if fields[7] != 'sha256=' + expected_sha:
            raise ValueError('Веса ESP отличаются от best.pt: повтори экспорт и прошивку нужного скетча')
        test, _ = self.request('SELFTEST', 'SELFTEST ')
        if not test.startswith('SELFTEST OK max_abs_error='):
            raise ValueError(f'Проверка модели на ESP не прошла: {test}')
        error = float(test.split('=', 1)[1])
        if not np.isfinite(error) or error < 0:
            raise ValueError('Некорректный результат SELFTEST')
        return dict(checkpoint_sha256=expected_sha, selftest_max_abs_error=error, info=line)

    def infer(self, observation, request_id):
        values = np.asarray(observation, dtype=np.float32)
        if values.shape != (29,) or not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
            raise ValueError('Ожидаются 29 конечных признаков в диапазоне [0, 1]')
        if not 0 <= request_id <= 0xffffffff:
            raise ValueError('request_id must be uint32')
        message = f'INFER {request_id} ' + ' '.join(format(float(value), '.9g') for value in values)
        line, round_trip = self.request(message, 'RESULT ')
        fields = line.split()
        if len(fields) != 6 or int(fields[1]) != request_id:
            raise ValueError(f'Неверный номер/формат ответа: {line}')
        action, elapsed = int(fields[2]), int(fields[5])
        logits = np.array([float(fields[3]), float(fields[4])], dtype=np.float64)
        if action not in (0, 1) or not np.isfinite(logits).all() or not 0 <= elapsed <= 0xffffffff:
            raise ValueError(f'Некорректные значения ответа: {line}')
        return dict(action=action, logits=logits, inference_us=elapsed, round_trip_ms=round_trip)
