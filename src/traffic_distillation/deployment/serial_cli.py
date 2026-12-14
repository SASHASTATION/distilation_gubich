"""Translate uncaught POSIX serial configuration errors into a useful CLI message."""


def run_serial_cli(entrypoint):
    try:
        return entrypoint()
    except Exception as exc:
        try:
            import termios
        except ImportError:
            raise exc
        if not isinstance(exc, termios.error):
            raise
        raise SystemExit(
            f'Ошибка настройки Serial: {exc}.\n'
            'Система не смогла выполнить операцию с Serial-портом.\n'
            'Закрой Arduino IDE/Serial Monitor и другие программы с доступом к плате.\n'
            'Отключи USB, подожди несколько секунд и подключи плату снова.\n'
            'Проверь имя порта и повтори команду. Скорость остаётся 115200; прошивку менять не нужно.'
        ) from None
