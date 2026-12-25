"""Explicit levels for the processing log.

The status bar still shows every status line. The log pane shows a line
only when the caller passes one of these levels. It does not look for
words inside the message.
"""


class LogLevel:
    DEBUG = 10
    INFO = 20
    WARNING = 30
    ERROR = 40

    _NAMES = {
        DEBUG: "DEBUG",
        INFO: "INFO",
        WARNING: "WARNING",
        ERROR: "ERROR",
    }

    @classmethod
    def name(cls, value):
        return cls._NAMES.get(int(value), str(value))

    @classmethod
    def coerce(cls, value):
        """Return None or a known level.

        Strings are rejected. Callers must pass ``None`` or one of the
        integer constants above, and the check happens before any widget
        update.
        """
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError("log level must be a LogLevel value or None")
        if value not in cls._NAMES:
            raise ValueError(f"unknown log level: {value}")
        return int(value)
