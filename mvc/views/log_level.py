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
