class OptimizationError(Exception):
    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class DependencyMissingError(OptimizationError):
    pass


class UnsupportedFormatError(OptimizationError):
    pass


class CalibrationDataError(OptimizationError):
    pass

