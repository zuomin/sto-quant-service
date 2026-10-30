"""统一错误类型；响应体为 {"error": "<中文说明>"}。"""

from __future__ import annotations


class ApiError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


def bad_request(msg: str) -> ApiError:
    return ApiError(400, msg)


def not_found(msg: str) -> ApiError:
    return ApiError(404, msg)


def conflict(msg: str) -> ApiError:
    return ApiError(409, msg)


def too_large(msg: str) -> ApiError:
    return ApiError(413, msg)
