#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from abc import ABCMeta, abstractmethod
from typing import TypeVar, Generic, TYPE_CHECKING

from linktools import utils
from linktools.core import environ
from linktools.decorator import timeoutable
from linktools.errors import Error

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable
    from typing import Any, IO
    from linktools.types import TimeoutType
    from linktools.runtime import Process
    from linktools.core import Tool

BridgeType = TypeVar("BridgeType", bound="Bridge")
DeviceType = TypeVar("DeviceType", bound="BaseDevice")

class BridgeError(Error):
    pass


class Bridge(Generic[DeviceType], metaclass=ABCMeta):

    def __init__(
            self,
            tool: "Tool",
            options: "Iterable[str]" = None,
            error_type: "Callable[[str], BridgeError]" = BridgeError
    ):
        self._tool = tool
        self._options = options or []
        self._error_type = error_type

    @abstractmethod
    def list_devices(self, alive: bool = None) -> "Generator['DeviceType', None, None]":
        """
        获取所有设备列表
        :param alive: 只显示在线的设备
        :return: 设备对象
        """
        pass

    def popen(self, *args: "Any", **kwargs) -> "Process":
        """
        执行命令
        :param args: 命令参数
        :param kwargs: 其他参数
        :return: 返回进程对象
        """
        return self._tool.popen(
            *(*self._options, *args),
            **kwargs
        )

    @timeoutable
    def exec(self, *args: "Any",
             timeout: "TimeoutType" = None,
             stdin: "int | IO" = None, stdout: "int | IO" = None, stderr: "int | IO" = None,
             log_output: bool = False, ignore_errors: bool = False,
             kill_on_return: bool = True) -> str:
        """
        执行命令
        :param args: 命令参数
        :param timeout: 超时时间
        :param stdin: 标准输入，默认为PIPE
        :param stdout: 标准输出，默认为PIPE
        :param stderr: 标准错误，默认为PIPE
        :param log_output: 把输出打印到logger中
        :param ignore_errors: 忽略错误，报错不会抛异常
        :param kill_on_return: 在返回时是否杀掉进程
        :return: 返回输出结果
        """
        import subprocess

        if stdin is None:
            stdin = subprocess.PIPE
        if stdout is None:
            stdout = subprocess.PIPE
        if stderr is None:
            stderr = subprocess.PIPE

        process = self.popen(*args, stdin=stdin, stdout=stdout, stderr=stderr)
        try:
            return self._exec(
                process,
                timeout=timeout,
                log_output=log_output,
                ignore_errors=ignore_errors
            )
        finally:
            if kill_on_return:
                try:
                    process.recursive_kill()
                finally:
                    process.close()

    def _exec(self, process: "Process", timeout: "TimeoutType", log_output: bool, ignore_errors: bool) -> str:
        logger = environ.get_logger("device") if log_output else None
        stdout_parts = []
        stderr_parts = []
        for _out, _err in process.fetch(timeout=timeout):
            if _out is not None:
                stdout_parts.append(_out)
                if logger is not None:
                    data: str = _out.decode(errors="ignore") if isinstance(_out, bytes) else _out
                    data = data.rstrip()
                    if data:
                        logger.info(data)
            if _err is not None:
                stderr_parts.append(_err)
                if logger is not None:
                    data: str = _err.decode(errors="ignore") if isinstance(_err, bytes) else _err
                    data = data.rstrip()
                    if data:
                        logger.error(data)

        if not ignore_errors:
            code = process.poll()
            if code is None:
                timeout.ensure(
                    self._error_type,
                    f"Timeout when executing command: {utils.list2cmdline(process.args)}"
                )
            if code not in (0, None):
                err = stderr_parts[0][:0].join(stderr_parts) if stderr_parts else None
                if isinstance(err, bytes):
                    err = err.decode(errors="ignore")
                    err = err.strip()
                elif isinstance(err, str):
                    err = err.strip()
                if err:
                    raise self._error_type(err)

        out = stdout_parts[0][:0].join(stdout_parts) if stdout_parts else None
        if isinstance(out, bytes):
            out = out.decode(errors="ignore")
            out = out.strip()
        elif isinstance(out, str):
            out = out.strip()

        return out or ""


class BaseDevice(metaclass=ABCMeta):

    @property
    @abstractmethod
    def id(self) -> str:
        """
        获取设备号
        :return: 设备号
        """
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        """
        获取设备号
        :return: 设备名
        """
        pass

    @abstractmethod
    def copy(self, **kwargs) -> "DeviceType":
        """
        获取设备名
        :return: 设备对象
        """
        pass

    @property
    def pretty_id(self) -> str:
        """
        获取可读的设备号信息
        :return: 设备号信息
        """
        name = utils.ignore_errors(lambda: f"({self.name})", default="")
        return f"{self.id} {name}" if name else ""


def list_devices(alive: bool = None) -> "Generator['BaseDevice', None, None]":
    """
    获取所有设备列表（包括Android、iOS、Harmony）
    :param alive: 只显示在线的设备
    :return: 设备对象
    """
    from .android import Adb
    for device in Adb().list_devices(alive=alive):
        yield device

    from .ios import GoIOS
    for device in GoIOS().list_devices(alive=alive):
        yield device

    from .harmony import Hdc
    for device in Hdc().list_devices(alive=alive):
        yield device
