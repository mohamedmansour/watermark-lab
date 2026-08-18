from __future__ import annotations

import ctypes
import json
import os
import sys
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Lock, Thread
from typing import Any, Iterator


class WebUIRenderError(RuntimeError):
    pass


def _library_names() -> tuple[str, ...]:
    if sys.platform == "win32":
        return ("webui_ffi.dll",)
    if sys.platform == "darwin":
        return ("libwebui_ffi.dylib",)
    return ("libwebui_ffi.so",)


def find_library(explicit_path: Path | None = None) -> Path:
    candidates: list[Path] = []
    if explicit_path is not None:
        candidates.append(explicit_path)
    root = Path(__file__).resolve().parents[1]
    for name in _library_names():
        candidates.extend(
            (
                root / "backend" / "native" / name,
                root / name,
                Path("/usr/local/lib") / name,
            )
        )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    searched = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(
        "Microsoft WebUI FFI library was not found. Run the native build script "
        f"or set WEBUI_FFI_LIBRARY. Searched: {searched}"
    )


class WebUIRenderer:
    """Thin, memory-safe ctypes wrapper around Microsoft's WebUI C FFI."""

    def __init__(self, protocol_path: Path, library_path: Path | None = None) -> None:
        self._protocol_path = protocol_path
        self._library_path = find_library(library_path)
        self._lib = ctypes.CDLL(os.fspath(self._library_path))
        self._configure_signatures()
        self._lock = Lock()
        self._protocol_buffer: ctypes.Array[ctypes.c_uint8] | None = None
        self._protocol: int | None = None
        self._handler: int | None = None
        self._load()

    def _configure_signatures(self) -> None:
        lib = self._lib
        lib.webui_protocol_create.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_size_t,
        ]
        lib.webui_protocol_create.restype = ctypes.c_void_p
        lib.webui_protocol_destroy.argtypes = [ctypes.c_void_p]
        lib.webui_handler_create_with_plugin.argtypes = [ctypes.c_char_p]
        lib.webui_handler_create_with_plugin.restype = ctypes.c_void_p
        lib.webui_handler_destroy.argtypes = [ctypes.c_void_p]
        lib.webui_handler_render.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
        ]
        lib.webui_handler_render.restype = ctypes.c_void_p
        lib.webui_streaming_session_create.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
        ]
        lib.webui_streaming_session_create.restype = ctypes.c_void_p
        lib.webui_streaming_session_destroy.argtypes = [ctypes.c_void_p]
        lib.webui_streaming_session_boundary.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.webui_streaming_session_boundary.restype = ctypes.c_bool
        lib.webui_streaming_session_write_shell.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        lib.webui_streaming_session_write_shell.restype = ctypes.c_void_p
        lib.webui_streaming_session_write_boundary.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_char_p,
            ctypes.c_bool,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        lib.webui_streaming_session_write_boundary.restype = ctypes.c_void_p
        lib.webui_streaming_session_finish.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        lib.webui_streaming_session_finish.restype = ctypes.c_void_p
        lib.webui_free.argtypes = [ctypes.c_void_p]
        lib.webui_last_error.restype = ctypes.c_char_p

    def _last_error(self) -> str:
        pointer = self._lib.webui_last_error()
        return pointer.decode("utf-8") if pointer else "Unknown WebUI FFI error"

    def _load(self) -> None:
        protocol_bytes = self._protocol_path.read_bytes()
        if not protocol_bytes:
            raise WebUIRenderError(f"Empty WebUI protocol: {self._protocol_path}")
        self._protocol_buffer = (
            ctypes.c_uint8 * len(protocol_bytes)
        ).from_buffer_copy(protocol_bytes)
        self._protocol = self._lib.webui_protocol_create(
            self._protocol_buffer, len(protocol_bytes)
        )
        if not self._protocol:
            raise WebUIRenderError(self._last_error())
        self._handler = self._lib.webui_handler_create_with_plugin(b"webui")
        if not self._handler:
            self.close()
            raise WebUIRenderError(self._last_error())

    def render(
        self,
        state: dict[str, Any],
        request_path: str,
        entry_id: str = "index.html",
    ) -> str:
        data = json.dumps(state, ensure_ascii=False, separators=(",", ":")).encode()
        with self._lock:
            pointer = self._lib.webui_handler_render(
                self._handler,
                self._protocol,
                data,
                entry_id.encode(),
                request_path.encode(),
            )
            if not pointer:
                raise WebUIRenderError(self._last_error())
            try:
                return ctypes.cast(pointer, ctypes.c_char_p).value.decode("utf-8")
            finally:
                self._lib.webui_free(pointer)

    def _copy_chunk(self, pointer: int | None, length: ctypes.c_size_t) -> bytes:
        if not pointer:
            raise WebUIRenderError(self._last_error())
        try:
            return ctypes.string_at(pointer, length.value)
        finally:
            self._lib.webui_free(pointer)

    def stream(
        self,
        state: dict[str, Any],
        request_path: str,
        entry_id: str = "index.html",
        boundary_name: str = "application",
    ) -> Iterator[bytes]:
        data = json.dumps(state, ensure_ascii=False, separators=(",", ":")).encode()
        queue: Queue[bytes | BaseException | None] = Queue(maxsize=1)
        cancelled = Event()

        def offer(item: bytes | BaseException | None) -> bool:
            while not cancelled.is_set():
                try:
                    queue.put(item, timeout=0.1)
                    return True
                except Full:
                    continue
            return False

        def render_worker() -> None:
            session = self._lib.webui_streaming_session_create(
                self._handler,
                self._protocol,
                entry_id.encode(),
                request_path.encode(),
            )
            if not session:
                offer(WebUIRenderError(self._last_error()))
                offer(None)
                return

            try:
                boundary = ctypes.c_uint32()
                if not self._lib.webui_streaming_session_boundary(
                    session, boundary_name.encode(), ctypes.byref(boundary)
                ):
                    raise WebUIRenderError(self._last_error())

                length = ctypes.c_size_t()
                if not offer(
                    self._copy_chunk(
                        self._lib.webui_streaming_session_write_shell(
                            session, data, ctypes.byref(length)
                        ),
                        length,
                    )
                ):
                    return

                length = ctypes.c_size_t()
                if not offer(
                    self._copy_chunk(
                        self._lib.webui_streaming_session_write_boundary(
                            session,
                            boundary.value,
                            data,
                            False,
                            ctypes.byref(length),
                        ),
                        length,
                    )
                ):
                    return

                length = ctypes.c_size_t()
                offer(
                    self._copy_chunk(
                        self._lib.webui_streaming_session_finish(
                            session, data, ctypes.byref(length)
                        ),
                        length,
                    )
                )
            except BaseException as error:
                offer(error)
            finally:
                self._lib.webui_streaming_session_destroy(session)
                offer(None)

        worker = Thread(target=render_worker, name="webui-stream", daemon=True)
        worker.start()
        try:
            while True:
                try:
                    item = queue.get(timeout=0.25)
                except Empty:
                    if not worker.is_alive():
                        break
                    continue
                if item is None:
                    break
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            cancelled.set()
            worker.join(timeout=1.0)

    def close(self) -> None:
        if self._handler:
            self._lib.webui_handler_destroy(self._handler)
            self._handler = None
        if self._protocol:
            self._lib.webui_protocol_destroy(self._protocol)
            self._protocol = None

    def __enter__(self) -> WebUIRenderer:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
