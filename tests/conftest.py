"""Shared test helpers."""

import socket

import pytest


@pytest.fixture
def no_network(monkeypatch):
    """Python sockets fail the test if used; GDAL's own HTTP reads (libcurl, outside Python) go to a proxy that does
    not exist, so they fail too."""

    def refuse(*args, **kwargs):
        raise AssertionError("a network connection was attempted")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    monkeypatch.setenv("GDAL_HTTP_PROXY", "127.0.0.1:9")  # port 9 (discard): nothing listens there
    monkeypatch.setenv("GDAL_HTTP_TIMEOUT", "2")
