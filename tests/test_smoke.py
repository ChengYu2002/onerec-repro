from importlib import import_module


def test_import_onerec():
    assert import_module("onerec").__name__ == "onerec"
