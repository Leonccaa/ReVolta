# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import io
import tarfile
import zipfile

import pytest

from tools import check_encoder_wheels
from tools.mtmd_libs import build


def archive_with(names):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for name in names:
            data = name.encode()
            member = tarfile.TarInfo(f"llama-b12931/{name}")
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
    buffer.seek(0)
    return tarfile.open(fileobj=buffer)


def test_select_closure_and_missing(monkeypatch):
    roots = [
        "libmtmd.so.1",
        "libllama.so.1",
        "libggml.so.1",
        "libggml-base.so.1",
        "libggml-cpu-x64.so",
    ]
    monkeypatch.setattr(
        build,
        "dependencies",
        lambda data, platform: ["libggml-extra.so", "libc.so.6"]
        if data == b"libmtmd.so.1"
        else [],
    )
    with archive_with(roots + ["libggml-extra.so", "libunused.so"]) as archive:
        selected, system = build.select(archive, "linux")
    assert set(selected) == set(roots + ["libggml-extra.so"])
    assert system == ["libc.so.6"]
    with (
        archive_with(roots) as archive,
        pytest.raises(ValueError, match="missing library"),
    ):
        build.select(archive, "linux")
    with archive_with(roots[:-1]) as archive, pytest.raises(ValueError, match="CPU"):
        build.select(archive, "linux")
    with (
        archive_with(roots[1:]) as archive,
        pytest.raises(ValueError, match="missing library"),
    ):
        build.select(archive, "linux")


def test_checksum_and_manifest(tmp_path):
    archive = tmp_path / "archive"
    archive.write_bytes(b"incorrect")
    with pytest.raises(ValueError, match="sha256"):
        build.build(archive, tmp_path, "linux")
    files = {"revolta_mtmd_libs/lib/libmtmd.so.1": b"library"}
    manifest = {"libmtmd.so.1": build.digest(b"library")}
    build.validate(files, manifest)
    with pytest.raises(ValueError, match="manifest"):
        build.validate(
            {**files, "revolta_mtmd_libs/lib/libunused.so": b"extra"}, manifest
        )
    with pytest.raises(ValueError, match="manifest"):
        build.validate({"revolta_mtmd_libs/lib/libmtmd.so.1": b"Library"}, manifest)
    with pytest.raises(ValueError, match="manifest"):
        build.validate({}, manifest)


def make_wheel(path, name, version, requirement=None, native=False):
    metadata = f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
    if requirement:
        metadata += f"Requires-Dist: {requirement}\n"
    with zipfile.ZipFile(path, "w") as wheel:
        wheel.writestr(f"{name}-1.dist-info/METADATA", metadata)
        if native:
            wheel.writestr("vllm/vllm-rs", b"\x7fELF" + b"library")


def test_release_check(tmp_path):
    main = tmp_path / "main.whl"
    encoder = tmp_path / "encoder.whl"
    make_wheel(main, "vllm", "0.2.2")
    requirement = f'revolta-mtmd-libs=={build.VERSION}; extra == "mtmd"'
    make_wheel(encoder, "revolta-encoder", "0.2.2", requirement)
    check_encoder_wheels.check(main, encoder)
    make_wheel(encoder, "revolta-encoder", "0.2.3", requirement)
    with pytest.raises(ValueError, match="versions differ"):
        check_encoder_wheels.check(main, encoder)
    make_wheel(encoder, "revolta-encoder", "0.2.2", requirement, native=True)
    with pytest.raises(ValueError, match="native"):
        check_encoder_wheels.check(main, encoder)
    make_wheel(
        encoder, "revolta-encoder", "0.2.2", 'revolta-mtmd-libs==1.0; extra == "mtmd"'
    )
    with pytest.raises(ValueError, match="mtmd extra"):
        check_encoder_wheels.check(main, encoder)
    make_wheel(
        encoder,
        "revolta-encoder",
        "0.2.2",
        requirement + '\nRequires-Dist: revolta-mtmd-libs==1.0; extra == "mtmd"',
    )
    with pytest.raises(ValueError, match="mtmd extra"):
        check_encoder_wheels.check(main, encoder)
    # pip normalizes runs of "-", "_" and "." in names, so this is the same package.
    make_wheel(
        encoder,
        "revolta-encoder",
        "0.2.2",
        requirement + '\nRequires-Dist: revolta--mtmd_libs==0.12930.0; extra == "mtmd"',
    )
    with pytest.raises(ValueError, match="mtmd extra"):
        check_encoder_wheels.check(main, encoder)


def test_setup_extra_only_on_encoder():
    import ast
    from pathlib import Path

    tree = ast.parse(Path("setup.py").read_text())
    setup = next(
        node.value
        for node in tree.body
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "setup"
    )
    extras = next(item.value for item in setup.keywords if item.arg == "extras_require")
    expression = compile(ast.Expression(extras), "setup.py", "eval")
    encoder = eval(expression, {"_no_device": lambda: True})
    main = eval(expression, {"_no_device": lambda: False})
    assert encoder["mtmd"] == [f"revolta-mtmd-libs=={build.VERSION}"]
    assert "mtmd" not in main
