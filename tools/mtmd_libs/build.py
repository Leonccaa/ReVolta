#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build wheels from the unmodified official llama.cpp binary archives."""

import argparse
import binascii
import csv
import hashlib
import io
import json
import struct
import tarfile
import zipfile
from pathlib import Path

BUILD = "b12931"
COMMIT = "cdaf1d9e8741c7e859ff88ed99d737737d3e2a64"
VERSION = "0.12931.0"
ARCHIVES = {
    "linux": (
        "llama-b12931-bin-ubuntu-x64.tar.gz",
        "f4c0dab286fa2fa5a9ed515f19d518c05eaf819ff2b06a86844e71b66418a92f",
        "manylinux_2_34_x86_64",
    ),
    "macos": (
        "llama-b12931-bin-macos-arm64.tar.gz",
        "7895967b0e1389f6e7b00c6e1cd4104adee1824a4b7f752e89a8e90656684696",
        None,  # Derived from the libraries' LC_BUILD_VERSION.
    ),
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def dependencies(data, platform):
    if platform == "linux":
        # ELF64 section headers identify the dynamic string table and DT_NEEDED.
        shoff = struct.unpack_from("<Q", data, 40)[0]
        entsize, count = struct.unpack_from("<HH", data, 58)
        sections = [
            struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * entsize)
            for i in range(count)
        ]
        dynamic = next(s for s in sections if s[1] == 6)
        strings = sections[dynamic[6]]
        table = data[strings[4] : strings[4] + strings[5]]
        needed = []
        for offset in range(dynamic[4], dynamic[4] + dynamic[5], dynamic[9]):
            tag, value = struct.unpack_from("<qQ", data, offset)
            if tag == 1:
                needed.append(table[value : table.index(b"\0", value)].decode())
        return needed
    # The official arm64 archive contains little-endian 64-bit Mach-O files.
    ncmds = struct.unpack_from("<I", data, 16)[0]
    offset = 32
    needed = []
    for _ in range(ncmds):
        cmd, size = struct.unpack_from("<II", data, offset)
        if cmd == 0xC:  # LC_LOAD_DYLIB
            name_offset = struct.unpack_from("<I", data, offset + 8)[0]
            start = offset + name_offset
            needed.append(data[start : data.index(b"\0", start)].decode())
        offset += size
    return needed


def select(archive, platform):
    members = {
        Path(m.name).name: m for m in archive.getmembers() if m.isfile() or m.issym()
    }
    if platform == "linux":
        roots = ["libmtmd.so.1", "libllama.so.1", "libggml.so.1", "libggml-base.so.1"]
        roots += sorted(
            n for n in members if n.startswith("libggml-cpu-") and n.endswith(".so")
        )
        if not roots[4:]:
            raise ValueError("missing CPU backends")
    else:
        roots = [
            f"lib{name}.1.dylib"
            for name in ("mtmd", "llama", "ggml", "ggml-base", "ggml-cpu", "ggml-metal")
        ]
    selected = {}
    system = set()
    pending = roots[:]
    while pending:
        name = pending.pop()
        if name in selected:
            continue
        if name not in members:
            raise ValueError(f"missing library: {name}")
        data = archive.extractfile(members[name]).read()
        selected[name] = data
        for dependency in dependencies(data, platform):
            short = dependency.rsplit("/", 1)[-1]
            if short in members:
                pending.append(short)
            elif dependency.startswith("@") or short.startswith(
                ("libmtmd", "libllama", "libggml")
            ):
                raise ValueError(f"missing library: {dependency}")
            else:
                system.add(dependency)
    return selected, sorted(system)


def validate(files, expected):
    prefix = "revolta_mtmd_libs/lib/"
    actual = {
        name[len(prefix) :]: digest(data)
        for name, data in files.items()
        if name.startswith(prefix)
    }
    if actual != expected:
        raise ValueError("wheel libraries do not match manifest")


def build(archive_path, output, platform):
    filename, expected_hash, tag = ARCHIVES[platform]
    if digest(archive_path.read_bytes()) != expected_hash:
        raise ValueError(f"archive sha256 mismatch: {filename}")
    with tarfile.open(archive_path, "r:gz") as archive:
        libraries, system = select(archive, platform)
        license_data = archive.extractfile(f"llama-{BUILD}/LICENSE").read()
    if platform == "macos":
        versions = []
        for data in libraries.values():
            offset = 32
            for _ in range(struct.unpack_from("<I", data, 16)[0]):
                cmd, size = struct.unpack_from("<II", data, offset)
                if cmd == 0x32:  # LC_BUILD_VERSION
                    version = struct.unpack_from("<I", data, offset + 12)[0]
                    versions.append((version >> 16, (version >> 8) & 0xFF))
                offset += size
        major, minor = max(versions)
        # macOS 11 and later wheel tags require a zero minor version.
        if major >= 11 and minor:
            major, minor = major + 1, 0
        tag = f"macosx_{major}_{minor}_arm64"
    manifest = {name: digest(data) for name, data in sorted(libraries.items())}
    package = "revolta_mtmd_libs"
    dist = f"{package}-{VERSION}.dist-info"
    init = f'''"""Official llama.cpp native libraries.

Linux requires glibc >= 2.34 and system libgomp.so.1 (libgomp1 on Debian/Ubuntu).
"""
import json
from pathlib import Path

LLAMA_CPP_BUILD = {BUILD!r}
LLAMA_CPP_COMMIT = {COMMIT!r}

def lib_dir() -> Path:
    return Path(__file__).parent / "lib"

def manifest() -> dict[str, str]:
    return json.loads((Path(__file__).parent / "manifest.json").read_text())
'''

    files = {f"{package}/lib/{name}": data for name, data in libraries.items()}
    files.update(
        {
            f"{package}/__init__.py": init.encode(),
            f"{package}/manifest.json": (
                json.dumps(manifest, indent=2, sort_keys=True) + "\n"
            ).encode(),
            f"{dist}/licenses/LICENSE": license_data,
            f"{dist}/METADATA": (
                "Metadata-Version: 2.4\nName: revolta-mtmd-libs\n"
                f"Version: {VERSION}\nLicense-File: LICENSE\n\n"
                "Linux requires glibc >= 2.34 and system libgomp.so.1 "
                "(libgomp1 on Debian/Ubuntu).\n"
            ).encode(),
            f"{dist}/WHEEL": (
                "Wheel-Version: 1.0\nGenerator: revolta-mtmd-libs\n"
                f"Root-Is-Purelib: false\nTag: py3-none-{tag}\n"
            ).encode(),
        }
    )
    record_path = f"{dist}/RECORD"
    record = io.StringIO(newline="")
    writer = csv.writer(record, lineterminator="\n")
    for name, data in sorted(files.items()):
        hash_value = (
            binascii.b2a_base64(hashlib.sha256(data).digest(), newline=False)
            .replace(b"+", b"-")
            .replace(b"/", b"_")
            .rstrip(b"=")
            .decode()
        )
        writer.writerow((name, f"sha256={hash_value}", len(data)))
    writer.writerow((record_path, "", ""))
    files[record_path] = record.getvalue().encode()
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{package}-{VERSION}-py3-none-{tag}.whl"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as wheel:
        for name, data in sorted(files.items()):
            wheel.writestr(name, data)
    with zipfile.ZipFile(path) as wheel:
        validate(
            {name: wheel.read(name) for name in wheel.namelist()},
            json.loads(wheel.read(f"{package}/manifest.json")),
        )
    return path, system


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("platform", choices=ARCHIVES)
    args = parser.parse_args()
    path, system = build(
        args.archive_dir / ARCHIVES[args.platform][0], args.output_dir, args.platform
    )
    print(path)
    print("System dependencies:", ", ".join(system))


if __name__ == "__main__":
    main()
