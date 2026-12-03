#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check the main and encoder wheels together before release upload."""

import argparse
import email
import re
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from mtmd_libs.build import VERSION


def metadata(wheel):
    names = [name for name in wheel.namelist() if name.endswith(".dist-info/METADATA")]
    if len(names) != 1:
        raise ValueError("wheel must contain one METADATA file")
    return email.message_from_bytes(wheel.read(names[0]))


def check(main_path, encoder_path):
    with zipfile.ZipFile(main_path) as main, zipfile.ZipFile(encoder_path) as encoder:
        main_meta, encoder_meta = metadata(main), metadata(encoder)
        if encoder_meta["Name"] != "revolta-encoder":
            raise ValueError("not a revolta-encoder wheel")
        if main_meta["Version"] != encoder_meta["Version"]:
            raise ValueError("wheel versions differ")
        if any(
            re.search(r"\.(so(?:\.[0-9.]+)?|dylib|dll|pyd)$", name, re.I)
            for name in encoder.namelist()
        ):
            raise ValueError("encoder wheel contains native files")
        requirements = encoder_meta.get_all("Requires-Dist", [])
        expected = re.compile(
            rf"""^revolta[-_.]mtmd[-_.]libs\s*\(?==\s*{re.escape(VERSION)}"""
            r"""\)?\s*;\s*extra\s*==\s*["']mtmd["']\s*$""",
            re.I,
        )
        if sum(bool(expected.fullmatch(item)) for item in requirements) != 1:
            raise ValueError("mtmd extra does not pin the expected version")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("main_wheel", type=Path)
    parser.add_argument("encoder_wheel", type=Path)
    args = parser.parse_args()
    check(args.main_wheel, args.encoder_wheel)
    print("Wheel versions and encoder metadata match")


if __name__ == "__main__":
    main()
