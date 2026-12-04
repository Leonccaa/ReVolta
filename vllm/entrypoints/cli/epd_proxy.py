# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import argparse

from vllm.entrypoints.cli.types import CLISubcommand


class EPDProxySubcommand(CLISubcommand):
    name = "epd-proxy"

    @staticmethod
    def cmd(args: argparse.Namespace) -> None:
        from vllm.entrypoints.epd.disagg_epd_proxy import run

        run(args, args.epd_parser)

    def subparser_init(self, subparsers):
        from vllm.entrypoints.epd.disagg_epd_proxy import add_arguments

        parser = subparsers.add_parser(self.name, help="Run the EPD proxy")
        add_arguments(parser)
        parser.set_defaults(epd_parser=parser)
        return parser


def cmd_init():
    return [EPDProxySubcommand()]
