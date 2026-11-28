"""Command-line-interface to run SHARP model.

For licensing see accompanying LICENSE file.
Copyright (C) 2025 Apple Inc. All Rights Reserved.
"""

import click

from . import app, compress, predict, render


@click.group()
def main_cli():
    """Run inference for SHARP model."""
    pass


main_cli.add_command(app.app_cli, "app")
main_cli.add_command(compress.compress_cli, "compress")
main_cli.add_command(predict.predict_cli, "predict")
main_cli.add_command(render.render_cli, "render")
