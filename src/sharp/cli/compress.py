"""Contains `sharp compress` CLI implementation."""

from __future__ import annotations

import logging
from pathlib import Path

import click

from sharp.utils import logging as logging_utils
from sharp.utils import spz as spz_utils

LOGGER = logging.getLogger(__name__)


@click.command()
@click.option(
    "-i",
    "--input-path",
    type=click.Path(exists=True, path_type=Path),
    help="Path to the ply or a folder of plys.",
    required=True,
)
@click.option(
    "-o",
    "--output-path",
    type=click.Path(path_type=Path, file_okay=False),
    default=None,
    help="Folder to save the .spz files to. Defaults to the folder of each ply.",
)
@click.option("-v", "--verbose", is_flag=True, help="Activate debug logs.")
def compress_cli(input_path: Path, output_path: Path | None, verbose: bool):
    """Convert Gaussian .ply files to compact .spz files."""
    logging_utils.configure(logging.DEBUG if verbose else logging.INFO)

    if input_path.is_dir():
        scene_paths = sorted(input_path.glob("*.ply"))
    elif input_path.suffix.lower() == ".ply":
        scene_paths = [input_path]
    else:
        scene_paths = []
    if len(scene_paths) == 0:
        LOGGER.info("No ply files found. Input was %s.", input_path)
        return

    if output_path is not None:
        output_path.mkdir(exist_ok=True, parents=True)

    for scene_path in scene_paths:
        target = (output_path or scene_path.parent) / f"{scene_path.stem}.spz"
        spz_utils.ply_to_spz(scene_path, target)
        LOGGER.info(
            "%s (%.1f MB) -> %s (%.1f MB)",
            scene_path.name,
            scene_path.stat().st_size / 1e6,
            target.name,
            target.stat().st_size / 1e6,
        )
