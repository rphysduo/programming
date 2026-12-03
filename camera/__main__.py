"""Launch the lab camera tools from the repository root."""

import argparse
from importlib import import_module
import sys


COMMANDS = {
    "preview": ("calibration_tools.web_tags", "Preview both cameras and board detection"),
    "calibrate": ("calibration_tools.web_calibrate", "Fit intrinsics, stereo or world alignment"),
    "validate": ("static_validation.validate_stereo_3d", "Capture and label static references"),
    "record": ("recording.record_stereo_waves", "Record and export stereo video"),
    "analyze": ("wave_analysis.analyze_wave_trial", "Annotate waves and run the analysis stages"),
    "diagnose": ("diagnostics.charuco_geometry_diagnostic", "Check geometry using known board corners"),
    "flatness": ("diagnostics.check_flatness", "Check the spatial pattern of board residuals"),
    "demo": ("wave_analysis.demo_wave_automation", "Run the synthetic wave analysis demo"),
}


def main(argv=None):
    """Dispatch to one tool, passing its arguments through unchanged."""
    args = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(
        prog="python -m camera", description=__doc__,
        epilog="Run python -m camera <command> --help for command options.",
    )
    subcommands = parser.add_subparsers(dest="command", metavar="<command>")
    for name, (_, description) in COMMANDS.items():
        subcommands.add_parser(name, help=description)
    if not args:
        parser.print_help()
        return 0
    command = parser.parse_args(args[:1]).command
    module_name, _ = COMMANDS[command]
    return import_module(f".{module_name}", package="camera").main(args[1:])


if __name__ == "__main__":
    raise SystemExit(main())
