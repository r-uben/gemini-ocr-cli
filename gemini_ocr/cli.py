"""Command-line interface for Gemini OCR."""

import os
import sys
from pathlib import Path

import click
from ocr_output_contract import resolve_output_root
from rich.console import Console
from rich.table import Table

from gemini_ocr import __version__
from gemini_ocr.config import DEFAULT_MODEL, Config
from gemini_ocr.processor import OCRProcessor
from gemini_ocr.processor import console as proc_console
from gemini_ocr.utils import (
    format_error,
    format_file_size,
    get_pdf_page_count,
    get_supported_files,
    is_pdf_file,
    redact_secrets,
    setup_logging,
)

console = Console()
err_console = Console(stderr=True)

# Get original working directory if set (for wrapper scripts)
_cwd_override = os.environ.get("GEMINI_OCR_CWD", "")
ORIGINAL_CWD = _cwd_override if _cwd_override and Path(_cwd_override).is_absolute() else os.getcwd()


def _resolve_path(path: Path) -> Path:
    """Resolve a path relative to the original working directory."""
    if not path.is_absolute():
        return Path(ORIGINAL_CWD) / path
    return path


@click.command()
@click.argument("input_path", type=click.Path(path_type=Path), required=False)
@click.option(
    "-o",
    "--output",
    "--output-dir",
    "output_dir",
    type=click.Path(path_type=Path),
    help="Output directory for results (default: <input-parent>/ocr/)",
)
@click.option(
    "--api-key",
    type=str,
    envvar="GEMINI_API_KEY",
    help="Gemini API key (or set GEMINI_API_KEY env var)",
)
@click.option(
    "--model",
    type=str,
    default=None,
    help=f"Gemini model to use (default: {DEFAULT_MODEL} / $GEMINI_MODEL)",
)
@click.option(
    "--task",
    type=click.Choice(["convert", "extract", "table", "describe_figure"]),
    default="convert",
    help="OCR task type (default: convert)",
)
@click.option(
    "--prompt",
    type=str,
    help="Custom prompt for OCR processing",
)
@click.option(
    "--per-page",
    is_flag=True,
    default=False,
    help=(
        "Force page-by-page OCR (one Gemini call per page) for PDFs. Slower but "
        "gives honest per-page failure tracking."
    ),
)
@click.option(
    "--whole-pdf",
    is_flag=True,
    default=False,
    help=(
        "Force whole-PDF OCR (one call per document) with NO truncation fallback. "
        "Cheapest, but a long doc may be silently truncated."
    ),
)
@click.option(
    "--include-images/--no-images",
    default=None,
    help="Extract embedded figures (default: True / $GEMINI_INCLUDE_IMAGES)",
)
@click.option(
    "--save-originals/--no-save-originals",
    default=None,
    hidden=True,
    help="Deprecated no-op: the output contract does not copy original inputs.",
)
@click.option(
    "--reprocess",
    is_flag=True,
    help="Reprocess files even if already done",
)
@click.option(
    "--dry-run",
    is_flag=True,
    help="List files that would be processed without calling API",
)
@click.option(
    "-q",
    "--quiet",
    is_flag=True,
    help="Suppress output except file paths (for scripting)",
)
@click.option(
    "-w",
    "--workers",
    type=click.IntRange(min=1),
    default=None,
    help="Number of concurrent workers (default: 1 / $GEMINI_MAX_WORKERS)",
)
@click.option(
    "-v",
    "--verbose",
    is_flag=True,
    help="Enable verbose output",
)
@click.option(
    "--env-file",
    type=click.Path(exists=True, path_type=Path),
    help="Path to .env file with configuration",
)
@click.option(
    "--info",
    is_flag=True,
    help="Show configuration and system information",
)
@click.version_option(version=__version__, prog_name="gemini-ocr")
def cli(
    input_path: Path | None,
    output_dir: Path | None,
    api_key: str | None,
    model: str | None,
    task: str,
    prompt: str | None,
    per_page: bool,
    whole_pdf: bool,
    include_images: bool | None,
    save_originals: bool | None,  # deprecated no-op
    reprocess: bool,
    dry_run: bool,
    quiet: bool,
    workers: int | None,
    verbose: bool,
    env_file: Path | None,
    info: bool,
) -> None:
    """Gemini OCR - Document processing using Google Gemini.

    Process PDF and image files with state-of-the-art OCR.

    \b
    Examples:
        gemini-ocr paper.pdf
        gemini-ocr ./papers/ -o ./results/
        gemini-ocr doc.pdf --model gemini-3.1-pro
        gemini-ocr chart.png --task describe_figure
        gemini-ocr --info
    """
    setup_logging(verbose=verbose)

    # Mode flags are mutually exclusive (default, with neither, is "auto").
    if per_page and whole_pdf:
        click.echo("Error: --per-page and --whole-pdf are mutually exclusive", err=True)
        sys.exit(1)

    # Handle --info flag
    if info:
        _show_info(api_key)
        return

    if input_path is None:
        ctx = click.get_current_context()
        raise click.UsageError("Missing argument 'INPUT_PATH'.", ctx=ctx)

    # Resolve paths
    input_path = _resolve_path(input_path)
    if not input_path.exists():
        click.echo(f"Error: Input path does not exist: {input_path}", err=True)
        sys.exit(1)

    if output_dir:
        output_dir = _resolve_path(output_dir)

    # Set quiet mode on processor console too
    if quiet:
        proc_console.quiet = True
        console.quiet = True

    # Handle --dry-run (no API key needed)
    if dry_run:
        _dry_run(input_path, output_dir)
        return

    secrets: tuple[str, ...] = (api_key,) if api_key else ()
    try:
        # Load configuration
        if env_file:
            config = Config.from_env(env_file)
        else:
            config = Config.from_env()

        # Pass CLI api_key directly to config (don't pollute os.environ)
        if api_key:
            config.api_key = api_key
        if getattr(config, "api_key", None):
            secrets = tuple(s for s in (api_key, config.api_key) if isinstance(s, str) and s)

        # Override config only when a flag was explicitly passed, so env-var /
        # .env precedence (GEMINI_MODEL, GEMINI_INCLUDE_IMAGES, GEMINI_MAX_WORKERS)
        # is respected rather than clobbered by click defaults.
        if model is not None:
            config.model = model
        # Mode flags override; when neither is passed, keep the config/env value
        # (GEMINI_PDF_MODE, default "auto") rather than clobbering it.
        if per_page:
            config.pdf_mode = "per_page"
        elif whole_pdf:
            config.pdf_mode = "whole_pdf"
        if include_images is not None:
            config.include_images = include_images
        if workers is not None:
            config.max_workers = workers
        config.verbose = verbose
        config.quiet = quiet

        if not quiet:
            console.print(f"[bold blue]Gemini OCR[/bold blue] [dim]v{__version__}[/dim]")
            console.print(f"[dim]Model: {config.model}[/dim]\n")

        processor = OCRProcessor(config)
        outcome = processor.process(
            input_path,
            output_path=output_dir,
            task=task,
            custom_prompt=prompt,
            reprocess=reprocess,
        )

        if quiet:
            # Scripting contract: emit one output .md path per line on stdout.
            for path in outcome.outputs:
                click.echo(path)
        else:
            console.print("\n[bold green]Done![/bold green]\n")

        # Uniform exit policy (canon SYS-02): nonzero if any file/page failed,
        # across both single-file and batch runs. Emit actionable error summary
        # on the last line of stderr so callers (e.g. socr) always see the reason.
        exit_code = outcome.exit_code
        if isinstance(exit_code, int) and not isinstance(exit_code, bool) and exit_code != 0:
            raw_errors = getattr(processor, "last_errors", None)
            if not isinstance(raw_errors, (list, tuple)) or not raw_errors:
                raw_failures = getattr(outcome, "failures", None)
                raw_errors = raw_failures if isinstance(raw_failures, (list, tuple)) else []
            summary = (
                "; ".join(str(err) for err in raw_errors[-3:])
                if raw_errors
                else f"OCR failed (exit {exit_code})"
            )
            click.echo(f"Error: {redact_secrets(summary, secrets)}", err=True)
            sys.exit(exit_code)

    except ValueError as e:
        click.echo(f"Error: {format_error(e, secrets)}", err=True)
        sys.exit(1)
    except KeyboardInterrupt:
        click.echo("Interrupted", err=True)
        sys.exit(130)
    except Exception as e:
        if verbose:
            import traceback

            click.echo(redact_secrets(traceback.format_exc(), secrets).rstrip(), err=True)
        click.echo(f"Error: {format_error(e, secrets)}", err=True)
        sys.exit(1)


def _dry_run(input_path: Path, output_dir: Path | None = None) -> None:
    """List files that would be processed without calling the API.

    Discovery mirrors the real run: resolve the output root first and exclude it
    so the dry run reports exactly what the real run would process (the same
    output-root exclusion, no 'ocr'-name false positives).
    """
    if input_path.is_file():
        files = [input_path]
    else:
        output_root = resolve_output_root(input_path, output_dir)
        files = get_supported_files(input_path, output_root)

    if not files:
        console.print("[yellow]No supported files found[/yellow]")
        return

    table = Table(title="Files to process (dry run)")
    table.add_column("File", style="cyan")
    table.add_column("Size", justify="right")
    table.add_column("Pages", justify="right")

    total_size = 0
    for f in files:
        size = f.stat().st_size
        total_size += size
        pages = str(get_pdf_page_count(f)) if is_pdf_file(f) else "-"
        table.add_row(f.name, format_file_size(size), pages)

    console.print(table)
    console.print(f"\n[dim]Total: {len(files)} file(s), {format_file_size(total_size)}[/dim]")


def _show_info(api_key: str | None = None) -> None:
    """Show configuration and system information."""
    console.print(f"[bold blue]Gemini OCR[/bold blue] [dim]v{__version__}[/dim]\n")

    sys_table = Table(title="System Information")
    sys_table.add_column("Component", style="cyan")
    sys_table.add_column("Value", style="green")
    sys_table.add_row(
        "Python",
        f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
    )
    sys_table.add_row("Platform", sys.platform)
    console.print(sys_table)
    console.print()

    try:
        config = Config.from_env()
        if api_key:
            config.api_key = api_key

        config_table = Table(title="Configuration")
        config_table.add_column("Setting", style="cyan")
        config_table.add_column("Value", style="yellow")
        config_table.add_row("API Key", "Set" if config.api_key else "[red]Not set[/red]")
        config_table.add_row("Model", config.model)
        config_table.add_row("Max File Size", f"{config.max_file_size_mb} MB")
        config_table.add_row("Include Images", str(config.include_images))
        console.print(config_table)
        console.print()

        if config.api_key:
            console.print("[dim]Testing API connection...[/dim]")
            try:
                from google import genai

                client = genai.Client(api_key=config.api_key)
                models = list(client.models.list())
                console.print("[green]API connection successful[/green]")
                console.print(f"[dim]Available models: {len(models)}[/dim]")
            except Exception as e:
                err_console.print(
                    f"[red]API connection failed:[/red] {format_error(e, (config.api_key,))}"
                )
        else:
            console.print("[yellow]Set GEMINI_API_KEY to enable API features[/yellow]")

    except Exception as e:
        err_console.print(f"[red]Error loading config:[/red] {format_error(e, (api_key or '',))}")

    console.print()
    console.print("[bold]Supported Formats:[/bold]")
    console.print("  Images: JPG, PNG, WEBP, GIF, BMP, TIFF")
    console.print("  Documents: PDF")
    console.print()


def main() -> None:
    """Entry point — handles bare invocations and delegates to cli()."""
    argv = sys.argv[1:]

    # If no args at all, show help
    if not argv:
        cli(["--help"])
        return

    cli()


if __name__ == "__main__":
    main()
