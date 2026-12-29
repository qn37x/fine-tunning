"""Command-line interface for dataset_gen (`python3 -m dataset_gen`)."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Callable, Sequence

from dataset_gen.agy_client import AgyClient, AgyClientError, DEFAULT_MODEL
from dataset_gen.contracts import GAP_SCENARIOS, VALID_BRANDS
from dataset_gen.generator import (
    _validate_common_options,
    _validate_positive_int,
    export_dataset,
    generate_media_examples,
    generate_text_examples,
    merge_generated,
    validate_jsonl_files,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dataset_gen",
        description="Orbitoa/Qwen3.5 bilingual SFT dataset generation, validation, export, and merge CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # generate
    gen_p = sub.add_parser("generate", help="Generate synthetic text SFT examples.")
    gen_p.add_argument("--scenario", required=True, choices=sorted(GAP_SCENARIOS.keys()))
    gen_p.add_argument("--count", type=int, default=5)
    gen_p.add_argument("--lang", dest="language", choices=["en", "es", "both"], default="both")
    gen_p.add_argument("--brand", choices=list(VALID_BRANDS), default="livii")
    gen_p.add_argument("--split", choices=["train", "valid", "test"], default="train")
    gen_p.add_argument("--model", default=DEFAULT_MODEL)
    gen_p.add_argument("--backend", choices=["auto", "agy", "gemini-api", "vertex-ai"], default="auto")
    gen_p.add_argument("--output-dir", default="generated")
    gen_p.add_argument("--corpus-dir", default=".")
    gen_p.add_argument("--dry-run", action="store_true")
    gen_p.add_argument("--allow-test", action="store_true")
    gen_p.add_argument("--effort", default=None)
    gen_p.add_argument("--timeout-seconds", type=float, default=180.0)
    gen_p.add_argument("--max-retries", type=int, default=1)
    gen_p.add_argument("--use-json-schema", action="store_true", help="Pass --json-schema to agy (off by default due to agy CLI timeout bug).")

    # generate-media
    med_p = sub.add_parser("generate-media", help="Generate multimodal VLM SFT examples.")
    med_p.add_argument("--media-dir", default=None)
    med_p.add_argument("--synthetic-count", type=int, default=3)
    med_p.add_argument("--batch-demo-count", type=int, default=1)
    med_p.add_argument("--lang", dest="language", choices=["en", "es", "both"], default="both")
    med_p.add_argument("--brand", choices=list(VALID_BRANDS), default="livii")
    med_p.add_argument("--split", choices=["train", "valid", "test"], default="train")
    med_p.add_argument("--model", default=DEFAULT_MODEL)
    med_p.add_argument("--backend", choices=["auto", "agy", "gemini-api", "vertex-ai"], default="auto")
    med_p.add_argument("--output-dir", default="generated")
    med_p.add_argument("--corpus-dir", default=".")
    med_p.add_argument("--dry-run", action="store_true")
    med_p.add_argument("--allow-test", action="store_true")
    med_p.add_argument("--effort", default=None)
    med_p.add_argument("--timeout-seconds", type=float, default=180.0)
    med_p.add_argument("--max-retries", type=int, default=1)
    med_p.add_argument("--use-json-schema", action="store_true", help="Pass --json-schema to agy (off by default due to agy CLI timeout bug).")
    med_p.add_argument("--scene-offset", type=int, default=0, help="Starting index into synthetic seed scenes so repeated runs generate fresh images.")

    # validate
    val_p = sub.add_parser("validate", help="Validate JSONL files against Orbitoa/Qwen3.5 contracts.")
    val_p.add_argument("--input", required=True, nargs="+")
    val_p.add_argument("--corpus-dir", default=None)
    val_p.add_argument("--brand", choices=list(VALID_BRANDS), default=None)
    val_p.add_argument("--allow-media", action="store_true")
    val_p.add_argument("--media-root", default=None)

    # export
    exp_p = sub.add_parser("export", help="Export and convert function.arguments format atomically.")
    exp_p.add_argument("--input", required=True, nargs="+")
    exp_p.add_argument("--output", required=True)
    exp_p.add_argument("--arguments-format", choices=["json_string", "dict"], default="json_string")
    exp_p.add_argument("--no-unwrap", action="store_true")

    # merge
    mrg_p = sub.add_parser("merge", help="Validate and safely merge generated rows into clean splits.")
    mrg_p.add_argument("--input", required=True)
    mrg_p.add_argument("--target-dir", "--corpus-dir", dest="target_dir", default=".")
    mrg_p.add_argument("--backup-dir", default=None)
    mrg_p.add_argument("--apply", action="store_true")
    mrg_p.add_argument("--allow-test", action="store_true")

    # models
    mod_p = sub.add_parser("models", help="List available models from `agy models`.")
    mod_p.add_argument("--agy-bin", default="agy")
    mod_p.add_argument("--timeout-seconds", type=float, default=30.0)

    return parser


def _default_client_factory(**kwargs: Any) -> AgyClient:
    return AgyClient(**kwargs)


def main(
    argv: Sequence[str] | None = None,
    *,
    client_factory: Callable[..., Any] | None = None,
) -> int:
    """CLI entry point returning 0 on success and non-zero on error/validation failure."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    make_client = client_factory or _default_client_factory

    try:
        if args.command == "generate":
            _validate_positive_int(args.count, "count", minimum=1)
            _validate_common_options(
                language=args.language,
                brand=args.brand,
                split=args.split,
                allow_test=args.allow_test,
            )
            client = (
                None
                if args.dry_run
                else make_client(
                    model=args.model,
                    effort=args.effort,
                    no_server=False,
                    timeout_seconds=args.timeout_seconds,
                    **({"backend": args.backend} if getattr(args, "backend", "auto") != "auto" else {}),
                )
            )
            report = generate_text_examples(
                count=args.count,
                scenario=args.scenario,
                language=args.language,
                brand=args.brand,
                split=args.split,
                model=args.model,
                output_dir=args.output_dir,
                corpus_dir=args.corpus_dir,
                client=client,
                dry_run=args.dry_run,
                allow_test=args.allow_test,
                effort=args.effort,
                timeout_seconds=args.timeout_seconds,
                max_retries=args.max_retries,
                use_json_schema=args.use_json_schema,
            )
            print(json.dumps(report, indent=2, ensure_ascii=False))
            return 0

        if args.command == "generate-media":
            _validate_positive_int(args.synthetic_count, "synthetic_count", minimum=0)
            _validate_positive_int(args.batch_demo_count, "batch_demo_count", minimum=0)
            _validate_common_options(
                language=args.language,
                brand=args.brand,
                split=args.split,
                allow_test=args.allow_test,
            )
            if args.media_dir is None and args.synthetic_count == 0 and args.batch_demo_count == 0:
                raise ValueError("Provide --media-dir or set --synthetic-count > 0 or --batch-demo-count > 0")
            client = (
                None
                if args.dry_run
                else make_client(
                    model=args.model,
                    effort=args.effort,
                    no_server=False,
                    timeout_seconds=args.timeout_seconds,
                    **({"backend": args.backend} if getattr(args, "backend", "auto") != "auto" else {}),
                )
            )
            report = generate_media_examples(
                media_dir=args.media_dir,
                synthetic_count=args.synthetic_count,
                batch_demo_count=args.batch_demo_count,
                language=args.language,
                brand=args.brand,
                split=args.split,
                model=args.model,
                output_dir=args.output_dir,
                corpus_dir=args.corpus_dir,
                client=client,
                dry_run=args.dry_run,
                allow_test=args.allow_test,
                effort=args.effort,
                timeout_seconds=args.timeout_seconds,
                max_retries=args.max_retries,
                use_json_schema=args.use_json_schema,
                scene_offset=args.scene_offset,
            )
            print(json.dumps(report, indent=2, ensure_ascii=False))
            return 0

        if args.command == "validate":
            all_ok, reports = validate_jsonl_files(
                args.input,
                corpus_dir=args.corpus_dir,
                allow_media=args.allow_media,
                media_root=args.media_root,
                expected_brand=args.brand,
            )
            payload: Any = reports[0] if len(reports) == 1 else {"ok": all_ok, "files": reports}
            print(json.dumps(payload, indent=2, ensure_ascii=False))
            return 0 if all_ok else 1

        if args.command == "export":
            stats = export_dataset(
                args.input,
                args.output,
                arguments_format=args.arguments_format,
                unwrap=not args.no_unwrap,
            )
            print(json.dumps(stats, indent=2, ensure_ascii=False))
            return 0

        if args.command == "merge":
            report = merge_generated(
                args.input,
                target_dir=args.target_dir,
                apply=args.apply,
                allow_test=args.allow_test,
                backup_dir=args.backup_dir,
            )
            print(json.dumps(report, indent=2, ensure_ascii=False))
            return 0 if report["ok"] else 1

        if args.command == "models":
            client = make_client(
                agy_bin=args.agy_bin,
                timeout_seconds=args.timeout_seconds,
            )
            models = client.list_models()
            print(json.dumps({"models": models}, indent=2, ensure_ascii=False))
            return 0

    except (ValueError, FileNotFoundError, NotADirectoryError, AgyClientError, OSError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 2
