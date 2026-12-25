"""Three independent sources for the LAB report."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",choices=["notebook","runs","train"],default="notebook")
    parser.add_argument("--tables-only",action="store_true",help="Only CSV tables and intermediate metrics")
    parser.add_argument("--runs",type=Path,help="Directory containing run.pt files, or fresh training destination")
    parser.add_argument("--archive-runs",type=Path,help="Optional separate historical series for sections 1, 2 and 7")
    parser.add_argument("--output",type=Path,help="Separate result directory for runs or train")
    parser.add_argument("--device",default="auto")
    parser.add_argument("--smoke",action="store_true",help="Test all sections with p=11 and 20 steps")
    parser.add_argument("--check",action="store_true",help="Check configuration and snapshot filenames without analysis")
    parser.add_argument("--allow-partial-lr",action="store_true",help="List missing optional warmup runs instead of requiring them")
    args=parser.parse_args()
    if (args.check or args.allow_partial_lr) and args.source!="runs":
        parser.error("--check and --allow-partial-lr require --source runs")
    if args.source!="notebook":
        from .scripts.run_report import generate
        return generate(args)
    if args.runs or args.archive_runs or args.output or args.smoke:
        parser.error("Choose --source runs or --source train")
    from .scripts import archive_results, import_colab, audit_results, build_report
    archive_results.main()
    import_colab.main()
    audit_results.audit()
    build_report.build(tables_only=args.tables_only)
    if not args.tables_only:
        from .scripts import build_defense
        build_defense.main([])


if __name__=="__main__":
    main()
