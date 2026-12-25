"""WWW supplied-region QA commands. Public inference and private scoring are separate."""
from __future__ import annotations

import argparse
import contextlib
import importlib
import io
import json
import sys

from ..io import read_json
from .cli import TerminalProgress
from .config import load_config


def module(name):
    return importlib.import_module(".2026-11-15_www_" + name, __package__)


def parser():
    policies = module("curation").rgb_policy
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="action", required=True)
    imp = commands.add_parser("archive-import", help="Validate/copy the shared public archive package; CPU")
    imp.add_argument("--package", required=True)
    index = commands.add_parser("archive-index", help="Index actual source text/images with the existing Jina worker")
    index.add_argument("--corpus", required=True)
    index.add_argument("--config", required=True)
    index.add_argument("--text-chars", type=int, default=600)
    index.add_argument("--image-grid", nargs=2, type=int, metavar=("ROWS", "COLUMNS"),
                       help="Also index native RGB cells for offline diagnostics (rows then columns)")
    run = commands.add_parser("run", help="Execute the public cohort in the selected WWW conditions")
    run.add_argument("--questions", required=True)
    run.add_argument("--config", required=True)
    run.add_argument("--archive-index")
    run.add_argument("--allow-empty-archive", action="store_true")
    modes = run.add_mutually_exclusive_group()
    modes.add_argument("--conditions", nargs="+", choices=module("runner").CONDITIONS,
                       default=module("runner").CONDITIONS)
    modes.add_argument("--diagnostic", metavar="ORACLE_BINDING",
                       help="B/B+/Oracle only, using the answer-free binding from plan --diagnostic")
    modes.add_argument("--policy-d", metavar="PLAN_MANIFEST",
                       help="Compare B+ with D using plan/run.json from plan --policy-d")
    modes.add_argument("--policy-e", metavar="PLAN_MANIFEST",
                       help="Compare D with E using plan/run.json from plan --policy-e")
    modes.add_argument("--adaptive-f", metavar="PLAN_MANIFEST",
                       help="Run fixed E, Adaptive and Adaptive with three frozen examples")
    modes.add_argument("--adaptive", metavar="PLAN_MANIFEST",
                       help="Compare fixed E with one adaptive Qwen from plan --adaptive")
    run.add_argument("--distinct-photos", action="store_true",
                     help="Use each archive display photo once in diagnostic B+")
    run.add_argument("--protocol", help="Optional frozen JSON evidence limits, not model settings")
    run.add_argument("--resume-from")
    run.add_argument("--identity-map")
    run.add_argument("--condition-major", action="store_true", help="Run every question in one condition before the next condition")
    demo = commands.add_parser("demo", help="Clearly synthetic CPU fixture; no real model execution")
    inventory = commands.add_parser("inventory", help="CPU inventory of all canonical tracks/splits for archive research")
    inventory.add_argument("--histories", required=True)
    inventory.add_argument("--candidates")
    inventory.add_argument("--exposure-audit")
    inventory.add_argument("--addresses", help="Optional sourced address metadata; never infer an address from an ID")
    inventory.add_argument("--identity-map")
    inventory.add_argument("--exposed-questions", action="append", default=[])
    inventory.add_argument("--qa-policy", choices=policies.POLICIES, default=policies.LEGACY)
    batch = commands.add_parser("batch", help="Select a deterministic batch before model outcomes")
    batch.add_argument("--candidates", required=True)
    batch.add_argument("--inventory", required=True)
    batch.add_argument("--size", type=int, default=100)
    batch.add_argument("--per-building", type=int, default=12)
    batch.add_argument("--seed", default="2026-11-15-www-v1")
    batch.add_argument("--max-overlap", type=float, default=.5)
    batch.add_argument("--cohort", choices=("all", "development", "evaluation"), help="Default: policy-specific; all for the new RGB QA review")
    batch.add_argument("--qa-policy", choices=policies.POLICIES, help="Must match the saved inventory; defaults to its policy")
    batch.add_argument("--targets", help="JSON provisional review-target counts, not answer labels")
    batch.add_argument("--exposed-questions", action="append", default=[])
    handoff = commands.add_parser("handoff", help="Import all 16 PRIVATE text judgments, with localization pending")
    handoff.add_argument("--bundle", required=True)
    handoff.add_argument("--candidates", help="Validate owner candidate bytes; omit only for portable handoff inspection")
    public = commands.add_parser("public", help="Export selected candidate questions for explicitly unscored inference")
    public.add_argument("--candidates", required=True)
    public.add_argument("--selection", required=True)
    public.add_argument("--limit", type=int)
    public.add_argument("--knowledge-cutoff", help="Explicit new freeze, e.g. for later archive collection; never backdate")
    review = commands.add_parser("review-page", help="Private static editor; exports explicit qa review decisions")
    review.add_argument("--candidates", required=True)
    review.add_argument("--selection", required=True)
    review.add_argument("--handoff")
    review.add_argument("--previous")
    review.add_argument("--archive-corpus")
    review.add_argument("--identity-map")
    review.add_argument("--private-audit")
    review.add_argument("--private-audit-supplement", help="V4.1 metadata handoff, alongside the original --private-audit gallery")
    review.add_argument("--inventory")
    package = commands.add_parser("review-package", help="CPU inventory, target selection and private local/archive review; no approvals")
    package.add_argument("--candidates", required=True)
    package.add_argument("--histories", required=True)
    package.add_argument("--archive-corpus", help="Optional for the new RGB QA preparation; no per-building archive coverage requirement")
    package.add_argument("--qa-policy", choices=policies.POLICIES, default=policies.LEGACY)
    package.add_argument("--size", type=int, help="New RGB QA target size (default 100); reference category mix is not a quota")
    package.add_argument("--archive-coverage-review", help="Optional private, corpus-bound human search/support log; reporting only")
    package.add_argument("--identity-map")
    package.add_argument("--exposure-audit")
    package.add_argument("--exposed-questions", action="append", default=[])
    package.add_argument("--handoff")
    package.add_argument("--preserved-selection")
    package.add_argument("--previous")
    package.add_argument("--targets")
    package.add_argument("--private-audit")
    package.add_argument("--private-audit-supplement", help="V4.1 metadata handoff; exposed privately without automatic coordinate transfer")
    package.add_argument("--per-building", type=int, default=12)
    package.add_argument("--seed", default="2026-11-16-www-review-v1")
    plan = commands.add_parser("plan", help="Freeze approved cohort/strata/model contract before model execution")
    plan.add_argument("--questions", required=True)
    plan.add_argument("--answers", required=True)
    plan.add_argument("--inventory", required=True)
    plan.add_argument("--config", required=True)
    plan.add_argument("--archive-index")
    plan.add_argument("--allow-empty-archive", action="store_true")
    plan.add_argument("--distinct-photos", action="store_true",
                      help="Freeze distinct display files within diagnostic B+ top K")
    plan.add_argument("--protocol")
    plan.add_argument("--identity-map")
    plan.add_argument("--include-reviewed", action="store_true", help="Freeze all eligible approved RGB QA cases, preserving unknown exposure")
    modes = plan.add_mutually_exclusive_group()
    modes.add_argument("--conditions", nargs="+", choices=module("runner").CONDITIONS,
                       default=module("runner").CONDITIONS)
    modes.add_argument("--diagnostic", action="store_true",
                       help="Freeze B/B+/Oracle only on reviewed known-source questions")
    modes.add_argument("--policy-d", action="store_true",
                       help="Freeze the B+/D comparison without selecting an Oracle source")
    modes.add_argument("--policy-e", action="store_true", help="Freeze the D/E evidence comparison")
    modes.add_argument("--adaptive-f", action="store_true",
                       help="Freeze E and the paired Adaptive / Adaptive F comparison")
    modes.add_argument("--adaptive", action="store_true",
                       help="Freeze the fixed E / adaptive WWW comparison")
    plan.add_argument("--condition-major", action="store_true")
    score = commands.add_parser("score", help="Offline primary metrics, qa localization, known-support and blind review")
    score.add_argument("--questions", required=True)
    score.add_argument("--answers", required=True)
    score.add_argument("--run", required=True)
    score.add_argument("--plan", required=True)
    pending = commands.add_parser("archive-audit-review", help="Private pending archive panels; independent of batch eligibility, CPU only")
    pending.add_argument("--private-audit", required=True, help="Local directory or ZIP; supplied scripts are never executed")
    pending.add_argument("--private-audit-supplement", help="Supplementary ZIP/directory without gallery images; all files exposed for review")
    pending.add_argument("--candidates")
    pending.add_argument("--inventory")
    pending.add_argument("--archive-corpus")
    pending.add_argument("--identity-map")
    pending.add_argument("--handoff")
    pending.add_argument("--previous")
    audit = commands.add_parser("audit", help="Blind factual review of saved outputs, including old unscored runs; no plan or inference")
    audit.add_argument("--run", required=True)
    audit.add_argument("--questions", help="Default: the saved run/questions.json")
    audit.add_argument("--candidates", help="Exact original candidates, only with --handoff")
    audit.add_argument("--handoff", help="Optional original human target text; never automatic factual judgments")
    costs = commands.add_parser("costs", help="Saved costs by Qwen/Jina role; no inference or image reads")
    costs.add_argument("--run", required=True)
    costs.add_argument("--questions")
    diagnose = commands.add_parser("diagnose", help="Offline paired outcomes and evidence in saved WWW calls")
    diagnose.add_argument("--run", required=True, help="One approved run root or inference directory")
    diagnose.add_argument("--plan", help="Explicit plan.private.json for an inference directory")
    diagnose.add_argument("--metrics", help="Matching metrics.private.json, never inferred from totals")
    interventions = commands.add_parser("interventions", help="Controlled photographic evidence comparison")
    source = interventions.add_mutually_exclusive_group(required=True)
    source.add_argument("--synthetic", action="store_true", help="Offline two-question fixture")
    source.add_argument("--spec", help="Private reviewed cases JSON (preparation only)")
    source.add_argument("--execute", help="Approved plan run.json, requires --approve-plan-sha256")
    source.add_argument("--readback", help="Offline analysis of one execution run.json")
    interventions.add_argument("--plan-only", action="store_true", help="Explicit default for --spec")
    interventions.add_argument("--approve-plan-sha256", help="Independently approved plan run.json digest")
    grid = commands.add_parser("grid-compare", help="G2 matched photo and region retrieval controls")
    source = grid.add_mutually_exclusive_group(required=True)
    source.add_argument("--synthetic", action="store_true", help="Run the scripted offline G1 fixture")
    source.add_argument("--spec", help="Approved private specification for zero-call planning")
    source.add_argument("--readback", help="Verify and score a frozen synthetic execution run.json")
    grid.add_argument("--plan-only", action="store_true", help="Required with --spec")
    grid.add_argument("--shortlist", type=int, help="Synthetic budget M (default 1)")
    grid.add_argument("--expect-plan-sha256", help="Require this plan run.json digest during readback")
    for command in (imp, index, run, demo, inventory, batch, handoff, public, review, grid,
                    package, plan, score, pending, audit, costs, diagnose, interventions):
        command.add_argument("--out", required=True)
        command.add_argument("--quiet", action="store_true")
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    progress = TerminalProgress(quiet=args.quiet)
    try:
        progress("command_started", task="www " + args.action, out=args.out)
        with contextlib.redirect_stdout(io.StringIO() if args.quiet else sys.stderr):
            if args.action == "archive-import":
                result = module("archive").import_archive(args.package, args.out)
            elif args.action == "archive-index":
                result = module("archive").index_archive(args.corpus, load_config(args.config), args.out,
                    text_chars=args.text_chars, image_grid=args.image_grid, progress=progress)
            elif args.action == "run":
                result = module("runner").run(args.questions, load_config(args.config), args.out,
                    archive_index=args.archive_index, allow_empty_archive=args.allow_empty_archive, conditions=args.conditions,
                    protocol=read_json(args.protocol) if args.protocol else None, resume_from=args.resume_from, progress=progress,
                    identity_map=args.identity_map, condition_major=args.condition_major,
                    adaptive=args.adaptive, adaptive_f=args.adaptive_f,
                    distinct_photos=args.distinct_photos,
                    diagnostic=args.diagnostic, policy_d=args.policy_d, policy_e=args.policy_e)
            elif args.action == "inventory":
                result = module("curation").inventory(args.histories, args.out, candidates_path=args.candidates,
                    exposure_path=args.exposure_audit, addresses_path=args.addresses, identity_map=args.identity_map,
                    exposed_questions=args.exposed_questions, qa_policy=args.qa_policy)
            elif args.action == "batch":
                result = module("curation").batch(args.candidates, args.inventory, args.out, size=args.size,
                    per_building=args.per_building, seed=args.seed, max_overlap=args.max_overlap, cohort=args.cohort,
                    qa_policy=args.qa_policy,
                    targets=read_json(args.targets) if args.targets else None, exposed_questions=args.exposed_questions)
            elif args.action == "handoff":
                result = module("curation").handoff(args.bundle, args.out, args.candidates)
            elif args.action == "public":
                result = module("curation").public_candidates(args.candidates, args.selection, args.out,
                    limit=args.limit, knowledge_cutoff=args.knowledge_cutoff)
            elif args.action == "review-page":
                result = module("curation").review_page(args.candidates, args.selection, args.out,
                    handoff_path=args.handoff, previous=args.previous, archive_corpus=args.archive_corpus,
                    identity_map=args.identity_map, private_audit=args.private_audit, inventory_path=args.inventory,
                    private_audit_supplement=args.private_audit_supplement, progress=progress)
            elif args.action == "review-package":
                result = module("curation").review_package(args.candidates, args.histories, args.archive_corpus, args.out,
                    identity_map=args.identity_map, exposure_path=args.exposure_audit, exposed_questions=args.exposed_questions,
                    handoff_path=args.handoff, preserved_selection=args.preserved_selection, previous=args.previous,
                    targets=read_json(args.targets) if args.targets else None, per_building=args.per_building, seed=args.seed,
                    private_audit=args.private_audit, private_audit_supplement=args.private_audit_supplement,
                    qa_policy=args.qa_policy, size=args.size, archive_coverage_review=args.archive_coverage_review, progress=progress)
            elif args.action == "archive-audit-review":
                result = importlib.import_module(".2026-11-16_www_private_audit", __package__).export(
                    args.private_audit, args.out, candidates_path=args.candidates, inventory_path=args.inventory,
                    archive_corpus=args.archive_corpus, identity_map=args.identity_map,
                    handoff_path=args.handoff, previous=args.previous, supplement_path=args.private_audit_supplement, progress=progress)
            elif args.action == "audit":
                result = importlib.import_module(".2026-11-16_www_factual", __package__).audit(
                    args.run, args.out, questions_path=args.questions, candidates_path=args.candidates,
                    handoff_path=args.handoff, progress=progress)
            elif args.action == "costs":
                result = importlib.import_module(".2026-11-16_www_factual", __package__).audit(
                    args.run, args.out, questions_path=args.questions, costs_only=True, progress=progress)
            elif args.action == "plan":
                result = module("evaluation").plan(args.questions, args.answers, args.inventory, load_config(args.config), args.out,
                    include_reviewed=args.include_reviewed, conditions=args.conditions, condition_major=args.condition_major,
                    adaptive=args.adaptive, adaptive_f=args.adaptive_f,
                    distinct_photos=args.distinct_photos,
                    diagnostic=args.diagnostic, policy_d=args.policy_d, policy_e=args.policy_e,
                    archive_index=args.archive_index, allow_empty_archive=args.allow_empty_archive,
                    protocol=read_json(args.protocol) if args.protocol else None, identity_map=args.identity_map)
            elif args.action == "score":
                result = module("evaluation").score(args.questions, args.answers, args.run, args.plan, args.out)
            elif args.action == "diagnose":
                diagnostic = importlib.import_module(".2026-12-16_www_diagnose", __package__)
                result = diagnostic.diagnose(args.run, args.out, plan=args.plan, metrics=args.metrics)
            elif args.action == "grid-compare":
                workflow = importlib.import_module(".2026-12-25_www_grid", __package__)
                result = workflow.command(args, progress)
            elif args.action == "interventions":
                workflow = importlib.import_module(".2026-12-18_www_interventions", __package__)
                result = workflow.command(args, progress)
            else:
                result = module("demo").demo(args.out, progress=progress)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        if args.action in {"diagnose", "interventions"} and result["status"] != "completed":
            return 2
        return 1 if result.get("status") == "completed_with_errors" else 0
    except (OSError, ValueError, RuntimeError, TypeError, KeyError) as exc:
        print(f"agentic www: {exc}", file=sys.stderr, flush=True)
        return 2
    finally:
        progress.close()
