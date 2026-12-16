#!/usr/bin/env python3
"""CPU review -> explicit selected GPU run -> CPU frozen-threshold report."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description='Реальные VAL-пары: просмотр перед тестом устойчивости')
    sub = parser.add_subparsers(dest='command', required=True)
    prepare = sub.add_parser('prepare', help='CPU: все кандидаты, GT и варианты освещения; без моделей')
    prepare.add_argument('--run', required=True, help='Исходный temporal-experiment')
    prepare.add_argument('--snapshot', required=True, help='Сохранённый temporal VAL snapshot')
    prepare.add_argument('--out', required=True, help='Новый каталог галереи')
    prepare.add_argument('--repo', help='Checkout с исходным неизменённым кодом чтения данных')
    prepare.add_argument('--boundary-tolerance', type=int, choices=(0, 2), default=0)
    review = sub.add_parser('review', help='CPU: статистика, фильтры и классы из уже подготовленных кропов')
    review.add_argument('--prepared', required=True, help='Готовый каталог prepare с manifest.json')
    review.add_argument('--out', required=True, help='Новый отдельный каталог просмотра')
    execute = sub.add_parser('run', help='Прогон только по сохранённому выбору из галереи')
    execute.add_argument('--prepared', required=True)
    execute.add_argument('--selection', required=True, help='reviewed_selection.json, скачанный из галереи')
    execute.add_argument('--out', required=True)
    execute.add_argument('--methods', nargs='+', help='По умолчанию все 8 методов, включая GeoSCD и ABS')
    execute.add_argument('--geoscd-run', help='Дополнительный кэш исходных GeoSCD-пар')
    execute.add_argument('--device', help='По умолчанию устройство исходного запуска')
    execute.add_argument('--resume', action='store_true')
    execute.add_argument('--retry-failed', action='store_true')
    report = sub.add_parser('report', help='CPU: метрики и комбинации; без подбора новых порогов')
    report.add_argument('--run', required=True, help='Выход robustness run')
    report.add_argument('--out', required=True, help='Новый каталог отчёта')
    report.add_argument('--calibration-run', help='Необязательно: готовая real LOFO-калибровка исходных карт')
    report.add_argument('--budgets', nargs='+', type=float, default=[.01, .05])
    controls = sub.add_parser('controls', help='CPU: синтетические контроли или проверка одной пары X1')
    mode = controls.add_mutually_exclusive_group(required=True)
    mode.add_argument('--synthetic', action='store_true', help='Только процедурные данные, RGB-DIFF и SSIM')
    mode.add_argument('--preflight', action='store_true', help='Только проверка входов, без прогнозов')
    controls.add_argument('--passport', help='Локальный паспорт X1 для --preflight')
    controls.add_argument('--out', required=True, help='Новый каталог')
    args = parser.parse_args(argv)
    repo = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo))
    if args.command == 'controls':
        if args.preflight != (args.passport is not None):
            parser.error('--passport обязателен и разрешён только с --preflight')
        from scripts.real_eval.robustness_run import controls
        result = controls(args.out, synthetic=args.synthetic, passport=args.passport)
        print(json.dumps({'out': str(Path(args.out).resolve()), 'status': result['status'],
                          'real_run_ready': result['x1']['real_run_ready']}, ensure_ascii=False))
    elif args.command == 'prepare':
        from scripts.real_eval.robustness_prepare import prepare
        result = prepare(args.run, args.snapshot, args.out, repo_path=args.repo or repo,
                         boundary_tolerance=args.boundary_tolerance)
        print(json.dumps({'gallery': str(Path(args.out).resolve() / 'gallery.html'),
                          'candidate_pairs': len(result['pairs']), 'gpu_started': False}, ensure_ascii=False))
    elif args.command == 'review':
        from scripts.real_eval.robustness_review import review
        review(args.prepared, args.out)
    elif args.command == 'run':
        from scripts.real_eval.robustness_run import run
        result = run(args.prepared, args.selection, args.out, methods=args.methods,
                     geoscd_run=args.geoscd_run, resume=args.resume,
                     retry_failed=args.retry_failed, device=args.device)
        print(json.dumps({'out': str(Path(args.out).resolve()), 'status': result.get('status')}, ensure_ascii=False))
    else:
        from scripts.real_eval.robustness_report import report
        report(args.run, args.out, calibration_run=args.calibration_run, budgets=tuple(args.budgets))


if __name__ == '__main__':
    main()
