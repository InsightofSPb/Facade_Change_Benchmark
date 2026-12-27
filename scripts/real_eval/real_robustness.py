#!/usr/bin/env python3
"""Reviewed robustness runs, CPU controls, X1 preflight and pair diagnostics."""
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
    pair = sub.add_parser('score-pair', help='CPU: RGB-DIFF и SSIM на одной исходной паре')
    route = pair.add_mutually_exclusive_group(required=True)
    route.add_argument('--prepared', help='Каталог prepare с манифестом VAL / PREVIOUS')
    route.add_argument('--passport', help='Одна пара X1 (пока только синтетический пример)')
    pair.add_argument('--selection', help='Проверенный выбор из галереи для --prepared')
    pair.add_argument('--pair-id', required=True, help='Точный ID выбранной пары')
    pair.add_argument('--fixture-run', help='Только для примеров из controls --synthetic')
    pair.add_argument('--out', required=True, help='Новый отдельный каталог')
    batch = sub.add_parser('score-pairs', allow_abbrev=False,
                           help='Девять непрерывных карт на каждую проверенную пару VAL')
    for flag in ('--prepared', '--selection', '--source-root', '--checkpoint-path', '--out'):
        batch.add_argument(flag, required=True, action='append')
    batch.add_argument('--pair-ids', nargs='+', required=True, action='append')
    batch.add_argument('--layer-weights', nargs=4, type=float, required=True, action='append',
                       help='Веса CD-007 в порядке блоков 2, 5, 8, 11')
    batch.add_argument('--layer-head', choices=('diagnostic',), required=True, action='append')
    batch.add_argument('--all-conditions', action='append_const', const=True,
                       help='CD-010: десять условий CD-008 и общие окна 32×32 для C2.5')
    batch.add_argument('--resume-from', action='append',
                       help='Предыдущий запуск в другом каталоге')
    compression = sub.add_parser(
        'score-compression', allow_abbrev=False,
        help='CD-011: сжатие RGB-остатков по готовым окнам CD-010')
    compression.add_argument('--batch-run', required=True,
                             help='CD-010 run.json')
    compression.add_argument('--msdzip-run',
                             help='run.json с картами MSDZip ABS')
    compression.add_argument('--out', required=True)
    layers = sub.add_parser('compare-layers', help='Сравнение четырёх блоков DINOv2')
    for command in (layers, batch):
        command.add_argument('--device', action='append', metavar='cpu|cuda:N',
                             help='DINOv2 и диагностическая голова. По умолчанию cpu. Для GPU укажите cuda:0')
    baseline = layers.add_mutually_exclusive_group(required=True)
    baseline.add_argument('--controls-run', help='Выход controls --synthetic, подставные признаки')
    baseline.add_argument('--pair-run', help='Выход score-pair для реальной VAL / PREVIOUS')
    layers.add_argument('--pair-id', help='Проверенный ID для --pair-run')
    layers.add_argument('--source-root', help='Локальный каталог DINOv2 с hubconf.py')
    layers.add_argument('--checkpoint-path', help='Локальный checkpoint ViT-S/14')
    layers.add_argument('--all-conditions', action='store_true',
                        help='CD-008: сравнить девять карт по всем десяти условиям')
    layers.add_argument('--include-mean', action='store_true',
                        help='Добавить среднее карт 2, 5, 8, 11 после сверки блока 11')
    layers.add_argument('--layer-weights', nargs=4, type=float, action='append',
                        metavar=('W2', 'W5', 'W8', 'W11'),
                        help='Один набор неотрицательных весов с суммой 1 (допуск 1e-12). '
                             'Добавляет обычное среднее и взвешенную сумму')
    layers.add_argument('--layer-head', choices=('diagnostic',), action='append',
                        help='Добавить обычное среднее и точечную голову с фиксированными '
                             'параметрами без обучения')
    layers.add_argument('--out', required=True, help='Новый отдельный каталог')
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
    elif args.command == 'score-pair':
        if (args.prepared is None) != (args.selection is None):
            parser.error('--prepared и --selection нужны вместе')
        from scripts.real_eval.robustness_run import score_pair
        result = score_pair(args.out, pair_id=args.pair_id, prepared=args.prepared,
                            selection=args.selection, passport=args.passport,
                            fixture_run=args.fixture_run)
        print(json.dumps({'out': str(Path(args.out).resolve()), 'status': result['status'],
                          'pair_id': result['pair']['pair_id'], 'route': result['mode']}))
    elif args.command == 'score-compression':
        from scripts.real_eval.robustness_run import score_compression

        result = score_compression(args.out, batch_run=args.batch_run,
                                   msdzip_run=args.msdzip_run)
        print(json.dumps(dict(out=str(Path(args.out).resolve()),
                              status=result['status'],
                              comparisons=result['comparisons'],
                              windows=result['windows']['count'])))
    elif args.command == 'score-pairs':
        from scripts.real_eval.robustness_run import score_pairs
        options = {}
        for name, values in vars(args).items():
            if name != 'command' and values is not None:
                if len(values) != 1:
                    batch.error(f'Повторный параметр --{name.replace("_", "-")}')
                options[name] = values[0]
        out = Path(options.pop('out')).expanduser().resolve()
        result = score_pairs(out, **options)
        print(json.dumps(dict(out=str(out), status=result['status'], work=result['work'])))
        if result['status'] != 'completed':
            raise SystemExit(1)
    elif args.command == 'compare-layers':
        if args.device and len(args.device) != 1:
            parser.error('--device можно указать только один раз')
        local = (args.pair_id, args.source_root, args.checkpoint_path)
        if (args.pair_run and not all(local)) or (args.controls_run and any(local)):
            parser.error('--pair-id, --source-root и --checkpoint-path нужны только вместе '
                         'с --pair-run')
        if args.layer_weights and len(args.layer_weights) != 1:
            parser.error('--layer-weights можно указать только один раз')
        if args.layer_head and len(args.layer_head) != 1:
            parser.error('--layer-head можно указать только один раз')
        from scripts.real_eval.robustness_run import LayerWeightError, compare_layers
        try:
            result = compare_layers(
                args.out, controls_run=args.controls_run, pair_run=args.pair_run,
                pair_id=args.pair_id, source_root=args.source_root,
                checkpoint_path=args.checkpoint_path, include_mean=args.include_mean,
                layer_weights=args.layer_weights[0] if args.layer_weights else None,
                layer_head=args.layer_head[0] if args.layer_head else None,
                all_conditions=args.all_conditions, device=args.device[0] if args.device else 'cpu')
        except LayerWeightError as exc:
            parser.error(str(exc))
        print(json.dumps({'out': str(Path(args.out).resolve()), 'status': result['status'],
                          'substitute': result['substitute'], 'parity': result['parity']}))
        if args.all_conditions and result['status'] != 'completed':
            raise SystemExit(1)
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
