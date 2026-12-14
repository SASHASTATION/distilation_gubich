"""Frozen-teacher distillation, one DAgger aggregation round, and held-out SUMO tests."""

from contextlib import redirect_stdout, redirect_stderr
import csv
import html
import json
from pathlib import Path
import signal
from statistics import mean
import sys
import tomllib
import traceback

import numpy as np
import torch
from torch.nn import functional as F

from traffic_distillation.config import REPOSITORY_ROOT, load_experiment
from traffic_distillation.student.model import StudentMLP, fingerprint, kd_loss, load_student
from traffic_distillation.teacher.scratch import evaluate, prepare_cases, selection_score
from traffic_distillation.teacher.scratch_env import ScratchWorld
from traffic_distillation.teacher.study import atomic_copy, atomic_json, read, run_lock, sha, status, StopRequest, Tee, write_csv


DEFAULT_CONFIG = REPOSITORY_ROOT / 'experiments/distillation/config.toml'
DEFAULT_RUN = REPOSITORY_ROOT / 'results/distillation/runs/student-mlp'


def atomic_torch(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def settings(path):
    config = tomllib.loads(Path(path).read_text())
    config['teacher_checkpoint'] = str((Path(path).resolve().parent / config['teacher_checkpoint']).resolve())
    groups = [set(config[f'{key}_seeds']) for key in ('train', 'validation', 'test')]
    if not all(groups) or any(groups[i] & groups[j] for i in range(3) for j in range(i)):
        raise ValueError('Scenario seed splits must be nonempty and disjoint')
    for key in ('rounds', 'epochs_per_round', 'validation_interval', 'min_epochs_per_round', 'patience', 'batch_size'):
        if config[key] < 1:
            raise ValueError(f'{key} must be positive')
    if (config['temperature'] <= 0 or config['learning_rate'] <= 0 or not config['hidden']
            or any(width < 1 for width in config['hidden'])
            or not 0 <= config['soft_weight'] <= 1 or not 0 <= config['exploration_epsilon'] <= 1
            or not 0 <= config['relative_min_delta'] < 1):
        raise ValueError('Invalid architecture, loss or exploration settings')
    if sha(config['teacher_checkpoint']) != config['teacher_sha256']:
        raise ValueError('Teacher SHA-256 differs from the pinned checkpoint')
    sidecar = Path(config['teacher_checkpoint']).with_suffix('.json')
    if not sidecar.exists() or read(sidecar).get('feature_version') != 'scratch_lane_v1':
        raise ValueError('Expected a scratch_lane_v1 teacher and its JSON sidecar')
    return config


def source_contract():
    from traffic_distillation.student import model
    from traffic_distillation.teacher import scratch_env, scratch
    return {Path(module.__file__).name: sha(module.__file__) for module in [model, scratch_env, scratch]} | {'distillation_train.py': sha(__file__)}


class Teacher:
    def __init__(self, path):
        from stable_baselines3 import PPO
        self.ppo = PPO.load(path, device='cpu')
        if self.ppo.observation_space.shape != (29,) or self.ppo.action_space.n != 2:
            raise ValueError('Teacher observation/action space mismatch')
        self.ppo.policy.set_training_mode(False)
        self.ppo.policy.requires_grad_(False)

    def logits(self, observations):
        with torch.inference_mode():
            obs = torch.as_tensor(observations, dtype=torch.float32)
            # Categorical.logits are normalized log probabilities. Temperature
            # softmax is invariant to this additive normalization constant.
            return self.ppo.policy.get_distribution(obs).distribution.logits.cpu().numpy()

    def predict(self, observations, deterministic=True):
        return self.ppo.predict(observations, deterministic=deterministic)


def initialize(config, output, models):
    output.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)
    expected = dict(config=config, models=str(models), source_sha256=source_contract())
    metadata = output / 'run.json'
    if metadata.exists() and read(metadata) != expected:
        raise ValueError('Configuration or source changed; use a new --run-dir')
    atomic_json(metadata, expected)
    if not (models / 'teacher_reference.zip').exists():
        atomic_copy(config['teacher_checkpoint'], models / 'teacher_reference.zip')
    if sha(models / 'teacher_reference.zip') != config['teacher_sha256']:
        raise ValueError('Frozen teacher snapshot changed')
    atomic_json(models / 'teacher_reference.json', dict(source=config['teacher_checkpoint'], sha256=config['teacher_sha256']))
    if not (output / 'splits.json').exists():
        prepare_cases(output, config)
    splits = read(output / 'splits.json')
    hashes = {}
    for cases in splits.values():
        for case in cases:
            options = load_experiment(case['experiment'])
            for path in [Path(case['experiment']), options['network'], options['routes'], options['sumocfg'], *options['additional']]:
                hashes[str(path)] = sha(path)
    if (output / 'input_sha256.json').exists() and read(output / 'input_sha256.json') != hashes:
        raise ValueError('Scenario files changed')
    atomic_json(output / 'input_sha256.json', hashes)
    if not (models / 'last.pt').exists():
        torch.manual_seed(config['training_seed'])
        student = StudentMLP(config['hidden'])
        optimizer = torch.optim.Adam(student.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
        initial = dict(model=student.state_dict(), hidden=config['hidden'], epoch=0,
                       feature_version='scratch_lane_v1', teacher_sha256=config['teacher_sha256'])
        atomic_torch(models / 'initial.pt', initial)
        state = dict(model=student.state_dict(), optimizer=optimizer.state_dict(), hidden=config['hidden'],
                     epoch=0, round=0, round_epoch=0, history=[], best_cost=float('inf'), best_epoch=None,
                     best_model=None, stale=0, patience_reference=float('inf'), training_complete=False,
                     feature_version='scratch_lane_v1', teacher_sha256=config['teacher_sha256'])
        atomic_torch(models / 'last.pt', state)
    return splits


def sample_key(split, round_id, behavior, case):
    return f"{split}-r{round_id}-{behavior}-{case['profile']}-{case['seed']}"


def collect(cases, split, round_id, behavior, output, teacher, config, stop, student=None):
    """One atomic NPZ per episode; train round 1+ follows the frozen current student."""
    paths = []
    identity = fingerprint(student) if student is not None else config['teacher_sha256']
    for case in cases:
        key = sample_key(split, round_id, behavior, case)
        path = output / 'samples' / f'{key}.npz'
        if stop.requested:
            return None
        if path.exists():
            with np.load(path, allow_pickle=False) as archive:
                metadata = json.loads(str(archive['metadata']))
            if metadata['behavior_sha256'] != identity or metadata['teacher_sha256'] != config['teacher_sha256']:
                raise ValueError('Cached labels or behavior policy changed')
            paths.append(path)
            continue
        status(output, phase='collecting', split=split, round=round_id, profile=case['profile'], scenario_seed=case['seed'])
        world = ScratchWorld([case['experiment']], output / 'worlds' / f"{case['profile']}-{case['seed']}")
        observations, labels, junctions, times = [], [], [], []
        rng = np.random.default_rng(config['training_seed'] + case['seed'] * 100 + round_id)
        try:
            obs = world.reset()
            while world.time < world.seconds:
                logits = teacher.logits(obs)
                observations.extend(obs.copy())
                labels.extend(logits.copy())
                junctions.extend([0, 1])
                times.extend([world.time, world.time])
                if student is not None:
                    actions = student.predict(obs)[0]
                else:
                    actions = logits.argmax(axis=-1)
                    if behavior == 'explore':
                        for i in range(2):
                            if rng.random() < config['exploration_epsilon']:
                                actions[i] = rng.integers(0, 2)
                obs, _, _, _ = world.advance(actions)
            summary = world.summary()
            if summary['unaccounted_vehicles'] or summary['collisions'] or summary['teleports']:
                raise RuntimeError(f'Invalid collection episode: {summary}')
        finally:
            world.close()
        metadata = dict(case=case, behavior=behavior, behavior_sha256=identity,
                        teacher_sha256=config['teacher_sha256'], summary=summary)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix('.npz.tmp')
        with temporary.open('wb') as stream:
            np.savez_compressed(stream, observations=np.asarray(observations, dtype=np.float32),
                                teacher_logits=np.asarray(labels, dtype=np.float32),
                                tls=np.asarray(junctions, dtype=np.int8), time=np.asarray(times, dtype=np.int32),
                                metadata=json.dumps(metadata))
        temporary.replace(path)
        paths.append(path)
        print(f'Collected {key}: {len(labels)} labeled local states', flush=True)
    return paths


def dataset(paths):
    xs, ys = [], []
    for path in paths:
        with np.load(path, allow_pickle=False) as archive:
            xs.append(archive['observations'])
            ys.append(archive['teacher_logits'])
    observations, logits = np.concatenate(xs), np.concatenate(ys)
    if observations.shape[1:] != (29,) or logits.shape[1:] != (2,) or not np.isfinite(observations).all() or not np.isfinite(logits).all():
        raise ValueError('Invalid labeled observations')
    return torch.from_numpy(observations), torch.from_numpy(logits)


def offline(student, data, config):
    student.eval()
    x, y = data
    with torch.inference_mode():
        logits = student(x)
        total, soft, hard = kd_loss(logits, y, config['temperature'], config['soft_weight'])
        matches = logits.argmax(-1) == y.argmax(-1)
        eligible = (x[:, 26] < 0.5) & (x[:, 27] >= ScratchWorld.min_green / ScratchWorld.max_green)
        kl = F.kl_div(F.log_softmax(logits, dim=-1), F.softmax(y, dim=-1), reduction='batchmean')
    return dict(loss=float(total), soft_loss=float(soft), hard_loss=float(hard),
                action_agreement=float(matches.float().mean()), kl_t1=float(kl), samples=len(x),
                eligible_agreement=float(matches[eligible].float().mean()) if eligible.any() else None)


def fit_epoch(student, optimizer, data, config, epoch):
    student.train()
    x, y = data
    indices = np.random.default_rng(config['training_seed'] + epoch).permutation(len(x))
    sums = np.zeros(3)
    for start in range(0, len(x), config['batch_size']):
        batch = indices[start:start + config['batch_size']]
        optimizer.zero_grad(set_to_none=True)
        loss, soft, hard = kd_loss(student(x[batch]), y[batch], config['temperature'], config['soft_weight'])
        if not torch.isfinite(loss):
            raise RuntimeError('Non-finite distillation loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1)
        optimizer.step()
        sums += np.array([loss.item(), soft.item(), hard.item()]) * len(batch)
    return dict(zip(('train_loss', 'train_soft_loss', 'train_hard_loss'), (sums / len(x)).tolist()))


def publish(models, state):
    # last.pt is the commit point; derived files can always be rebuilt from it.
    atomic_torch(models / 'last.pt', state)
    if state['best_model'] is not None:
        atomic_torch(models / 'best.pt', dict(model=state['best_model'], hidden=state['hidden'],
                     epoch=state['best_epoch'], validation_cost=state['best_cost'],
                     feature_version='scratch_lane_v1', teacher_sha256=state['teacher_sha256']))


def plots(output, state, phase):
    from traffic_distillation.teacher.study import status
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    status(output, phase=phase, epoch=state['epoch'], round=state['round'], best_epoch=state['best_epoch'],
           best_validation_cost=state['best_cost'] if state['best_epoch'] is not None else None)
    history = state['history']
    if history:
        fields = list(dict.fromkeys(key for row in history for key in row))
        write_csv(output / 'history.csv', history, fields)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for key in ('train_loss', 'val_loss'):
        rows = [r for r in history if key in r]
        axes[0, 0].plot([r['epoch'] for r in rows], [r[key] for r in rows], label=key)
    for key in ('train_soft_loss', 'train_hard_loss'):
        rows = [r for r in history if key in r]
        axes[0, 1].plot([r['epoch'] for r in rows], [r[key] for r in rows], label=key)
    rows = [r for r in history if 'val_action_agreement' in r]
    axes[1, 0].plot([r['epoch'] for r in rows], [r['val_action_agreement'] for r in rows])
    rows = [r for r in history if 'val_cost' in r]
    axes[1, 1].plot([r['epoch'] for r in rows], [r['val_cost'] for r in rows], 'o-')
    for axis, title in zip(axes.flat, ['Distillation loss', 'Soft / hard training loss', 'Validation action agreement', 'SUMO validation cost / second']):
        axis.set(title=title, xlabel='Global training epoch')
        axis.grid(alpha=0.2)
    axes[0, 0].legend()
    axes[0, 1].legend()
    fig.tight_layout()
    temp = output / 'curves.tmp.png'
    fig.savefig(temp, dpi=150)
    plt.close(fig)
    temp.replace(output / 'curves.png')
    page = '<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="30"><title>Student distillation</title>'
    page += '<style>body{font:16px system-ui;max-width:1100px;margin:2em auto}img{max-width:100%}</style>'
    page += '<h1>Student distillation</h1><pre>' + html.escape(json.dumps(read(output / 'status.json'), indent=2)) + '</pre>'
    page += '<p><a href="console.log">Console log</a> · <a href="history.csv">Loss CSV</a></p><img src="curves.png">'
    if (output / 'report.md').exists():
        page += '<p><a href="report.md">Final report</a></p>'
    (output / 'index.html').write_text(page)


def train_rounds(config, splits, output, models, teacher, stop):
    state = torch.load(models / 'last.pt', map_location='cpu', weights_only=True)
    if state['training_complete']:
        return state
    student = StudentMLP(config['hidden'])
    student.load_state_dict(state['model'])
    optimizer = torch.optim.Adam(student.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    optimizer.load_state_dict(state['optimizer'])
    val_paths = collect(splits['validation'], 'validation', 0, 'teacher', output, teacher, config, stop)
    if val_paths is None:
        return None
    val_data = dataset(val_paths)

    def validate(record):
        values = offline(student, val_data, config)
        record.update({f'val_{key}': value for key, value in values.items()})
        records = evaluate(splits['validation'], output / 'validation_work', model=student, variant='student')
        cost = selection_score(records)
        record['val_cost'] = cost
        atomic_json(output / 'validation' / f"epoch-{state['epoch']:04d}.json", dict(student_sha256=fingerprint(student), cases=records, **record))
        if cost < state['best_cost']:
            state['best_cost'], state['best_epoch'] = cost, state['epoch']
            state['best_model'] = {key: value.detach().clone() for key, value in student.state_dict().items()}
        reference = state['patience_reference']
        if not np.isfinite(reference) or cost < reference * (1 - config['relative_min_delta']):
            state['patience_reference'], state['stale'] = cost, 0
        else:
            state['stale'] += 1
        print(f"Epoch {state['epoch']}: validation cost={cost:.3f}; agreement={values['action_agreement']:.1%}; best={state['best_epoch']}", flush=True)

    if not state['history']:
        record = dict(epoch=0, round=0)
        validate(record)
        state['history'].append(record)
        publish(models, state)
        plots(output, state, 'training')
    for round_id in range(state['round'], config['rounds']):
        if stop.requested:
            return None
        if round_id > 0:
            behavior_path = models / f'behavior-round-{round_id}.pt'
            if not behavior_path.exists():
                atomic_torch(behavior_path, dict(model=student.state_dict(), hidden=config['hidden'], epoch=state['epoch']))
            behavior = load_student(behavior_path)
            paths = collect(splits['train'], 'train', round_id, 'student', output, teacher, config, stop, behavior)
            if paths is None:
                return None
        else:
            for behavior_name in ('teacher', 'explore'):
                if collect(splits['train'], 'train', 0, behavior_name, output, teacher, config, stop) is None:
                    return None
        train_paths = sorted(path for path in (output / 'samples').glob('train-*.npz')
                             if int(path.name.split('-')[1][1:]) <= round_id)
        train_data = dataset(train_paths)
        print(f'Round {round_id}: {len(train_data[0])} training states, {len(val_data[0])} validation states', flush=True)
        already_stopped = state['round_epoch'] >= config['min_epochs_per_round'] and state['stale'] >= config['patience']
        next_epochs = [] if already_stopped else range(state['round_epoch'] + 1, config['epochs_per_round'] + 1)
        for epoch_in_round in next_epochs:
            if stop.requested:
                return None
            state['epoch'] += 1
            state['round_epoch'] = epoch_in_round
            record = dict(epoch=state['epoch'], round=round_id, train_samples=len(train_data[0]),
                          **fit_epoch(student, optimizer, train_data, config, state['epoch']))
            validate_now = epoch_in_round % config['validation_interval'] == 0 or epoch_in_round == config['epochs_per_round']
            if validate_now:
                validate(record)
            state['history'].append(record)
            state['model'], state['optimizer'] = student.state_dict(), optimizer.state_dict()
            publish(models, state)
            if validate_now:
                atomic_copy(models / 'last.pt', models / f"epoch-{state['epoch']:04d}.pt")
                plots(output, state, 'training')
            if validate_now and epoch_in_round >= config['min_epochs_per_round'] and state['stale'] >= config['patience']:
                print(f'Early stopping round {round_id}: no material validation improvement', flush=True)
                break
        state['round'] = round_id + 1
        state['round_epoch'], state['stale'], state['patience_reference'] = 0, 0, float('inf')
        publish(models, state)
    state['training_complete'] = True
    publish(models, state)
    return state


def export_student(model, destination):
    destination.mkdir(exist_ok=True)
    weights = {key.replace('.', '_'): value.detach().cpu().numpy() for key, value in model.state_dict().items()}
    np.savez(destination / 'student_weights.npz', **weights)
    atomic_json(destination / 'student_architecture.json', dict(input=29, hidden=model.hidden, output=2,
                activation='ReLU', feature_version='scratch_lane_v1', weights_layout='out_features,in_features',
                dtype='float32', action='argmax over requested phase logits; external traffic safety controller required'))
    model.eval()
    exported = torch.export.export(model, (torch.zeros(1, 29),))
    torch.export.save(exported, destination / 'student.pt2')
    sample = torch.linspace(0, 1, 29).reshape(1, 29)
    with torch.inference_mode():
        torch.testing.assert_close(torch.export.load(destination / 'student.pt2').module()(sample), model(sample))


def test_and_report(config, splits, output, models, teacher, state, stop):
    selection = dict(best_epoch=state['best_epoch'], best_validation_cost=state['best_cost'],
                     student_sha256=sha(models / 'best.pt'), teacher_sha256=config['teacher_sha256'], test_used_for_selection=False)
    frozen = output / 'selection_frozen.json'
    if frozen.exists() and read(frozen) != selection:
        raise ValueError('Student selection changed after test barrier')
    atomic_json(frozen, selection)
    variants = [('teacher', teacher), ('student', load_student(models / 'best.pt')),
                ('initial_student', load_student(models / 'initial.pt')), ('last_student', load_student(models / 'last.pt'))]
    variants += [(name, None) for name in ('constant_phase_0', 'random', 'always_switch', 'queue_greedy')]
    records = []
    for name, policy in variants:
        identity = config['teacher_sha256'] if name == 'teacher' else (fingerprint(policy) if policy is not None else None)
        for case in splits['test']:
            if stop.requested:
                return False
            path = output / 'test_cases' / f"{name}-{case['profile']}-{case['seed']}.json"
            if path.exists():
                record = read(path)
                if record['policy_sha256'] != identity:
                    raise ValueError('Cached test policy changed')
            else:
                record = dict(policy_sha256=identity, **evaluate([case], output / 'worlds' / f"{case['profile']}-{case['seed']}", model=policy, variant=name)[0])
                atomic_json(path, record)
                print(f"TEST {name} {case['profile']} {case['seed']}: cost={record['cost_per_second']:.3f}", flush=True)
            records.append(record)
    paths = collect(splits['test'], 'test', 0, 'teacher', output, teacher, config, stop)
    if paths is None:
        return False
    student = load_student(models / 'best.pt')
    fidelity = offline(student, dataset(paths), config)
    atomic_json(output / 'offline_test.json', fidelity)
    for case in splits['test']:
        paired = [r for r in records if r['profile'] == case['profile'] and r['seed'] == case['seed']]
        if any(r['input_sha256'] != paired[0]['input_sha256'] for r in paired):
            raise ValueError('Unpaired test inputs')
    atomic_json(output / 'test_results.json', records)
    fields = ['variant', 'profile', 'seed', 'arrived', 'remaining', 'waiting_for_insertion', 'cost_per_second', 'all_axes_served', 'collisions', 'teleports']
    write_csv(output / 'test_per_seed.csv', records, fields)
    actor = teacher.ppo.policy
    teacher_size = sum(p.numel() for p in actor.mlp_extractor.policy_net.parameters()) + sum(p.numel() for p in actor.action_net.parameters())
    student_size = sum(p.numel() for p in student.parameters())
    atomic_json(output / 'compression.json', dict(teacher_actor_parameters=teacher_size, student_parameters=student_size,
                parameter_reduction=teacher_size / student_size, student_float32_weight_bytes=student_size * 4,
                student_changed=fingerprint(student) != fingerprint(load_student(models / 'initial.pt'))))
    lines = ['# Дистилляция собственного teacher в student', '',
             f"Student: 29 → {' → '.join(map(str, config['hidden']))} → 2, ReLU; {student_size} параметров.",
             f'Teacher actor: {teacher_size}; уменьшение параметров: {teacher_size / student_size:.1f}×.',
             f"Выбран epoch {state['best_epoch']} по SUMO validation cost {state['best_cost']:.3f}. Test не участвовал в выборе.",
             f"Всего обучено {state['epoch']} эпох, раундов: {config['rounds']}. Раунд 0 — teacher/exploration; следующие — DAgger.", '',
             f"На состояниях teacher из test: совпадение действий {fidelity['action_agreement']:.2%}; KL(T=1)={fidelity['kl_t1']:.6f}.",
             'Это offline fidelity; качество замкнутого управления оценивается отдельно ниже. Все варианты используют одинаковые ограничения фаз.', '']
    for profile in ('balanced', 'tidal_peak'):
        lines += [f'## {profile}', '', '| Вариант | Cost/с ↓ | Прибыли ↑ | Ждут вставки в конце ↓ | Обе оси во всех случаях |', '|---|---:|---:|---:|---|']
        for name, _ in variants:
            local = [r for r in records if r['variant'] == name and r['profile'] == profile]
            lines.append(f"| {name} | {mean(r['cost_per_second'] for r in local):.3f} | {mean(r['arrived'] for r in local):.1f} | "
                         f"{mean(r['waiting_for_insertion'] for r in local):.1f} | {'да' if all(r['all_axes_served'] for r in local) else 'нет'} |")
        baseline = mean(r['cost_per_second'] for r in records if r['variant'] == 'teacher' and r['profile'] == profile)
        compressed = mean(r['cost_per_second'] for r in records if r['variant'] == 'student' and r['profile'] == profile)
        lines += ['', f'Изменение стоимости student относительно teacher: {(compressed / baseline - 1) * 100:+.2f}%.', '']
    lines += ['Обслуживание обеих осей частично обеспечено max_green. Сжатие не доказывает сохранения качества: '
              'смотрите парные test-метрики, исходный student и простые контроллеры. Это один seed обучения student и одна геометрия.', '',
              'Экспорт float32: exports/student_weights.npz, student_architecture.json, student.pt2 (batch 1). '
              'Это подготовка модели; ESP32 firmware и квантизация здесь не реализованы. '
              'Признак pending_insertion остаётся симуляторным. Ограничения фаз выполняет внешняя среда.']
    (output / 'report.md').write_text('\n'.join(lines) + '\n')
    export_student(student, models / 'exports')
    if sha(models / 'best.pt') != selection['student_sha256'] or sha(models / 'teacher_reference.zip') != config['teacher_sha256']:
        raise ValueError('Frozen weights changed during test')
    return True


def run(config_path=DEFAULT_CONFIG, run_dir=DEFAULT_RUN, models_dir=None, prepare_only=False, stop=None):
    output = Path(run_dir).resolve()
    config = settings(config_path)
    models = Path(models_dir).resolve() if models_dir else REPOSITORY_ROOT / 'checkpoints/student' / output.name
    stop = stop or StopRequest()
    torch.set_num_threads(config.get('torch_threads', 2))
    with run_lock(output), (output / 'console.log').open('a', buffering=1) as log:
        with redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
            splits = initialize(config, output, models)
            state = torch.load(models / 'last.pt', map_location='cpu', weights_only=True)
            if prepare_only:
                phase = read(output / 'status.json')['phase'] if (output / 'status.json').exists() else 'prepared'
                plots(output, state, phase)
                print('Prepared frozen teacher, scenarios and initial student. Training not started.', flush=True)
                return output
            if (output / 'complete.json').exists():
                if sha(models / 'best.pt') != read(output / 'complete.json')['student_sha256']:
                    raise ValueError('Completed student checkpoint changed')
                print('Already complete:', output / 'report.md', flush=True)
                return output
            try:
                teacher = Teacher(models / 'teacher_reference.zip')
                if (output / 'selection_frozen.json').exists() and not state['training_complete']:
                    raise ValueError('Test barrier exists; training must not restart')
                state = train_rounds(config, splits, output, models, teacher, stop)
                if state is None:
                    state = torch.load(models / 'last.pt', map_location='cpu', weights_only=True)
                    plots(output, state, 'paused')
                    return output
                plots(output, state, 'test')
                if not test_and_report(config, splits, output, models, teacher, state, stop):
                    plots(output, state, 'paused_during_test')
                    return output
                atomic_json(output / 'complete.json', dict(student_sha256=sha(models / 'best.pt'), teacher_sha256=config['teacher_sha256']))
                plots(output, state, 'complete')
                print('Complete. Report:', output / 'report.md', flush=True)
                print('Student:', models / 'best.pt', flush=True)
            except BaseException as exc:
                status(output, phase='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed', error=str(exc))
                traceback.print_exc()
                raise
    return output


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--run-dir', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--models-dir', type=Path)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    stop = StopRequest()
    signal.signal(signal.SIGINT, stop.handle)
    signal.signal(signal.SIGTERM, stop.handle)
    run(args.config, args.run_dir, args.models_dir, args.prepare_only, stop)
