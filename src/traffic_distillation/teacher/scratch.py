"""Bounded from-scratch PPO pilot: diagnose learning separately from safety guards."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
from statistics import mean
from tempfile import mkdtemp
import tomllib

import numpy as np

from traffic_distillation.config import REPOSITORY_ROOT, load_experiment
from traffic_distillation.teacher.scratch_env import ScratchWorld, SharedWorldVecEnv


DEFAULT_CONFIG = REPOSITORY_ROOT / 'experiments/teacher_scratch/config.toml'


def fingerprint(model, actor_only=False):
    digest = hashlib.sha256()
    for key, tensor in sorted(model.policy.state_dict().items()):
        if not actor_only or key.startswith(('mlp_extractor.policy_net.', 'action_net.')):
            digest.update(key.encode())
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def prepare_cases(output, config):
    from traffic_distillation.simulation.prepare_unitsa import generate_scenario
    splits = {}
    for split in ('train', 'validation', 'test'):
        splits[split] = []
        for profile in ('balanced', 'tidal_peak'):
            for seed in config[f'{split}_seeds']:
                folder = output / 'datasets' / split / f'{profile}-{seed}'
                generate_scenario(folder, seed=seed, vehicles=600 if profile == 'tidal_peak' else 1800,
                                  period=0.8 if profile == 'tidal_peak' else 2, profile=profile)
                splits[split].append(dict(profile=profile, seed=seed, experiment=str(folder / 'experiment.toml')))
    write_json(output / 'splits.json', splits)
    return splits


def baseline_actions(world, variant, rng):
    if variant == 'random':
        return rng.integers(0, 2, size=2)
    actions = []
    for tls in world.tls_ids:
        light = world.lights[tls]
        if variant == 'constant_phase_0':
            action = 0
        elif variant == 'always_switch':
            action = 1 - light['phase']
        elif variant == 'queue_greedy':
            queues = [sum(world.sumo.lane.getLastStepHaltingNumber(lane) for lane in lanes)
                      for lanes in light['phase_lanes']]
            action = int(np.argmax(queues)) if queues[0] != queues[1] else light['phase']
        else:
            raise ValueError(variant)
        actions.append(action)
    return actions


def evaluate(cases, workspace, model=None, variant='policy'):
    world = ScratchWorld([row['experiment'] for row in cases], workspace)
    records = []
    try:
        for case in cases:
            obs = world.reset()
            rng = np.random.default_rng(case['seed'])
            while world.time < world.seconds:
                actions = model.predict(obs, deterministic=True)[0] if model is not None else baseline_actions(world, variant, rng)
                obs, _, _, _ = world.advance(actions)
            record = {**case, **world.summary(), 'variant': variant}
            config = load_experiment(case['experiment'])
            record['input_sha256'] = {key: hashlib.sha256(config[key].read_bytes()).hexdigest()
                                      for key in ('network', 'routes')}
            if record['unaccounted_vehicles'] or record['collisions'] or record['teleports']:
                raise RuntimeError(f'Invalid evaluation: {record}')
            records.append(record)
    finally:
        world.close()
    return records


def selection_score(records):
    # Exactly the undiscounted training cost, averaged over both junctions and time.
    return mean(row['cost_per_second'] for row in records)


def report(output, history, tests, identity):
    lines = ['# PPO + MLP с нуля: первый короткий эксперимент', '',
             f"Шагов PPO: {identity['steps']}; завершённых миров обучения: {identity['episodes']}. "
             f"Веса actor изменились: {identity['actor_changed']}. Checkpoint выбран на шаге {identity['selected_steps']}.", '',
             'Один шаг PPO — решение одного перекрёстка. Два решения выполняются одновременно за 5 секунд SUMO. '
             'Два столбца rollout соответствуют связанным агентам, а не независимым симуляциям. '
             'Actor общий, наблюдения и награды локальные. Обучение — со случайным выбором действий, оценка — deterministic.', '',
             'State: 29 признаков (16 плотностей/очередей входящих полос, 8 плотностей выходов, '
             '2 индикатора зелёной фазы, индикатор жёлтого, возраст зелёного, очередь вставки). '
             'Action: запрос фазы 0 или 1 каждые 5 секунд. Жёлтый 3 с, зелёный 10–50 с; '
             'ограничения одинаковы для всех вариантов. Reward = −sum(queue + pending + 0.1*incoming_vehicles)/(5*20) '
             'за интервал. Actor и critic: отдельные MLP 256×256, Tanh; случайная инициализация. '
             'История кадров и чужие веса не используются.', '',
             'Сценарии train/validation/test длятся по 600 с; режимы tidal меняются каждые 120 с. '
             'Геометрия общая, seed маршрутов разделены. Это пилот, не доказательство переноса или сходимости.', '',
             '| PPO steps | Validation cost ↓ |', '|---|---:|']
    lines += [f"| {row['steps']} | {row['score']:.3f} |" for row in history]
    for profile in ('balanced', 'tidal_peak'):
        lines += ['', f'## Test: {profile}', '',
                  '| Вариант | Прибыли ↑ | Cost/с ↓ | Очередь в сети, средняя ↓ | Ждут вставки в конце ↓ | Оба направления на обоих узлах | Доля принудительных переключений |',
                  '|---|---:|---:|---:|---:|---|---:|']
        variants = list(dict.fromkeys(r['variant'] for r in tests))
        for variant in variants:
            rows = [r for r in tests if r['profile'] == profile and r['variant'] == variant]
            forced = sum(l['forced_switches'] for r in rows for l in r['lights'].values())
            switches = sum(l['switches'] for r in rows for l in r['lights'].values())
            queue = mean(sum(l['mean_queue'] for l in r['lights'].values()) for r in rows)
            lines.append(f"| {variant} | {mean(r['arrived'] for r in rows):.1f} | "
                         f"{mean(r['cost_per_second'] for r in rows):.2f} | {queue:.2f} | "
                         f"{mean(r['waiting_for_insertion'] for r in rows):.1f} | "
                         f"{'да' if all(r['all_axes_served'] for r in rows) else 'нет'} | {forced / max(switches, 1):.1%} |")
    lines += ['', 'initial — случайно инициализированная сеть до обучения; selected — выбор по validation '
              '(может совпасть с initial); last_trained — конец обучения. Constant phase 0 показывает вклад '
              'защитного максимума зелёного. Always switch здесь работает с новым минимумом зелёного, '
              'поэтому его числа нельзя напрямую сравнивать с прежним UniTSA-экспериментом.', '',
              'Обслуживание направлений само по себе не доказывает обучение: max_green обеспечивает смену фаз '
              'даже у постоянной политики. Изменение весов подтверждает оптимизацию; выигрыш относительно '
              'initial/constant/random на отложенных сценариях оценивает полезность обучения. '
              'Превосходство над queue_greedy не гарантируется. test_results.json содержит crossings EW/NS '
              'для каждого перекрёстка, добровольные/принудительные переключения и баланс машин.', '',
              'Кривая: summary.png. Конфигурация: config.json. Чужие checkpoint и исходники third_party не изменялись.']
    (output / 'report.md').write_text('\n'.join(lines) + '\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axis = plt.subplots(figsize=(7, 4))
    axis.plot([row['steps'] for row in history], [row['score'] for row in history], 'o-')
    axis.set(xlabel='Agent transitions (2 per joint SUMO step)', ylabel='Validation cost / second',
             title='PPO from scratch: lower is better')
    fig.tight_layout()
    fig.savefig(output / 'summary.png', dpi=160)
    plt.close(fig)


def train(config_path=DEFAULT_CONFIG, timesteps=None):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.logger import configure

    torch.set_num_threads(2)
    config = tomllib.loads(Path(config_path).read_text())
    if timesteps is not None:
        config['total_timesteps'] = timesteps
    groups = [set(config[f'{split}_seeds']) for split in ('train', 'validation', 'test')]
    if any(groups[i] & groups[j] for i in range(3) for j in range(i)):
        raise ValueError('Scenario seed splits must be disjoint')
    rollout = 2 * config['ppo']['n_steps']
    if (config['total_timesteps'] <= 0 or config['checkpoint_interval'] <= 0
            or config['total_timesteps'] % rollout or config['checkpoint_interval'] % rollout):
        raise ValueError('Budget and checkpoint interval must be positive multiples of rollout size')
    parent = REPOSITORY_ROOT / 'results/teacher_scratch/runs'
    parent.mkdir(parents=True, exist_ok=True)
    output = Path(mkdtemp(prefix='scratch-', dir=parent))
    models = REPOSITORY_ROOT / 'checkpoints/teacher_scratch' / output.name
    models.mkdir(parents=True)
    write_json(output / 'config.json', config)
    splits = prepare_cases(output, config)
    rng = np.random.default_rng(config['training_seed'])
    train_cases = list(splits['train'])
    rng.shuffle(train_cases)
    env = SharedWorldVecEnv(ScratchWorld([r['experiment'] for r in train_cases], output / 'training_work'))
    model = PPO('MlpPolicy', env, device='cpu', seed=config['training_seed'], verbose=0,
                policy_kwargs=dict(net_arch=dict(pi=config['architecture']['actor'], vf=config['architecture']['critic'])),
                **config['ppo'])
    model.set_logger(configure(str(output), ['csv']))
    initial = fingerprint(model, actor_only=True)
    model.save(models / 'initial.zip')
    history = []
    best = float('inf')
    selected_steps = 0

    class Progress(BaseCallback):
        def _on_step(self):
            if self.num_timesteps % 2048 == 0:
                print(f"PPO {self.num_timesteps}/{config['total_timesteps']}; completed worlds={len(env.world.completed)}", flush=True)
            return True

    targets = list(range(config['checkpoint_interval'], config['total_timesteps'] + 1, config['checkpoint_interval']))
    if not targets or targets[-1] != config['total_timesteps']:
        targets.append(config['total_timesteps'])
    try:
        for target in [0, *targets]:
            if target:
                model.learn(total_timesteps=target - model.num_timesteps, reset_num_timesteps=False, callback=Progress())
            model.save(models / f'step-{target}.zip')
            # libsumo owns one world per process. Pause and close training before evaluating.
            env.world.close()
            records = evaluate(splits['validation'], output / 'validation_work', model=model)
            write_json(output / f'validation-{target}.json', records)
            score = selection_score(records)
            history.append(dict(steps=target, score=score, actor_sha256=fingerprint(model, actor_only=True)))
            write_json(output / 'training_history.json', history)
            if score < best:
                best, selected_steps = score, target
                shutil.copy2(models / f'step-{target}.zip', models / 'best.zip')
            print(f'Validation step={target}: cost={score:.3f}; best={selected_steps}', flush=True)
            # A fresh episode after every validation; no stale rollout observation survives.
            model._last_obs = None
            model._last_episode_starts = np.ones(2, dtype=bool)
        model.save(models / 'last.zip')
        identity = dict(steps=model.num_timesteps, episodes=len(env.world.completed), selected_steps=selected_steps,
                        actor_changed=fingerprint(model, actor_only=True) != initial,
                        actor_initial_sha256=initial, actor_final_sha256=fingerprint(model, actor_only=True),
                        selected_sha256=hashlib.sha256((models / 'best.zip').read_bytes()).hexdigest(),
                        policy_parameters=sum(p.numel() for p in model.policy.parameters()),
                        actor_parameters=sum(p.numel() for p in model.policy.mlp_extractor.policy_net.parameters())
                                         + sum(p.numel() for p in model.policy.action_net.parameters()),
                        from_scratch=True, test_used_for_selection=False)
        if not identity['actor_changed']:
            raise RuntimeError('Actor weights did not change')
        write_json(output / 'identity.json', identity)
        write_json(output / 'training_episodes.json', env.world.completed)
        for name, steps in (('initial', 0), ('best', selected_steps), ('last', model.num_timesteps)):
            write_json(models / f'{name}.json', dict(algorithm='PPO', architecture='MLP',
                       observation_version='scratch_lane_v1', trained_steps=steps, from_scratch=True,
                       interval_seconds=5, min_green_seconds=10, max_green_seconds=50, yellow_seconds=3))
    finally:
        env.close()
    print('Selection frozen; evaluating held-out test cases', flush=True)
    tests = []
    for variant, checkpoint in [('initial', 'initial'), ('selected', 'best'), ('last_trained', 'last'),
                                ('constant_phase_0', None), ('random', None), ('always_switch', None), ('queue_greedy', None)]:
        policy = PPO.load(models / f'{checkpoint}.zip', device='cpu') if checkpoint else None
        records = evaluate(splits['test'], output / 'test_work', model=policy, variant=variant)
        tests.extend(records)
        write_json(output / 'test_results.json', tests)
        print(f"TEST {variant}: cost={selection_score(records):.3f}, all axes served={all(r['all_axes_served'] for r in records)}", flush=True)
    for case in splits['test']:
        paired = [r for r in tests if r['profile'] == case['profile'] and r['seed'] == case['seed']]
        assert all(r['input_sha256'] == paired[0]['input_sha256'] for r in paired)
    assert hashlib.sha256((models / 'best.zip').read_bytes()).hexdigest() == identity['selected_sha256']
    with (output / 'test_per_seed.csv').open('w', newline='') as stream:
        keys = ['variant', 'profile', 'seed', 'arrived', 'remaining', 'waiting_for_insertion', 'cost_per_second', 'all_axes_served']
        writer = csv.DictWriter(stream, fieldnames=keys, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(tests)
    report(output, history, tests, identity)
    print('Report:', output / 'report.md', flush=True)
    print('Weights:', models, flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--timesteps', type=int)
    args = parser.parse_args()
    train(args.config, args.timesteps)
