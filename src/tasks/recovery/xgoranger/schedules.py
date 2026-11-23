"""Ranger action-rate weights relative to the current training invocation."""
import math


def linear_action_rate_weight(relative_iteration, start_weight=-.1, end_weight=-.6,
                              ramp_iterations=3000):
    if ramp_iterations <= 0:
        raise ValueError('ramp_iterations must be positive')
    if not all(math.isfinite(v) for v in (relative_iteration, start_weight, end_weight)):
        raise ValueError('Schedule inputs must be finite')
    progress = min(max(float(relative_iteration) / ramp_iterations, 0.), 1.)
    return float(start_weight + (end_weight - start_weight) * progress)


def begin_action_rate_schedule(env, steps_per_iteration=None):
    """Start a new local schedule after checkpoint counters have been restored."""
    cfg = env.cfg.events.get('action_rate_schedule')
    if cfg is None:
        return
    env._ranger_action_rate_run_start_step = int(env.common_step_counter)
    env._ranger_action_rate_steps_per_iteration = int(steps_per_iteration or cfg.params['steps_per_iteration'])
    env._ranger_action_rate_last_logged_iteration = -1
    update_action_rate_weight(env, None, **cfg.params)


def update_action_rate_weight(env, env_ids, start_weight=-.1, end_weight=-.6,
                              ramp_iterations=3000, steps_per_iteration=48):
    """Update the next control step's reward weight without changing actions."""
    del env_ids
    steps_per_iteration = getattr(env, '_ranger_action_rate_steps_per_iteration', steps_per_iteration)
    if steps_per_iteration <= 0:
        raise ValueError('steps_per_iteration must be positive')
    if not hasattr(env, '_ranger_action_rate_run_start_step'):
        env._ranger_action_rate_run_start_step = max(int(env.common_step_counter) - 1, 0)
        env._ranger_action_rate_last_logged_iteration = -1
    elapsed = max(int(env.common_step_counter) - env._ranger_action_rate_run_start_step, 0)
    relative_iteration = elapsed / steps_per_iteration
    weight = linear_action_rate_weight(relative_iteration, start_weight, end_weight, ramp_iterations)
    env.reward_manager.get_term_cfg('action_rate').weight = weight
    env._ranger_action_rate_schedule_state = dict(
        run_start_step=env._ranger_action_rate_run_start_step,
        relative_iteration=relative_iteration, start_weight=start_weight,
        end_weight=end_weight, ramp_iterations=ramp_iterations,
        steps_per_iteration=steps_per_iteration, weight=weight)
    iteration = int(relative_iteration)
    last = env._ranger_action_rate_last_logged_iteration
    if last < 0 or iteration - last >= 100 or last < ramp_iterations <= iteration:
        print(f'RANGER_ACTION_RATE_SCHEDULE relative_iter={relative_iteration:.3f} '
              f'weight={weight:.6f} start={start_weight} end={end_weight} '
              f'ramp_iterations={ramp_iterations}', flush=True)
        env._ranger_action_rate_last_logged_iteration = iteration
