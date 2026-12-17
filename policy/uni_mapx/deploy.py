"""XPolicyLab deployment loop for one environment per policy server.

Uses only the environment's public methods (`is_episode_end`, `get_obs`, `take_action`) and polls the
policy server until the next batch of actions is ready.
"""

from __future__ import annotations


def _resolve_env_and_client(args, kwargs):
    """Accept both positional (env, model_client) and keyword invocation cleanly."""
    if len(args) >= 2:
        return args[0], args[1]
    model_client = kwargs.get("model_client", args[1] if len(args) > 1 else None)
    if len(args) >= 1:
        env = args[0]
    else:
        other_keys = [k for k in kwargs if k != "model_client"]
        if not other_keys:
            raise TypeError("Missing environment handle argument")
        env = kwargs[other_keys[0]]
    return env, model_client


def eval_one_episode(*args, **kwargs):
    """Single-environment closed-loop evaluation with bounded poll_action keepalive."""
    env, model_client = _resolve_env_and_client(args, kwargs)
    model_client.call(func_name="reset")
    try:
        while not env.is_episode_end():
            obs = env.get_obs()
            model_client.call(func_name="update_obs", obs=obs)
            while True:
                reply = model_client.call(func_name="poll_action")
                if reply.get("ready"):
                    actions = reply["actions"]
                    break
            for action in actions:
                env.take_action(action)
                if env.is_episode_end():
                    break
    except BaseException:
        try:
            model_client.call(func_name="trial_end", obs={})
        except Exception:
            pass
        raise
    else:
        model_client.call(func_name="trial_end", obs={})


def eval_one_episode_batch(*args, **kwargs):
    """Batch entrypoint delegating single-env servers to eval_one_episode."""
    env, model_client = _resolve_env_and_client(args, kwargs)
    num_envs = int(getattr(env, "num_envs", 1))
    if num_envs != 1:
        raise ValueError("Uni-MapX supports one environment per policy server instance")
    eval_one_episode(env, model_client)
