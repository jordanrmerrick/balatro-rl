"""RL environment and models (lane I). Not imported by the core.

* :mod:`balatro.rl.layout`  -- fixed macro action slots and the mask builder (numpy only)
* :mod:`balatro.rl.obs`     -- entity-structured observation encoder and key vocabulary
* :mod:`balatro.rl.env`     -- ``BalatroMacroEnv`` (gymnasium); rounds are played by a RoundPolicy
* :mod:`balatro.rl.vec_env` -- sync / subprocess vector envs with auto-reset
* :mod:`balatro.rl.model`   -- transformer policy/value net (torch)
* :mod:`balatro.rl.ppo`     -- masked PPO training loop (torch)

Needs the ``rl`` extra: ``uv sync --extra rl``.
"""
